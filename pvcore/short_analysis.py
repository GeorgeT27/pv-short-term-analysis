"""短期：单个窗口（D+1 / D+4）的逐站面板 + 指标 + 舰队总览。读数据在入口脚本里做一次，这里只编排。

功率打分 = 打分模型（场站 / 省级各自指定）对南网宽表真值，窗口内对齐；没有真值（新报告）就只画预测。
省级伪站不进舰队排名，单独写 province_power.csv。任何单站异常只打一行 [error]，其余站照跑。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .ghi_real import split_side
from .history_raw import is_area_station
from .input_table import capacity, col_series, station_rows
from .metrics import scoring_prediction, flag_outliers, nanwang_factor_row, rmse
from .panel_data import build_panels_or_skip_backtest, find, has_data
from .panels import DEFAULT_PANELS
from .plots_short import plot_dashboard
from .plots_station import plot_station
from .predict_ds import metric_model_for
from .report_data import station_record, write_snapshot
from .timeseries import _aligned, sanitize

WINDOW_OFFSETS = {"D+1": 1, "D+4": 4}
STEP = pd.Timedelta(minutes=15)
ISSUE_OFFSET = pd.Timedelta(hours=10, minutes=15)          # 短期首个预测点 = 起报 D 10:00 + 15min
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


@dataclass
class ShortContext:
    inp: pd.DataFrame
    preds: dict
    truth: dict
    report_day: pd.Timestamp
    args: object
    panels: tuple = DEFAULT_PANELS
    backtest: object = None                    # pvcore.backtest.ShortBacktest；None = 不画回测线
    ghi_real: dict = field(default_factory=dict)   # {站: 实测 GHI}


def compute_windows(D, wanted) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    D = pd.Timestamp(D).normalize()
    day = pd.Timedelta(days=1)
    return [(w, D + WINDOW_OFFSETS[w] * day, D + (WINDOW_OFFSETS[w] + 1) * day) for w in wanted]


def stations_of(ctx: ShortContext) -> list[str]:
    sts = [str(s) for s in pd.unique(ctx.inp["station"])]
    return sts + [s for s in ctx.preds if s not in sts]


def _in_win(s: pd.Series, win) -> pd.Series:
    if s is None or s.empty:
        return EMPTY
    return s[(s.index >= win[0]) & (s.index < win[1])].dropna()


def _station(ctx, st, win, pfx):
    """一个站：面板数据 + 功率指标行 + 舰队记录 + 是否缺真值。"""
    a = ctx.args
    rows = station_rows(ctx.inp, st)
    cap = capacity(rows)
    models = ctx.preds.get(st, {})
    metric = metric_model_for(st, a.metric_model_station, a.metric_model_prov)
    truth = ctx.truth.get(st, EMPTY)

    def fetch(col, side):
        if col.source == "power_truth":
            return truth
        if col.source == "ghi_real":
            D = ctx.report_day
            return split_side(ctx.ghi_real.get(st, EMPTY), side, D + ISSUE_OFFSET - STEP, D + ISSUE_OFFSET)
        return col_series(rows, col.name, side)

    bt = None
    if ctx.backtest is not None:
        try:
            bt = ctx.backtest.for_station(st)
        except Exception as e:                               # noqa: BLE001 —— 回测线出错只少画，不影响线上
            print(f"  {pfx}[warn] station {st}: backtest lines skipped ({type(e).__name__}: {e})")
    pdat = build_panels_or_skip_backtest(ctx.panels, fetch, models, metric, bt, f"  {pfx}[warn] station {st}")
    prow, rec, no_truth = None, {"station": st}, False

    pred = models.get(metric) if metric else None
    power = find(pdat, "Power", "future")
    if pred is None:
        if models:
            print(f"  {pfx}[warn] station {st}: no '{metric}' prediction -> drawn, not scored")
    elif _in_win(truth, win).empty:
        no_truth = True
        if power is not None:
            power.note = "truth not available yet"
    else:
        al = _aligned(truth, pred, a.drop_night, a.night_end_hour, win)
        al_all = _aligned(truth, scoring_prediction(pred), False, a.night_end_hour, win)
        if al_all is not None:
            times_all, t_all, p_all = al_all
            nw = nanwang_factor_row(t_all, p_all, cap)
            _, t, p = al if al is not None else ([], np.array([]), np.array([]))
            rv = rmse(p, t) if len(t) else np.nan
            n = len(t_all) if nw else 0
            prow = {"station": st, "model": metric, "power_rmse": round(rv, 6),
                    "power_nrmse": round(rv / cap * 100, 4) if cap else np.nan,
                    "nanwang_official_power": nw.get("nanwang_official_power", np.nan),
                    "capacity": cap if cap else np.nan, "n_points": n, "rmse_n_points": len(t),
                    "t_start": str(times_all.min()), "t_end": str(times_all.max())}
            rec.update(power_rmse=round(rv, 4), power_nrmse=prow["power_nrmse"],
                       capacity=cap, n_points=n)
            rec.update(nw)
        else:
            no_truth = True

    return pdat, prow, rec, no_truth


def run_window(ctx: ShortContext, label: str, win, out_dir: str) -> dict:
    a = ctx.args
    pfx = f"[{label}] "
    os.makedirs(out_dir, exist_ok=True)
    D = ctx.report_day
    day = pd.Timedelta(days=1)
    bands = [win] if win[0] == D + day else [(D + day, D + 2 * day), win]
    power_rows, prov_rows, fleet, hourly, jobs, no_truth = [], [], [], {}, [], []
    stations, errors = stations_of(ctx), 0
    html_rows, html_series, html_errors = [], {}, []
    for st in stations:
        try:
            pdat, prow, rec, nt = _station(ctx, st, win, pfx)
            if not has_data(pdat):
                print(f"  {pfx}[warn] station {st}: no data -> skipped")
                continue
            row, series = station_record("short", D, WINDOW_OFFSETS[label], st, pdat,
                                         station_rows(ctx.inp, st),
                                         metric_model_for(st, a.metric_model_station, a.metric_model_prov), a)
        except Exception as e:                               # noqa: BLE001
            print(f"  {pfx}[error] station {st}: {type(e).__name__}: {e}")
            errors += 1
            html_errors.append(f"{st}: {type(e).__name__}: {e}")
            continue
        power_panel = find(pdat, "Power", "future")
        if power_panel is not None and row["acc"] is not None:
            power_panel.note = f"南网{'中期（短期公式）' if label == 'D+4' else '短期'}准确率={row['acc']:.2f}%"
        rec["nanwang_official_power"] = row["acc"]
        html_rows.append(row)
        html_series[st] = series
        area = is_area_station(st)
        if prow:
            (prov_rows if area else power_rows).append(prow)
        if not area:
            fleet.append(rec)
            hourly[st] = row["hourlyAcc"]
        if nt:
            no_truth.append(st)
        jobs.append((st, pdat))

    if no_truth:
        print(f"  {pfx}truth not available for {len(no_truth)} station(s) in {win[0]:%Y-%m-%d} -> prediction only")

    fdf = pd.DataFrame(fleet)
    sel = None
    if a.worst_only > 0 and "nanwang_official_power" in fdf and np.isfinite(fdf["nanwang_official_power"].astype(float)).any():
        scored = fdf[np.isfinite(fdf["nanwang_official_power"].astype(float))]
        ranked = scored.sort_values("nanwang_official_power", ascending=True)
        sel = set(ranked.head(a.worst_only)["station"])
        print(f"  {pfx}[worst-only] drawing {sorted(sel)}")
    imgs = 0
    if not (a.no_plots or a.no_station_plots):
        frange = (D + ISSUE_OFFSET, win[1])
        for st, pdat in jobs:
            if sel is not None and st not in sel:
                continue
            if plot_station(st, f"issue {D:%Y-%m-%d} 10:00   {label}", pdat,
                            os.path.join(out_dir, f"station_{sanitize(st)}.png"), a.tick_hours, frange, bands):
                imgs += 1

    prod = [f"station PNG x{imgs}"] if imgs else []
    if power_rows:
        pd.DataFrame(power_rows).sort_values("nanwang_official_power", ascending=True, na_position="last").to_csv(
            os.path.join(out_dir, "station_power_rmse.csv"), index=False)
        prod.append("station_power_rmse.csv")
    if prov_rows:
        pd.DataFrame(prov_rows).to_csv(os.path.join(out_dir, "province_power.csv"), index=False)
        prod.append("province_power.csv")
    if not a.no_fleet and "nanwang_official_power" in fdf:
        nr = fdf["nanwang_official_power"].astype(float)
        fdf["power_outlier"] = flag_outliers(-nr.to_numpy(), a.mad_k)
        fdf["power_rank"] = nr.rank(ascending=True, method="min").astype("Int64")
        out = fdf.sort_values("nanwang_official_power", ascending=True, na_position="last")
        out.to_csv(os.path.join(out_dir, "fleet_ranking.csv"), index=False)
        prod.append("fleet_ranking.csv")
        if not a.no_plots:
            ddf = fdf if sel is None else fdf[fdf["station"].isin(sel)]
            try:
                plot_dashboard(ddf, hourly, a, out_dir)
                prod.append("fleet_overview.png")
            except Exception as e:                           # noqa: BLE001
                print(f"  {pfx}[warn] fleet_overview.png failed ({type(e).__name__}: {e})")
    write_snapshot(os.path.join(out_dir, "report.json"), "short", D, WINDOW_OFFSETS[label],
                   html_rows, html_series, a, errors=html_errors)
    prod.append("report.json")
    print(f"  {pfx}-> {out_dir}: " + (" + ".join(prod) if prod else "nothing scored"))
    return {"scored": len(power_rows) + len(prov_rows), "no_truth": no_truth,
            "stations": len(stations), "errors": errors}
