#!/usr/bin/env python3
"""超短期分析：分析日 D 当天 96 点，每 15min 一次起报、每次一个 ds 文件。

数据：
  --input-dir       ds_trajectory_input/.../predict_type=ultra_short/date=D/（每次起报一份，读入后聚合）
                    左列历史 = 当天最早一份的整条历史 list；右列气象预测 = 各次起报 lead-1 拼接
  --predict-dir     场站、省级两个当天目录；每个目标 t 的 16 个预测来自起报 t-15min..t-4h，
                    起报只认 [--issue-start, --issue-end]（缺省 02:15–19:45），范围外记 0、范围内缺失记 NaN，
                    画图时目标 t 在范围外（夜间）整行置 0；打分仅置零原始有效预测、排除构造零及缺失；
                    曲线 = 16 个 lead 等权平均（南网超短期公式各 lead 等权）
  --hist-root       南网宽表根目录，功率真值读最新日期文件夹
  --ghi-real-root   可选：场站实测 GHI（final_ghi，一天一个文件），画进 GHI 图的历史 7 天和预测侧，只画不打分
  --backtest-root   可选：backtest_infer.py 的输出目录。有就加回测线（历史 = 当天最早一份回测 input，未来 = 各次起报 lead-1，
                    预测 = 各组 16 lead 等权平均），只画不打分
指标：power_rmse / power_nrmse 用平均曲线对真值（--drop-night 生效）；nanwang_ultrashort 按公式逐 lead 算，
全天有效目标点（最多96点）、不受 --drop-night 影响。省级伪站单独写 province_power.csv。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from pvcore.backtest import load_ultra_backtest
from pvcore.ghi_real import HIST, load_ghi_real, split_side
from pvcore.history_raw import is_area_station, load_power_truth
from pvcore.input_table import CAP_COL, capacity, col_series, station_rows
from pvcore.metrics import nanwang_ultrashort, rmse
from pvcore.panel_data import build_panels_or_skip_backtest, find, has_data
from pvcore.panels import DEFAULT_PANELS, input_fields, panels_arg, warn_missing, with_ghi_real
from pvcore.plots_station import plot_station
from pvcore.predict_ds import metric_model_for
from pvcore.report_data import issue_coverage, station_record, write_snapshot
from pvcore.timeseries import _aligned, sanitize
from pvcore.ultra import (apply_night_zero, lead1_series, lead_average, load_ultra_history, load_ultra_inputs,
                          load_ultra_predictions, target_grid)
from pvcore.weather_aggregation import configure, output_fields, source_fields

EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def _input_columns(panels, side: str | None = None) -> list[str]:
    """ultra input 只读这些列：聚合规则的原始字段 + 面板直接引用的 input 列 + 容量。
    side="future" 时只要预测侧（*_predict 原始字段 + future 面板的 input 列）。"""
    rule_fields = source_fields()
    panel_cols = set(input_fields(panels, side))
    if side == "future":
        return sorted({"station", "timestamp_win"} | {f for f in rule_fields if f.endswith("_predict")} | panel_cols)
    return sorted({"station", "timestamp_win", CAP_COL} | rule_fields | panel_cols)


def _station(st, a, D, hist_df, inputs, mats, truth, grid, win, backtest=None, ghi_real=None):
    rows = station_rows(hist_df, st)
    cap = capacity(rows)
    metric = metric_model_for(st, a.metric_model_station, a.metric_model_prov)
    zeroed = {m: apply_night_zero(mat, D, a.issue_start, a.issue_end, preserve_missing=False)
              for m, mat in mats.get(st, {}).items()}
    models = {m: lead_average(z).dropna() for m, z in zeroed.items()}
    tr = truth.get(st, EMPTY)

    def fetch(col, side):
        if col.source == "power_truth":
            return tr
        if col.source == "ghi_real":
            return split_side((ghi_real or {}).get(st, EMPTY), side, rows["timestamp_win"].max() if len(rows) else D, D)
        return col_series(rows, col.name, "hist") if side == "hist" else lead1_series(inputs, st, col.name)

    bt = None
    if backtest is not None:
        try:
            bt = backtest.for_station(st)
        except Exception as e:                               # noqa: BLE001 —— 回测线出错只少画
            print(f"  [warn] station {st}: backtest lines skipped ({type(e).__name__}: {e})")
    pdat = build_panels_or_skip_backtest(a.plot_fields, fetch, models, metric, bt, f"  [warn] station {st}")
    power = find(pdat, "Power", "future")
    prow, no_truth = None, False
    if metric not in models:
        if models:
            print(f"  [warn] station {st}: no '{metric}' prediction -> drawn, not scored")
    elif tr.empty or tr[(tr.index >= win[0]) & (tr.index < win[1])].dropna().empty:
        no_truth = True
        if power is not None:
            power.note = "truth not available yet"
    else:
        al = _aligned(tr, models[metric], a.drop_night, a.night_end_hour, win)
        scored = apply_night_zero(mats[st][metric], D, preserve_missing=True)
        acc, n_t = nanwang_ultrashort(tr.reindex(grid), scored, cap)
        if al is not None or n_t:
            times, t, p = al if al is not None else ([], np.array([]), np.array([]))
            rv = rmse(p, t) if len(t) else np.nan
            prow = {"station": st, "model": metric, "power_rmse": round(rv, 6),
                    "power_nrmse": round(rv / cap * 100, 4) if cap else np.nan,
                    "nanwang_ultrashort": round(acc, 4) if acc is not None else np.nan,
                    "capacity": cap if cap else np.nan, "n_points": n_t, "rmse_n_points": int(len(times))}
            if power is not None and acc is None:              # 有分数时标题由 main 按 station_record 的结果写
                power.note = "南网超短期准确率：无法打分"

    return pdat, prow, no_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="ultra input 当天目录（每次起报一份）")
    ap.add_argument("--predict-dir", nargs="*", default=[], help="ultra 预测当天目录：场站、省级")
    ap.add_argument("--date", required=True, help="分析日 D")
    ap.add_argument("--metric-model-station", default=None)
    ap.add_argument("--metric-model-prov", default=None)
    ap.add_argument("--pred-models", default=None, help="逗号分隔，只画这些模型列（缺省全部）")
    ap.add_argument("--plot-fields", type=panels_arg, default=DEFAULT_PANELS,
                    help="每张图画哪些 input 字段，如 'GHI = general_GHI, EC_JTKRD7RO_GHI; TEMP = general_TEMP'"
                         "（预测列自动加 _predict）")
    ap.add_argument("--hist-root", default=None)
    ap.add_argument("--ghi-real-root", default=None, help="实测 GHI 根目录（含 YYYYMMDD 文件夹那层）；缺省不画")
    ap.add_argument("--truth-date", default=None)
    ap.add_argument("--hist-area-id", default=None)
    ap.add_argument("--hist-tjlx", type=int, default=1)
    ap.add_argument("--issue-start", default="02:15")
    ap.add_argument("--issue-end", default="19:45")
    ap.add_argument("--out-dir", default="station_analysis_ultra_short_out")
    ap.add_argument("--tick-hours", type=int, default=1)
    ap.add_argument("--drop-night", action="store_true")
    ap.add_argument("--night-end-hour", type=float, default=5.0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--backtest-root", default=None, help="回测重推产物目录（backtest_infer.py --out）；缺省不画回测线")
    ap.add_argument("--weather-rules", default=None, help="聚合规则文件路径（含 RULES），缺省用 pvcore 自带的 v2_1")
    ap.add_argument("--weather-engine", default=None, help="聚合引擎文件路径（含 aggregate_features），缺省用 pvcore 自带的")
    a = ap.parse_args()
    configure(a.weather_rules, a.weather_engine)
    D = pd.Timestamp(a.date).normalize()
    win = (D, D + pd.Timedelta(days=1))
    grid = target_grid(D)

    inputs = load_ultra_inputs(a.input_dir, D, a.issue_start, a.issue_end, columns=_input_columns(a.plot_fields, "future"),
                               keep=input_fields(a.plot_fields, "future"))
    if not inputs:
        print(f"[ultra] no ultra input file in {a.input_dir} for {D:%Y-%m-%d} {a.issue_start}-{a.issue_end}")
        sys.exit(1)
    print(f"[ultra] D={D:%Y-%m-%d}: {len(inputs)} input 起报 (first {inputs[0][0]:%H:%M})")
    pred_models = [m.strip() for m in a.pred_models.split(",")] if a.pred_models else None
    mats = load_ultra_predictions(a.predict_dir, D, a.issue_start, a.issue_end, pred_models)
    stations = []
    for _, df in inputs:
        stations += [s for s in pd.unique(df["station"].astype(str)) if s not in stations]
    stations += [s for s in mats if s not in stations]
    hist_df = load_ultra_history(a.input_dir, D, stations, a.issue_start, a.issue_end, columns=_input_columns(a.plot_fields))
    warn_missing(a.plot_fields, hist_df.columns, {c for _, df in inputs for c in df.columns}, output_fields())
    backtest = None
    if a.backtest_root:
        try:
            backtest = load_ultra_backtest(a.backtest_root, D, stations, a.issue_start, a.issue_end,
                                           hist_columns=_input_columns(a.plot_fields),
                                           future_columns=_input_columns(a.plot_fields, "future"),
                                           keep=input_fields(a.plot_fields, "future"), pred_models=pred_models)
        except Exception as e:                               # noqa: BLE001 —— 回测部分出错只告警
            print(f"  [warn] [backtest] 读回测产物失败 ({type(e).__name__}: {e}) -> 不画回测线")
    truth = load_power_truth(a.hist_root, stations, win[0], win[1] - pd.Timedelta(minutes=15), a.hist_tjlx,
                             area_id=a.hist_area_id, truth_date=a.truth_date)
    ghi_real = {}
    if a.ghi_real_root:
        a.plot_fields = with_ghi_real(a.plot_fields)
        ghi_real = load_ghi_real(a.ghi_real_root, stations, inputs[0][0] - HIST, win[1] - pd.Timedelta(minutes=15))

    out = os.path.join(a.out_dir, f"{D:%Y%m%d}")
    os.makedirs(out, exist_ok=True)
    power_rows, prov_rows, no_truth, imgs, errors = [], [], [], 0, 0
    html_rows, html_series, html_errors = [], {}, []
    for st in stations:
        try:
            pdat, prow, nt = _station(st, a, D, hist_df, inputs, mats, truth, grid, win, backtest, ghi_real)
            if not has_data(pdat):
                print(f"  [warn] station {st}: no data -> skipped")
                continue
            zeroed = {m: apply_night_zero(mat, D, preserve_missing=True)
                      for m, mat in mats.get(st, {}).items()}
            row, series = station_record("ultra", D, 1, st, pdat, station_rows(hist_df, st),
                                         metric_model_for(st, a.metric_model_station, a.metric_model_prov),
                                         a, leads=zeroed)
        except Exception as e:                               # noqa: BLE001
            print(f"  [error] station {st}: {type(e).__name__}: {e}")
            errors += 1
            html_errors.append(f"{st}: {type(e).__name__}: {e}")
            continue
        power_panel = find(pdat, "Power", "future")
        if power_panel is not None and row["acc"] is not None:
            power_panel.note = f"南网超短期准确率={row['acc']:.2f}%"
        html_rows.append(row)
        html_series[st] = series
        if prow:
            (prov_rows if is_area_station(st) else power_rows).append(prow)
        if nt:
            no_truth.append(st)
        if not a.no_plots and plot_station(st, f"ultra-short {D:%Y-%m-%d}", pdat,
                                           os.path.join(out, "stations", f"station_{sanitize(st)}.png"),
                                           a.tick_hours, win):
            imgs += 1
    if no_truth:
        print(f"  truth not available for {len(no_truth)} station(s) on {D:%Y-%m-%d} -> prediction only")
    prod = [f"station PNG x{imgs}"] if imgs else []
    for rows, name in ((power_rows, "station_power_rmse.csv"), (prov_rows, "province_power.csv")):
        if rows:
            df = pd.DataFrame(rows).sort_values("nanwang_ultrashort", ascending=True, na_position="last")
            df.to_csv(os.path.join(out, name), index=False)
            prod.append(name)
    coverage = issue_coverage(D, [r["st"] for r in html_rows], mats, a.issue_start, a.issue_end)
    write_snapshot(os.path.join(out, "report.json"), "ultra", D, 1, html_rows, html_series, a,
                   coverage=coverage, errors=html_errors)
    prod.append("report.json")
    print(f"[ultra] -> {out}: " + (" + ".join(prod) if prod else "nothing scored"))
    if stations and errors == len(stations):
        print(f"[ultra] every station failed ({errors}) -> exit 1")
        sys.exit(1)


if __name__ == "__main__":
    main()
