"""Export the actual analysis panels and metrics for the offline HTML report.

Naive timestamps are the source's local wall time. Encoding that wall time as
UTC milliseconds lets the browser render it identically in every time zone.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .history_raw import is_area_station
from .input_table import capacity
from .metrics import SCORE_POLICY, scoring_prediction, hourly_nrmse, nanwang_official, nanwang_ultrashort, resolve_cap, rmse
from .timeseries import STEP, _aligned
from .ultra import issue_window

EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
DAY = pd.Timedelta(days=1)


def millis(value):
    t = pd.Timestamp(value)
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Shanghai").tz_localize(None)
    return int(t.value // 1_000_000)


def clean(value):
    """JSON has no NaN/Infinity. Keep missing observations as null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _finite(s):
    return s[np.isfinite(s.to_numpy(float))].sort_index()


def _values(s, grid):
    return clean(np.round(s.reindex(grid).to_numpy(float), 6))


def _accuracy(truth, pred, cap, win, leads=None):
    if leads is not None:
        matrix = leads.loc[(leads.index >= win[0]) & (leads.index < win[1])]
        return nanwang_ultrashort(truth.reindex(matrix.index), scoring_prediction(matrix), cap)[0]
    full = _aligned(truth, scoring_prediction(pred), False, 5, win)
    return nanwang_official(full[1], full[2], cap) if full is not None else None


def _score(truth, pred, cap, win, args, leads=None):
    truth, pred = _finite(truth), _finite(pred)
    result = dict(acc=None, nrmse=None, bias=None, rmse=None, leadAcc=None, n=0, rmseN=0)
    al = _aligned(truth, pred, args.drop_night, args.night_end_hour, win)
    if al is not None:
        times, t, p = al
        rv = rmse(p, t)
        result.update(rmse=round(rv, 6), nrmse=round(rv / cap * 100, 4) if cap else None,
                      bias=round(float(np.mean(p - t)) / cap * 100, 4) if cap else None, rmseN=len(times))
    result["acc"] = _accuracy(truth, pred, cap, win, leads)
    grid = pd.date_range(win[0], win[1] - STEP, freq=STEP)
    t = truth.reindex(grid).to_numpy(float)
    p = scoring_prediction(pred).reindex(grid).to_numpy(float)
    losses = np.full(len(grid), np.nan)
    if cap is not None and np.isfinite(cap) and cap > 0:
        if leads is None:
            valid = np.isfinite(t) & np.isfinite(p)
            losses[valid] = ((t[valid] - p[valid]) / np.maximum(t[valid], .2 * cap)) ** 2
        else:
            matrix = scoring_prediction(leads).reindex(grid)
            vals = matrix.to_numpy(float)
            valid = np.isfinite(t[:, None]) & np.isfinite(vals)
            ll = np.where(valid, np.abs(t[:, None] - vals) / np.maximum(t[:, None], .2 * cap), np.nan)
            counts = valid.sum(axis=1)
            losses = np.where(counts > 0, np.nansum(ll, axis=1) / np.maximum(counts, 1), np.nan)
            result.update(leadLoss=clean(ll), leadN=int(valid.sum()), leadTotal=int(vals.size))
    result.update(loss=clean(losses), n=int(np.isfinite(losses).sum()))
    if leads is not None:
        leads = scoring_prediction(leads.loc[(leads.index >= win[0]) & (leads.index < win[1])])
        result["leadAcc"] = [nanwang_ultrashort(truth.reindex(leads.index), leads[[k]], cap)[0]
                             for k in leads.columns]
    if result["acc"] is not None:
        result["acc"] = round(result["acc"], 4)
    return result


def _series(panels, D, win, mode, rows, args):
    issue = D + pd.Timedelta(hours=10)
    if mode == "ultra":
        issue = (pd.to_datetime(rows["timestamp_win"]).min() if not rows.empty
                 else issue_window(D, args.issue_start, args.issue_end)[0])
    start = D + pd.Timedelta(hours=10, minutes=15) if mode == "short" else D
    fg = pd.date_range(start, win[1] - STEP, freq=STEP)
    out = {"I": millis(issue), "Ih": millis(issue), "fg": [millis(t) for t in fg],
           "hist": {}, "future": {}, "issueStart": getattr(args, "issue_start", "02:15"),
           "issueEnd": getattr(args, "issue_end", "19:45")}
    for panel in panels:
        lines = []
        for line in panel.lines:
            s = line.series
            if panel.panel.side == "future":
                grid = fg
            elif s.empty:
                grid = pd.DatetimeIndex([])
            else:
                grid = pd.date_range(s.index.min(), min(s.index.max(), issue), freq=STEP)
            role = "model" if line.role == "metric_model" else line.role
            if panel.panel.side == "hist":
                role = {"GHI_real": "truth-in", "observe_power": "obs", "final_power": "line2"}.get(line.label, role)
            lines.append({"name": line.label, "role": role,
                          "data": list(zip([millis(t) for t in grid], _values(s, grid)))})
        out[panel.panel.side][panel.panel.row] = lines
    return out


def station_record(mode, D, offset, st, panels, rows, metric, args, leads=None):
    """Return a PV.report row and its six panel series, from already loaded data."""
    D = pd.Timestamp(D).normalize()
    win = (D + offset * DAY, D + (offset + 1) * DAY) if mode == "short" else (D, D + DAY)
    grid = pd.date_range(win[0], win[1] - STEP, freq=STEP)
    cap = capacity(rows)
    station = {"id": st, "kind": "prov" if is_area_station(st) else "st", "cap": cap,
               "lat": None, "lon": None}
    # Only known, explicitly named input columns can supply coordinates.
    for target, names in (("lat", ("latitude", "lat")), ("lon", ("longitude", "lon"))):
        for name in names:
            if name in rows:
                vals = pd.to_numeric(rows[name], errors="coerce").dropna()
                if len(vals):
                    v = float(vals.iloc[-1])
                    if abs(v) <= (90 if target == "lat" else 180):
                        station[target] = v
                        break
    power = next((p for p in panels if p.panel.row == "Power" and p.panel.side == "future"), None)
    lines = power.lines if power else []
    truth = next((l.series for l in lines if l.role == "truth"), EMPTY)
    models = {l.label: l.series for l in lines if l.role in ("model", "metric_model")}
    tr = truth.reindex(grid)
    count = int(np.isfinite(tr.to_numpy(float)).sum())
    r = {"st": station, "models": list(models), "metric": metric, "grid": [millis(t) for t in grid],
         "P": _values(tr, grid), "hasTruth": count > 0, "truthCount": count,
         "inMiss": rows.empty, "inputPresent": not rows.empty, "by": {}, "ghi": None,
         "ghiTruthPresent": False, "hourly": None, "flags": [], "decay": [None] * 5,
         "hourlyAcc": [None] * 24, "decayAcc": [None] * 5}
    for name, pred in models.items():
        matrix = leads.get(name) if leads is not None else None
        score = _score(truth, pred, cap, win, args, matrix)
        score.update(pred=_values(pred, grid),
                     leads=clean(np.round(matrix.reindex(grid).to_numpy(float), 6)) if matrix is not None else None)
        r["by"][name] = score
    metric_score = r["by"].get(metric, {})
    for key in ("acc", "nrmse", "bias"):
        r[key] = metric_score.get(key)
    valid = [m for m in models if r["by"][m]["acc"] is not None]
    r["best"] = max(valid, key=lambda m: r["by"][m]["acc"]) if valid else None
    if metric in models and cap:
        matrix = leads.get(metric) if leads is not None else None
        for h in range(24):
            hw = (win[0] + pd.Timedelta(hours=h), win[0] + pd.Timedelta(hours=h+1))
            value = _accuracy(_finite(truth), _finite(models[metric]), cap, hw, matrix)
            r["hourlyAcc"][h] = round(value, 4) if value is not None else None
        al = _aligned(_finite(truth), _finite(models[metric]), args.drop_night, args.night_end_hour, win)
        if al is not None:
            r["hourly"] = clean(hourly_nrmse(al[0], al[2] - al[1], cap))
        if mode == "short":
            for k in range(5):
                dw = (max(D + k * DAY, D + pd.Timedelta(hours=10, minutes=15)), D + (k + 1) * DAY)
                day_score = _score(truth, models[metric], cap, dw, args)
                r["decay"][k] = day_score["nrmse"]
                r["decayAcc"][k] = day_score["acc"]
    ghi = next((p for p in panels if p.panel.row == "GHI" and p.panel.side == "future"), None)
    if ghi:
        gt = next((l.series for l in ghi.lines if l.role == "truth"), EMPTY)
        gp = next((l.series for l in ghi.lines if l.role == "pred"), EMPTY)
        r["ghiTruthPresent"] = bool(np.isfinite(gt.reindex(grid).to_numpy(float)).any())
        al = _aligned(_finite(gt), _finite(gp), args.drop_night, args.night_end_hour, win)
        if al is not None:
            r["ghi"] = round(rmse(al[2], al[1]) / resolve_cap(None, al[1]) * 100, 4)
    if not count:
        r["status"] = ["none", "无真值 / 待真值"]
    elif r["acc"] is None:
        r["status"] = ["none", "无法打分"]
    else:
        low, high = (82, 90) if mode == "short" else (88, 92)
        r["status"] = ["bad", "偏差大"] if r["acc"] < low else (["warn", "关注"] if r["acc"] < high else ["good", "正常"])
    if rows.empty:
        r["flags"].append("缺输入")
    if metric not in models:
        r["flags"].append("缺打分模型" if metric else "未指定打分模型")
    if 0 < count < len(grid):
        r["flags"].append(f"真值 {count}/{len(grid)}")
    if not cap:
        r["flags"].append("缺容量")
    return clean(r), _series(panels, D, win, mode, rows, args)


def issue_coverage(D, stations, raw_matrices, start, end):
    """Coverage of usable prediction issues, before artificial night zeroing.

This does not assert file existence: an all-NaN row is also unavailable.
"""
    issues = pd.date_range(*issue_window(D, start, end), freq=STEP)
    rows = []
    for st in stations:
        valid = set()
        for mat in raw_matrices.get(st["id"], {}).values():
            for k in mat.columns:
                valid.update(t - STEP * int(k) for t in mat.index[np.isfinite(mat[k].to_numpy(float))])
        rows.append({"st": st, "ok": [t in valid for t in issues]})
    return {"issues": [millis(t) for t in issues], "rows": rows}


def write_snapshot(path, mode, D, offset, rows, series, args, coverage=None, errors=None):
    payload = {"schema": 1, "scorePolicy": SCORE_POLICY, "mode": mode, "D": millis(D), "win": offset,
               "generated_at": datetime.now(timezone.utc).isoformat(), "rows": rows, "series": series,
               "metric": {"st": args.metric_model_station, "prov": args.metric_model_prov},
               "coverage": coverage or {"issues": [], "rows": []},
               "issueStart": getattr(args, "issue_start", "02:15"),
               "issueEnd": getattr(args, "issue_end", "19:45"), "errors": errors or []}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".report-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean(payload), f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
