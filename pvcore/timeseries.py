"""时间序列骨架：把 parquet 的 list 单元格摊成绝对时间序列，再按夜间/窗口筛，最后对齐成可打分的数组。

指标走 _aligned（交集，只打分两边都有的点）；绘图在 plots_station 里放到完整 15min 网格上（缺口 NaN 断线）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)


def numeric_values(value) -> np.ndarray:
    """Coerce individual bad points to NaN without shifting their neighbours."""
    try:
        out = np.asarray(value, dtype=float).ravel()
    except (ValueError, TypeError):
        arr = np.asarray(value, dtype=object).ravel()
        out = np.asarray(pd.to_numeric(arr, errors="coerce"), dtype=float)
    return np.where(np.isfinite(out), out, np.nan)


def sanitize(s) -> str:
    return "".join(c if str(c).isalnum() else "_" for c in str(s))


# ---------------------------------------------------------------- flatten
def series_from_lists(wins, lists, step) -> pd.Series:
    """Flatten all windows of a station's list column into an (absolute time -> value) series, groupby time to dedup.
    Non-list / None / NaN cells are auto-skipped (robust: a station missing this feature -> returns empty series)."""
    times, vals = [], []
    for t0, fut in zip(wins, lists):
        if fut is None or np.ndim(fut) == 0:          # scalar/None/NaN -> skip
            continue
        arr = numeric_values(fut)
        if arr.size == 0:
            continue
        t0 = pd.Timestamp(t0)
        if pd.isna(t0):
            continue
        for k, v in enumerate(arr):
            if np.isfinite(v):
                times.append(t0 + step * (k + 1))
                vals.append(float(v))
    if not times:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(vals, index=pd.DatetimeIndex(times))
    return s.groupby(s.index).mean().sort_index()


def series_from_lists_history(wins, lists, step) -> pd.Series:
    """Like series_from_lists but the list runs BACKWARD from the window time (起报时间): for a cell
    with timestamp_win=t0 and finite array of length L, element i -> t0 - step*(L-1-i), so the LAST
    element lands at t0, the second-to-last at t0-step, etc. Non-list / None / NaN cells auto-skipped;
    flatten all windows, groupby absolute time and dedup by mean."""
    times, vals = [], []
    for t0, fut in zip(wins, lists):
        if fut is None or np.ndim(fut) == 0:
            continue
        arr = numeric_values(fut)
        if arr.size == 0:
            continue
        t0 = pd.Timestamp(t0)
        if pd.isna(t0):
            continue
        L = arr.size
        for i, v in enumerate(arr):
            if np.isfinite(v):
                times.append(t0 - step * (L - 1 - i))
                vals.append(float(v))
    if not times:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(vals, index=pd.DatetimeIndex(times))
    return s.groupby(s.index).mean().sort_index()


# ---------------------------------------------------------------- masks / alignment
def night_mask(idx: pd.DatetimeIndex, drop_night: bool, night_end_hour: float) -> np.ndarray:
    """True = keep. When drop_night, remove points in [00:00, night_end_hour)."""
    if not drop_night:
        return np.ones(len(idx), bool)
    hod = idx.hour + idx.minute / 60.0
    return ~(hod < night_end_hour)


def window_mask(idx: pd.DatetimeIndex, win) -> np.ndarray:
    """True = keep. win=(start,end) keeps [start, end) (end exclusive); win=None keeps all."""
    if win is None:
        return np.ones(len(idx), bool)
    start, end = win
    return (idx >= start) & (idx < end)


def _aligned(a: pd.Series, b: pd.Series, drop_night, night_end_hour, win=None):
    """Take common time points of two series + drop night + restrict to win. Returns (times, a_vals, b_vals) or None."""
    common = a.index.intersection(b.index).sort_values()
    if len(common) == 0:
        return None
    keep = night_mask(common, drop_night, night_end_hour) & window_mask(common, win)
    common = common[keep]
    if len(common) == 0:
        return None
    av, bv = numeric_values(a.loc[common]), numeric_values(b.loc[common])
    valid = np.isfinite(av) & np.isfinite(bv)
    return (common[valid], av[valid], bv[valid]) if valid.any() else None
