"""--covariate-real：旧格式 input 里的 GHI 实测（GHI_real_future，480 点正向 list）。

可给多个文件 / 目录（目录读其中全部 parquet）。每站把所有来源摊平后按时间拼接，
同一时刻有多个来源时取 timestamp_win 最新那份的值。缺路径 / 缺列只告警跳过。
"""
from __future__ import annotations

import os

import pandas as pd

from .ds_io import read_parquet_safe
from .timeseries import STEP, series_from_lists

COV_COL = "GHI_real_future"


def _files(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        got = sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".parquet"))
        if not got:
            print(f"  [warn] [covariate-real] no .parquet under {path}")
        return got
    print(f"  [warn] [covariate-real] {path} does not exist -> skipped")
    return []


def load_covariate_real(paths, col: str = COV_COL) -> dict[str, pd.Series]:
    if not paths:
        return {}
    parts = {}                                               # 站 -> [(timestamp_win, Series)]
    for path in paths:
        for f in _files(path):
            df = read_parquet_safe(f, columns=["station", "timestamp_win", col])
            if df is None:
                continue
            if not {col, "station", "timestamp_win"}.issubset(df.columns):
                print(f"  [warn] [covariate-real] {f} missing station / timestamp_win / {col} -> skipped")
                continue
            for st, g in df.groupby(df["station"].astype(str), sort=False):
                s = series_from_lists(g["timestamp_win"].to_numpy(), g[col].to_numpy(), STEP)
                if not s.empty:
                    parts.setdefault(st, []).append((g["timestamp_win"].max(), s))
    out = {}
    for st, items in parts.items():
        merged = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        for _, s in sorted(items, key=lambda x: x[0], reverse=True):   # 新的先占位，旧的只补空
            merged = s if merged.empty else merged.combine_first(s)
        out[st] = merged.sort_index()
    if out:
        print(f"  [covariate-real] {col}: {len(out)} station(s)")
    return out
