"""线上 input 表（ds_trajectory_input）：读入 -> 按线上独立规则聚合 -> 按站按列展开成时间序列。

历史列反向（list[-1] 落在 timestamp_win），预测列正向（首元素落在 timestamp_win + 15min）。
列不存在 / 单元格不是 list 一律给空 Series，由画图层显示 no data，不报错。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .weather_aggregation import aggregate
from .ds_io import read_parquet_safe, resolve_parquet
from .timeseries import STEP, numeric_values, series_from_lists, series_from_lists_history

CAP_COL = "cap_power_on_val"



def load_input(path: str, tag: str = "input") -> pd.DataFrame | None:
    p = resolve_parquet(path, tag)
    if p is None:
        return None
    df = read_parquet_safe(p)
    if df is None:
        return None
    if not {"station", "timestamp_win"}.issubset(df.columns):
        print(f"  [warn] [{tag}] {p}: missing station / timestamp_win -> skipped")
        return None
    df = df.dropna(subset=["station", "timestamp_win"])
    print(f"  [{tag}] {p}: {len(df)} row(s)")
    return aggregate(df)


def station_rows(df: pd.DataFrame, st) -> pd.DataFrame:
    return df[df["station"].astype(str) == str(st)]


def col_series(rows: pd.DataFrame, col: str, side: str) -> pd.Series:
    """side='hist' 反向展开，'future' 正向展开；列不在表里 -> 空 Series。"""
    if col not in rows.columns or rows.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    fn = series_from_lists_history if side == "hist" else series_from_lists
    return fn(rows["timestamp_win"].to_numpy(), rows[col].to_numpy(), STEP)


def capacity(rows: pd.DataFrame) -> float | None:
    """cap_power_on_val：标量或 list，取最后一个有限且 > 0 的值；没有 -> None。"""
    if CAP_COL not in rows.columns:
        return None
    vals = []
    for v in rows[CAP_COL]:
        if v is None:
            continue
        vals.extend(numeric_values(v).tolist())
    good = [v for v in vals if np.isfinite(v) and v > 0]
    return float(good[-1]) if good else None
