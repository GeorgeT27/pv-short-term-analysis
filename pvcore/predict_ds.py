"""短期 ds 预测表（场站一份、省级一份，模型列可以不同）-> {站: {模型: Series}}。

每行一个 (站, 起报)，模型列每格是 480 点正向 list，首元素落在 timestamp_win + 15min。
只收起报日那天的行；同站出现在多份文件里保留先给的那份；全 NaN 的单元格不成线。
"""
from __future__ import annotations

import pandas as pd

from .ds_io import model_columns, read_parquet_safe, resolve_parquet
from .history_raw import is_area_station
from .timeseries import STEP, series_from_lists


def metric_model_for(st, station_model: str | None, prov_model: str | None) -> str | None:
    """站名带 province 的区域伪站用省级那个打分模型，其余用场站那个。"""
    return prov_model if is_area_station(st) else station_model


def load_short_predictions(paths, report_day, pred_models: list[str] | None = None) -> dict:
    day = pd.Timestamp(report_day).normalize()
    out, src, seen_models = {}, {}, set()
    for path in paths or []:
        p = resolve_parquet(path, "predict")
        if p is None:
            continue
        df = read_parquet_safe(p)
        if df is None or "station" not in df.columns or "timestamp_win" not in df.columns:
            print(f"  [warn] [predict] {p}: no station / timestamp_win column -> skipped")
            continue
        models = model_columns(df)
        seen_models.update(models)
        off = df["timestamp_win"].dt.normalize() != day
        if off.any():
            print(f"  [warn] [predict] {p}: {int(off.sum())} row(s) not issued on {day:%Y-%m-%d} ignored")
        df = df[~off]
        print(f"  [predict] {p}: {df['station'].nunique()} station(s), models {models}")
        for st, g in df.groupby(df["station"].astype(str), sort=False):
            if st in src:
                print(f"  [warn] [predict] station {st} also in {p}; keeping {src[st]}")
                continue
            src[st] = p
            lines = {}
            for m in models:
                s = series_from_lists(g["timestamp_win"].to_numpy(), g[m].to_numpy(), STEP)
                if not s.empty:
                    lines[m] = s
            out[st] = lines
    if pred_models:
        miss = [m for m in pred_models if m not in seen_models]
        if miss:
            print(f"  [warn] [predict] --pred-models {miss} not in any predict file (have {sorted(seen_models)})")
        out = {st: {m: lines[m] for m in pred_models if m in lines} for st, lines in out.items()}
    return out
