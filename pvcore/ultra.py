"""超短期：每 15min 一次起报、一次一个 ds 文件，重建 D 当天 96 个目标时刻 × 16 个 lead 的预测矩阵。

单元 (t, k) = 起报 S = t - 15min×k 那份文件里该站该模型 list 的第 k 个元素（list 首元素落在 S+15min）。
只认 D 当天 [start, end]（缺省 02:15–19:45）内的起报：
  S 在范围外（含前一天）-> 0.0（规则：不读前后一天，范围外按没有出力处理）；
  S 在范围内但文件 / 站 / 模型列缺失、值非有限 -> NaN（数据缺口，不冒充预测为 0）。
矩阵另存 source_valid；打分排除构造零和缺失，夜间仅对原始有效预测置零。
绘图显式 preserve_missing=False 沿用原夜间展示，曲线 = 16 个 lead 等权平均。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ds_io import issue_files, model_columns, read_parquet_safe
from .input_table import aggregate, station_rows
from .timeseries import numeric_values

N_LEADS = 16
STEP = pd.Timedelta(minutes=15)


def target_grid(D) -> pd.DatetimeIndex:
    D = pd.Timestamp(D).normalize()
    return pd.date_range(D, D + pd.Timedelta(days=1) - STEP, freq=STEP)


def issue_window(D, start: str = "02:15", end: str = "19:45") -> tuple[pd.Timestamp, pd.Timestamp]:
    D = pd.Timestamp(D).normalize()
    return D + pd.Timedelta(f"{start}:00"), D + pd.Timedelta(f"{end}:00")


def _in_window_files(dirpath, D, start, end, tag):
    a, b = issue_window(D, start, end)
    files = issue_files(dirpath, tag)
    return {S: p for S, p in files.items() if a <= S <= b}


def _first_k(v) -> np.ndarray:
    out = np.full(N_LEADS, np.nan)
    if v is None or np.ndim(v) == 0:
        return out
    arr = numeric_values(v)[:N_LEADS]
    out[:arr.size] = arr
    return out


def load_ultra_predictions(dirs, D, start: str = "02:15", end: str = "19:45", pred_models=None) -> dict:
    """{站: {模型: DataFrame(index=target_grid(D), columns=1..16)}}；同站出现在多个目录 -> 先给的目录优先。"""
    a, b = issue_window(D, start, end)
    data, owner = {}, {}                             # data[站][模型][S] = 长 16 的数组
    for d in dirs or []:
        files = _in_window_files(d, D, start, end, "ultra-predict")
        if files:
            n_all = len(pd.date_range(a, b, freq=STEP))
            if len(files) < n_all:
                print(f"  [warn] [ultra-predict] {d}: {len(files)}/{n_all} 起报 files in {start}-{end} "
                      f"(missing ones leave NaN)")
        for S, p in files.items():
            df = read_parquet_safe(p)
            if df is None or "station" not in df.columns:
                continue
            models = model_columns(df)
            for _, row in df.iterrows():
                st = str(row["station"])
                if owner.setdefault(st, d) != d:
                    continue
                for m in models:
                    data.setdefault(st, {}).setdefault(m, {})[S] = _first_k(row[m])
    grid = target_grid(D)
    out = {}
    for st, per_model in data.items():
        names = [m for m in (pred_models or per_model) if m in per_model]
        out[st] = {}
        for m in names:
            by_s = per_model[m]
            if not any(np.isfinite(v).any() for v in by_s.values()):
                print(f"  [warn] [ultra-predict] station {st}, model {m}: no valid points -> skipped")
                continue
            mat = np.full((len(grid), N_LEADS), np.nan)
            observed = np.zeros_like(mat, dtype=bool)
            for i, t in enumerate(grid):
                for k in range(1, N_LEADS + 1):
                    S = t - STEP * k
                    if S < a or S > b:
                        mat[i, k - 1] = 0.0
                    elif S in by_s:
                        mat[i, k - 1] = by_s[S][k - 1]
                        observed[i, k - 1] = np.isfinite(by_s[S][k - 1])
            out[st][m] = pd.DataFrame(mat, index=grid, columns=list(range(1, N_LEADS + 1)))
            out[st][m].attrs["source_valid"] = observed.tolist()
    if pred_models:
        seen = {m for pm in data.values() for m in pm}
        miss = [m for m in pred_models if m not in seen]
        if miss:
            print(f"  [warn] [ultra-predict] --pred-models {miss} not in any file (have {sorted(seen)})")
    return out


def apply_night_zero(mat: pd.DataFrame, D, start: str = "02:15", end: str = "19:45", *, preserve_missing=True) -> pd.DataFrame:
    """夜间有效预测置零，默认保留缺失；preserve_missing=False 仅用于兼容原绘图。"""
    a, b = issue_window(D, start, end)
    out = mat.copy()
    if preserve_missing and "source_valid" in mat.attrs:
        out = out.where(np.asarray(mat.attrs["source_valid"], dtype=bool))
    night = (out.index < a) | (out.index > b)
    out.loc[night, :] = out.loc[night, :].where(~np.isfinite(out.loc[night, :]), 0.0) if preserve_missing else 0.0
    return out


def lead_average(mat: pd.DataFrame) -> pd.Series:
    """逐目标时刻对 16 个 lead 等权平均（南网超短期公式各 lead 等权）；全 NaN 行 -> NaN。"""
    v = mat.to_numpy(float)
    v = np.where(np.isfinite(v), v, np.nan)
    cnt = np.isfinite(v).sum(axis=1)
    s = np.where(cnt > 0, np.nansum(v, axis=1) / np.maximum(cnt, 1), np.nan)
    return pd.Series(s, index=mat.index)


def load_ultra_inputs(input_dir, D, start: str = "02:15", end: str = "19:45",
                      columns: list[str] | None = None, keep: list[str] | None = None
                      ) -> list[tuple[pd.Timestamp, pd.DataFrame]]:
    """窗口内每份 ultra input 读入并聚合，按起报升序；columns 给出时只读这些列（省 IO）。
    keep 给出时每份只留 station / timestamp_win + keep 列，且 list 单元格缩成首元素（lead-1 标量）——
    真实文件一份约 15MB、一天 71 份，整表常驻会吃掉几个 GB，未来面板只需要 lead-1。"""
    out = []
    for S, p in sorted(_in_window_files(input_dir, D, start, end, "ultra-input").items()):
        df = read_parquet_safe(p, columns=columns)
        if df is None or not {"station", "timestamp_win"}.issubset(df.columns):
            print(f"  [warn] [ultra-input] {p}: missing station / timestamp_win -> skipped")
            continue
        df = df.dropna(subset=["station", "timestamp_win"])
        if df.empty:
            continue
        df = aggregate(df)
        if keep is not None:
            cols = ["station", "timestamp_win"] + [c for c in keep if c in df.columns]
            df = df[cols].copy()
            for c in cols[2:]:
                df[c] = [_first_k(v)[0] if np.ndim(v) else numeric_values(v)[0] for v in df[c]]
        out.append((S, df))
    return out


def load_ultra_history(input_dir, D, stations, start: str = "02:15", end: str = "19:45",
                       columns: list[str] | None = None) -> pd.DataFrame:
    """每站取它第一次出现的那份 ultra input 的整行（聚合后），供历史面板与容量用。
    通常第一份（02:15）就覆盖全部站，只在有站缺席时才往后多读。"""
    need, parts = {str(s) for s in stations}, []
    for S, p in sorted(_in_window_files(input_dir, D, start, end, "ultra-history").items()):
        if not need:
            break
        ids = read_parquet_safe(p, columns=["station"])
        if ids is None or "station" not in ids.columns or not need & set(ids["station"].astype(str)):
            continue
        df = read_parquet_safe(p, columns=columns)
        if df is None or not {"station", "timestamp_win"}.issubset(df.columns):
            continue
        df = df.dropna(subset=["station", "timestamp_win"])
        df = df[df["station"].astype(str).isin(need)]
        parts.append(aggregate(df))
        need -= set(df["station"].astype(str))
    if need:
        print(f"  [warn] [ultra-history] {len(need)} station(s) in no input file: {sorted(need)[:10]}")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["station", "timestamp_win"])


def lead1_series(inputs, st, col: str) -> pd.Series:
    """每次起报取该站 col 的第 1 个元素，落在 S + 15min，拼成当天曲线。"""
    times, vals = [], []
    for S, df in inputs:
        if col not in df.columns:
            continue
        rows = station_rows(df, st)
        if rows.empty:
            continue
        cell = rows[col].iloc[0]
        v = _first_k(cell)[0] if np.ndim(cell) else numeric_values(cell)[0]
        if np.isfinite(v):
            times.append(S + STEP)
            vals.append(float(v))
    return pd.Series(vals, index=pd.DatetimeIndex(times), dtype=float)
