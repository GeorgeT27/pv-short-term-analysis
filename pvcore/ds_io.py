"""ds 格式文件的发现与安全读取。

线上目录形如 .../date=YYYY-MM-DD/<起报YYYYMMDDHHMM>_<批次>.parquet。这里的函数一律不退出：
路径不存在、目录为空、文件读不动都只打一行 [warn] 并返回 None / 空，由调用方决定降级成什么。
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

ISSUE_RE = re.compile(r"^(\d{12})_")
META_COLS = ("station", "timestamp_win", "update_time")


def read_parquet_safe(path: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """读 parquet；columns 里表中没有的列静默忽略。读失败 -> warn，None。时间列统一转 datetime64。"""
    try:
        if columns is not None:
            import pyarrow.parquet as pq
            have = set(pq.read_schema(path).names)
            columns = [c for c in columns if c in have]
        df = pd.read_parquet(path, columns=columns)
    except Exception as e:                                   # noqa: BLE001 —— 任何读失败都只降级
        print(f"  [warn] cannot read {path}: {type(e).__name__}: {e}")
        return None
    for c in ("timestamp_win", "update_time"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _max_update_time(path: str) -> pd.Timestamp:
    df = read_parquet_safe(path, columns=["update_time"])
    if df is None or "update_time" not in df.columns or df["update_time"].isna().all():
        return pd.Timestamp.min
    return df["update_time"].max()


def _latest(paths: list[str]) -> str:
    return max(paths, key=lambda p: (_max_update_time(p), p))


def resolve_parquet(path: str, tag: str) -> str | None:
    """文件 -> 原样；目录 -> 其中唯一的 parquet，多份取 update_time 最大的那份；没有 -> warn，None。"""
    if path is None:
        return None
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        print(f"  [warn] [{tag}] {path} does not exist -> skipped")
        return None
    files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".parquet"))
    if not files:
        print(f"  [warn] [{tag}] no .parquet under {path} -> skipped")
        return None
    if len(files) == 1:
        return files[0]
    pick = _latest(files)
    print(f"  [warn] [{tag}] {len(files)} parquet files under {path}: "
          f"{[os.path.basename(f) for f in files]} -> using latest update_time: {os.path.basename(pick)}")
    return pick


def issue_files(dirpath: str, tag: str) -> dict[pd.Timestamp, str]:
    """{起报时刻: 文件}：按文件名首段 YYYYMMDDHHMM 认起报；同一起报多份取 update_time 最大。"""
    if not dirpath or not os.path.isdir(dirpath):
        print(f"  [warn] [{tag}] directory {dirpath} does not exist -> no files")
        return {}
    groups, bad = {}, []
    for f in sorted(os.listdir(dirpath)):
        if not f.endswith(".parquet"):
            continue
        m = ISSUE_RE.match(f)
        try:
            S = pd.Timestamp(pd.to_datetime(m.group(1), format="%Y%m%d%H%M")) if m else None
        except ValueError:
            S = None
        if S is None:
            bad.append(f)
            continue
        groups.setdefault(S, []).append(os.path.join(dirpath, f))
    if bad:
        print(f"  [warn] [{tag}] {len(bad)} file name(s) without a YYYYMMDDHHMM_ prefix ignored: {bad[:5]}")
    out = {}
    for S, paths in sorted(groups.items()):
        out[S] = paths[0] if len(paths) == 1 else _latest(paths)
        if len(paths) > 1:
            print(f"  [warn] [{tag}] {len(paths)} files for 起报 {S:%Y-%m-%d %H:%M} -> using "
                  f"{os.path.basename(out[S])} (latest update_time)")
    return out


def _is_list_cell(v) -> bool:
    return v is not None and np.ndim(v) > 0


def model_columns(df: pd.DataFrame, exclude=META_COLS) -> list[str]:
    """模型列 = 除 exclude 外至少一个单元格是 list / ndarray 的列，保持表内顺序。"""
    return [str(c) for c in df.columns
            if c not in exclude and any(_is_list_cell(v) for v in df[c])]
