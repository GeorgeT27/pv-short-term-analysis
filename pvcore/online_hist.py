#!/usr/bin/env python3
"""读取线上 ds_data_online 的短期输入 parquet，取其中的历史功率 observe_power，拼成每站一条时间序列。

    {root}/train/short/area=<区域>/date=YYYY-MM-DD/time=10:00/hw_nuoya_ds_<YYYYMMDDHHMM>_short_<区域>.parquet

路径由调用方整条给出（日期由外部脚本替换），这里不拼路径。表结构同短期 input：一行一个 (站, 起报窗)，
observe_power 是往回数的 list（list[-1] -> timestamp_win，逐元素往前退 15min），正常长 672 = 7 天。

供短期分析在左下历史功率面板上叠「线上」那条线：input 表里的 observe_power 是离线训练侧的，线上推理
当时看到的历史可能不一样（缺测、清洗口径、延迟），两条线放一起才看得出来。
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .timeseries import STEP, series_from_lists_history

EXPECTED_LEN = 672                                  # 7 天 x 96 点


def _nmae_pct(online: pd.Series, offline: pd.Series):
    """公共时点上 mean|线上 − 离线| / max|离线| × 100；无公共时点或离线全 0 -> (None, n)。"""
    online = online.dropna()                        # 网格上的缺测不算「公共时点」
    common = online.index.intersection(offline.index)
    if len(common) == 0:
        return None, 0
    off = offline.loc[common].to_numpy(dtype=float)
    peak = float(np.nanmax(np.abs(off))) if off.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return None, len(common)
    diff = np.abs(online.loc[common].to_numpy(dtype=float) - off)
    return float(np.nanmean(diff) / peak * 100), len(common)


def load_online_history(path, inp, report_date, station_col="station", win_col="timestamp_win",
                        hist_col="observe_power", step=STEP, ghi_col="GHI_SOLARGIS") -> dict:
    """-> {station(str): {"power": Series, "ghi": Series|None}}，只收 inp 里有的站。两条线铺在同一完整
    15min 网格上（缺测 NaN）；文件没有 ghi_col 时 ghi=None，归因退回 input 的 GHI。
    缺文件/缺功率列直接报错退出；其余问题逐站告警、照画：长度不是 672、timestamp_win 不在起报日。"""
    if not os.path.exists(path):
        raise SystemExit(f"--online-hist file not found: {path}")
    import pyarrow.parquet as pq
    names = pq.read_schema(path).names
    need = [station_col, win_col, hist_col]
    miss = [c for c in need if c not in names]
    if miss:
        raise SystemExit(f"--online-hist {path} missing column(s) {miss}; needs {need}; "
                         f"actual columns: {names[:30]}")
    has_ghi = ghi_col in names
    on = pd.read_parquet(path, columns=need + ([ghi_col] if has_ghi else []))
    on[win_col] = pd.to_datetime(on[win_col])
    on[station_col] = on[station_col].astype(str)
    fname = os.path.basename(path)

    wanted = [str(s) for s in pd.unique(inp[station_col])]
    have = set(on[station_col])
    absent = [s for s in wanted if s not in have]
    if absent:
        print(f"  [online-hist] {len(absent)} station(s) of --input not in {fname} -> no online line for: "
              f"{absent[:10]}{' ...' if len(absent) > 10 else ''}")

    day = pd.Timestamp(report_date).normalize()
    out = {}
    for st in wanted:
        if st not in have:
            continue
        sub = on[on[station_col] == st]
        lens = sorted({int(np.size(v)) for v in sub[hist_col] if v is not None and np.ndim(v) > 0})
        bad_len = [n for n in lens if n != EXPECTED_LEN]
        if bad_len:
            print(f"  [online-hist] {st}: observe_power length {bad_len[0]} != {EXPECTED_LEN} "
                  f"(expected 7 days x 96)")
        wdays = sorted({t.normalize() for t in sub[win_col]})
        if any(d != day for d in wdays):
            print(f"  [online-hist] {st}: timestamp_win on {', '.join(f'{d:%Y-%m-%d}' for d in wdays)} "
                  f"but 起报日 {day:%Y-%m-%d} -> the online line will not end where the input line ends")
        s = series_from_lists_history(sub[win_col].to_numpy(), sub[hist_col].to_numpy(), step)
        if s.empty:
            print(f"  [online-hist] {st}: observe_power empty in {fname} -> no online line")
            continue
        # 摊平会丢掉 NaN；铺回 list 本身覆盖的完整 15min 网格，缺测留 NaN -> 画图断线，而不是被直线连过去
        t_end = sub[win_col].max()
        t_start = sub[win_col].min() - step * (max(lens) - 1)
        grid = pd.date_range(t_start, t_end, freq=step)
        s = s.reindex(grid)
        g = None
        if has_ghi:
            g = series_from_lists_history(sub[win_col].to_numpy(), sub[ghi_col].to_numpy(), step)
            g = g.reindex(grid) if not g.empty else None
        out[st] = {"power": s, "ghi": g}
        n_miss = int(s.isna().sum())

        off = pd.Series(dtype=float)
        rows = inp[inp[station_col].astype(str) == st]
        if hist_col in inp.columns and not rows.empty:
            off = series_from_lists_history(rows[win_col].to_numpy(), rows[hist_col].to_numpy(), step)
        nmae, n_common = _nmae_pct(s, off) if not off.empty else (None, 0)
        cmp = (f"vs input observe_power: nMAE={nmae:.2f}% over {n_common} common pts" if nmae is not None
               else f"vs input observe_power: not comparable ({n_common} common pts)")
        print(f"  [online-hist] {st}: {len(s)} pts{f' ({n_miss} missing)' if n_miss else ''}  {s.index[0]:%Y-%m-%d %H:%M} -> {s.index[-1]:%Y-%m-%d %H:%M}  "
              f"range [{s.min():.4g}, {s.max():.4g}]  {cmp}")
    return out
