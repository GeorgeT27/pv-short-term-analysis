"""场站实测 GHI：{root}/{YYYYMMDD}/guangxi_{YYYYMMDD}_plants_ghi.parquet 的 final_ghi，一天一个文件。

只画不打分。预测窗口跨几天就读几天的文件：12-22 起报的 D+1 读 12-22、12-23 两份，12-19 起报的 D+4 读 12-19 到 12-23，
超短期只读当天。文件 / 列 / 站点缺了只打 [warn] 并少画对应的一段，不影响其余部分。
省级伪站在文件里没有对应的行，不画。
"""
from __future__ import annotations

import os

import pandas as pd

from .ds_io import read_parquet_safe
from .history_raw import is_area_station, station_to_plant_id

FILENAME = "guangxi_{ymd}_plants_ghi.parquet"
VALUE, TIME, IDS = "final_ghi", "dtime", ("station_id", "PlantID")


def day_path(root, day) -> str:
    ymd = f"{pd.Timestamp(day):%Y%m%d}"
    return os.path.join(root, ymd, FILENAME.format(ymd=ymd))


def _head(items, n=5) -> str:
    return "、".join(map(str, items[:n])) + (f" 等 {len(items)} 个" if len(items) > n else "")


def _read_day(path) -> pd.DataFrame | None:
    """-> 列 id / t / v；读不了或缺列 -> None。"""
    df = read_parquet_safe(path, columns=[TIME, VALUE, *IDS])
    if df is None:
        return None
    sid = next((c for c in IDS if c in df.columns), None)
    if sid is None or TIME not in df.columns or VALUE not in df.columns:
        print(f"  [warn] [ghi-real] {path}: 需要 {TIME}、{VALUE} 和 {'/'.join(IDS)}，实际只有 {list(df.columns)} -> 跳过")
        return None
    t = pd.to_datetime(df[TIME], errors="coerce")
    if t.dt.tz is not None:                                  # 其余数据都是不带时区的北京时间
        t = t.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return pd.DataFrame({"id": df[sid].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
                         "t": t,
                         "v": pd.to_numeric(df[VALUE], errors="coerce")})


def load_ghi_real(root, stations, t_start, t_end) -> dict:
    """{站: Series}，裁到 [t_start, t_end]，已去掉缺测点。任何问题都只告警。"""
    try:
        return _load(root, stations, pd.Timestamp(t_start), pd.Timestamp(t_end))
    except Exception as e:                                   # noqa: BLE001 —— 附加的参考线，出错只少画
        print(f"  [warn] [ghi-real] {type(e).__name__}: {e} -> 不画实测 GHI")
        return {}


def _load(root, stations, t_start, t_end) -> dict:
    if not os.path.isdir(root):
        print(f"  [warn] [ghi-real] 目录 {root} 不存在 -> 不画实测 GHI")
        return {}
    parts, missing = [], []
    for day in pd.date_range(t_start.normalize(), t_end.normalize(), freq="D"):
        path = day_path(root, day)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        try:
            part = _read_day(path)
        except Exception as e:                               # noqa: BLE001 —— 一天的文件有问题只少那一天
            print(f"  [warn] [ghi-real] {path}: {type(e).__name__}: {e} -> 跳过这一天")
            continue
        if part is not None:
            parts.append(part)
    if missing:
        print(f"  [warn] [ghi-real] 缺文件，这些天不画实测 GHI：{_head(missing)}")
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True).dropna()
    df = df[(df["t"] >= t_start) & (df["t"] <= t_end)].drop_duplicates(["id", "t"], keep="last")
    by_id = {k: g.set_index("t")["v"].astype(float).sort_index() for k, g in df.groupby("id")}
    plants = [str(s) for s in stations if not is_area_station(s)]
    out = {s: by_id[station_to_plant_id(s)] for s in plants if station_to_plant_id(s) in by_id}
    print(f"  [ghi-real] {root}: {len(parts)} 天，{len(out)}/{len(plants)} 站有实测 GHI")
    lost = [s for s in plants if s not in out]
    if lost:
        print(f"  [warn] [ghi-real] 没有实测 GHI 的站：{_head(lost)}")
    return out
