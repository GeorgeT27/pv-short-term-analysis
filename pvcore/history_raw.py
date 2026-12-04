#!/usr/bin/env python3
"""读取南网 IN 侧的原始可用功率宽表，拼成每站一条时间序列。

场站级    {root}/{YYYY-MM-DD}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt
          —— {root} 指到「含日期文件夹」那一层，例如 .../products/data/qy/63/1002
区域级    {root}/{YYYY-MM-DD}/IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt
          —— 站名带 province 的整省/整区域伪站（如 province_guangxi_solar）走这一路：没有场站文件夹，
          文件直接摆在 IN/ 下，首列列名是 AreaID 而不是 PlantID，其余格式与场站级逐字相同。
          一个区域文件里可以装着多个 AREAID，选哪个由 --hist-area-id 指定；只有一个时自动用它。
宽表格式  utf-8、回车隔行、空格隔列、大小写不敏感；数值空列写 "null"（-> NaN，画图时断线）。
          列 = PlantID|AreaID PDate Tjlx V0000 V0015 ... V2345，V0000 即当日 00:00 的取值。
          Tjlx = 0 调度端 / 1 场站端 / 2 agc限电标志位，同一 id+date 可能每种一行。

供短期分析在历史功率面板上叠加「原始」那条线（主表 observe_power 是调整后的，两者是两回事）。
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

WIDE_FILENAME = "DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt"
AREA_WIDE_FILENAME = "DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt"
STEP = pd.Timedelta("15min")
VCOLS = [f"V{h:02d}{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]   # V0000..V2345, 96 个
_FIXED = ["PLANTID", "PDATE", "TJLX"]                                      # 无表头时的文档列序
_FIXED_AREA = ["AREAID", "PDATE", "TJLX"]                                  # 区域级同上，首列换名
AREA_STATION_RE = re.compile(r"province", re.I)                            # 区域级伪站名的判据


def is_area_station(station) -> bool:
    """站名里带 province -> 区域级伪站（province_guangxi_solar 这类整省聚合），读 IN/ 下的区域宽表。
    普通场站名（plant_guangfu1358）不含这个词，照旧进场站文件夹。"""
    return bool(AREA_STATION_RE.search(str(station)))


def station_to_plant_id(station) -> str:
    """站名 -> 场站文件夹号：取末尾连续数字（plant_guangfu1358 -> 1358），没有数字就原样返回。"""
    m = re.search(r"(\d+)\s*$", str(station))
    return m.group(1) if m else str(station)


def _to_float(tok) -> float:
    """"null" / 空 / 不可解析 -> NaN。功率里 0 是合法值（夜间、停机都是真 0），拿 0 冒充缺测就再也
    分不出「没出力」和「没数据」，所以缺测一律 NaN，画图时断线。"""
    try:
        v = float(tok)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _read_table(path, area: bool = False):
    """(pos, rows)：pos = 列名（大写）-> 下标，rows = 数据行的 token 列表。
    有表头行就按表头取（缺哪列就是缺哪列），没有就按文档列序 —— 区域级的首列列名是 AREAID。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.split() for ln in f.read().splitlines() if ln.strip()]
    if not lines:
        return {}, []
    head = [t.upper() for t in lines[0]]
    if any(re.fullmatch(r"V\d{4}", t) for t in head):        # 有表头行
        cols, rows = head, lines[1:]
    else:                                                    # 无表头行：V 列从第 4 个 token 起
        cols, rows = (_FIXED_AREA if area else _FIXED) + VCOLS, lines
    return {c: i for i, c in enumerate(cols)}, rows


def scan_ids(path, area: bool = False) -> list:
    """文件里 id 列（区域级 AREAID / 场站级 PLANTID）出现过的取值，去重并保持出现顺序。
    区域宽表一个文件装着多个区域，用它把候选摆给用户看，而不是默默把几个省平均成一条线。"""
    pos, rows = _read_table(path, area)
    ii = pos.get("AREAID" if area else "PLANTID")
    if ii is None:
        return []
    out = []
    for r in rows:
        if ii < len(r) and r[ii].strip() and r[ii].strip() not in out:
            out.append(r[ii].strip())
    return out


def parse_wide_file(path, tjlx: int = 1, area: bool = False, id_value=None) -> pd.Series | None:
    """一个宽表文件 -> 匹配 Tjlx 的**每一行** PDate 各 96 点，拼成一条 Series（缺列/null 留 NaN）。
    文件里没有请求的 Tjlx 那一行时返回 None —— 交给调用方告警并留空洞，不拿一整天的空值冒充。

    行才是「天」，列只是当天的 96 个时刻，所以一个文件装多天完全合法（文件名里就写着 HISTORY），
    加上同一天可能 Tjlx=0/1/2 各一行。早先在循环里遇到第一个匹配行就 return，多天文件只取得到最老
    的那一天，裁到分析窗口后整station 变空、还一声不吭 —— 这里必须收全。

    area=True 时无表头文件按区域级列序解析（首列 AREAID）。id_value 给出时只收 id 列等于它的行
    （大小写与两侧空白都不计）：区域文件装着多个区域，不筛就会把几个省混进同一条线。"""
    pos, rows = _read_table(path, area)
    if not rows:
        return None
    ti, di = pos.get("TJLX"), pos.get("PDATE")
    ii = pos.get("AREAID" if area else "PLANTID")
    want = None if id_value is None else str(id_value).strip().upper()
    days = []
    for r in rows:
        if ti is None or ti >= len(r) or di is None or di >= len(r):
            continue
        if want is not None and not (ii is not None and ii < len(r)
                                     and r[ii].strip().upper() == want):
            continue
        tv = _to_float(r[ti])                                # Tjlx 本身解析不出来就当这行不匹配
        if not np.isfinite(tv) or int(tv) != int(tjlx):
            continue
        day = pd.to_datetime(r[di], errors="coerce")         # PDate 写歪的那一行跳过，不拖垮整个文件
        if pd.isna(day):
            continue
        idx = pd.date_range(day.normalize(), periods=96, freq=STEP)
        vals = [_to_float(r[pos[c]]) if c in pos and pos[c] < len(r) else np.nan for c in VCOLS]
        days.append(pd.Series(vals, index=idx))
    return pd.concat(days) if days else None


def load_raw_history(root, stations, t_start, t_end, tjlx: int = 1, verbose: bool = True,
                     area_id=None, folder_date=None, tag: str = "hist-raw") -> dict:
    """{站: Series} —— 每站只读**起报日那一个**日期文件夹，裁到 [t_start, t_end]。

    宽表是累积的：{root}/{起报日}/IN/{plant}/ 下那个文件从很早一路排到起报日当天（最后一行的 PDate
    就是起报日），一个文件就盖住了整条历史线，所以不必再逐日期文件夹翻一遍。起报日取 t_end 那天 ——
    主表历史线收在起报时刻（当日 10:00），也就是最新那份交付。
    裁剪就是两条线对齐的地方：两条线同起同止。
    站名带 province 的区域级伪站改读 {起报日}/IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt（没有场站
    文件夹这一层），按 AREAID 列筛行：area_id 显式给出就用它，没给而文件里只有一个 AREAID 就用那个，
    有多个则整条线不画并把候选列出来 —— 把几个省平均成一条线是静默的错，不能干。
    root 不存在 -> 告警并返回 {}（每日任务不因缺数据整趟退出）。
    folder_date 给出时开那个日期的文件夹（真值读 D+5 那份）；tag 是日志前缀。"""
    if not root or not os.path.isdir(root):
        print(f"  [warn] [{tag}] --hist-root {root} is not a directory -> no wide-table power")
        return {}
    t_start, t_end = pd.Timestamp(t_start), pd.Timestamp(t_end)
    day = pd.Timestamp(folder_date).normalize() if folder_date is not None else t_end.normalize()
    in_dir = os.path.join(root, f"{day:%Y-%m-%d}", "IN")
    out, miss_station, miss_tjlx, off_window, short = {}, [], [], {}, {}
    area_diag = {"missing": [], "ambiguous": {}, "bad_id": {}, "picked": {}}
    for st in stations:
        area = is_area_station(st)
        if area:
            plant = AREA_WIDE_FILENAME                   # 区域级没有场站号，报错时就报文件名
            path = os.path.join(in_dir, AREA_WIDE_FILENAME)
        else:
            plant = station_to_plant_id(st)
            path = os.path.join(in_dir, plant, WIDE_FILENAME)
        if not os.path.isfile(path):
            (area_diag["missing"] if area else miss_station).append((str(st), plant))
            out[str(st)] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            continue
        try:
            wanted_id = None
            if area:
                ids = scan_ids(path, area=True)
                if area_id is not None:
                    hit = next((i for i in ids if i.strip().upper() == str(area_id).strip().upper()), None)
                    if hit is None:                          # 指定的区域号这文件里没有（或根本没有 AREAID
                        # 这一列，此时候选列表是空的）：报出实际有哪些，不硬读、也不悄悄忽略这个筛选条件
                        area_diag["bad_id"][str(st)] = (str(area_id), ids)
                        out[str(st)] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                        continue
                    wanted_id = hit
                elif len(ids) > 1:                           # 多个区域挤在一个文件里，不许平均成一条线
                    area_diag["ambiguous"][str(st)] = ids
                    out[str(st)] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
                    continue
                elif ids:
                    wanted_id = ids[0]
                    area_diag["picked"][str(st)] = wanted_id
            s = parse_wide_file(path, tjlx, area=area, id_value=wanted_id)
        except (OSError, ValueError, TypeError) as e:
            print(f"  [warn] [{tag}] station {st}: cannot read {path}: {e} -> skipped")
            out[str(st)] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            continue
        if s is None:
            miss_tjlx.append((str(st), plant))
            out[str(st)] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            continue
        s = s.groupby(s.index).mean().sort_index()       # 同一 PDate 重复出现时合掉；NaN 不参与均值
        covered = (s.index[0], s.index[-1])              # 裁之前文件覆盖了哪一段，裁空/覆盖不全时要报
        s = s[(s.index >= t_start) & (s.index <= t_end)]
        if s.empty:
            off_window[str(st)] = covered
        else:
            if covered[0] > t_start:                     # 文件回溯得不够早：线只能从这里起
                short[str(st)] = covered[0]
            # 补齐成完整 15 分钟网格：整天缺失的地方留 NaN。不补的话索引里直接没有这些点，
            # matplotlib 会从缺口前一点拉一条直线连到后一点，看起来像有数据。
            s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq=STEP))
        out[str(st)] = s
    if verbose:
        _report(out, in_dir, miss_station, miss_tjlx, off_window, short, t_start, t_end, tjlx,
                area_diag, tag)
    return out


def latest_date_folder(root) -> pd.Timestamp | None:
    """root 下名为 YYYY-MM-DD 的子目录里最新的那天；没有 -> None。宽表是累积的，最新那份含全部历史。"""
    if not root or not os.path.isdir(root):
        return None
    days = []
    for name in os.listdir(root):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", name) and os.path.isdir(os.path.join(root, name)):
            try:
                days.append(pd.Timestamp(name))
            except ValueError:
                continue
    return max(days) if days else None


def load_power_truth(root, stations, t_start, t_end, tjlx: int = 1, area_id=None, truth_date=None) -> dict:
    """功率真值 {站: Series(已 dropna)}：文件夹 = truth_date，缺省 root 下最新的日期文件夹。
    root 缺失 / 没有日期文件夹 -> 告警，{}。窗口那几天还没进文件 -> 该站裁出来是空的，由调用方当「真值未到」。"""
    folder = pd.Timestamp(truth_date).normalize() if truth_date else latest_date_folder(root)
    if folder is None:
        print(f"  [warn] [truth] no YYYY-MM-DD folder under --hist-root {root} -> no power truth")
        return {}
    print(f"  [truth] folder={folder:%Y-%m-%d} Tjlx={tjlx} window {pd.Timestamp(t_start):%Y-%m-%d %H:%M} -> "
          f"{pd.Timestamp(t_end):%Y-%m-%d %H:%M}")
    got = load_raw_history(root, stations, t_start, t_end, tjlx, area_id=area_id, folder_date=folder,
                           tag="truth")
    return {k: v.dropna() for k, v in got.items()}


def _head(items, n=5):
    """只列前 n 个，其余汇总成一句——139 个站不能刷屏。"""
    return items[:n], (f"  ... and {len(items) - n} more" if len(items) > n else "")


def _report_area(in_dir, area_diag, tag="hist-raw"):
    """区域级那一路的四种情形：文件不在 IN/ 下、指定的 AREAID 不存在、文件里有多个 AREAID、
    自动选中了唯一的那个（后者也要说，用户才知道线画的是哪个区域）。"""
    if area_diag["missing"]:
        have = sorted(x for x in os.listdir(in_dir) if os.path.isfile(os.path.join(in_dir, x))) \
            if os.path.isdir(in_dir) else []
        head, rest = _head([st for st, _ in area_diag["missing"]])
        print(f"  [{tag}] no {AREA_WIDE_FILENAME} directly under {in_dir} for "
              f"{len(area_diag['missing'])} area station(s): {head}{rest}; files there: "
              f"{have[:15]}{' ...' if len(have) > 15 else ''}")
    for st, (given, ids) in sorted(area_diag["bad_id"].items()):
        print(f"  [{tag}] {st}: --hist-area-id '{given}' is not in {AREA_WIDE_FILENAME}; "
              f"AREAID values present: {ids[:10]}{' ...' if len(ids) > 10 else ''} -> no raw line")
    for st, ids in sorted(area_diag["ambiguous"].items()):
        print(f"  [{tag}] {st}: {AREA_WIDE_FILENAME} carries {len(ids)} AREAID values "
              f"{ids[:10]}{' ...' if len(ids) > 10 else ''} -> refusing to average them into one "
              f"line; pass --hist-area-id <AREAID> to say which region this station is")
    for st, picked in sorted(area_diag["picked"].items()):
        print(f"  [{tag}] {st}: area file holds a single AREAID '{picked}' -> using it")


def _report(out, in_dir, miss_station, miss_tjlx, off_window, short, t_start, t_end, tjlx,
            area_diag=None, tag="hist-raw"):
    """把「线为什么不是你以为的样子」全部说出来。静默失败是这条链上最贵的 bug。"""
    if area_diag:
        _report_area(in_dir, area_diag, tag)
    if miss_station:
        have = sorted(x for x in os.listdir(in_dir) if os.path.isdir(os.path.join(in_dir, x))) \
            if os.path.isdir(in_dir) else []
        head, rest = _head([f"{st} -> '{p}'" for st, p in miss_station])
        print(f"  [{tag}] no {WIDE_FILENAME} for {len(miss_station)} station(s) under {in_dir}: "
              f"{head}{rest}; folders available there: {have[:15]}{' ...' if len(have) > 15 else ''}")
    if miss_tjlx:
        head, rest = _head([st for st, _ in miss_tjlx])
        print(f"  [{tag}] Tjlx={tjlx} absent for {len(miss_tjlx)} station(s): {head}{rest} "
              f"-> no raw line for them")
    # 裁空曾是这条链上唯一不留痕迹的路：文件读到了、Tjlx 那行也找到了，可时间戳一个都没落进窗口，
    # 于是下面那个 if len(s) 恰好把它跳过，整条橘线不见了却没有任何一行日志。必须先说话。
    for st, (a, b) in sorted(off_window.items())[:5]:
        print(f"  [{tag}] {st}: read {WIDE_FILENAME} and found Tjlx={tjlx}, but every point falls "
              f"OUTSIDE the window -- the file covers {a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M}, "
              f"the window needs {t_start:%Y-%m-%d %H:%M} -> {t_end:%Y-%m-%d %H:%M}. "
              f"The time axis comes from the PDate column, NOT from the date folder name.")
    if len(off_window) > 5:
        print(f"  [{tag}] ... and {len(off_window) - 5} more station(s) in the same state "
              f"(no raw line will be drawn for any of them)")
    if short:
        head, rest = _head([f"{st} from {d:%Y-%m-%d %H:%M}" for st, d in sorted(short.items())])
        print(f"  [{tag}] {len(short)} station(s) whose file does not reach back to "
              f"{t_start:%Y-%m-%d %H:%M}: {head}{rest} -> that line starts later than the window")
    for st, s in out.items():
        if len(s):
            n_gap = int(s.isna().sum())                  # 网格里的空洞：缺测点 + 整天缺失
            gap = f"  ({n_gap} missing -> line broken there)" if n_gap else ""
            rng = (f"[{s.min():.4g}, {s.max():.4g}]" if s.notna().any() else "[all missing]")
            print(f"  [{tag}] {st}: {int(s.notna().sum())} pts  {s.index[0]:%Y-%m-%d %H:%M} -> "
                  f"{s.index[-1]:%Y-%m-%d %H:%M}  range {rng}{gap}")
