"""history_avail_power.py 单测：南网 IN 宽表的读取与拼接。

场站级：{root}/{YYYY-MM-DD}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt
区域级：{root}/{YYYY-MM-DD}/IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt（站名带 province 的整省伪站，
       没有场站文件夹那一层，首列列名是 AreaID，按 AREAID 筛行）
宽表格式：空格分列、utf-8、大小写不敏感；列 = PlantID|AreaID PDate Tjlx V0000 V0015 ... V2345；
         V0000 即当日 00:00 的取值；数值空列写 "null"。
"""
import os

import numpy as np
import pandas as pd
import pytest

from pvcore import history_raw as hap

VCOLS = [f"V{h:02d}{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]


def write_wide(root, date, plant, rows, header=True, vcols=None):
    """rows = [(tjlx, {vcol: 文本值}[, pdate]), ...]；未给的 vcol 补 "0"，未给的 pdate 用文件夹日期。
    行才是「天」：一个文件可以排好几行 PDate，真实的宽表就是这么累积的。返回写出的文件路径。"""
    vcols = list(VCOLS if vcols is None else vcols)
    d = os.path.join(root, date, "IN", plant)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, hap.WIDE_FILENAME)
    lines = []
    if header:
        lines.append(" ".join(["PlantID", "PDate", "Tjlx"] + vcols))
    for row in rows:
        tjlx, vals, pdate = row[0], row[1], (row[2] if len(row) > 2 else date)
        lines.append(" ".join([plant, pdate, str(tjlx)] + [str(vals.get(c, "0")) for c in vcols]))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ============================================================ 单文件解析
def test_parse_wide_file_expands_to_96_quarter_hour_points(tmp_path):
    """一个文件 = 当日 96 个点，V0000 落在 00:00、V2345 落在 23:45。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V0000": "1.5", "V1045": "42.0", "V2345": "9.0"})])
    s = hap.parse_wide_file(p, tjlx=1)
    assert len(s) == 96
    assert s.index[0] == pd.Timestamp("2026-08-13 00:00")
    assert s.index[-1] == pd.Timestamp("2026-08-13 23:45")
    assert s[pd.Timestamp("2026-08-13 00:00")] == 1.5
    assert s[pd.Timestamp("2026-08-13 10:45")] == 42.0
    assert s[pd.Timestamp("2026-08-13 23:45")] == 9.0


def test_parse_wide_file_null_becomes_nan(tmp_path):
    """数值空列写作 null（大小写不敏感）-> NaN 而不是 0：功率里 0 是合法值，不能拿来冒充缺测。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358",
                   [(1, {"V0000": "null", "V0015": "NULL", "V0030": "3.0"})])
    s = hap.parse_wide_file(p, tjlx=1)
    assert np.isnan(s[pd.Timestamp("2026-08-13 00:00")])
    assert np.isnan(s[pd.Timestamp("2026-08-13 00:15")])
    assert s[pd.Timestamp("2026-08-13 00:30")] == 3.0


def test_parse_wide_file_missing_column_becomes_nan(tmp_path):
    """文件里根本没有 V1045 这一列 -> 该时刻仍要出现（96 点一个不少）但取 NaN。"""
    short = [c for c in VCOLS if c != "V1045"]
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V1030": "7.0"})], vcols=short)
    s = hap.parse_wide_file(p, tjlx=1)
    assert len(s) == 96
    assert s[pd.Timestamp("2026-08-13 10:30")] == 7.0
    assert np.isnan(s[pd.Timestamp("2026-08-13 10:45")])


def test_parse_wide_file_picks_requested_tjlx(tmp_path):
    """同一 plant+date 可能有多行统计类型：0-调度端 1-场站端 2-agc限电标志位，只取要的那行。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358",
                   [(0, {"V0000": "10.0"}), (1, {"V0000": "20.0"}), (2, {"V0000": "1"})])
    assert hap.parse_wide_file(p, tjlx=1)[pd.Timestamp("2026-08-13 00:00")] == 20.0
    assert hap.parse_wide_file(p, tjlx=0)[pd.Timestamp("2026-08-13 00:00")] == 10.0


def test_parse_wide_file_absent_tjlx_returns_none(tmp_path):
    """要的统计类型这天没有 -> 返回 None（调用方据此告警并留空洞），不是一整天的 0。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(0, {"V0000": "10.0"})])
    assert hap.parse_wide_file(p, tjlx=1) is None


def test_parse_wide_file_is_case_insensitive(tmp_path):
    """文档写明所有字符对大小写不敏感：表头小写照样认。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V0000": "5.0"})])
    with open(p, encoding="utf-8") as f:
        text = f.read()
    head, rest = text.split("\n", 1)
    with open(p, "w", encoding="utf-8") as f:
        f.write(head.lower() + "\n" + rest)
    assert hap.parse_wide_file(p, tjlx=1)[pd.Timestamp("2026-08-13 00:00")] == 5.0


def test_parse_wide_file_without_header_uses_documented_order(tmp_path):
    """没有表头行时按文档列序 PlantID PDate Tjlx V0000...V2345 解析。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358",
                   [(1, {"V0000": "5.0", "V0015": "6.0"})], header=False)
    s = hap.parse_wide_file(p, tjlx=1)
    assert len(s) == 96
    assert s[pd.Timestamp("2026-08-13 00:00")] == 5.0
    assert s[pd.Timestamp("2026-08-13 00:15")] == 6.0


# ============================================================ 站名 -> 场站文件夹号
def test_station_to_plant_id_takes_trailing_digits():
    assert hap.station_to_plant_id("plant_guangfu1358") == "1358"
    assert hap.station_to_plant_id("1358") == "1358"


def test_station_to_plant_id_without_digits_falls_back_to_name():
    assert hap.station_to_plant_id("stationA") == "stationA"


# ============================================================ 多日期 / 多场站 拼接与裁剪
def test_load_raw_history_expands_every_row_and_clips_to_span(tmp_path):
    """起报日那一个文件里排着三行 PDate -> 拼成一条线，再按主表历史线的 [t_start, t_end] 裁剪。
    这就是两条线对齐的地方。行才是「天」，所以三天全在这一个文件里。"""
    write_wide(str(tmp_path), "2026-08-13", "1358",
               [(1, {c: v for c in VCOLS}, day)
                for day, v in (("2026-08-11", "1.0"), ("2026-08-12", "2.0"), ("2026-08-13", "3.0"))])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-11 10:15"), pd.Timestamp("2026-08-13 10:00"), tjlx=1)
    s = got["plant_guangfu1358"]
    assert s.index[0] == pd.Timestamp("2026-08-11 10:15")     # 起点被裁到 10:15，不是当日 00:00
    assert s.index[-1] == pd.Timestamp("2026-08-13 10:00")    # 终点收在起报时刻 10:00
    assert s[pd.Timestamp("2026-08-12 00:00")] == 2.0         # 中间那天来自它自己那一行
    assert len(s) == 55 + 96 + 41


def test_load_raw_history_last_row_is_not_the_only_row_read(tmp_path):
    """回归闸：曾经在循环里遇到第一个匹配行就 return，于是只拿得到最老的那一行（这里是 08-11），
    要的那天（最后一行 08-13）从没被读过 —— 裁到窗口后整站变空、还一声不吭。"""
    write_wide(str(tmp_path), "2026-08-13", "1358",
               [(1, {c: "1.0" for c in VCOLS}, "2026-06-02"),      # 第一行：远早于窗口
                (1, {c: "7.0" for c in VCOLS}, "2026-08-13")])     # 最后一行：要的就是它
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    assert set(got["plant_guangfu1358"].dropna()) == {7.0}


def test_load_raw_history_missing_day_leaves_a_gap(tmp_path, capsys):
    """文件里整天缺行 -> 网格补齐成 NaN 并把缺口数报出来，绝不拿一整天的 0 冒充（那在图上等于
    假装全天停机）。补进网格是为了让 matplotlib 真的断线：索引里直接少这些点的话，图上会从缺口前
    一点拉直线连到后一点。"""
    write_wide(str(tmp_path), "2026-08-13", "1358",
               [(1, {c: "1.0" for c in VCOLS}, day) for day in ("2026-08-11", "2026-08-13")])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    s = got["plant_guangfu1358"]
    assert len(s) == 288                                   # 三天整网格，缺的那天也占着位置
    assert int(s.notna().sum()) == 192                     # 但只有两天有真数据
    assert pd.Timestamp("2026-08-12 00:00") in s.index     # 缺失日在索引里…
    assert s.loc["2026-08-12"].isna().all()                # …整天全是 NaN，不是 0
    assert "96 missing -> line broken there" in capsys.readouterr().out


def test_load_raw_history_single_missing_point_breaks_the_line(tmp_path):
    """单点 null（10:15 那格）-> NaN 空洞，而不是 0：图上断一格，不会被读成「这一刻没出力」。"""
    write_wide(str(tmp_path), "2026-08-13", "1358",
               [(1, {c: ("null" if c == "V1015" else "5.0") for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    s = got["plant_guangfu1358"]
    assert len(s) == 96
    assert np.isnan(s[pd.Timestamp("2026-08-13 10:15")])
    assert s[pd.Timestamp("2026-08-13 10:00")] == 5.0
    assert s[pd.Timestamp("2026-08-13 10:30")] == 5.0


def test_load_raw_history_missing_station_folder_lists_what_exists(tmp_path, capsys):
    """场站文件夹找不到 -> 告警里列出该日期下实际有哪些文件夹，方便用户核对站号规则。"""
    write_wide(str(tmp_path), "2026-08-13", "9999", [(1, {"V0000": "1.0"})])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    out = capsys.readouterr().out
    assert got.get("plant_guangfu1358") is None or got["plant_guangfu1358"].empty
    assert "1358" in out and "9999" in out


def test_load_raw_history_keeps_stations_separate(tmp_path):
    """多场站各读各的文件夹，互不串味。"""
    write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {c: "1.0" for c in VCOLS})])
    write_wide(str(tmp_path), "2026-08-13", "1025", [(1, {c: "2.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358", "plant_guangfu1025"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    assert set(got["plant_guangfu1358"]) == {1.0}
    assert set(got["plant_guangfu1025"]) == {2.0}


def test_load_raw_history_only_opens_the_forecast_day_folder(tmp_path):
    """宽表是累积的：起报日（= t_end 那天）那份已经盖住整条历史线，别的日期文件夹一概不开 ——
    139 个站 x 8 天曾经是把同一个文件读 8 遍，靠 groupby 去重收场。"""
    write_wide(str(tmp_path), "2026-08-11", "1358",
               [(1, {c: "1.0" for c in VCOLS}, "2026-08-10"),
                (1, {c: "1.0" for c in VCOLS}, "2026-08-11")])
    write_wide(str(tmp_path), "2026-08-12", "1358", [(1, {c: "9.0" for c in VCOLS})])   # 更晚，不该读
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-11 23:45"), tjlx=1)
    s = got["plant_guangfu1358"]
    assert s.index.min() == pd.Timestamp("2026-08-11 00:00")
    assert s.index.max() == pd.Timestamp("2026-08-11 23:45")
    assert set(s.dropna()) == {1.0}                        # 08-12 那份的 9.0 没混进来


def test_load_raw_history_warns_when_the_file_does_not_reach_back_far_enough(tmp_path, capsys):
    """只读一个文件夹的代价：那份文件回溯得不够早时橘线就比蓝线短，必须明说，不能让用户以为
    线本来就该那么短。"""
    write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {c: "1.0" for c in VCOLS})])
    hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                         pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    out = capsys.readouterr().out
    assert "does not reach back to 2026-08-11 00:00" in out
    assert "plant_guangfu1358 from 2026-08-13 00:00" in out


def test_load_raw_history_missing_root_warns_and_returns_empty(tmp_path, capsys):
    """--hist-root 指错了：告警、返回空，其余流程照跑（每日任务不许因缺数据整趟退出）。"""
    got = hap.load_raw_history(str(tmp_path / "nope"), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    assert got == {}
    assert "[warn]" in capsys.readouterr().out


# ============================================================ 真值：最新文件夹
def test_latest_date_folder_picks_max_and_ignores_junk(tmp_path):
    for d in ("2026-11-08", "2026-11-10", "tmp"):
        (tmp_path / d).mkdir()
    assert hap.latest_date_folder(str(tmp_path)) == pd.Timestamp("2026-11-10")
    assert hap.latest_date_folder(str(tmp_path / "nope")) is None


def _truth_tree(root):
    full = {c: "5.0" for c in VCOLS}
    nulls = {c: "null" for c in VCOLS}
    write_wide(root, "2026-11-08", "1358", [(1, full, "2026-11-07")])
    write_wide(root, "2026-11-10", "1358", [(1, full, "2026-11-08"), (1, full, "2026-11-09"),
                                            (1, nulls, "2026-11-10")])


def test_load_power_truth_uses_latest_folder(tmp_path, capsys):
    _truth_tree(str(tmp_path))
    s = hap.load_power_truth(str(tmp_path), ["plant_guangfu1358"], pd.Timestamp("2026-11-08"),
                             pd.Timestamp("2026-11-11"))["plant_guangfu1358"]
    day9 = s[(s.index >= "2026-11-09") & (s.index < "2026-11-10")]
    assert len(day9) == 96 and (day9 == 5.0).all()
    assert not (s.index >= pd.Timestamp("2026-11-10")).any()        # null 行 dropna 掉
    assert "folder=2026-11-10" in capsys.readouterr().out


def test_load_power_truth_truth_date_overrides(tmp_path):
    _truth_tree(str(tmp_path))
    got = hap.load_power_truth(str(tmp_path), ["plant_guangfu1358"], pd.Timestamp("2026-11-07"),
                               pd.Timestamp("2026-11-08"), truth_date="2026-11-08")
    assert (got["plant_guangfu1358"].index < pd.Timestamp("2026-11-08")).all()


def test_load_power_truth_without_root_is_empty(tmp_path, capsys):
    assert hap.load_power_truth(None, ["s"], pd.Timestamp("2026-11-08"), pd.Timestamp("2026-11-09")) == {}
    assert hap.load_power_truth(str(tmp_path), ["s"], pd.Timestamp("2026-11-08"),
                                pd.Timestamp("2026-11-09")) == {}
    assert "[warn]" in capsys.readouterr().out


# ============================================================ 区域级宽表（站名带 province）
AREA_ST = "province_guangxi_solar"


def write_area_wide(root, date, rows, header=True, vcols=None, id_col="AreaID"):
    """区域级宽表：文件直接摆在 {root}/{date}/IN/ 下，没有场站文件夹那一层，首列是 AreaID。
    rows = [(areaid, tjlx, {vcol: 文本值}[, pdate]), ...]；其余格式与场站级逐字相同。"""
    vcols = list(VCOLS if vcols is None else vcols)
    d = os.path.join(root, date, "IN")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, hap.AREA_WIDE_FILENAME)
    lines = []
    if header:
        lines.append(" ".join([id_col, "PDate", "Tjlx"] + vcols))
    for row in rows:
        aid, tjlx, vals = row[0], row[1], row[2]
        pdate = row[3] if len(row) > 3 else date
        lines.append(" ".join([str(aid), pdate, str(tjlx)] + [str(vals.get(c, "0")) for c in vcols]))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def test_is_area_station_matches_province_pseudo_station():
    """站名里带 province 的是整省/整区域伪站，普通场站名不带。"""
    assert hap.is_area_station("province_guangxi_solar")
    assert hap.is_area_station("station_province_guangxi_solar")
    assert not hap.is_area_station("plant_guangfu1358")


def test_load_raw_history_reads_the_area_file_for_a_province_station(tmp_path):
    """区域级站读 IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt —— 不去找场站文件夹（那里没有它）。"""
    write_area_wide(str(tmp_path), "2026-08-13", [("GUANGXI", 1, {c: "4.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1)
    s = got[AREA_ST]
    assert len(s) == 96 and set(s.dropna()) == {4.0}


def test_load_raw_history_area_id_selects_one_region(tmp_path):
    """一个区域文件装着多个 AREAID 时，--hist-area-id 指定哪个就只收哪个的行（大小写不敏感）。"""
    write_area_wide(str(tmp_path), "2026-08-13",
                    [("GUANGXI", 1, {c: "4.0" for c in VCOLS}),
                     ("GUANGDONG", 1, {c: "9.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1, area_id="guangxi")
    assert set(got[AREA_ST].dropna()) == {4.0}          # 广东那条 9.0 没被平均进来


def test_load_raw_history_refuses_to_average_several_areas(tmp_path, capsys):
    """多个 AREAID 又没指定要哪个 -> 整条线不画，并把候选摆出来。两个省平均成一条线是静默的错，
    图上看不出来，所以宁可不画。"""
    write_area_wide(str(tmp_path), "2026-08-13",
                    [("GUANGXI", 1, {c: "4.0" for c in VCOLS}),
                     ("GUANGDONG", 1, {c: "9.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1)
    out = capsys.readouterr().out
    assert got[AREA_ST].empty
    assert "2 AREAID values" in out and "GUANGXI" in out and "--hist-area-id" in out


def test_load_raw_history_single_area_id_is_used_and_announced(tmp_path, capsys):
    """文件里只有一个 AREAID -> 自动用它，但要说出来用的是哪个区域。"""
    write_area_wide(str(tmp_path), "2026-08-13", [("GUANGXI", 1, {c: "4.0" for c in VCOLS})])
    hap.load_raw_history(str(tmp_path), [AREA_ST],
                         pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"), tjlx=1)
    assert "single AREAID 'GUANGXI'" in capsys.readouterr().out


def test_load_raw_history_unknown_area_id_lists_what_exists(tmp_path, capsys):
    """--hist-area-id 给错 -> 报出文件里实际有哪些 AREAID，不拿整个文件的行冒充。"""
    write_area_wide(str(tmp_path), "2026-08-13", [("GUANGXI", 1, {c: "4.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1, area_id="YUNNAN")
    out = capsys.readouterr().out
    assert got[AREA_ST].empty
    assert "'YUNNAN' is not in" in out and "GUANGXI" in out


def test_load_raw_history_area_id_given_but_file_has_no_areaid_column(tmp_path, capsys):
    """区域文件的表头里根本没有 AREAID 这一列（写成了 PlantID）而用户指定了 --hist-area-id ->
    候选列表为空地报出来并不画线。悄悄忽略这个筛选条件才是坏的：那等于放任多区域混线。"""
    write_area_wide(str(tmp_path), "2026-08-13", [("GUANGXI", 1, {c: "4.0" for c in VCOLS})],
                    id_col="PlantID")
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1, area_id="GUANGXI")
    out = capsys.readouterr().out
    assert got[AREA_ST].empty
    assert "'GUANGXI' is not in" in out and "AREAID values present: []" in out


def test_load_raw_history_missing_area_file_names_that_filename(tmp_path, capsys):
    """区域文件不在 IN/ 下 -> 告警点名区域文件名（而不是去列场站文件夹让人以为站号写错了）。"""
    write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V0000": "1.0"})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1)
    out = capsys.readouterr().out
    assert got[AREA_ST].empty
    assert hap.AREA_WIDE_FILENAME in out and "area station" in out


def test_load_raw_history_mixes_area_and_plant_stations_in_one_call(tmp_path):
    """同一趟里区域级站与普通场站各走各的路径，互不影响。"""
    write_area_wide(str(tmp_path), "2026-08-13", [("GUANGXI", 1, {c: "4.0" for c in VCOLS})])
    write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {c: "1.0" for c in VCOLS})])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST, "plant_guangfu1358"],
                               pd.Timestamp("2026-08-13 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1)
    assert set(got[AREA_ST].dropna()) == {4.0}
    assert set(got["plant_guangfu1358"].dropna()) == {1.0}


def test_parse_area_wide_file_picks_requested_tjlx(tmp_path):
    """区域文件里同一天也有 Tjlx=0/1/2 各一行，取法与场站级一致。"""
    p = write_area_wide(str(tmp_path), "2026-08-13",
                        [("GUANGXI", 0, {"V0000": "10.0"}), ("GUANGXI", 1, {"V0000": "20.0"})])
    s = hap.parse_wide_file(p, tjlx=1, area=True, id_value="GUANGXI")
    assert s[pd.Timestamp("2026-08-13 00:00")] == 20.0


def test_parse_area_wide_file_without_header_uses_area_column_order(tmp_path):
    """无表头的区域文件按 AreaID PDate Tjlx V0000... 解析，AREAID 筛行照样管用。"""
    p = write_area_wide(str(tmp_path), "2026-08-13",
                        [("GUANGXI", 1, {"V0000": "5.0"}),
                         ("GUANGDONG", 1, {"V0000": "9.0"})], header=False)
    assert hap.scan_ids(p, area=True) == ["GUANGXI", "GUANGDONG"]
    s = hap.parse_wide_file(p, tjlx=1, area=True, id_value="GUANGXI")
    assert len(s) == 96 and s[pd.Timestamp("2026-08-13 00:00")] == 5.0


def test_area_file_rows_are_days_too(tmp_path):
    """区域文件同样是「行才是天」：多行 PDate 拼成一条线，再裁到窗口。"""
    write_area_wide(str(tmp_path), "2026-08-13",
                    [("GUANGXI", 1, {c: "1.0" for c in VCOLS}, "2026-08-12"),
                     ("GUANGXI", 1, {c: "2.0" for c in VCOLS}, "2026-08-13")])
    got = hap.load_raw_history(str(tmp_path), [AREA_ST],
                               pd.Timestamp("2026-08-12 00:00"), pd.Timestamp("2026-08-13 23:45"),
                               tjlx=1)
    s = got[AREA_ST]
    assert len(s) == 192
    assert s[pd.Timestamp("2026-08-12 06:00")] == 1.0 and s[pd.Timestamp("2026-08-13 06:00")] == 2.0


# ============================================================ 真实文件可能长的样子
def test_parse_wide_file_tolerates_bom_and_tabs(tmp_path):
    """真实落盘的 txt 可能带 utf-8 BOM、或用制表符而非空格分列 —— 两者都不该让解析失手。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V0000": "5.0", "V1045": "42.0"})])
    with open(p, encoding="utf-8") as f:
        text = f.read()
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write(text.replace(" ", "\t"))
    s = hap.parse_wide_file(p, tjlx=1)
    assert len(s) == 96
    assert s[pd.Timestamp("2026-08-13 00:00")] == 5.0
    assert s[pd.Timestamp("2026-08-13 10:45")] == 42.0


def test_parse_wide_file_tolerates_trailing_blank_and_crlf(tmp_path):
    """Windows 换行 + 末尾空行。"""
    p = write_wide(str(tmp_path), "2026-08-13", "1358", [(1, {"V0000": "5.0"})])
    with open(p, encoding="utf-8") as f:
        text = f.read()
    with open(p, "wb") as f:
        f.write((text.replace("\n", "\r\n") + "\r\n").encode("utf-8"))
    assert hap.parse_wide_file(p, tjlx=1)[pd.Timestamp("2026-08-13 00:00")] == 5.0


# ============================================================ folder_date / tag（真值那一趟要用）
def test_load_raw_history_folder_date_opens_that_folder_not_t_end(tmp_path):
    """folder_date 显式给出时开它，而不是 t_end 那天：真值要读 D+5 的累积文件，窗口却是 D..D+5。"""
    write_wide(str(tmp_path), "2026-08-11", "1358", [(1, {c: "1.0" for c in VCOLS}, "2026-08-11")])
    write_wide(str(tmp_path), "2026-08-16", "1358",
               [(1, {c: "1.0" for c in VCOLS}, "2026-08-11"),
                (1, {c: "7.0" for c in VCOLS}, "2026-08-12")])
    got = hap.load_raw_history(str(tmp_path), ["plant_guangfu1358"],
                               pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-13 00:00"),
                               tjlx=1, verbose=False, folder_date=pd.Timestamp("2026-08-16"))
    s = got["plant_guangfu1358"]
    assert s[pd.Timestamp("2026-08-12 12:00")] == 7.0        # 只有 08-16 那份才有 08-12 这一行


def test_load_raw_history_tag_prefixes_every_log_line(tmp_path, capsys):
    """tag 换掉日志前缀：真值那一趟打 [truth]，不能和左下角的 [hist-raw] 混在一起。"""
    write_wide(str(tmp_path), "2026-08-11", "1358", [(1, {c: "1.0" for c in VCOLS})])
    hap.load_raw_history(str(tmp_path), ["plant_guangfu1358", "plant_guangfu9999"],
                         pd.Timestamp("2026-08-11 00:00"), pd.Timestamp("2026-08-11 23:45"),
                         tjlx=1, tag="truth")
    out = capsys.readouterr().out
    assert "[truth] plant_guangfu1358: 96 pts" in out
    assert "[truth] no " in out                               # 9999 没文件，也用新前缀点名
    assert "[hist-raw]" not in out
