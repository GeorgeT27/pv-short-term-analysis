"""实测 GHI（govern_data 的 final_ghi）：按预测窗口找文件、按站号对应、缺了只告警。"""
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from pvcore.ghi_real import day_path, load_ghi_real
from pvcore.panel_data import build_panels, has_data
from pvcore.panels import make_panels, with_ghi_real
from test_plot_fields import ROOT, run, write_inputs

PROV = "province_guangxi_solar"


def write_day(root, day, ids=(1,), **drop):
    """与线上同样的列；值 = 日 * 100 + 站号，方便认出读的是哪天哪站。"""
    t = pd.date_range(day, periods=96, freq="15min")
    df = pd.concat([pd.DataFrame({"dtime": t, "observe_ghi": -1., "final_ghi": pd.Timestamp(day).day * 100. + i,
                                  "PlantID": i, "station_id": i}) for i in ids], ignore_index=True)
    path = day_path(root, day)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.drop(columns=drop.get("columns", [])).to_parquet(path)
    return path


def test_path_matches_server_layout():
    assert day_path("/r", "2026-12-24") == "/r/20261224/guangxi_20261224_plants_ghi.parquet"


def test_reads_each_day_of_the_window_and_maps_station_ids(tmp_path, capsys):
    for d in ("2026-12-22", "2026-12-23"):
        write_day(tmp_path, d, ids=(1358, 6138))
    got = load_ghi_real(str(tmp_path), ["plant_guangfu1358", "plant_x9999", PROV], "2026-12-22 10:15", "2026-12-23 23:45")
    s = got["plant_guangfu1358"]
    assert list(got) == ["plant_guangfu1358", PROV]
    assert (s.index[0], s.index[-1], len(s)) == (pd.Timestamp("2026-12-22 10:15"), pd.Timestamp("2026-12-23 23:45"), 55 + 96)
    assert s["2026-12-22 23:45"] == 2200 + 1358 and s["2026-12-23 00:00"] == 2300 + 1358
    log = capsys.readouterr().out
    assert "plant_x9999" in log and PROV not in log


@pytest.mark.parametrize("dtype", [str, float, "Int64"])
def test_station_id_type_does_not_matter(tmp_path, dtype):
    path = write_day(tmp_path, "2026-12-23", ids=(1358,))
    pd.read_parquet(path).astype({"station_id": dtype}).to_parquet(path)
    assert len(load_ghi_real(str(tmp_path), ["plant_guangfu1358"], "2026-12-23", "2026-12-23 23:45")["plant_guangfu1358"]) == 96


def test_timezone_and_plant_id_fallback(tmp_path):
    path = write_day(tmp_path, "2026-12-23", ids=(1358,), columns=["station_id"])
    df = pd.read_parquet(path)
    df["dtime"] = df["dtime"].dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    df.to_parquet(path)
    s = load_ghi_real(str(tmp_path), ["plant_guangfu1358"], "2026-12-23", "2026-12-23 23:45")["plant_guangfu1358"]
    assert (len(s), s.index[0]) == (96, pd.Timestamp("2026-12-23"))


def test_no_empty_line_and_not_enough_to_count_as_data():
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    real = pd.Series([1.], index=[pd.Timestamp("2026-12-23 12:00")])
    panels = with_ghi_real(make_panels())
    labels = lambda s: [x.label for p in build_panels(panels, lambda c, _: s if c.source == "ghi_real" else empty, {}, None)
                        for x in p.lines]
    assert "ghi_real" in labels(real) and "ghi_real" not in labels(empty)
    assert not has_data(build_panels(panels, lambda c, _: real if c.source == "ghi_real" else empty, {}, None))


def test_daily_scripts_pass_root_and_empty_turns_it_off():
    text = (ROOT / "run_daily.sh").read_text()
    assert text.count('${GHI_REAL_ROOT:+--ghi-real-root "$GHI_REAL_ROOT"}') == 2
    line = next(x for x in text.splitlines() if x.startswith("GHI_REAL_ROOT="))
    show = lambda **env: subprocess.run(["bash", "-c", line + '\necho ${GHI_REAL_ROOT:+--ghi-real-root "$GHI_REAL_ROOT"}'],
                                        env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True).stdout.strip()
    assert show() == "--ghi-real-root /jtdata/products/govern_data/ghi" and show(GHI_REAL_ROOT="") == ""


def test_problems_only_warn(tmp_path, capsys):
    a = (["plant_1"], "2026-12-19 10:15", "2026-12-23 23:45")
    assert load_ghi_real(str(tmp_path / "none"), *a) == {}
    assert load_ghi_real(str(tmp_path), *a) == {}
    write_day(tmp_path, "2026-12-20")
    write_day(tmp_path, "2026-12-21", columns=["final_ghi"])
    broken = tmp_path / "20261222" / "guangxi_20261222_plants_ghi.parquet"
    broken.parent.mkdir()
    broken.write_text("broken")
    s = load_ghi_real(str(tmp_path), *a)["plant_1"]
    assert set(s.index.day) == {20}                                    # 其余天缺文件、缺列、坏文件
    log = capsys.readouterr().out
    assert "不存在" in log and "20261219" in log and "20261223" in log and "final_ghi" in log and "cannot read" in log


def test_province_is_mean_of_stations_that_have_a_value(tmp_path):
    path = write_day(tmp_path, "2026-12-23", ids=(10, 20, 60))
    df = pd.read_parquet(path)
    df.loc[(df["station_id"] == 60) & (df["dtime"] == "2026-12-23 12:00"), "final_ghi"] = np.nan
    df.to_parquet(path)
    s = load_ghi_real(str(tmp_path), ["plant_10", PROV], "2026-12-23", "2026-12-23 23:45")[PROV]
    assert (len(s), s["2026-12-23 11:45"], s["2026-12-23 12:00"]) == (96, 2330, 2315)


def test_history_is_as_long_as_the_input_history():
    t = pd.date_range("2026-12-20", periods=960, freq="15min")
    real, inp = pd.Series(1., index=t), pd.Series(2., index=t[300:500])
    p = next(p for p in build_panels(with_ghi_real(make_panels()), lambda c, _: real if c.source == "ghi_real" else inp, {}, None)
             if (p.panel.row, p.panel.side) == ("GHI", "hist"))
    line = next(x for x in p.lines if x.label == "ghi_real")
    assert (line.series.index[0], line.series.index[-1]) == (t[300], t[499])


def test_line_is_added_to_both_sides_of_ghi_panels_only():
    panels = with_ghi_real(make_panels("GHI = general_GHI; 辐照 = GHI_SOLARGIS; TEMP = general_TEMP"))
    assert [(p.row, p.side) for p in panels if any(getattr(c, "source", "") == "ghi_real" for c in p.lines)] \
        == [("GHI", "hist"), ("GHI", "future"), ("辐照", "hist"), ("辐照", "future")]


def test_scripts_write_ghi_real_into_report_json(tmp_path):
    """D+1 / D+4 / 超短期各自读到窗口对应的那几天。"""
    D, out, root = pd.Timestamp("2026-12-19"), tmp_path / "out", tmp_path / "ghi"
    for d in pd.date_range(D - pd.Timedelta(days=7), periods=12):
        write_day(str(root), d)
    short = write_inputs(tmp_path, "short", [D + pd.Timedelta(hours=10)], 480)
    ultra = write_inputs(tmp_path, "ultra", pd.date_range(D + pd.Timedelta("2h15min"), periods=3, freq="15min"), 16)
    for p in [*short.glob("*.parquet"), *ultra.glob("*.parquet")]:                  # 输入里带 7 天历史
        df = pd.read_parquet(p)
        df["GHI_SOLARGIS"] = [[400.] * 672]
        df.to_parquet(p)
    fields = "GHI = GHI_SOLARGIS; TEMP = general_TEMP"
    logs = [run("station_analysis_short.py", "--plot-fields", fields, "--input", short, "--date", "2026-12-19", "--ghi-real-root", root,
                "--out-dir", out / "short", "--no-plots", "--no-fleet"),
            run("station_analysis_ultra_short.py", "--plot-fields", fields, "--input-dir", ultra, "--date", "2026-12-19", "--ghi-real-root", root,
                "--out-dir", out / "ultra", "--no-plots")]
    assert [c for c, _ in logs] == [0, 0], logs
    for path, days in (("short/20261219/D+1", [19, 20]), ("short/20261219/D+4", [19, 20, 21, 22, 23]), ("ultra/20261219", [19])):
        s = json.loads((out / path / "report.json").read_text())["series"]["plant_1"]
        line = next(x for x in s["future"]["GHI"] if x["name"] == "ghi_real")
        t = pd.to_datetime([p[0] for p in line["data"]], unit="ms")
        v = np.array([p[1] for p in line["data"]], float)
        assert line["role"] == "truth" and sorted(set(t.day)) == days
        assert (v == t.day * 100 + 1).all()
        assert not any(x["name"] == "ghi_real" for x in s["hist"]["TEMP"] + s["future"]["TEMP"])
        h = next(x for x in s["hist"]["GHI"] if x["name"] == "ghi_real")["data"]
        ht = pd.to_datetime([q[0] for q in h], unit="ms")
        issue = D + pd.Timedelta("2h15min" if path.startswith("ultra") else "10h")
        assert (len(h), ht[0], ht[-1]) == (672, issue - pd.Timedelta(days=7) + pd.Timedelta(minutes=15), issue)
        assert [q[1] for q in h] == list(ht.day * 100. + 1)
