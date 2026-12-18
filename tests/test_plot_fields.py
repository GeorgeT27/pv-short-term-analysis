"""PLOT_FIELDS：从 start_daily.sh 选字段 -> 两个分析脚本 -> report.json -> 网页。"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from pvcore.panels import (DEFAULT_PANELS, input_fields, line_color, make_panels, parse_plot_fields, row_names,
                           warn_missing)

ROOT = Path(__file__).resolve().parent.parent
GDFS, EC, SG = "GDFS_JTHFGNED_MID_JTNWQISX_GHI", "EC_JTKRD7RO_GHI", "GHI_SOLARGIS"
SPEC = f"""
GHI = general_GHI, {GDFS}, {EC}, {SG}, {EC}_p13
# TEMP = general_TEMP
风速 = WS_SOLARGIS   # 新增一张图
"""


def names(panels, row, side):
    return [c.name for p in panels if p.row == row and p.side == side for c in p.lines]


def test_empty_spec_keeps_default_fields():
    assert make_panels("") == make_panels(" \n# 全部注释\n") == DEFAULT_PANELS
    assert input_fields(DEFAULT_PANELS, "future") == ["general_GHI_predict", "general_TEMP_predict"]


def test_spec_picks_fields_rows_and_comments():
    panels = make_panels(SPEC)
    assert row_names(panels) == ["GHI", "风速", "Power"]
    assert names(panels, "GHI", "hist") == ["general_GHI", GDFS, EC, SG, f"{EC}_p13"]
    assert names(panels, "GHI", "future") == [f"{n}_predict" for n in names(panels, "GHI", "hist")]
    assert names(panels, "Power", "hist") == ["observe_power_repaired", "final_power", "observe_power"]


def test_one_line_chinese_punctuation_duplicates_and_predict_suffix():
    assert parse_plot_fields("GHI＝a，b_predict；GHI=a,c; power = observe_power") == {
        "GHI": ("a", "b", "c"), "Power": ("observe_power",)}


@pytest.mark.parametrize("bad", ["general_GHI", "GHI =", "= a", "GHI = a b"])
def test_bad_spec_is_explained(bad):
    with pytest.raises(ValueError, match="字段"):
        make_panels(bad)


def test_colors_unique_in_a_chart_and_same_on_both_sides():
    panels = make_panels("GHI = " + ",".join(f"f{i}" for i in range(25)))
    hist, future = ([c.color for c in p.lines] for p in panels if p.row == "GHI")
    assert hist == future and len(set(hist)) == 25
    assert len({line_color(i) for i in range(40)}) == 40


def test_missing_warning_is_per_side_and_skips_default_power(capsys):
    panels = make_panels("GHI = general_GHI, only_hist")
    assert warn_missing(panels, ["general_GHI", "only_hist"], ["general_GHI_predict"], []) == ["only_hist_predict"]
    assert "only_hist_predict" in capsys.readouterr().out
    assert warn_missing(make_panels("GHI = a; Power = b"), ["a"], ["a_predict"], []) == ["b"]


def write_inputs(base, mode, issues, horizon):
    for S in issues:
        row = dict(station="plant_1", timestamp_win=S, cap_power_on_val=100., observe_power=[10.] * 8,
                   GHI_SOLARGIS=[400.] * 8, GHI_SOLARGIS_predict=[40.] * horizon,
                   WS_SOLARGIS=[3.] * 8, WS_SOLARGIS_predict=[5.] * horizon)
        for p in (7, 8, 9, 12, 13, 14, 17, 18, 19):
            row.update({f"{GDFS}_p{p}": [100.] * 8, f"{GDFS}_p{p}_predict": [10.] * horizon,
                        f"{EC}_p{p}": [200. + p] * 8, f"{EC}_p{p}_predict": [20. + p] * horizon})
        d = base / mode
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_parquet(d / f"{S:%Y%m%d%H%M}_x.parquet")
    return base / mode


def run(script, *args):
    r = subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, text=True, capture_output=True)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    base, out = tmp_path_factory.mktemp("fields"), tmp_path_factory.mktemp("fields-out")
    D = pd.Timestamp("2026-11-13")
    short = write_inputs(base, "short", [D + pd.Timedelta(hours=10)], 480)
    ultra = write_inputs(base, "ultra", pd.date_range(D + pd.Timedelta("2h15min"), periods=3, freq="15min"), 16)
    spec = SPEC + "GHI = typo_GHI"
    logs = [run("station_analysis_short.py", "--input", short, "--date", "2026-11-13", "--windows", "D+1",
                "--plot-fields", spec, "--out-dir", out / "short", "--no-fleet"),
            run("station_analysis_ultra_short.py", "--input-dir", ultra, "--date", "2026-11-13",
                "--plot-fields", spec, "--out-dir", out / "ultra")]
    assert [c for c, _ in logs] == [0, 0], logs
    return out, [t for _, t in logs]


@pytest.mark.parametrize("path", ["short/20261113/D+1", "ultra/20261113"])
def test_selected_fields_reach_report_json_with_right_values(outputs, path):
    out, logs = outputs
    s = json.loads((out / path / "report.json").read_text())["series"]["plant_1"]
    assert list(s["hist"]) == list(s["future"]) == ["GHI", "风速", "Power"]
    last = lambda side, row: {l["name"]: next((v for _, v in reversed(l["data"]) if v is not None), None) for l in s[side][row]}
    assert last("hist", "GHI") == {"general_GHI": 213., GDFS: 100., EC: 213., SG: 400., f"{EC}_p13": 213., "typo_GHI": None}
    assert last("future", "GHI") == {"general_GHI_predict": 33., f"{GDFS}_predict": 10., f"{EC}_predict": 33.,
                                     f"{SG}_predict": 40., f"{EC}_p13_predict": 33., "typo_GHI_predict": None}
    assert last("future", "风速") == {"WS_SOLARGIS_predict": 5.}
    assert list((out / path).rglob("station_*.png"))
    for log in logs:
        assert "图上会是空的：typo_GHI, typo_GHI_predict\n" in log and EC in log.split("可选字段")[1]


def test_bad_spec_stops_before_any_work(tmp_path):
    code, log = run("station_analysis_short.py", "--input", tmp_path, "--plot-fields", "general_GHI")
    assert code == 2 and "图名 = 字段1, 字段2" in log


def test_start_daily_value_is_valid_and_daily_run_passes_it():
    value = re.search(r"export PLOT_FIELDS='(.*?)'", (ROOT / "start_daily.sh").read_text(), re.S).group(1)
    rows = parse_plot_fields(value)
    assert rows["GHI"] == ("general_GHI", GDFS, EC, SG) and list(rows) == ["GHI", "TEMP", "Power"]
    assert (ROOT / "run_daily.sh").read_text().count('--plot-fields "$PLOT_FIELDS"') == 2


def test_page_draws_every_row_and_line_with_unique_colors(outputs):
    exe = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not exe:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser checks")
    from playwright.sync_api import sync_playwright
    from pvcore.html_report import build_report
    page_file = build_report(outputs[0], "2026-11-13", today="2026-11-20", template="classic")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe, headless=True)
        page, errors = browser.new_page(offline=True), []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_file.as_uri() + "#station")
        lines = lambda i: page.evaluate("id => Object.fromEntries(echarts.getInstanceByDom(document.getElementById(id)).getOption().series.filter(s => s.name !== '_marks').map(s => [s.name, s.lineStyle.color]))", i)
        for mode in ("short", "ultra"):
            page.locator("#mode").select_option(mode)
            assert page.locator(".rowhead h3").all_inner_texts()[:3] == ["GHI", "风速", "Power"]
            hist, future = lines("h-GHI"), lines("f-GHI")
            assert len(hist) == len(future) == 6 and len(set(hist.values())) == 6
            assert list(hist.values()) == list(future.values())
            assert list(lines("f-风速")) == ["WS_SOLARGIS_predict"]
        # 图例关掉第一条线：这条线隐藏，D+1 / D+4 高亮还在。
        page.locator("#mode").select_option("short")
        state = page.evaluate("""() => {
            const c = echarts.getInstanceByDom(document.getElementById('f-GHI'));
            c.dispatchAction({type: 'legendToggleSelect', name: 'general_GHI_predict'});
            const o = c.getOption(), shown = o.series.filter(s => o.legend[0].selected[s.name] !== false);
            return {legend: o.legend[0].data, shown: shown.map(s => s.name),
                    bands: shown.flatMap(s => s.markArea?.data || []).map(a => a[0].name)};
        }""")
        assert "general_GHI_predict" not in state["shown"] and len(state["shown"]) == 6
        assert "_marks" not in state["legend"] and state["bands"] == ["D+1", "D+4"]
        assert not errors
        browser.close()


def _distance(a, b):
    """OKLab 距离 ×100：人眼看到的颜色差。"""
    def lab(h):
        r, g, b_ = (((v / 12.92) if v <= .04045 else ((v + .055) / 1.055) ** 2.4)
                    for v in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)))
        l, m, s = (x ** (1 / 3) for x in (.4122214708 * r + .5363325363 * g + .0514459929 * b_,
                                          .2119034982 * r + .6806995451 * g + .1073969566 * b_,
                                          .0883024619 * r + .2817188376 * g + .6299787005 * b_))
        return (.2104542553 * l + .793617785 * m - .0040720468 * s, 1.9779984951 * l - 2.428592205 * m + .4505937099 * s,
                .0259040371 * l + .7827717662 * m - .808675766 * s)
    return 100 * sum((x - y) ** 2 for x, y in zip(lab(a), lab(b))) ** .5


def test_page_palette_is_distinguishable_in_both_themes():
    html = (ROOT / "pvcore/assets/report.html").read_text()
    themes = [dict(re.findall(r"--(truth|metric|p\d): (#[0-9a-f]{6})", block)) for block in html.split("--bg:")[1:4]]
    assert themes[1] == themes[2]                                  # 跟随系统的暗色与手动暗色一致
    for theme in themes:
        colors = list(theme.values())
        assert len(colors) == 10
        assert min(_distance(a, b) for i, a in enumerate(colors) for b in colors[:i]) > 10


def test_page_survives_odd_row_names(tmp_path, outputs):
    exe = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not exe:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser checks")
    from playwright.sync_api import sync_playwright
    from pvcore.html_report import build_report
    data = json.loads((outputs[0] / "short/20261113/D+1/report.json").read_text())
    odd = ["constructor", "a b\"c'<i>x</i>", "x.y#z"]
    for side in ("hist", "future"):
        panels = data["series"]["plant_1"][side]
        panels.update({name: panels["风速"] for name in odd})
    target = tmp_path / "short/20261113/D+1/report.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(data))
    page_file = build_report(tmp_path, "2026-11-13", today="2026-11-20", template="classic")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe, headless=True)
        page, errors = browser.new_page(offline=True), []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_file.as_uri() + "#station")
        assert page.locator(".rowhead h3").all_inner_texts()[:6] == ["GHI", "风速", *odd, "Power"]
        assert "undefined" not in page.locator("#st-rows").inner_text()
        assert not errors
        browser.close()
