"""新版网页模板（report_v2）：缺省模板、不带 ECharts；单站页回测对比（online / backtest baseline / backtest <组>）可开关。"""
import json
import os
import re

import pytest


def _payload(path):
    html = path.read_text(encoding="utf-8")
    return html, json.loads(re.search(r'<script id="pv-data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_v2_is_default_and_self_contained(tmp_path):
    from demo.generate_mock_report import generate
    from pvcore.html_report import DEFAULT_TEMPLATE, build_report
    assert DEFAULT_TEMPLATE == "v2"
    html, data = _payload(generate(tmp_path))
    assert "echarts" not in html.lower() and "<!-- REPORT_DATA -->" not in html
    assert "样稿演示" not in html and data["date"] == "2026-11-07"
    with pytest.raises(ValueError, match="模板"):
        build_report(tmp_path, "2026-11-07", today="2026-11-13", template="nope")


def test_backtest_demo_payload_has_online_baseline_and_group_lines(tmp_path):
    from demo.generate_backtest_demo import GROUPS, generate
    _, data = _payload(generate(tmp_path, history_days=2))
    short = next(r for r in data["reports"] if r["mode"] == "short" and r["win"] == 1)
    st = next(iter(short["series"].values()))
    ghi = st["future"]["GHI"]
    general = [(l.get("variant"), l.get("group")) for l in ghi if l["name"] == "general_GHI_predict"]
    assert general == [("online", None)] + [("backtest", g.id) for g in GROUPS]
    groups = {l.get("group") for l in st["future"]["Power"] if l.get("variant") == "backtest"}
    assert groups == {g.id for g in GROUPS}
    row = short["rows"][0]
    assert all("backtest" not in m for m in row["models"])            # 回测线不打分


def test_v2_backtest_controls_in_browser(tmp_path):
    executable = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not executable:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser validation")
    from playwright.sync_api import sync_playwright
    from demo.generate_backtest_demo import generate
    from demo.generate_mock_report import generate as plain
    page_bt, page_plain = generate(tmp_path / "bt", history_days=2), plain(tmp_path / "plain")
    keys = "bs=>bs.map(b=>(b.getAttribute('aria-pressed')==='false'?'-':'+')+b.textContent)"
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(offline=True, viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for view in ["day", "models", "trend", "data"]:
            page.goto(page_bt.as_uri() + "#" + view)
            page.wait_for_timeout(100)
        page.goto(page_bt.as_uri() + "#station")
        page.wait_for_selector("#sbt .btbar")
        power = page.eval_on_selector_all("#s0 .key button[data-i]", keys)
        assert "+M1_B（打分） · online" in power and "+M1_B · backtest baseline" in power
        assert "+M1_B · backtest EC+GDFS（换预测）" in power
        assert not any("Baseline · backtest" in k for k in power)    # 缺省只开打分模型与集成列
        ghi = page.eval_on_selector_all("#w0 .key button[data-i]", keys)
        assert ghi[:3] == ["+综合 · online", "+综合 · backtest baseline", "+综合 · backtest SolarGIS（换预测）"]
        assert "-SolarGIS · backtest" in ghi and "+SolarGIS" in ghi   # 单个来源的回测线缺省关掉
        page.click('#sbt [data-g="ec_nuoya+gdfs_nuoya@future"]')
        page.click('#sbt [data-m="BaselineModel"]')
        power = page.eval_on_selector_all("#s0 .key button[data-i]", keys)
        assert not any("EC+GDFS" in k for k in power) and "+Baseline · backtest baseline" in power
        assert not any("EC+GDFS" in k for k in page.eval_on_selector_all("#w0 .key button[data-i]", keys))
        page.click("#nx")                                             # 换站：开关保留
        assert page.eval_on_selector_all("#sbt button[aria-pressed=false]", "bs=>bs.map(b=>b.dataset.g||b.dataset.m)") \
            == ["ec_nuoya+gdfs_nuoya@future", "TransformersAdaptedTimesFM3Model"]
        page.goto(page_plain.as_uri() + "#station")                   # 没有回测：没有对比栏，图例不带 online
        page.wait_for_selector("#s0 .key")
        assert page.query_selector("#sbt .btbar") is None
        assert not any("online" in k for k in page.eval_on_selector_all("#s0 .key button[data-i]", keys))
        assert errors == []
        browser.close()
