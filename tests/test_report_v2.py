"""新版网页模板（report_v2）：缺省模板、不带 ECharts；单站页回测对比（online / backtest baseline / backtest <组>）可开关。"""
import json
import os
import re

import pytest


def _payload(path):
    html = path.read_text(encoding="utf-8")
    return html, json.loads(re.search(r'<script id="pv-data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_v2_is_default_and_self_contained(mock_root):
    from demo.generate_mock_report import build_page
    from pvcore.html_report import DEFAULT_TEMPLATE, build_report
    assert DEFAULT_TEMPLATE == "v2"
    html, data = _payload(build_page(mock_root))
    assert "echarts" not in html.lower() and "<!-- REPORT_DATA -->" not in html
    assert "样稿演示" not in html and data["date"] == "2026-11-07"
    with pytest.raises(ValueError, match="模板"):
        build_report(mock_root, "2026-11-07", today="2026-11-13", template="nope")


def test_backtest_demo_payload_has_online_baseline_and_group_lines(backtest_page):
    from demo.generate_backtest_demo import GROUPS
    _, data = _payload(backtest_page)
    short = next(r for r in data["reports"] if r["mode"] == "short" and r["win"] == 1)
    st = next(iter(short["series"].values()))
    ghi = st["future"]["GHI"]
    general = [(l.get("variant"), l.get("group")) for l in ghi if l["name"] == "general_GHI_predict"]
    assert general == [("online", None)] + [("backtest", g.id) for g in GROUPS]
    groups = {l.get("group") for l in st["future"]["Power"] if l.get("variant") == "backtest"}
    assert groups == {g.id for g in GROUPS}
    row = short["rows"][0]
    assert all("backtest" not in m for m in row["models"])            # 回测线不打分


def test_v2_backtest_controls_in_browser(mock_root, backtest_page):
    executable = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not executable:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser validation")
    from playwright.sync_api import sync_playwright
    from demo.generate_mock_report import build_page
    page_bt, page_plain = backtest_page, build_page(mock_root)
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


def test_hourly_loss_share():
    from pvcore.html_report import _hourly_loss
    grid = [h * 3600000 for h in range(24)]
    row = {"metric": "M", "grid": grid, "by": {"M": {"loss": [None] * 10 + [1.0, 3.0] + [0.0] * 12}}}
    share = _hourly_loss(row)
    assert share[10] == 0.25 and share[11] == 0.75 and sum(share) == 1
    row["by"]["M"]["loss"] = [0.0] * 24
    assert _hourly_loss(row) == [0.0] * 24                             # 全天没有失分
    row["by"]["M"]["loss"] = [None] * 24
    assert _hourly_loss(row) is None and _hourly_loss({**row, "metric": None}) is None   # 没有逐点失分


def test_v2_loss_hours_and_better_model_hint_in_browser(mock_root):
    """失分时段、“换个模型更准”都要真的显示出来；有误差的站不能写成“全天没有失分”。"""
    executable = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not executable:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser validation")
    from playwright.sync_api import sync_playwright
    from demo.generate_mock_report import build_page
    page_path = build_page(mock_root)
    _, data = _payload(page_path)
    rows = [r for rep in data["reports"] for r in rep["rows"]]
    assert all("loss" not in s and "leadLoss" not in s for r in rows for s in r["by"].values())
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(offline=True, viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(page_path.as_uri() + "#day")
        page.wait_for_selector("#c1 svg")
        assert "失分最多的是" in page.inner_text(".lead")
        tiles = page.eval_on_selector_all(".tile", "els => els.map(e => e.textContent)")
        assert any("时失分最多" in x for x in tiles) and not any("全天没有失分" in x for x in tiles)
        hints = []
        page.goto(page_path.as_uri() + "#station")
        for i in range(page.eval_on_selector("#ss", "s => s.options.length")):
            page.select_option("#ss", index=i)
            hints.append(page.inner_text(".lead"))
        assert any("更准，" in h for h in hints)
        assert errors == []
        browser.close()
