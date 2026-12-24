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


def test_v2_drops_input_backtest_lines_but_classic_keeps_them():
    from pvcore.html_report import _drop_input_backtest
    general = {"name": "general_GHI", "variant": "backtest", "group": "g"}
    source, online = {"name": "ec_nuoya_GHI_p1", "variant": "backtest"}, {"name": "ec_nuoya_GHI_p1", "variant": "online"}
    power = {"name": "observe_power_repaired", "variant": "backtest"}
    report = {"series": {"s": {"hist": {"GHI": [online, source, general], "Power": [power]}, "future": {}}}}
    _drop_input_backtest(report)
    assert report["series"]["s"]["hist"] == {"GHI": [online, general], "Power": [power]}


def test_classic_payload_keeps_input_backtest_lines(backtest_page):
    from pvcore.html_report import build_report
    def count(path):
        _, data = _payload(path)
        return sum(x.get("variant") == "backtest" and not x.get("group") for r in data["reports"]
                   for s in r["series"].values() for x in s["future"]["GHI"])
    v2 = backtest_page.read_bytes()
    try:
        classic = build_report(backtest_page.parent, "2026-11-07", today="2026-11-13", template="classic")
        assert count(classic) > 0
    finally:
        backtest_page.write_bytes(v2)
    assert count(backtest_page) == 0


def _edit_payload(path, name, edit):
    """改一份网页里的数据另存，用来看缺数据、重推不一致时的页面。"""
    html, data = _payload(path)
    for r in data["reports"]:
        for s in r["series"].values():
            edit(s)
    out = path.with_name(name)
    text = json.dumps(data).replace("<", "\\u003c")
    out.write_text(re.sub(r'(<script id="pv-data" type="application/json">).*?(</script>)',
                          lambda m: m[1] + text + m[2], html, flags=re.S), encoding="utf-8")
    return out


@pytest.fixture
def browser_page():
    executable = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not executable:
        pytest.skip("Set PV_BROWSER_EXECUTABLE for browser validation")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(offline=True, viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        yield page
        browser.close()
        assert errors == []


def _names(page, selector):
    return page.eval_on_selector_all(selector, "els => els.map(e => e.textContent)")


def test_v2_realtime_page_has_no_backtest_lines(mock_root, backtest_page, browser_page):
    from demo.generate_mock_report import build_page
    page = browser_page
    for view in ["day", "models", "trend", "data"]:
        page.goto(backtest_page.as_uri() + "#" + view)
        page.wait_for_timeout(100)
    page.goto(backtest_page.as_uri() + "#station")
    page.click('#rg [data-k="all"]')
    power, ghi = _names(page, "#s0 .key button[data-i]"), _names(page, "#w0 .key button[data-i]")
    assert "M1_B（打分）" in power and "Baseline" in power
    assert ghi[:2] == ["实测", "综合"] and len(ghi) == len(set(ghi)) == 8
    assert not any(w in k for k in power + ghi for w in ("backtest", "online"))
    page.click("#w0 .core")                                        # 只看综合和实测 -> 全部显示
    assert page.locator('#w0 [data-i][aria-pressed="true"]').count() == 2
    page.click("#w0 .all:not(.core)")
    assert page.locator('#w0 [data-i][aria-pressed="true"]').count() == 8
    assert "实测" not in _names(page, "#w1 .key button[data-i]")
    left = """() => [document.querySelector('#w0 .plot path[stroke="var(--truth)"]').getBBox().x,
        document.querySelector('#w0 .plot path[stroke="var(--ink)"]').getBBox().x]"""
    real, general = page.evaluate(left)                            # 加上历史：实测和综合都从最左边开始
    assert real == pytest.approx(general, abs=2) and real < 60
    page.select_option("#ss", next(v for v in page.eval_on_selector_all("#ss option", "o => o.map(x => x.value)") if "province" in v))
    assert "各站实测 GHI 的平均" in page.inner_text("#main")
    page.goto(build_page(mock_root).as_uri() + "#station/cf")       # 没有回测：反事实页说明原因
    assert "没有反事实结果" in page.inner_text("#cf")


def test_v2_counterfactual_page_dedupes_weather_and_toggles(backtest_page, browser_page):
    page = browser_page
    page.goto(backtest_page.as_uri() + "#station")
    page.click('.modes [data-m="cf"]')
    assert page.url.endswith("#station/cf")
    rows = page.eval_on_selector_all(".cft [data-r]", "els => els.map(e => e.dataset.r)")
    assert rows == ["~", "solargis_nuoya@future", "solargis_nuoya@both", "ec_nuoya+gdfs_nuoya@future",
                    "solar_southern+solar_southern_v2@both"]          # baseline 与线上一致，不列
    assert _names(page, "#k0 span") == ["实际", "线上原预测", "SolarGIS（只换预测）", "SolarGIS（历史和预测）",
                                        "EC + GDFS（只换预测）", "AI 气象 + AI 气象 v2（历史和预测）"]
    weather = ["实测", "线上", "SolarGIS2 个方案共用", "EC + GDFS", "AI 气象 + AI 气象 v2"]
    assert _names(page, "#kw0 span") == weather                       # 四个方案，三种不同的气象
    page.click('[data-p="solargis_nuoya@future"]')
    assert "SolarGIS2 个方案共用" in _names(page, "#kw0 span")        # 还有一个方案在用，线保留
    page.click('[data-p="solargis_nuoya@both"]')
    assert not any("SolarGIS" in k for k in _names(page, "#kw0 span") + _names(page, "#k0 span"))
    page.click("#nx")                                                 # 换站：开关保留
    assert page.locator('.pick[aria-pressed="false"]').count() == 2
    page.click('[data-q="all"]')
    assert page.locator('.pick[aria-pressed="false"]').count() == 0
    page.click('[data-q="ref"]')
    assert _names(page, "#k0 span") == ["实际", "线上原预测"]
    page.select_option("#cm", "BaselineModel")
    assert page.input_value("#cm") == "BaselineModel"


def test_v2_counterfactual_lists_baseline_when_it_differs(backtest_page, browser_page):
    def power(s):
        for line in s["future"]["Power"]:
            if line.get("group") == "baseline":
                line["data"] = [[t, v and v * 1.05] for t, v in line["data"]]

    def weather(s):                                                   # 线上后来刷新过轨迹：功率一致，气象不同
        for line in s["hist"]["GHI"]:
            if line["name"] == "general_GHI" and line.get("variant") == "online":
                line["data"] = [[t, v and v * 1.05] for t, v in line["data"]]

    page = browser_page
    for name, edit in (("bt_power.html", power), ("bt_weather.html", weather)):
        page.goto(_edit_payload(backtest_page, name, edit).as_uri() + "#station/cf")
        assert page.locator('.cft [data-r="baseline"]').count() == 1
        assert "不一致" in page.inner_text(".lead")
        assert "比原规则重推" in page.inner_text(".cft thead")
    changed = page.inner_text('.cft [data-r="ec_nuoya+gdfs_nuoya@future"] td:nth-child(3)')
    assert changed == "GHI、TEMP"


def test_v2_counterfactual_with_partial_data(backtest_page, browser_page):
    page, metric = browser_page, "TransformersAdaptedM1Model_B"
    solargis = "solargis_nuoya@future"

    def no_weather(s):
        for side in ("hist", "future"):
            for k in ("GHI", "TEMP"):
                s[side][k] = [x for x in s[side][k] if x.get("group") != solargis]

    def no_online(s):
        s["future"]["Power"] = [x for x in s["future"]["Power"] if x["name"] != metric or x.get("group")]

    def extra_panel(s):
        s["future"]["WIND"] = [{"name": "wind_speed", "role": "pred", "data": s["future"]["GHI"][0]["data"]}]

    def one_point_missing(s):
        for x in s["future"]["Power"]:
            if x.get("group") not in (None, "baseline"):
                noon = max(range(len(x["data"])), key=lambda i: x["data"][i][1] or 0)
                x["data"][noon][1] = None

    def one_group_failed(s):
        s["future"]["Power"] = [x for x in s["future"]["Power"] if x.get("group") != solargis]

    def no_truth(s):
        s["future"]["Power"] = [x for x in s["future"]["Power"] if x["role"] != "truth"]

    def show(edit):
        page.goto(_edit_payload(backtest_page, f"bt_{edit.__name__}.html", edit).as_uri() + "#station/cf")
        return page.inner_text(".lead")

    lead = show(no_weather)
    assert "缺气象数据" in lead
    assert page.inner_text(f'.cft [data-r="{solargis}"] td:nth-child(3)') == "GHI（缺数据）、TEMP（缺数据）"
    lead = show(no_online)
    assert "线上没有这个模型的预测" in lead and "还没有实际功率" not in lead and "不一致" not in lead
    show(extra_panel)
    assert _names(page, ".cfp h3") == ["功率", "辐照度 GHI", "温度 TEMP"]
    lead = show(one_point_missing)
    assert "最接近实际" in lead and page.locator(".cft .tag").count() == 1
    lead = show(one_group_failed)
    assert "SolarGIS（只换预测） 没有这个模型的预测" in lead and "3 个方案" in page.inner_text(".modes")
    assert page.locator(f'.cft [data-r="{solargis}"]').count() == 0
    assert "还没有实际功率" in show(no_truth)


@pytest.mark.parametrize("width", [1440, 390])
def test_v2_tooltip_keeps_long_names_and_values_inside(backtest_page, browser_page, width):
    def rename(s):
        for lines in s["future"].values():
            for line in lines:
                if line.get("group"):
                    line["group"] = line["group"].replace("solar_southern+solar_southern_v2", "+".join(
                        ["solar_southern", "solar_southern_v2", "solar_southern_v1_2", "solargis_nuoya", "ec_nuoya", "gdfs_nuoya"]))

    page = browser_page
    page.set_viewport_size({"width": width, "height": 1000})
    page.goto(_edit_payload(backtest_page, f"bt_long{width}.html", rename).as_uri() + "#station/cf")
    page.locator("#p0 svg").scroll_into_view_if_needed()
    for x in (.2, .5, .95):
        box = page.locator("#p0 svg").bounding_box()
        page.mouse.move(box["x"] + box["width"] * x, box["y"] + 150)
        inside = page.evaluate("""() => { const t = document.querySelector('#tip'), r = t.getBoundingClientRect();
            const v = [...t.querySelectorAll('b')].map(e => e.getBoundingClientRect());
            return !t.hidden && v.length > 5 && r.left >= 0 && r.right <= innerWidth
                && v.every(q => q.left >= r.left && q.right <= r.right && q.bottom <= r.bottom && q.height < 30); }""")
        assert inside
    size = page.evaluate("document.querySelector('#tip').offsetWidth")   # 先在右边缘显示过短提示，也不能把下一个压窄
    page.evaluate("""() => { const d = document.createElement('i'); d.id = 'edge'; d.dataset.tip = '短';
        d.style.cssText = 'position:fixed;right:0;top:300px;width:8px;height:8px;z-index:99'; document.body.append(d); }""")
    page.hover("#edge")
    page.mouse.move(box["x"] + box["width"] * .95, box["y"] + 150)
    assert page.evaluate("document.querySelector('#tip').offsetWidth") == size
    page.goto(backtest_page.as_uri() + "#trend")                       # 趋势图的提示框也走同一套
    page.hover("#t0 .plot svg")
    assert page.locator("#tip .tg b").count() == 3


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
