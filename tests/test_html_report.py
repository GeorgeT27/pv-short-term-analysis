import json
from html.parser import HTMLParser
from pathlib import Path

import pytest


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external = []
        self.data = []
        self.in_data = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("script", "link", "img", "iframe") and (a.get("src") or a.get("href")):
            self.external.append(a)
        if tag == "script" and a.get("id") == "pv-data":
            self.in_data = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, s):
        if self.in_data:
            self.data.append(s)


def save(root, date="20261108", mode="short", win=1):
    from datetime import datetime, timezone
    p = root / mode / date
    if mode == "short":
        p /= f"D+{win}"
    p.mkdir(parents=True, exist_ok=True)
    d = {"schema": 1, "mode": mode, "D": int(datetime.strptime(date, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()*1000),
         "win": win, "rows": [], "series": {}}
    (p / "report.json").write_text(json.dumps(d), encoding="utf-8")
    return p / "report.json"


def test_html_embeds_library_and_escapes_json(tmp_path):
    from pvcore.html_report import build_report
    p = save(tmp_path)
    d = json.loads(p.read_text())
    d["errors"] = ['站</script><script>window.bad=1</script>&\u2028']
    p.write_text(json.dumps(d))
    result = build_report(tmp_path, "2026-11-08", today="2026-11-11", template="classic")
    assert result.name == "广西光伏预测_起报20261108.html"
    text = result.read_text()
    parser = Assets()
    parser.feed(text)
    assert not parser.external
    data = json.loads(''.join(parser.data))
    assert data["reports"][0]["errors"] == d["errors"]
    assert '<script>window.bad=1</script>' not in text
    assert 'ECHARTS_INLINE' not in text and 'REPORT_MODEL' not in text
    assert result.stat().st_size > 1_000_000


def payload_of(page):
    parser = Assets()
    parser.feed(page.read_text())
    return json.loads(''.join(parser.data))


def test_page_contains_only_the_requested_issue_day(tmp_path):
    """网页只收一个起报日；别的日子只留准确率给趋势用，不带曲线。"""
    from pvcore.html_report import build_report
    for day in ("20261107", "20261108", "20261109"):
        save(tmp_path, day)
        save(tmp_path, day, mode="ultra")
    data = payload_of(build_report(tmp_path, "2026-11-08", today="2026-11-20"))
    nov8 = 1794096000000
    assert data["date"] == "2026-11-08"
    assert {(r["mode"], r["win"], r["D"]) for r in data["reports"]} == {("short", 1, nov8), ("ultra", 1, nov8)}
    assert all(f"|{nov8}|" in k for k in data["analytics"])
    assert {h["D"] for h in data["history"]} == {nov8 - 86400000, nov8}      # 之后的起报日不进趋势
    assert all(set(h) == {"mode", "D", "win", "rows"} for h in data["history"])


def test_issue_day_without_any_result_is_an_error(tmp_path):
    from pvcore.html_report import build_report
    save(tmp_path, "20261107")
    with pytest.raises(ValueError, match="2026-11-08"):
        build_report(tmp_path, "2026-11-08", today="2026-11-20")


def test_command_requires_a_date(tmp_path):
    import subprocess, sys
    root = Path(__file__).resolve().parent.parent
    save(tmp_path, "20261108")
    run = lambda *a: subprocess.run([sys.executable, "generate_report.py", "--out-dir", str(tmp_path), *a],
                                    cwd=root, capture_output=True, text=True)
    assert run().returncode == 2
    assert run("--date", "2026/11/08").returncode == 2
    ok = run("--date", "2026-11-08")
    assert ok.returncode == 0, ok.stderr
    assert "短期 D+1：有" in ok.stdout and "中期 D+4：缺失" in ok.stdout and "超短期：缺失" in ok.stdout
    assert (tmp_path / "广西光伏预测_起报20261108.html").is_file()


@pytest.mark.parametrize("today,expected", [
    ("2026-11-14", {"ultra"}),                  # D+1 的目标日就是今天，还没过完
    ("2026-11-15", {"ultra", "D+1"}),           # 13 号起报的 D+4 是 17 号，肯定没有
    ("2026-11-17", {"ultra", "D+1"}),
    ("2026-11-18", {"ultra", "D+1", "D+4"}),
])
def test_snapshot_is_hidden_until_its_target_day_is_over(tmp_path, today, expected):
    """目录里残留的提前生成的快照，不能让页面在 D+4 还没到时显示有数据。"""
    from pvcore.html_report import collect_reports
    save(tmp_path, "20261113", win=1)
    save(tmp_path, "20261113", win=4)
    save(tmp_path, "20261113", mode="ultra")
    got = {"ultra" if r["mode"] == "ultra" else f"D+{r['win']}" for r in collect_reports(tmp_path, "2026-11-13", today)}
    assert got == expected


def test_old_snapshots_do_not_show_removed_ghi_real_lines(tmp_path):
    from pvcore.html_report import _station_series
    lines = [{"name": n, "role": "line", "data": [[0, 1.0]]} for n in ("general_GHI", "GHI_real", "GHI_real_future")]
    got = _station_series({"hist": {"GHI": lines}, "future": {"GHI": lines}})
    for side in ("hist", "future"):
        assert [l["name"] for l in got[side]["GHI"]] == ["general_GHI"]


def test_history_is_limited_to_fourteen_issue_days(tmp_path):
    from pvcore.html_report import build_report
    for day in range(1, 19):
        save(tmp_path, f"202611{day:02d}")
    data = payload_of(build_report(tmp_path, "2026-11-16", today="2026-11-30"))
    assert len(data["history"]) == 14


def test_empty_input_does_not_overwrite_existing_html(tmp_path):
    from pvcore.html_report import build_report
    p = tmp_path / "广西光伏预测_起报20261108.html"
    p.write_text("existing")
    with pytest.raises(ValueError, match="没有可用结果"):
        build_report(tmp_path, "2026-11-08")
    assert p.read_text() == "existing"


def test_corrupt_library_fails_instead_of_emitting_broken_page(tmp_path, monkeypatch):
    from pvcore import html_report
    save(tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "echarts-5.5.0.min.js").write_text("truncated")
    monkeypatch.setattr(html_report, "ASSETS", assets)
    with pytest.raises(ValueError, match="SHA256"):
        html_report.build_report(tmp_path, "2026-11-08", today="2026-11-11", template="classic")


def test_corrupt_snapshot_does_not_block_valid_reports(tmp_path):
    from pvcore.html_report import build_report
    save(tmp_path, "20261108")
    bad = save(tmp_path, "20261108", mode="ultra")
    bad.write_text("{broken")
    data = payload_of(build_report(tmp_path, "2026-11-08", today="2026-11-11"))
    assert len(data["reports"]) == 1
    assert "ultra/20261108" in data["notes"][0]


def test_one_bad_station_does_not_drop_other_stations(tmp_path):
    from pvcore.html_report import collect_reports
    from pvcore.report_data import station_record
    from test_report_data import fixture_data
    D, panels, rows, a = fixture_data()
    row, series = station_record('short', D, 1, 'plant_test', panels, rows, 'M', a)
    p = save(tmp_path)
    d = json.loads(p.read_text())
    d['rows'] = [None, row]
    d['series'] = {'plant_test': series}
    p.write_text(json.dumps(d))
    warnings = []
    reports = collect_reports(tmp_path, '2026-11-08', '2026-11-11', warnings=warnings)
    assert len(reports) == 1
    assert [r['st']['id'] for r in reports[0]['rows']] == ['plant_test']
    assert len(reports[0]['errors']) == 1 and not warnings      # 站点级问题只记在该快照里，页面不会重复显示


@pytest.mark.parametrize('damage', ['model', 'series', 'coverage'])
def test_nested_missing_data_cannot_emit_a_broken_page(tmp_path, damage):
    from pvcore.html_report import collect_reports
    from pvcore.report_data import station_record
    from test_report_data import fixture_data
    D, panels, rows, a = fixture_data()
    row, series = station_record('short', D, 1, 'plant_test', panels, rows, 'M', a)
    p = save(tmp_path)
    d = json.loads(p.read_text())
    d.update(rows=[row], series={'plant_test': series})
    if damage == 'model':
        row['by']['M'] = None
    elif damage == 'series':
        series['future']['Power'] = None
    else:
        d['coverage'] = {'issues': [], 'rows': None}
    p.write_text(json.dumps(d))
    reports = collect_reports(tmp_path, '2026-11-08', '2026-11-11')
    assert len(reports) == 1
    r = reports[0]
    if damage == 'model':
        assert not r['rows'] or all(isinstance(x['by'].get(m), dict) for x in r['rows'] for m in x['models'])
    elif damage == 'series':
        assert isinstance(r['series'].get('plant_test', {}).get('future', {}).get('Power', []), list)
    else:
        assert isinstance(r['coverage']['rows'], list)
