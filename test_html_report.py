import hashlib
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


def save(root, date="20261108", mode="short"):
    from datetime import datetime, timezone
    p = root / mode / date
    if mode == "short":
        p /= "D+1"
    p.mkdir(parents=True, exist_ok=True)
    d = {"schema": 1, "mode": mode, "D": int(datetime.strptime(date, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()*1000),
         "win": 1, "rows": [], "series": {}}
    (p / "report.json").write_text(json.dumps(d), encoding="utf-8")
    return p / "report.json"


def test_html_embeds_library_and_escapes_json(tmp_path):
    from pvcore.html_report import build_report
    p = save(tmp_path)
    d = json.loads(p.read_text())
    d["errors"] = ['站</script><script>window.bad=1</script>&\u2028']
    p.write_text(json.dumps(d))
    result = build_report(tmp_path, "2026-11-11")
    assert result.name == "广西光伏预测日报_20261111.html"
    text = result.read_text()
    parser = Assets(); parser.feed(text)
    assert not parser.external
    data = json.loads(''.join(parser.data))
    assert data["reports"][0]["errors"] == d["errors"]
    assert '<script>window.bad=1</script>' not in text
    assert 'ECHARTS_INLINE' not in text and 'REPORT_MODEL' not in text
    assert result.stat().st_size > 1_000_000


def test_excludes_failed_task_snapshots_and_future_dates(tmp_path):
    from pvcore.html_report import collect_reports
    save(tmp_path, "20261108"); save(tmp_path, "20261109"); save(tmp_path, "20261112")
    reports = collect_reports(tmp_path, "2026-11-11", exclude=["short/20261108"])
    assert len(reports) == 1 and reports[0]["D"] == 1794182400000


def test_retains_fourteen_analysis_dates_for_medium_seven_day_history(tmp_path):
    from pvcore.html_report import collect_reports
    for day in range(1, 17):
        save(tmp_path, f"202611{day:02d}")
    assert len(collect_reports(tmp_path, "2026-11-16")) == 14


def test_empty_input_does_not_overwrite_existing_html(tmp_path):
    from pvcore.html_report import build_report
    p = tmp_path / "广西光伏预测日报_20261111.html"
    p.write_text("existing")
    with pytest.raises(ValueError, match="report.json"):
        build_report(tmp_path, "2026-11-11")
    assert p.read_text() == "existing"


def test_corrupt_library_fails_instead_of_emitting_broken_page(tmp_path, monkeypatch):
    from pvcore import html_report
    save(tmp_path)
    assets = tmp_path / "assets"; assets.mkdir()
    (assets / "echarts-5.5.0.min.js").write_text("truncated")
    monkeypatch.setattr(html_report, "ASSETS", assets)
    with pytest.raises(ValueError, match="SHA256"):
        html_report.build_report(tmp_path, "2026-11-11")


def test_corrupt_snapshot_does_not_block_valid_reports(tmp_path):
    from pvcore.html_report import build_report
    save(tmp_path, "20261108")
    bad = save(tmp_path, "20261109")
    bad.write_text("{broken")
    page = build_report(tmp_path, "2026-11-11")
    parser = Assets(); parser.feed(page.read_text())
    payload = json.loads(''.join(parser.data))
    assert len(payload["reports"]) == 1
    assert "20261109" in payload["failures"][0]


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
    reports = collect_reports(tmp_path, '2026-11-11', warnings=warnings)
    assert len(reports) == 1
    assert [r['st']['id'] for r in reports[0]['rows']] == ['plant_test']
    assert warnings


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
    reports = collect_reports(tmp_path, '2026-11-11')
    assert len(reports) == 1
    r = reports[0]
    if damage == 'model':
        assert not r['rows'] or all(isinstance(x['by'].get(m), dict) for x in r['rows'] for m in x['models'])
    elif damage == 'series':
        assert isinstance(r['series'].get('plant_test', {}).get('future', {}).get('Power', []), list)
    else:
        assert isinstance(r['coverage']['rows'], list)
