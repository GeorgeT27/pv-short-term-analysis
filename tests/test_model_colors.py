"""Many model curves must not collapse to a single fallback color."""
import os
import pytest


def test_many_models_have_distinct_stable_chart_colors(tmp_path):
    executable = os.environ.get('PV_BROWSER_EXECUTABLE')
    if not executable:
        pytest.skip('Set PV_BROWSER_EXECUTABLE for browser checks')
    from playwright.sync_api import sync_playwright
    from test_report_data import fixture_data
    from pvcore.panel_data import Line
    from pvcore.report_data import station_record, write_snapshot
    from pvcore.html_report import build_report
    D, panels, inp, args = fixture_data()
    args.metric_model_station = args.metric_model_prov = 'M00'
    original = panels[0].lines[0].series
    truth = panels[0].lines[-1]
    names = [f'M{i:02}' for i in range(30)]
    rows = []
    series = {}
    for sid, models in [('A', names), ('B', list(reversed(names[5:]))+['M00'])]:
        panels[0].lines = [Line(m, original+i, 'metric_model' if m == 'M00' else 'model') for i, m in enumerate(models)]+[truth]
        row, ss = station_record('short', D, 1, sid, panels, inp, 'M00', args)
        rows.append(row)
        series[sid] = ss
    write_snapshot(tmp_path/'short/20261108/D+1/report.json', 'short', D, 1, rows, series, args)
    html = build_report(tmp_path, '2026-11-08', template='classic')
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        page = browser.new_page(offline=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(html.as_uri()+'#station')

        def colors():
            return page.locator('#f-Power').evaluate('(el)=>Object.fromEntries(echarts.getInstanceByDom(el).getOption().series.filter(s=>s.name!=="_marks").map(s=>[s.name,s.lineStyle.color]))')
        first = colors()
        assert len(set(first.values())) == 31  # 30 models plus truth
        page.locator('#st-sel').select_option('B')
        second = colors()
        assert all(first[name] == color for name, color in second.items())
        assert first['M00（打分）'] == '#d0383a'
        assert first[truth.label] == '#1d6ad6'
        assert not errors
        browser.close()
