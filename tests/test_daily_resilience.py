"""Daily pipeline and optional real-browser regression, using temporary fixture data only."""
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def daily_outputs(tmp_path_factory):
    ROOT = Path(__file__).resolve().parent.parent
    BASE = tmp_path_factory.mktemp("pv-daily")
    TRAIN = BASE / "train"
    OUT = BASE / "out"
    AREA = "province_guangxi_solar"

    def write(dataset, mode, D, S, rows):
        p = TRAIN / dataset / f'area={AREA}' / f'predict_type={mode}' / f'date={D}'
        p.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(p / f'{S:%Y%m%d%H%M}_x.parquet')

    def input_rows(S):
        return [dict(station='plant_1', timestamp_win=S, cap_power_on_val=100.,
                     observe_power=[10., None, 20.], general_TEMP=[20., None, 22.]),
                dict(station='plant_2', timestamp_win=S, cap_power_on_val=None,
                     observe_power=[None]*3, general_TEMP=None),
                dict(station='empty', timestamp_win=S, cap_power_on_val=None,
                     observe_power=None, general_TEMP=None)]

    for D in ['2026-11-16', '2026-11-13', '2026-11-19']:
        S = pd.Timestamp(D) + pd.Timedelta(hours=10)
        write('ds_trajectory_input', 'short', D, S, input_rows(S))
        values = ['10'] * 480
        values[55:58] = ['null', 'NaN', 'inf']
        write('ds_trajectory_pred_short_station', 'short', D, S,
              [dict(station='plant_1', timestamp_win=S, M=values),
               dict(station='plant_2', timestamp_win=S, M=['12']*480),
               dict(station='empty', timestamp_win=S, M=[None]*480)])
    for D in ['2026-11-17', '2026-11-20']:
        for S in pd.date_range(D + ' 02:15', D + ' 19:45', freq='15min'):
            if S.hour == 12:  # intentional missing issues
                continue
            write('ds_trajectory_input', 'ultra_short', D, S, input_rows(S))
            write('ds_trajectory_pred_ultra_short_station', 'ultra_short', D, S,
                  [dict(station='plant_1', timestamp_win=S, M=['10', 'null', 'inf']+['10']*13),
                   dict(station='plant_2', timestamp_win=S, M=['12']*16),
                   dict(station='empty', timestamp_win=S, M=[None]*16)])
    truthdir = BASE / 'truth/2026-11-18/IN/1'
    truthdir.mkdir(parents=True, exist_ok=True)
    cols = [f'V{h:02d}{m:02d}' for h in range(24) for m in (0, 15, 30, 45)]
    vals = ['10']*96
    vals[3] = 'null'
    (truthdir / 'DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt').write_text(
        ' '.join(['PlantID', 'PDate', 'Tjlx']+cols)+'\n'+'\n'.join(' '.join(['1', d, '1']+vals) for d in ['2026-11-14', '2026-11-17', '2026-11-20'])+'\n')
    env = dict(os.environ, TRAIN_ROOT=str(TRAIN), OUT=str(OUT), HIST_ROOT=str(BASE/'truth'),
               PY=sys.executable, TODAY='2026-11-18', METRIC_MODEL_STATION_SHORT='M',
               METRIC_MODEL_PROV_SHORT='M', METRIC_MODEL_STATION_ULTRA='M', METRIC_MODEL_PROV_ULTRA='M')
    result = subprocess.run(['bash', 'run_daily.sh'], env=env, text=True, capture_output=True, cwd=ROOT)
    (BASE/'run.log').write_text(result.stdout+'\n'+result.stderr)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    snaps = list(OUT.rglob('report.json'))
    assert {p.relative_to(OUT).as_posix() for p in snaps} == {
        'short/20261116/D+1/report.json', 'short/20261113/D+1/report.json',
        'short/20261113/D+4/report.json', 'ultra/20261117/report.json'}
    for p in snaps:
        d = json.loads(p.read_text())
        assert {r['st']['id'] for r in d['rows']} == {'plant_1', 'plant_2'}, p
        assert not d['errors'], (p, d['errors'])
        csv = p.parent/'station_power_rmse.csv'
        if csv.exists():
            frame = pd.read_csv(csv)
            for row in d['rows']:
                matches = frame.loc[frame.station == row['st']['id']]
                if len(matches):
                    score = row['by']['M']
                    c = matches.iloc[0]
                    assert score['n'] == c.n_points
                    assert np.isclose(score['rmse'], c.power_rmse)
                    assert np.isclose(score['nrmse'], c.power_nrmse)
                    assert np.isclose(score['acc'], c.get('nanwang_ultrashort', c.get('nanwang_official_power')))
    pngs = list(OUT.rglob('*.png'))
    assert len(pngs) >= 8
    print(json.dumps({'snapshots': len(snaps), 'pngs': len(pngs), 'csvs': len(list(OUT.rglob('*.csv'))),
                      }, ensure_ascii=False))
    assert not list(OUT.glob('*.html'))      # 每日任务只更新 short/ 与 ultra/
    # Keep reproducible browser stress variants apart from the report outputs.
    from pvcore.html_report import build_report
    for day in ['2026-11-13', '2026-11-16', '2026-11-17']:
        build_report(OUT, day, today='2026-11-18', template='classic')
    source = json.loads((OUT/'short/20261116/D+1/report.json').read_text())
    for scenario in ['empty', 'broken_station', 'missing_panels', 'missing_model']:
        d = json.loads(json.dumps(source))
        if scenario == 'empty':
            d.update(rows=[], series={})
        elif scenario == 'broken_station': d['rows'].insert(0, None)
        elif scenario == 'missing_panels':
            d['series']['plant_1']['hist']['Power'] = None
            d['series']['plant_1']['future']['Power'] = [{'name': 'bad', 'data': None}]
            d['coverage'] = {'issues': [], 'rows': None}
        elif scenario == 'missing_model':
            for row in d['rows']:
                row.update(metric='absent', acc=None, nrmse=None, bias=None)
        folder = BASE/scenario
        p = folder/'short/20261116/D+1/report.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d))
        build_report(folder, '2026-11-16', today='2026-11-18', template='classic')
    return BASE


def test_daily_pipeline(daily_outputs):
    from test_html_report import payload_of
    got = {}
    for day in ('20261113', '20261116', '20261117'):
        data = payload_of(daily_outputs / 'out' / f'广西光伏预测_起报{day}.html')
        got[day] = {(r['mode'], r['win']) for r in data['reports']}
    assert got == {'20261113': {('short', 1), ('short', 4)}, '20261116': {('short', 1)}, '20261117': {('ultra', 1)}}


def test_offline_browser(daily_outputs):
    executable = os.environ.get("PV_BROWSER_EXECUTABLE")
    if not executable:
        pytest.skip("Set PV_BROWSER_EXECUTABLE to enable the optional real-browser check")
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    BASE = daily_outputs
    checks = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=executable, headless=True)
        context = browser.new_context(offline=True, viewport={'width': 1440, 'height': 1000})
        page = context.new_page()
        errors = []
        requests = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)
        page.on('request', lambda req: requests.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
        for scenario in ['out', 'empty', 'broken_station', 'missing_panels', 'missing_model']:
            for html in sorted((BASE/scenario).glob('*.html')):
                page.goto(html.as_uri(), wait_until='domcontentloaded')
                for mode in ['short', 'medium', 'ultra']:
                        page.locator('#mode').select_option(mode)
                        for tab in ['overview', 'station', 'models', 'errors', 'trend', 'health']:
                            page.locator(f'nav.tabs a[href="#{tab}"]').click()
                            page.locator(f'#tab-{tab}').wait_for(state='visible')
                            assert page.locator('#count').inner_text()
                            visible_text = page.locator('body').inner_text()
                            assert 'nRMSE' not in visible_text and 'RMSE' not in visible_text
                            if tab == 'station' and page.locator('#st-sel option').count():
                                for st in page.locator('#st-sel option').evaluate_all('(els)=>els.map(e=>e.value)'):
                                    page.locator('#st-sel').select_option(st)
                                    assert page.locator('#st-rows canvas').count() >= 6
                            checks += 1
                        page.locator('#q').fill('does-not-exist')
                        for tab in ['overview', 'station', 'models', 'errors', 'trend', 'health']:
                            page.locator(f'nav.tabs a[href="#{tab}"]').click()
                            page.locator(f'#tab-{tab}').wait_for(state='visible')
                            assert '显示 0' in page.locator('#count').inner_text()
                            checks += 1
                        page.locator('#q').fill('')
            assert not errors, (scenario, errors)
        page.goto((BASE/'out/广西光伏预测_起报20261117.html').as_uri()+'#station', wait_until='domcontentloaded')
        page.locator('#st-rows canvas').first.wait_for()
        option = page.locator('#f-Power').evaluate('(el)=>echarts.getInstanceByDom(el).getOption()')
        assert any(any(point[1] is None for point in series['data']) for series in option['series'])
        assert all(not series['connectNulls'] for series in option['series'])
        page.screenshot(path=str(BASE/'station.png'), full_page=True)
        assert not errors, errors
        assert not requests, requests
        print(json.dumps({'render_checks': checks, 'console_errors': errors, 'network_requests': requests, 'offline_file': True}))
        browser.close()


@pytest.mark.parametrize("issue,failed_task", [("2026-11-16", "short-new"), ("2026-11-13", "short-refresh")])
def test_daily_failure_reports_it_and_keeps_existing_results(daily_outputs, tmp_path, issue, failed_task):
    """One failed task: exit 1, name it in the summary, leave its folder alone and still run the others."""
    import shutil
    root = Path(__file__).resolve().parent.parent
    shutil.copytree(daily_outputs / 'train', tmp_path / 'train')
    shutil.copytree(daily_outputs / 'out', tmp_path / 'out')
    missing = tmp_path / f'train/ds_trajectory_input/area=province_guangxi_solar/predict_type=short/date={issue}'
    shutil.rmtree(missing)  # this test owns the temporary input copy
    out = tmp_path / 'out'
    before = {p: p.read_bytes() for p in out.rglob('report.json')}
    env = dict(os.environ, TRAIN_ROOT=str(tmp_path / 'train'), OUT=str(out),
               HIST_ROOT=str(daily_outputs / 'truth'), PY=sys.executable, TODAY='2026-11-18',
               METRIC_MODEL_STATION_SHORT='M', METRIC_MODEL_PROV_SHORT='M',
               METRIC_MODEL_STATION_ULTRA='M', METRIC_MODEL_PROV_ULTRA='M',
               SHORT_EXTRA_ARGS='--no-plots', ULTRA_EXTRA_ARGS='--no-plots')
    result = subprocess.run(['bash', 'run_daily.sh'], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert f'FAIL  {failed_task}  {issue}' in result.stdout
    for path, content in before.items():
        stale = issue.replace('-', '') in path.parts
        assert (path.read_bytes() == content) == stale, path      # generated_at 变了 = 重跑过


def test_three_days_later_adds_d4_and_preserves_history(daily_outputs, tmp_path):
    import shutil
    root = Path(__file__).resolve().parent.parent
    out = tmp_path/'out'
    shutil.copytree(daily_outputs/'out', out)
    old = {p.relative_to(out): p.read_bytes() for p in out.rglob('report.json')}
    assert not (out/'short/20261116/D+4/report.json').exists()
    env = dict(os.environ, TRAIN_ROOT=str(daily_outputs/'train'), OUT=str(out),
             HIST_ROOT=str(daily_outputs/'truth'), PY=sys.executable, TODAY='2026-11-21',
             METRIC_MODEL_STATION_SHORT='M', METRIC_MODEL_PROV_SHORT='M',
             METRIC_MODEL_STATION_ULTRA='M', METRIC_MODEL_PROV_ULTRA='M',
             SHORT_EXTRA_ARGS='--no-plots --windows D+4', ULTRA_EXTRA_ARGS='--no-plots')
    # Even an old --windows value in extra args cannot override the daily schedule.
    result = subprocess.run(['bash', 'run_daily.sh'], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout+result.stderr
    expected = {'short/20261119/D+1/report.json', 'short/20261116/D+1/report.json',
              'short/20261116/D+4/report.json', 'ultra/20261120/report.json'}
    for name in expected:
        assert (out/name).is_file()
    assert not (out/'short/20261119/D+4/report.json').exists()
    for path, content in old.items():
        if path.as_posix() == 'short/20261116/D+1/report.json':
            assert (out/path).read_bytes() != content  # refreshed
        else:
            assert (out/path).read_bytes() == content  # history unchanged
    assert len(list(out.rglob('report.json'))) == 7
