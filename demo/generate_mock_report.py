"""Generate a standalone demo with deterministic synthetic data, never production inputs."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvcore.panel_data import Line, PanelData
from pvcore.panels import Panel
from pvcore.report_data import station_record, write_snapshot, issue_coverage
from pvcore.html_report import build_report

OUT = Path(__file__).resolve().parent
T = pd.Timestamp('2026-11-13')
Q = pd.Timedelta(minutes=15)
MODELS = ['TransformersAdaptedM1Model_B', 'TransformersAdaptedTimesFM3Model', 'BaselineModel']
ARGS = SimpleNamespace(drop_night=False, night_end_hour=5., issue_start='02:15', issue_end='19:45',
                       metric_model_station=MODELS[0], metric_model_prov=MODELS[0])
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def solar(grid, seed):
    hour = grid.hour.to_numpy() + grid.minute.to_numpy() / 60
    sun = np.maximum(0, np.sin((hour - 6.5) / 12 * np.pi))
    sun[(hour < 6.5) | (hour > 18.5)] = 0
    phase = (grid.asi8 // Q.value).astype(float)
    cloud = 0.82 + 0.13 * np.sin(phase * .17 + seed) + .05 * np.cos(phase * .49)
    return sun * cloud


def panel(row, side, lines):
    return PanelData(Panel(row, side, ()), lines)


def write_snapshots(root):
    """写 12 个起报日的模拟 report.json；同一份数据可以打包成任意一天的网页。"""
    for days in range(13, 1, -1):
        D = T - pd.Timedelta(days=days)
        for mode, offset in [('short', 1), ('short', 4), ('ultra', 1)]:
            # Demonstrate an issue date with only D+1: switching must not change date.
            if days == 3 and (mode, offset) != ('short', 1):
                continue
            records, series, matrices = [], {}, {}
            for n in range(7):
                st = f'plant_mock_{1001+n}' if n < 6 else 'province_guangxi_solar_mock'
                cap = [60, 90, 120, 50, 80, 100, 500][n]
                I = D + pd.Timedelta(hours=10 if mode == 'short' else 2.25)
                hist = pd.date_range(I - pd.Timedelta(days=2), I, freq=Q)
                future = pd.date_range(I+Q if mode == 'short' else D,
                                       D+pd.Timedelta(days=offset+1 if mode == 'short' else 1)-Q, freq=Q)
                base = solar(future, n)
                history = solar(hist, n)
                power_truth = pd.Series(base*cap, index=future)
                power_truth.loc[power_truth.index >= T-pd.Timedelta(days=1)] = np.nan
                if n == 3:
                    power_truth[:] = np.nan
                if n == 1:
                    power_truth.iloc[::13] = np.nan
                models = {}
                leads = {}
                for m, name in enumerate(MODELS):
                    if n == 5 and m == 0:
                        continue
                    pred = base*cap*(1 + [0.04 + .012*days, -0.09, 0.18][m] + .035*n)
                    pred += np.maximum(0, np.sin(np.arange(len(future))*.21+n))*cap*.025*(base > 0)
                    if mode == 'ultra':
                        vals = np.column_stack([pred*(1+k*.003) for k in range(16)])
                        if n == 1:
                            vals[40:44, :] = np.nan
                        leads[name] = pd.DataFrame(vals, index=future, columns=range(1, 17))
                        models[name] = leads[name].mean(axis=1)
                    else:
                        models[name] = pd.Series(pred, index=future)
                        if n == 1:
                            models[name].iloc[65:72] = np.nan
                gp = pd.Series(base*990+15*(base > 0), index=future)
                temp = pd.Series(21+7*solar(future, 0), index=future)
                panels = [
                    panel('GHI', 'hist', [Line('general_GHI', pd.Series(history*960, index=hist), 'line')]),
                    panel('GHI', 'future', [Line('general_GHI_predict', gp if n != 4 else EMPTY, 'pred')]),
                    panel('TEMP', 'hist', [Line('general_TEMP', pd.Series(21+history*7, index=hist), 'line')]),
                    panel('TEMP', 'future', [Line('general_TEMP_predict', temp, 'pred')]),
                    panel('Power', 'hist', [Line('observe_power_repaired', pd.Series(history*cap, index=hist), 'line'),
                                         Line('final_power', pd.Series(history*cap*.98, index=hist), 'line'),
                                         Line('observe_power', pd.Series(history*cap*1.02, index=hist), 'line')]),
                    panel('Power', 'future', [*[Line(m, v, 'metric_model' if m == MODELS[0] else 'model')
                                                for m, v in models.items()],
                                              Line('power truth', power_truth, 'truth')])]
                inp = pd.DataFrame([{'station': st, 'timestamp_win': I, 'cap_power_on_val': cap if n != 4 else None,
                                     'latitude': 22.3+n*.34, 'longitude': 107.1+(n % 3)*.67}])
                r, s = station_record(mode, D, offset, st, panels, inp, MODELS[0], ARGS, leads=leads if mode == 'ultra' else None)
                records.append(r)
                series[st] = s
                matrices[st] = leads
            target = root / mode / D.strftime('%Y%m%d')
            if mode == 'short':
                target /= f'D+{offset}'
            coverage = issue_coverage(D, [r['st'] for r in records], matrices, '02:15', '19:45') if mode == 'ultra' else None
            write_snapshot(target/'report.json', mode, D, offset, records, series, ARGS, coverage=coverage)


def build_page(root, issue_date='2026-11-07', template='v2'):
    return build_report(root, issue_date, today='2026-11-13', area='MOCK 模拟数据 · 非真实业务结果', template=template, notes=[
        '演示网页：全部曲线、容量、坐标和评分均为模拟数据，仅供查看页面效果。',
        '缺失场景：1002 曲线缺点；1004 无功率真值；1005 缺容量及 GHI 预测；1006 缺打分模型。'])


def generate(root, issue_date='2026-11-07', template='v2'):
    write_snapshots(root)
    return build_page(root, issue_date, template)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='pv-mock-preview-') as tmp:
        page = generate(Path(tmp))
        html = page.read_text(encoding='utf-8').replace('广西光伏预测日报', '广西光伏预测日报 · MOCK 演示')
        dest = OUT / '广西光伏预测日报_MOCK.html'
        dest.write_text(html, encoding='utf-8')
        print(dest)
