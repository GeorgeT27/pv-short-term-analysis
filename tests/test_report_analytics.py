import copy
import pytest
from pvcore.report_analytics import accuracy, common_scores, build_analytics, POLICY, DAY, key


def row(loss=(0, .04, None), model='M'):
    return dict(st=dict(id='A', kind='st', cap=100), grid=[1, 2, 3], P=[0, 100, None],
                models=[model], metric=model, acc=accuracy(loss, 'short'), by={model: dict(loss=list(loss))})


def snap(day, win=1, rows=None):
    return dict(mode='short', D=day-win*DAY, win=win, scorePolicy=POLICY, rows=rows or [row()])


def test_common_sample_recomputes_sqrt_and_drops_unpaired():
    a = row()
    b = row((None, .16, .25), 'B')
    result = common_scores([a, b], ['M', 'B'], 'short')
    assert result['n'] == 1
    assert result['scores'] == pytest.approx({'M': 80, 'B': 60})
    b['P'][1] = 99
    assert common_scores([a, b], ['M', 'B'], 'short') is None


def test_ultra_common_leads_before_times():
    a = row()
    b = row(model='B')
    a['by']['M']['leadLoss'] = [[0, .4]+[None]*14, [.8]+[None]*15, [None]*16]
    b['by']['B']['leadLoss'] = [[None, .2]+[None]*14, [.2, .1]+[None]*14, [None]*16]
    result = common_scores([a, b], ['M', 'B'], 'ultra')
    assert result['n'] == 2 and result['leadN'] == 2
    assert result['scores'] == pytest.approx({'M': 40, 'B': 80})


def test_same_target_horizon_and_calendar_history_and_model_wins():
    target = 20*DAY
    today = snap(target)
    medium = snap(target, 4, [row((0, .16, None))])
    yesterday = snap(target-DAY, rows=[row((0, 0, None))])
    ancient = snap(target-7*DAY, rows=[row((1, 1, None))])
    missing = copy.deepcopy(yesterday)
    missing['D'] -= DAY
    missing.pop('scorePolicy')
    today['rows'][0]['models'] += ['B']
    today['rows'][0]['by']['B'] = {'loss': [None, .16, None]}
    result = build_analytics([today, medium, yesterday, ancient, missing])[key(today)]
    r = result['rows'][0]
    assert r['days'] == 2
    assert r['delta'] < 0
    assert r['pair']['n'] == 2
    assert r['pair']['delta'] == pytest.approx(14.1421356)
    assert result['models'][0]['summary'][1]['wins'] == 1  # M wins on common second point
    assert result['models'][0]['stations'][0]['n'] == 1
    assert build_analytics([missing])[key(missing)]['legacy']
