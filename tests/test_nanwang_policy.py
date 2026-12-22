import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from pvcore.metrics import nanwang_official, nanwang_ultrashort
from pvcore.report_data import _score


def test_bottom_formula_drops_missing_pairs():
    assert nanwang_official([100, np.nan, 100], [80, 0, np.nan], 100) == pytest.approx(80)
    assert nanwang_official([np.nan], [0], 100) is None
    assert nanwang_official([100], [80], np.inf) is None


def test_score_night_boundaries_and_no_fill():
    ix = pd.to_datetime(['2026-11-09 '+t for t in ['02:00', '02:15', '19:45', '20:00', '20:15', '20:30']])
    truth = pd.Series([0, 100, 100, 0, np.nan, 0], index=ix)
    pred = pd.Series([-20, 80, 80, 50, 10, np.nan], index=ix)
    a = SimpleNamespace(drop_night=True, night_end_hour=5)
    score = _score(truth, pred, 100, (ix[0].normalize(), ix[0].normalize()+pd.Timedelta(days=1)), a)
    assert score['n'] == 4
    assert score['acc'] == pytest.approx(85.8579)
    assert pred.iloc[0] == -20


def test_ultra_missing_night_not_scored():
    from pvcore.ultra import apply_night_zero
    ix = pd.date_range('2026-11-09', periods=3, freq='15min')
    mat = pd.DataFrame([[np.nan, np.nan], [10, np.nan], [10, 20]], index=ix)
    z = apply_night_zero(mat, ix[0], preserve_missing=True)
    assert z.iloc[0].isna().all()
    assert z.iloc[1, 0] == 0 and pd.isna(z.iloc[1, 1])
    assert nanwang_ultrashort(pd.Series([0, 0, np.nan], index=ix), z, 100) == (100, 1)


def test_96_minus_missing_truth_is_95_samples():
    ix = pd.date_range('2026-11-09', periods=96, freq='15min')
    truth = pd.Series(0., index=ix)
    pred = pd.Series(50., index=ix)
    truth.iloc[48] = 100
    pred.iloc[48] = 80
    pred.loc[(ix.hour >= 3) & (ix.hour <= 19)] = 0
    pred.iloc[48] = 80
    truth.iloc[0] = np.nan
    a = SimpleNamespace(drop_night=False, night_end_hour=5)
    result = _score(truth, pred, 100, (ix[0], ix[0]+pd.Timedelta(days=1)), a)
    assert result['n'] == 95
    # Check the actual per-sample losses, independently of snapshot's rounded score.
    valid = [v for v in result['loss'] if v is not None]
    assert result['acc'] == pytest.approx((1-np.sqrt(sum(valid)/95))*100, abs=.00005)


def test_night_only_csv_does_not_depend_on_drop_night(tmp_path):
    from pvcore.short_analysis import ShortContext, run_window
    from pvcore.report_data import millis
    import json
    d = pd.Timestamp('2026-11-08')
    ix = pd.date_range(d+pd.Timedelta(days=4), periods=2, freq='15min')
    truth = pd.Series([0., np.nan], index=ix)
    pred = pd.Series([99., 99.], index=ix)
    args = SimpleNamespace(drop_night=True, night_end_hour=5, metric_model_station='M',
        metric_model_prov='M', worst_only=0, no_plots=True, no_station_plots=True, no_fleet=True, mad_k=3)
    inp = pd.DataFrame({'station': ['A'], 'timestamp_win': [d], 'cap_power_on_val': [100.]})
    run_window(ShortContext(inp, {'A': {'M': pred}}, {'A': truth}, d, args), 'D+4',
               (ix[0], ix[0]+pd.Timedelta(days=1)), str(tmp_path))
    csv = pd.read_csv(tmp_path/'station_power_rmse.csv').iloc[0]
    row = json.loads((tmp_path/'report.json').read_text())['rows'][0]
    assert csv['nanwang_official_power'] == row['acc'] == 100
    assert csv['n_points'] == row['by']['M']['n'] == 1
    assert csv['rmse_n_points'] == 0
    assert row['by']['M']['pred'][0] == 99  # raw chart data stays unchanged
