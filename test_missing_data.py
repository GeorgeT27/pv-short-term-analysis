"""Regression cases: a bad point/station must not poison the daily report."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pvcore.timeseries import STEP, _aligned, series_from_lists, series_from_lists_history


@pytest.mark.parametrize('fn', [series_from_lists, series_from_lists_history])
def test_invalid_point_preserves_neighbours_and_time(fn):
    s = fn([pd.Timestamp('2026-11-08 10:00')], [[1, 'null', pd.NA, float('inf'), '5']], STEP)
    assert s.tolist() == [1., 5.]
    assert s.index[1] - s.index[0] == 4 * STEP


def test_invalid_timestamp_is_skipped():
    s = series_from_lists([pd.NaT, pd.Timestamp('2026-11-08')], [[1], [2]], STEP)
    assert s.tolist() == [2.] and not s.index.hasnans


def test_alignment_excludes_nonfinite_pairs():
    idx = pd.date_range('2026-11-09', periods=4, freq='15min')
    a = pd.Series([1, np.nan, 3, 4], index=idx)
    b = pd.Series([2, 2, np.inf, 5], index=idx)
    times, truth, pred = _aligned(a, b, False, 5)
    assert truth.tolist() == [1, 4] and pred.tolist() == [2, 5]
    assert len(times) == 2


def test_ultra_invalid_points_and_infinity():
    from pvcore.ultra import _first_k, lead_average
    assert np.allclose(_first_k([1, 'null', np.inf, '4'])[:4], [1, np.nan, np.nan, 4], equal_nan=True)
    assert lead_average(pd.DataFrame([[1, np.inf], [np.nan, np.inf]])).iloc[0] == 1
    assert np.isnan(lead_average(pd.DataFrame([[np.nan, np.inf]])).iloc[0])


def test_bad_capacity_does_not_drop_station():
    from pvcore.input_table import capacity
    assert capacity(pd.DataFrame({'cap_power_on_val': [[None, 'null', 100]]})) == 100


def test_bad_weather_row_does_not_erase_good_station():
    from pvcore.input_table import aggregate
    from pvcore.weather_rules import POINTS
    fields = {f'GDFS_JTHFGNED_MID_JTNWQISX_GHI_p{p}': [[100.] * 4, [100.] * 2] for p in POINTS}
    fields.update({f'EC_JTKRD7RO_GHI_p{p}': [[200.] * 4, [200.] * 3] for p in POINTS})
    fields['GHI_SOLARGIS'] = [[400.] * 4, None]
    df = pd.DataFrame({'station': ['good', 'bad'], **fields})
    out = aggregate(df)
    assert np.allclose(out.loc[0, 'general_GHI'], [200.] * 4)


def test_missing_ultra_timestamp_skips_file(tmp_path):
    from pvcore.ultra import load_ultra_inputs
    pd.DataFrame({'station': ['bad'], 'X': [[1.]]}).to_parquet(tmp_path / '202611090215_x.parquet')
    assert load_ultra_inputs(str(tmp_path), pd.Timestamp('2026-11-09'), keep=['X']) == []


def test_missing_covariate_timestamp_skips_file(tmp_path):
    from pvcore.covariate_real import load_covariate_real
    p = tmp_path / 'bad.parquet'
    pd.DataFrame({'station': ['bad'], 'GHI_real_future': [[1.]]}).to_parquet(p)
    assert load_covariate_real([str(p)]) == {}


def test_empty_station_skipped_but_good_station_exported(tmp_path):
    from pvcore.short_analysis import ShortContext, run_window
    D = pd.Timestamp('2026-11-08')
    args = SimpleNamespace(metric_model_station='M', metric_model_prov='M', drop_night=False,
                           night_end_hour=5, worst_only=0, no_plots=True, no_station_plots=True,
                           no_fleet=True)
    inp = pd.DataFrame({'station': ['empty', 'good'], 'timestamp_win': [D + 10 * pd.Timedelta(hours=1)] * 2})
    pred = pd.Series([1., 3.], index=pd.date_range('2026-11-09', periods=2, freq='30min'))
    run_window(ShortContext(inp, {'good': {'M': pred}}, {}, {}, D, args), 'D+1',
               (D + pd.Timedelta(days=1), D + pd.Timedelta(days=2)), str(tmp_path))
    snap = json.loads((tmp_path / 'report.json').read_text())
    assert [r['st']['id'] for r in snap['rows']] == ['good']
    assert 'empty' not in snap['series']


def test_all_null_ultra_model_not_fabricated_as_night_zeros(tmp_path):
    from pvcore.ultra import load_ultra_predictions
    pd.DataFrame({'station': ['empty'], 'timestamp_win': [pd.Timestamp('2026-11-09 02:15')],
                  'M': [[None, None]]}).to_parquet(tmp_path / '202611090215_x.parquet')
    mats = load_ultra_predictions([str(tmp_path)], pd.Timestamp('2026-11-09'))
    assert not mats.get('empty', {})


def test_short_input_without_time_column_is_unavailable(tmp_path):
    from pvcore.input_table import load_input
    p = tmp_path / 'bad.parquet'
    pd.DataFrame({'station':['bad'], 'observe_power':[[1.]]}).to_parquet(p)
    assert load_input(str(p)) is None


def test_unreadable_truth_station_does_not_stop_other_stations(tmp_path, monkeypatch):
    from pvcore import history_raw
    from test_history_avail_power import write_wide
    for st in ['1','2']:
        write_wide(str(tmp_path),'2026-11-09',st,[(1,{'V0000':'10'})])
    original = history_raw._read_table
    def read(path, area=False):
        if '/IN/1/' in str(path):
            raise PermissionError('unreadable station')
        return original(path,area)
    monkeypatch.setattr(history_raw,'_read_table',read)
    got = history_raw.load_raw_history(str(tmp_path),['plant_1','plant_2'],
                                       '2026-11-09','2026-11-09 23:45')
    assert got.get('plant_1',pd.Series(dtype=float)).empty
    assert got['plant_2'].iloc[0] == 10
