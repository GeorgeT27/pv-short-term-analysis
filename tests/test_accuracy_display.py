"""Public rankings and charts must use Nanwang accuracy, not RMSE ordering."""
from types import SimpleNamespace

import pandas as pd


def test_fleet_rank_uses_nanwang_when_rmse_order_disagrees(tmp_path):
    from pvcore.short_analysis import ShortContext, run_window
    D = pd.Timestamp('2026-11-08')
    grid = pd.date_range('2026-11-09 12:00', periods=2, freq='15min')
    inp = pd.DataFrame({'station': ['A', 'B'], 'timestamp_win': [D]*2, 'cap_power_on_val': [100., 100.]})
    truth = pd.Series([0., 100.], index=grid)
    predictions = {'A': {'M': pd.Series([20., 100.], index=grid)},
                   'B': {'M': pd.Series([0., 70.], index=grid)}}
    a = SimpleNamespace(metric_model_station='M', metric_model_prov='M', drop_night=False,
                        night_end_hour=5, worst_only=1, no_plots=True, no_station_plots=True,
                        no_fleet=False, mad_k=3)
    run_window(ShortContext(inp, predictions, dict(A=truth, B=truth), D, a), 'D+1',
               (D+pd.Timedelta(days=1), D+pd.Timedelta(days=2)), str(tmp_path))
    frame = pd.read_csv(tmp_path/'fleet_ranking.csv').set_index('station')
    assert frame.loc['A', 'power_nrmse'] < frame.loc['B', 'power_nrmse']
    assert frame.loc['A', 'nanwang_official_power'] < frame.loc['B', 'nanwang_official_power']
    assert frame.loc['A', 'power_rank'] == 1
    assert frame.loc['B', 'power_rank'] == 2
