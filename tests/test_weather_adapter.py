"""The replaceable online pair drives BOTH aggregation and ultra column selection."""
import numpy as np
import pandas as pd
from pvcore import weather_aggregation as adapter


def test_input_and_ultra_follow_replaced_engine_and_rules(monkeypatch):
    from pvcore.input_table import aggregate
    from pvcore.panels import DEFAULT_PANELS
    from station_analysis_ultra_short import _input_columns
    rule = {'input_cols': {'fields': [{'field': 'new_GHI_predict'}]}, 'agg_output_col': 'general_GHI_predict'}
    replacement = [rule]
    monkeypatch.setattr(adapter.rules, 'RULES', replacement)
    calls = []

    def new_engine(df, rules):
        calls.append(rules)
        return df.assign(general_GHI_predict=df.new_GHI_predict.map(lambda x: [v*2 for v in x]))
    monkeypatch.setattr(adapter.engine, 'aggregate_features', new_engine)
    result = aggregate(pd.DataFrame({'new_GHI_predict': [[1., 2.]]}))
    assert result.general_GHI_predict.iloc[0] == [2., 4.]
    assert calls == [replacement]
    assert 'new_GHI_predict' in _input_columns(DEFAULT_PANELS, 'future')
    assert 'EC_JTKRD7RO_GHI_p7_predict' not in _input_columns(DEFAULT_PANELS, 'future')


def test_adapter_isolates_bad_rows_without_changing_good_results(monkeypatch):
    rule = {'input_cols': {'fields': [{'field': 'x'}]}, 'agg_output_col': 'out'}
    monkeypatch.setattr(adapter.rules, 'RULES', [rule])

    def engine(df, rules):
        if (df.x < 0).any():
            raise ValueError('bad row')
        return df.assign(out=df.x*3)
    monkeypatch.setattr(adapter.engine, 'aggregate_features', engine)
    out = adapter.aggregate(pd.DataFrame({'x': [2, -1, 4]}))
    assert out.out.iloc[0] == 6 and np.isnan(out.out.iloc[1]) and out.out.iloc[2] == 12


def test_legacy_imports_are_aliases_not_copies():
    from pvcore.aggregation import aggregate_features
    from pvcore.weather_rules import RULES
    assert aggregate_features is adapter.engine.aggregate_features
    assert RULES is adapter.rules.RULES
