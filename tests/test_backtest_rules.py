"""pvcore.backtest_rules：气象源组解析与规则替换。"""
from pvcore.backtest_rules import BASELINE_GROUP, build_group_rules, parse_sources, target_rules

# v5_1g 的四条目标规则（general_*_predict 不含 ec / gdfs），外加一条无关规则确认不被动到
TEMPLATE = [
    {"agg_output_col": "solar_southern_GHI", "agg_method": "median", "min_valid": 2,
     "input_cols": {"fields": [{"field": "solar_southern_GHI_p7"}]}},
    {"agg_output_col": "general_GHI", "agg_method": "mean", "min_valid": 1, "input_cols": {"fields": [
        {"field": "solar_southern_GHI"}, {"field": "solargis_nuoya_GHI"}, {"field": "ec_nuoya_GHI_p1"}]}},
    {"agg_output_col": "general_TEMP", "agg_method": "mean", "min_valid": 1, "input_cols": {"fields": [
        {"field": "solar_southern_TEMP"}, {"field": "solargis_nuoya_TEMP"}]}},
    {"agg_output_col": "general_GHI_predict", "agg_method": "mean", "min_valid": 1, "input_cols": {"fields": [
        {"field": "solar_southern_GHI_predict"}, {"field": "solar_southern_v1_2_GHI_predict"},
        {"field": "solar_southern_v2_GHI_predict"}, {"field": "solargis_nuoya_GHI_predict"}]}},
    {"agg_output_col": "general_TEMP_predict", "agg_method": "mean", "min_valid": 1, "input_cols": {"fields": [
        {"field": "solar_southern_TEMP_predict"}, {"field": "solargis_nuoya_TEMP_predict"}]}},
]


def fields(rules, col):
    return [f["field"] for r in rules if r["agg_output_col"] == col for f in r["input_cols"]["fields"]]


def test_parse_groups_scopes_aliases_and_errors():
    groups, errors = parse_sources("solargis@future ; ec,gdfs@hist ; solar_southern,solar_southern_v2@both ;"
                                   " nope@future ; solargis@sideways ; solargis", default_scope="future")
    assert [g.id for g in groups] == ["solargis_nuoya@future", "ec_nuoya+gdfs_nuoya@hist",
                                      "solar_southern+solar_southern_v2@both"]   # 末尾的 solargis 与第一组重复，只留一个
    assert len(errors) == 2 and "nope" in errors[0] and "sideways" in errors[1]


def test_parse_default_scope_and_chinese_punctuation():
    groups, errors = parse_sources("ec，gdfs；solargis", default_scope="hist")
    assert not errors and [g.id for g in groups] == ["ec_nuoya+gdfs_nuoya@hist", "solargis_nuoya@hist"]
    assert parse_sources("", "future") == ([], [])
    assert parse_sources("solargis", "bogus")[1]


def test_future_scope_only_touches_predict_rules_and_keeps_method():
    g = parse_sources("ec,gdfs@future")[0][0]
    gr = build_group_rules(TEMPLATE, g)
    assert fields(gr.rules, "general_GHI_predict") == ["ec_nuoya_GHI_p1_predict", "gdfs_nuoya_GHI_p1_predict"]
    assert fields(gr.rules, "general_TEMP_predict") == ["ec_nuoya_TEMP_p1_predict", "gdfs_nuoya_TEMP_p1_predict"]
    assert fields(gr.rules, "general_GHI") == fields(TEMPLATE, "general_GHI")          # hist 不动
    assert all(r["agg_method"] == "mean" for r in target_rules(gr.rules))
    assert fields(TEMPLATE, "general_GHI_predict")[0] == "solar_southern_GHI_predict"  # 模板本身没被改
    assert gr.rules[0] == TEMPLATE[0] and not gr.notes


def test_hist_and_both_scopes():
    hist = build_group_rules(TEMPLATE, parse_sources("solargis@hist")[0][0])
    assert fields(hist.rules, "general_GHI") == ["solargis_nuoya_GHI"]
    assert fields(hist.rules, "general_GHI_predict") == fields(TEMPLATE, "general_GHI_predict")
    both = build_group_rules(TEMPLATE, parse_sources("solargis@both")[0][0])
    assert fields(both.rules, "general_TEMP") == ["solargis_nuoya_TEMP"]
    assert fields(both.rules, "general_TEMP_predict") == ["solargis_nuoya_TEMP_predict"]


def test_missing_variable_falls_back_to_online_fields_with_note():
    gr = build_group_rules(TEMPLATE, parse_sources("solar_southern_v1_2@future")[0][0])
    assert fields(gr.rules, "general_GHI_predict") == ["solar_southern_v1_2_GHI_predict"]
    assert fields(gr.rules, "general_TEMP_predict") == fields(TEMPLATE, "general_TEMP_predict")
    assert len(gr.notes) == 1 and "TEMP" in gr.notes[0] and "回退" in gr.notes[0]


def test_baseline_is_an_unchanged_copy_and_missing_rule_is_noted():
    gr = build_group_rules(TEMPLATE, BASELINE_GROUP)
    assert gr.rules == TEMPLATE and gr.rules is not TEMPLATE and gr.rules[1] is not TEMPLATE[1]
    gr = build_group_rules(TEMPLATE[:2], parse_sources("solargis@both")[0][0])
    assert any("general_TEMP_predict" in n for n in gr.notes)


def test_source_names_ignore_case_and_order_duplicates():
    groups, errors = parse_sources("EC,GDFS@future ; gdfs,ec@future ; SolarGIS@HIST")
    assert errors == []
    assert [g.id for g in groups] == ["ec_nuoya+gdfs_nuoya@future", "solargis_nuoya@hist"]
