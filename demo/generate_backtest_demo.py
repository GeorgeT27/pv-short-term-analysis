"""回测重推（backtest）演示网页：确定性的模拟数据，不读任何生产数据。新版模板（report_v2）。

  python demo/generate_backtest_demo.py   ->  demo/backtest_demo.html（单文件，离线可看）

走的是真实链路：面板由 pvcore.panel_data.build_panels 生成，各组的 general_GHI / general_TEMP 由
pvcore.backtest_rules.build_group_rules 改写的规则、经 pvcore.weather_aggregation 的引擎重新聚合；只有源数据是编的。
  - 气象：6 个气象源（v5_1g 字段名）各一条线 + 综合；
    综合有 online / backtest baseline / backtest <组> 三类；单个来源的 backtest 线缺省关掉。
  - 功率：online 各模型 + 每组每个模型的回测线（缺省只开打分模型与集成列）；回测功率随该组的 GHI 变化。
  - 线上起报时历史功率最后 3 小时还没到，回测时已补齐；SolarGIS 预测上游修正过（baseline 与 online 的差别来自这里）。
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_mock_report import ARGS, Q, T, solar  # noqa: E402  同目录的模拟数据工具
from pvcore import weather_aggregation  # noqa: E402
from pvcore.backtest_rules import BASELINE_GROUP, build_group_rules, parse_sources, target_rules  # noqa: E402
from pvcore.html_report import build_report  # noqa: E402
from pvcore.panel_data import ENSEMBLE_COL, Backtest, build_panels  # noqa: E402
from pvcore.panels import Col, make_panels  # noqa: E402
from pvcore.report_data import issue_coverage, station_record, write_snapshot  # noqa: E402

OUT = Path(__file__).resolve().parent
ISSUE = "2026-11-07"
MODELS = ["TransformersAdaptedM1Model_B", "TransformersAdaptedTimesFM3Model", "BaselineModel", ENSEMBLE_COL]
METRIC = MODELS[0]
BIAS = {METRIC: 0.05, MODELS[1]: -0.08, MODELS[2]: 0.15, ENSEMBLE_COL: 0.02}
SOURCES = "solargis_nuoya@future ; ec_nuoya,gdfs_nuoya@future ; solar_southern,solar_southern_v2@both"
# 源 -> (GHI 倍数, 云相位, TEMP 偏差；None = 没有 TEMP)。ec / gdfs 偏低，solargis 偏高。
SRC = {"solar_southern": (1.00, 0.0, 0.0), "solar_southern_v1_2": (0.97, 0.6, None), "solar_southern_v2": (1.03, 1.1, 0.3),
       "solargis_nuoya": (1.10, 1.9, -0.4), "ec_nuoya": (0.93, 0.4, 0.8), "gdfs_nuoya": (0.90, 0.8, 1.2)}


def field(src, var):
    return f"{src}_{var}_p1" if src in ("ec_nuoya", "gdfs_nuoya") else f"{src}_{var}"


GHI_F = [field(s, "GHI") for s in SRC]
TEMP_F = [field(s, "TEMP") for s, v in SRC.items() if v[2] is not None]
FIELD_SRC = {field(s, var): s for s in SRC for var in ("GHI", "TEMP")}
PANELS = make_panels(f"GHI = general_GHI, {', '.join(GHI_F)}\nTEMP = general_TEMP, {', '.join(TEMP_F)}")


def _rule(out, fields):
    return {"agg_output_col": out, "agg_method": "mean", "min_valid": 1, "input_cols": {"fields": [{"field": f} for f in fields]}}


# 线上 v5_1g 的四条目标规则（预测侧不用 ec / gdfs）
TEMPLATE = [_rule("general_GHI", GHI_F), _rule("general_TEMP", TEMP_F),
            _rule("general_GHI_predict", [f + "_predict" for f in GHI_F if not f.endswith("_p1")]),
            _rule("general_TEMP_predict", [f + "_predict" for f in TEMP_F if not f.endswith("_p1")])]
GROUPS = [BASELINE_GROUP, *parse_sources(SOURCES)[0]]
RULES = {g.id: target_rules(build_group_rules(TEMPLATE, g).rules) for g in GROUPS}
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def make_fetch(hist, future, n, cap, truth, revised):
    """revised = 回测时拿到的数据：上游修正过的 SolarGIS 预测（+4%）、补齐的历史功率。"""
    def aggregate(name, side):
        rule = next(r for r in TEMPLATE if r["agg_output_col"] == name)
        return weather_aggregation.combine({f: fetch(Col(f), side) for f in weather_aggregation.rule_fields(rule)}, rule)

    def fetch(col, side):
        grid, name = (hist if side == "hist" else future), col.name
        base = name.removesuffix("_predict")
        if col.source == "power_truth":
            return truth
        if name.startswith("general_"):                            # online 的综合 = 线上规则聚合
            return aggregate(name, side)
        if name in ("observe_power_repaired", "observe_power", "final_power"):
            s = pd.Series(solar(hist, n) * cap * {"observe_power": 1.02, "final_power": .98}.get(name, 1.0), index=hist)
            if not revised:
                s.iloc[-12:] = np.nan                               # 线上起报时最后 3 小时还没到
            return s
        src = FIELD_SRC.get(base)
        if src is None:
            return EMPTY
        gain, phase, dt = SRC[src]
        sun = solar(grid, n + phase)
        if "_TEMP" in base:
            return pd.Series(21 + 7 * sun + dt, index=grid)
        bump = 1.04 if revised and src == "solargis_nuoya" and name.endswith("_predict") else 1.0
        return pd.Series(sun * 960 * gain * bump, index=grid)
    return fetch


def generate(root, history_days=12):
    """history_days：起报日前后共生成多少天（趋势页用；测试里取小一点省时间）。"""
    for days in range(min(13, 6 + history_days), max(2, 6 - history_days // 2) - 1, -1):
        D = T - pd.Timedelta(days=days)
        for mode, offset in [("short", 1), ("short", 4), ("ultra", 1)]:
            records, series, matrices = [], {}, {}
            for n in range(5):
                st = f"plant_mock_{1001 + n}" if n < 4 else "province_guangxi_solar_mock"
                cap = [60, 90, 120, 80, 500][n]
                I = D + pd.Timedelta(hours=10 if mode == "short" else 2.25)
                hist = pd.date_range(I - pd.Timedelta(days=2), I, freq=Q)
                future = pd.date_range(I + Q if mode == "short" else D,
                                       D + pd.Timedelta(days=offset + 1 if mode == "short" else 1) - Q, freq=Q)
                online = make_fetch(hist, future, n, cap, None, revised=False)
                bt_fetch = make_fetch(hist, future, n, cap, None, revised=True)
                # 真值：六个源的平均（含线上预测没用的 ec / gdfs）再加一点起伏 -> 换成 ec+gdfs 的组更准
                ghi_all = pd.concat([online(Col(f + "_predict"), "future") for f in GHI_F], axis=1).mean(axis=1)
                wobble = 1 + .06 * np.sin(np.arange(len(future)) * .3 + n)
                truth = (ghi_all / 960 * cap * (1 + .02 * n) * wobble).reindex(future)
                truth.loc[truth.index >= T - pd.Timedelta(days=1)] = np.nan
                online = make_fetch(hist, future, n, cap, truth, revised=False)
                bt_fetch = make_fetch(hist, future, n, cap, truth, revised=True)

                def power(ghi, m):
                    return (ghi.reindex(future).fillna(0) / 960 * cap * (1 + BIAS[m] + .02 * n)).clip(lower=0)

                ghi_online = online(Col("general_GHI_predict"), "future")
                leads, models = {}, {}
                for m in MODELS:
                    p = power(ghi_online, m)
                    if mode == "ultra":
                        leads[m] = pd.DataFrame(np.column_stack([p * (1 + k * .003) for k in range(16)]),
                                                index=future, columns=range(1, 17))
                        models[m] = leads[m].mean(axis=1)
                    else:
                        models[m] = p
                bt_models = {}
                for g in GROUPS:                                     # 回测功率随该组的 general_GHI_predict 变化
                    rule = next(r for r in RULES[g.id] if r["agg_output_col"] == "general_GHI_predict")
                    ghi_g = weather_aggregation.combine(
                        {f: bt_fetch(Col(f), "future") for f in weather_aggregation.rule_fields(rule)}, rule)
                    bt_models[g.id] = {m: power(ghi_g, m) for m in MODELS}
                panels = build_panels(PANELS, online, models, METRIC, Backtest(bt_fetch, bt_models, RULES))
                inp = pd.DataFrame([{"station": st, "timestamp_win": I, "cap_power_on_val": cap,
                                     "latitude": 22.3 + n * .34, "longitude": 107.1 + (n % 3) * .67}])
                r, s = station_record(mode, D, offset, st, panels, inp, METRIC, ARGS,
                                      leads=leads if mode == "ultra" else None)
                records.append(r)
                series[st] = s
                matrices[st] = leads
            target = root / mode / D.strftime("%Y%m%d")
            if mode == "short":
                target /= f"D+{offset}"
            coverage = issue_coverage(D, [r["st"] for r in records], matrices, "02:15", "19:45") if mode == "ultra" else None
            write_snapshot(target / "report.json", mode, D, offset, records, series, ARGS, coverage=coverage)
    return build_report(root, ISSUE, today="2026-11-13", area="模拟数据 · 回测重推演示，非真实业务结果", notes=[
        "演示网页：全部曲线均为模拟数据，仅用于查看回测重推（backtest）的展示与开关效果。",
        f"回测气象源组：{SOURCES}（另自动带 baseline：规则不变、数据用今天的）。",
        "单站页：实线 = online；虚线 = backtest。“回测对比”一栏按组、按模型开关；每张图的名称也能单独点掉某条线。",
        "回测线只画不打分：准确率、排名与未开回测时一致。"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pv-backtest-demo-") as tmp:
        page = generate(Path(tmp))
        html = page.read_text(encoding="utf-8").replace("<h1>广西光伏预测日报", "<h1>广西光伏预测日报 · 回测重推演示", 1)
        dest = OUT / "backtest_demo.html"
        dest.write_text(html, encoding="utf-8")
        print(dest)
