"""回测重推（backtest）演示网页：确定性的模拟数据，不读任何生产数据。

  python demo/generate_backtest_demo.py   ->  demo/backtest_demo.html（单文件，离线可看）

演示内容：每站 GHI / TEMP / 历史功率都有 online（实线）与 backtest（同色虚线）；预测面板每个气象源组每个模型一条回测线。
单站页「回测」开关：输入线总开关、按组、按模型勾选（缺省只开打分模型与集成列）。回测线只画不打分。
"""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_mock_report import ARGS, Q, T, panel, solar  # noqa: E402  同目录的模拟数据工具
from pvcore.html_report import build_report  # noqa: E402
from pvcore.panel_data import BACKTEST, ENSEMBLE_COL, ONLINE, Line, group_color  # noqa: E402
from pvcore.report_data import issue_coverage, station_record, write_snapshot  # noqa: E402

OUT = Path(__file__).resolve().parent
ISSUE = "2026-11-07"
MODELS = ["TransformersAdaptedM1Model_B", "TransformersAdaptedTimesFM3Model", "BaselineModel", ENSEMBLE_COL]
METRIC = MODELS[0]
# 组 -> GHI 预测相对线上的倍数。baseline = 规则不变、数据用今天的（上游补数后略有变化）
GROUPS = {"baseline": 1.03, "solargis_nuoya@future": 1.12, "ec_nuoya+gdfs_nuoya@future": 0.88,
          "solar_southern@both": 0.97}
BIAS = {METRIC: 0.05, MODELS[1]: -0.08, MODELS[2]: 0.15, ENSEMBLE_COL: 0.02}


def generate(root):
    for days in range(13, 1, -1):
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
                base, history = solar(future, n), solar(hist, n)
                truth = pd.Series(base * cap * 0.97, index=future)
                truth.loc[truth.index >= T - pd.Timedelta(days=1)] = np.nan

                def power(scale, m):
                    p = base * cap * scale * (1 + BIAS[m] + .02 * n)
                    return p + np.maximum(0, np.sin(np.arange(len(future)) * .21 + n + scale)) * cap * .02 * (base > 0)

                leads, online = {}, {}
                for m in MODELS:
                    p = power(1.0, m)
                    if mode == "ultra":
                        leads[m] = pd.DataFrame(np.column_stack([p * (1 + k * .003) for k in range(16)]),
                                                index=future, columns=range(1, 17))
                        online[m] = leads[m].mean(axis=1)
                    else:
                        online[m] = pd.Series(p, index=future)
                bt_models = []
                for gi, (g, scale) in enumerate(GROUPS.items()):
                    for m in MODELS:
                        ls = "--" if m == METRIC else (":" if m == ENSEMBLE_COL else "-.")
                        bt_models.append(Line(m, pd.Series(power(scale, m), index=future),
                                              "metric_model" if m == METRIC else "model", group_color(gi), ls, BACKTEST, g))
                # 线上起报时最后 3 小时历史功率还没到（缺），回测时已补齐；回测 GHI 预测因上游修正略有不同
                obs = pd.Series(history * cap, index=hist)
                obs_online = obs.copy()
                obs_online.iloc[-12:] = np.nan
                ghi = pd.Series(base * 990 + 15 * (base > 0), index=future)
                ghi_bt = ghi * (1.03 + .05 * np.sin(np.arange(len(future)) * .05))
                temp = pd.Series(21 + 7 * solar(future, 0), index=future)

                def pair(name, s_on, s_bt, role, color=None):
                    return [Line(name, s_on, role, color, "-", ONLINE), Line(name, s_bt, role, color, "--", BACKTEST)]

                panels = [
                    panel("GHI", "hist", pair("general_GHI", pd.Series(history * 960, index=hist),
                                              pd.Series(history * 975, index=hist), "line", "#d62728")),
                    panel("GHI", "future", pair("general_GHI_predict", ghi, ghi_bt, "pred", "#d62728")),
                    panel("TEMP", "hist", pair("general_TEMP", pd.Series(21 + history * 7, index=hist),
                                               pd.Series(21.3 + history * 7, index=hist), "line", "#d62728")),
                    panel("TEMP", "future", pair("general_TEMP_predict", temp, temp + .4, "pred", "#d62728")),
                    panel("Power", "hist", [Line("observe_power_repaired", obs_online, "line", variant=ONLINE),
                                            Line("observe_power", obs_online * 1.02, "line", variant=ONLINE),
                                            Line("observe_power_repaired", obs, "line", None, "--", BACKTEST)]),
                    panel("Power", "future", [*[Line(m, v, "metric_model" if m == METRIC else "model", variant=ONLINE)
                                                for m, v in online.items()],
                                              *bt_models, Line("power truth", truth, "truth")])]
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
    return build_report(root, ISSUE, today="2026-11-13", area="MOCK 模拟数据 · 回测重推演示", notes=[
        "演示网页：全部曲线均为模拟数据，仅用于查看回测重推（backtest）的展示与开关效果。",
        "单站曲线页：实线 = online（线上当时的输入与预测），虚线 = backtest（今天的数据重建 + 指定气象源组重推）。",
        "「回测」一栏可开关：输入线（GHI / TEMP / 历史功率的回测线）、各气象源组、各模型；缺省只显示打分模型与集成列。",
        "回测线只画不打分：准确率、排名与未开回测时一致。历史功率的回测线补齐了线上起报时缺的最后 3 小时。"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pv-backtest-demo-") as tmp:
        page = generate(Path(tmp))
        html = page.read_text(encoding="utf-8").replace("广西光伏预测日报", "广西光伏预测日报 · 回测重推演示")
        dest = OUT / "backtest_demo.html"
        dest.write_text(html, encoding="utf-8")
        print(dest)
