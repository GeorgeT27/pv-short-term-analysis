#!/usr/bin/env python3
"""短期分析：起报日 D（起报 D 10:00），出 D+1 / D+4 两个 24h 窗口的逐站组合图、指标 CSV 与舰队总览。

数据：
  --input           线上 ds_trajectory_input（原始气象格点字段，读入后按 pvcore/weather_aggregation_rules_v2_1 聚合出 general_*）
  --predict         ds 预测，场站一份、省级一份（目录或文件），模型列可以不同
  --hist-root       南网宽表根目录，功率真值读最新日期文件夹（--truth-date 可覆盖）
  --ghi-real-root   可选：场站实测 GHI（final_ghi，一天一个文件），画进 GHI 图的历史 7 天和预测侧，只画不打分
  --backtest-root   可选：backtest_infer.py 的输出目录。有就在每张图上加回测线（原线标 online，回测线同色虚线），只画不打分
每站一张图，画哪些字段由 --plot-fields 决定（缺省 GHI / TEMP / Power × 历史 / 未来）。
数据缺失只降级（断线 / no data / 跳过该站）；只有 --input 整份读不到才退出码 1。
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from pvcore.backtest import load_short_backtest
from pvcore.ghi_real import HIST, load_ghi_real
from pvcore.history_raw import load_power_truth
from pvcore.input_table import load_input
from pvcore.panels import DEFAULT_PANELS, panels_arg, warn_missing, with_ghi_real
from pvcore.predict_ds import load_short_predictions
from pvcore.short_analysis import ISSUE_OFFSET, WINDOW_OFFSETS, ShortContext, compute_windows, run_window, stations_of
from pvcore.weather_aggregation import configure, output_fields


def _windows(spec: str) -> list[str]:
    got = [w.strip() for w in spec.split(",") if w.strip()]
    bad = [w for w in got if w not in WINDOW_OFFSETS]
    if bad or not got:
        raise argparse.ArgumentTypeError(f"--windows must be a subset of {list(WINDOW_OFFSETS)}, got {spec!r}")
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="ds_trajectory_input 当天目录或文件")
    ap.add_argument("--predict", nargs="*", default=[], help="ds 预测目录 / 文件，场站与省级各一份")
    ap.add_argument("--metric-model-station", default=None, help="场站打分模型列")
    ap.add_argument("--metric-model-prov", default=None, help="省级伪站（站名含 province）打分模型列")
    ap.add_argument("--pred-models", default=None, help="逗号分隔，只画这些模型列（缺省全部）")
    ap.add_argument("--plot-fields", type=panels_arg, default=DEFAULT_PANELS,
                    help="每张图画哪些 input 字段，如 'GHI = general_GHI, EC_JTKRD7RO_GHI; TEMP = general_TEMP'"
                         "（预测列自动加 _predict）")
    ap.add_argument("--hist-root", default=None, help="南网宽表根目录（含 YYYY-MM-DD 文件夹那层）")
    ap.add_argument("--ghi-real-root", default=None, help="实测 GHI 根目录（含 YYYYMMDD 文件夹那层）；缺省不画")
    ap.add_argument("--truth-date", default=None, help="真值读哪个日期文件夹；缺省最新")
    ap.add_argument("--hist-area-id", default=None, help="区域宽表取哪个 AREAID（文件里只有一个时自动选）")
    ap.add_argument("--hist-tjlx", type=int, default=1, help="宽表统计类型：0 调度端 / 1 场站端 / 2 限电标志")
    ap.add_argument("--date", default=None, help="起报日 D；缺省取 input timestamp_win 最早那天")
    ap.add_argument("--windows", type=_windows, default=list(WINDOW_OFFSETS), help="D+1,D+4 的子集")
    ap.add_argument("--out-dir", default="station_analysis_out")
    ap.add_argument("--drop-night", action="store_true", help="RMSE 去掉每天 00:00-night_end_hour")
    ap.add_argument("--night-end-hour", type=float, default=5.0)
    ap.add_argument("--tick-hours", type=int, default=1)
    ap.add_argument("--top-n", type=int, default=30, help="舰队排名图最多显示几站（0=全部）")
    ap.add_argument("--mad-k", type=float, default=3.0, help="离群阈值 median + k×MAD")
    ap.add_argument("--worst-only", type=int, default=0, help="只画南网短期准确率最低的 N 站（CSV 不受影响）")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-station-plots", action="store_true")
    ap.add_argument("--no-fleet", action="store_true")
    ap.add_argument("--backtest-root", default=None, help="回测重推产物目录（backtest_infer.py --out）；缺省不画回测线")
    ap.add_argument("--weather-rules", default=None, help="聚合规则文件路径（含 RULES），缺省用 pvcore 自带的 v2_1")
    ap.add_argument("--weather-engine", default=None, help="聚合引擎文件路径（含 aggregate_features），缺省用 pvcore 自带的")
    args = ap.parse_args()
    configure(args.weather_rules, args.weather_engine)

    inp = load_input(args.input)
    if inp is None or inp.empty or "station" not in inp.columns:
        print(f"[short] input {args.input} unavailable -> nothing to do")
        sys.exit(1)
    D = (pd.Timestamp(args.date) if args.date else inp["timestamp_win"].min()).normalize()
    print(f"[short] 起报日 {D:%Y-%m-%d}, windows {args.windows}")
    warn_missing(args.plot_fields, inp.columns, inp.columns, output_fields())
    pred_models = [m.strip() for m in args.pred_models.split(",")] if args.pred_models else None
    preds = load_short_predictions(args.predict, D, pred_models)
    ctx = ShortContext(inp, preds, {}, D, args, args.plot_fields)
    if args.backtest_root:
        try:
            ctx.backtest = load_short_backtest(args.backtest_root, D, pred_models)
        except Exception as e:                               # noqa: BLE001 —— 回测部分出错只告警
            print(f"  [warn] [backtest] 读回测产物失败 ({type(e).__name__}: {e}) -> 不画回测线")
    ctx.truth = load_power_truth(args.hist_root, stations_of(ctx), D, D + pd.Timedelta(days=5) - pd.Timedelta(minutes=15),
                                 args.hist_tjlx, area_id=args.hist_area_id, truth_date=args.truth_date)
    windows = compute_windows(D, args.windows)
    if args.ghi_real_root:                                   # 从起报前 7 天到最后一个窗口结束
        ctx.panels = with_ghi_real(ctx.panels)
        ctx.ghi_real = load_ghi_real(args.ghi_real_root, stations_of(ctx), D + ISSUE_OFFSET - HIST,
                                     max(end for _, _, end in windows) - pd.Timedelta(minutes=15))
    root = os.path.join(args.out_dir, f"{D:%Y%m%d}")
    all_failed = False
    for label, start, end in windows:
        res = run_window(ctx, label, (start, end), os.path.join(root, label))
        if res["stations"] and res["errors"] == res["stations"]:
            print(f"[short] [{label}] every station failed ({res['errors']}) -> exit 1")
            all_failed = True
    if all_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
