#!/usr/bin/env python3
"""短期分析：起报日 D（起报 D 10:00），出 D+1 / D+4 两个 24h 窗口的逐站组合图、指标 CSV 与舰队总览。

数据：
  --input           线上 ds_trajectory_input（原始气象格点字段，读入后按 pvcore/weather_aggregation_rules_v2_1 聚合出 general_*）
  --predict         ds 预测，场站一份、省级一份（目录或文件），模型列可以不同
  --covariate-real  旧格式 input（GHI_real_future），GHI 未来窗口的真值；可多份
  --hist-root       南网宽表根目录，功率真值读最新日期文件夹（--truth-date 可覆盖）
每站一张图，行列由 pvcore/panels.py 配置决定（缺省 GHI / TEMP / Power × 历史 / 未来）。
数据缺失只降级（断线 / no data / 跳过该站）；只有 --input 整份读不到才退出码 1。
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from pvcore.covariate_real import load_covariate_real
from pvcore.history_raw import load_power_truth
from pvcore.input_table import load_input
from pvcore.predict_ds import load_short_predictions
from pvcore.short_analysis import WINDOW_OFFSETS, ShortContext, compute_windows, run_window, stations_of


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
    ap.add_argument("--covariate-real", nargs="*", default=[], help="旧格式 input（GHI_real_future），可多份")
    ap.add_argument("--hist-root", default=None, help="南网宽表根目录（含 YYYY-MM-DD 文件夹那层）")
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
    args = ap.parse_args()

    inp = load_input(args.input)
    if inp is None or inp.empty or "station" not in inp.columns:
        print(f"[short] input {args.input} unavailable -> nothing to do")
        sys.exit(1)
    D = (pd.Timestamp(args.date) if args.date else inp["timestamp_win"].min()).normalize()
    print(f"[short] 起报日 {D:%Y-%m-%d}, windows {args.windows}")
    pred_models = [m.strip() for m in args.pred_models.split(",")] if args.pred_models else None
    preds = load_short_predictions(args.predict, D, pred_models)
    cov = load_covariate_real(args.covariate_real)
    ctx = ShortContext(inp, preds, cov, {}, D, args)
    ctx.truth = load_power_truth(args.hist_root, stations_of(ctx), D, D + pd.Timedelta(days=5) - pd.Timedelta(minutes=15), args.hist_tjlx,
                                 area_id=args.hist_area_id, truth_date=args.truth_date)
    root = os.path.join(args.out_dir, f"{D:%Y%m%d}")
    all_failed = False
    for label, start, end in compute_windows(D, args.windows):
        res = run_window(ctx, label, (start, end), os.path.join(root, label))
        if res["stations"] and res["errors"] == res["stations"]:
            print(f"[short] [{label}] every station failed ({res['errors']}) -> exit 1")
            all_failed = True
    if all_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
