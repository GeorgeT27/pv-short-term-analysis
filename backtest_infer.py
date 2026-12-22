#!/usr/bin/env python3
"""回测重推（backtest）：用线上当时存下的轨迹、指定的气象源组，调用线上 multi_infer.py 把某次起报重推一遍。

用模型环境的 python 运行（需要 torch 等推理依赖）；分析脚本只读这里写出的 parquet，不依赖推理环境。
线上代码（multi_infer.py、规则文件、聚合引擎）都按路径加载，替换后只要关键函数名不变即可继续用。

  python backtest_infer.py --out daily_out/backtest --predict-type short --report-time 2026-12-16 \
      --sources "solargis@future ; ec,gdfs@future ; solar_southern,solar_southern_v2@both"
  python backtest_infer.py --out daily_out/backtest --predict-type ultra_short \
      --report-time "2026-12-17 02:15..19:45/15min" --sources "solargis"

所有写出都在 --out 里（推理的输出路径全部改到这里；--out 放在线上目录里会被拒绝；跑完若发现线上分区有新文件会告警）。
已跑过的 (起报, 组) 自动跳过（上次失败的会重跑），--force 全部重跑。
退出码：0 全部成功；1 部分起报 / 组失败（已告警）；2 配置或推理代码加载失败，什么都没跑。
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

from pvcore.backtest_runner import DEFAULT_ALGO_HOME, DEFAULT_JTDATA_HOME, PREDICT_TYPES, Config, log, run

BUNDLED_INFER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nuoya_infer")   # 本项目自带的 multi_infer.py


def env(name: str, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=env("CF_OUT"), help="沙箱根目录（所有产物都写这里）[CF_OUT]")
    ap.add_argument("--predict-type", choices=PREDICT_TYPES, required=True, help="原样传给 multi_infer 的 predict_type")
    ap.add_argument("--report-time", nargs="+", required=True,
                    help="起报时刻，可多个 / 逗号分隔 / 范围：2026-12-16（短期 10:00）、'2026-12-16 10:00'、"
                         "'2026-12-17 00:00..23:45/15min'")
    ap.add_argument("--sources", default=env("CF_SOURCES", ""),
                    help="气象源组，';' 分组、',' 组内多源、'@hist|future|both' 范围 [CF_SOURCES]")
    ap.add_argument("--cf-scope", default=env("CF_SCOPE", "future"), help="组里没写 @ 时的范围 [CF_SCOPE]")
    ap.add_argument("--no-baseline", action="store_true", help="不跑 baseline 组（规则原样重推）")
    ap.add_argument("--infer-dir", default=env("CF_INFER_DIR"),
                    help="multi_infer.py 所在目录，缺省用本项目的 nuoya_infer/；其余代码都从 --algo-home 导入 [CF_INFER_DIR]")
    ap.add_argument("--algo-home", default=env("CF_ALGO_HOME", DEFAULT_ALGO_HOME),
                    help="算法 home（algo/、checkpoints）[CF_ALGO_HOME]")
    ap.add_argument("--jtdata-home", default=env("CF_JTDATA_HOME", DEFAULT_JTDATA_HOME),
                    help="线上 jtdata 根目录；只用来替换源码里的路径、拦住往里写 [CF_JTDATA_HOME]")
    ap.add_argument("--train-root", default=env("TRAIN_ROOT"),
                    help="线上轨迹根目录（含 ds_trajectory_input），只读，每次起报取第一份；缺省 <algo-home>/data/train [TRAIN_ROOT]")
    ap.add_argument("--log-dir", default=env("CF_LOG_DIR"), help="multi_infer 日志目录，缺省 --out/logs [CF_LOG_DIR]")
    ap.add_argument("--rules", default=env("CF_RULES"),
                    help="规则文件路径（含 RULES），缺省用 multi_infer 自己导入的那份 [CF_RULES]")
    ap.add_argument("--engine", default=env("CF_ENGINE"),
                    help="聚合引擎文件路径（含 aggregate_features），缺省用 multi_infer 自己的 [CF_ENGINE]")
    ap.add_argument("--force", action="store_true", help="已有结果也重跑")
    a = ap.parse_args(argv)
    if not a.out:
        ap.error("需要 --out（或环境变量 CF_OUT）")
    cfg = Config(out=a.out, predict_type=a.predict_type, report_times=a.report_time, sources=a.sources,
                 scope=a.cf_scope, baseline=not a.no_baseline, infer_dir=a.infer_dir or BUNDLED_INFER,
                 algo_home=a.algo_home, jtdata_home=a.jtdata_home, train_root=a.train_root, log_dir=a.log_dir, rules=a.rules,
                 engine=a.engine, force=a.force)
    try:
        s = run(cfg)
    except Exception as e:                                   # noqa: BLE001 —— 兜底：回测是附属功能，只返回码，不抛到日报
        log(f"[warn] 回测异常退出: {type(e).__name__}: {e}")
        traceback.print_exc()
        return 2
    for t, g, why in s.failed:
        log(f"[warn] 失败 {t} {g}: {why}")
    for e in s.errors:
        log(f"[warn] {e}")
    return s.exit_code


if __name__ == "__main__":
    sys.exit(main())
