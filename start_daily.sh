#!/usr/bin/env bash
# 日常使用：修改下面配置，然后执行 bash start_daily.sh。
# 推荐填写绝对路径；相对路径按本脚本所在目录解析。
set -euo pipefail
cd "$(dirname "$0")"

# ---------------- 只需修改此配置区 ----------------
export TRAIN_ROOT='/home/nfdw/nuoya/data/train'
export AREA='province_guangxi_solar'

# 必填：南网宽表根目录，指到包含 YYYY-MM-DD 文件夹的那层。
export HIST_ROOT='/实际路径/products/data/qy/63/1002'

# 可选：旧 input 路径模板，保留 {date}，脚本自动替换日期。
# 没有这份数据时改成空字符串 ''，未来 GHI 真值线不画。
export COVARIATE_REAL_TMPL='/实际路径/旧input/date={date}'
export OUT='/实际路径/日报输出'

# 填 parquet 中实际的模型列名；只决定打分模型，默认仍绘制全部模型。
export METRIC_MODEL_STATION_SHORT='场站短期模型列名'
export METRIC_MODEL_PROV_SHORT='省级短期模型列名'
export METRIC_MODEL_STATION_ULTRA='场站超短期模型列名'
export METRIC_MODEL_PROV_ULTRA='省级超短期模型列名'

# 可以改为虚拟环境 Python 的绝对路径。
export PY='python3'

# 默认北京时间当天；补跑时改成固定日期，例如 '2026-11-11'。
# TODAY 是日报日期，分析日期由 run_daily.sh 自动推算。
export TODAY="$(TZ=Asia/Shanghai date +%Y-%m-%d)"

# 可选参数；例如不生成逐站 PNG（仍生成 HTML）：
# SHORT_EXTRA_ARGS='--no-station-plots' / ULTRA_EXTRA_ARGS='--no-plots'
export SHORT_EXTRA_ARGS=''
export ULTRA_EXTRA_ARGS=''
# ---------------- 配置区结束 ----------------

# 避免忘记替换示例值就运行。
for name in HIST_ROOT COVARIATE_REAL_TMPL OUT METRIC_MODEL_STATION_SHORT METRIC_MODEL_PROV_SHORT METRIC_MODEL_STATION_ULTRA METRIC_MODEL_PROV_ULTRA; do
    case "${!name}" in
        *实际路径*|*模型列名*)
            printf '请先修改 start_daily.sh 中的 %s（当前还是示例值）。\n' "$name" >&2
            exit 2
            ;;
    esac
done
exec bash ./run_daily.sh
