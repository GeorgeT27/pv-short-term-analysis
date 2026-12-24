#!/usr/bin/env bash
# 每日例行：按今天 T 推出 3 个任务，历史目录保留。
#   短期·新报告   起报日 T-2   只生成 D+1
#   短期·历史更新 起报日 T-5   更新 D+1、补充 D+4
#   超短期        起报日 T-1
# 任一任务失败不影响其余任务；结尾打印汇总，有失败则退出码 1。
# CF_ENABLE=1 时先用 backtest_infer.py 回测重推（线上当时的轨迹 + 指定气象源组），再把回测线画进同一张图；
# 回测任何一步失败只记 WARN，不影响分析任务，也不影响退出码。
# 这里只更新 short/ 与 ultra/ 文件夹，不出网页。看某个起报日：python3 generate_report.py --out-dir <OUT> --date YYYY-MM-DD
# 下面 CONFIG 均可用同名环境变量覆盖，例：TODAY=2026-11-11 HIST_ROOT=/data/qy/63/1002 ./run_daily.sh
cd "$(dirname "$0")"

# ------------------------------------------------------------------ CONFIG
TRAIN_ROOT=${TRAIN_ROOT:-/home/nfdw/nuoya/data/train}
AREA=${AREA:-province_guangxi_solar}
HIST_ROOT=${HIST_ROOT:-}                       # 南网宽表根目录（含 YYYY-MM-DD 文件夹那层）【必填】
GHI_REAL_ROOT=${GHI_REAL_ROOT-/jtdata/products/govern_data/ghi}   # 实测 GHI（含 YYYYMMDD 文件夹那层）；设成空 = 不画
OUT=${OUT:-daily_out}
METRIC_MODEL_STATION_SHORT=${METRIC_MODEL_STATION_SHORT:-TransformersAdaptedM1Model_B}
METRIC_MODEL_PROV_SHORT=${METRIC_MODEL_PROV_SHORT:-TransformersAdaptedM1Model_B}
METRIC_MODEL_STATION_ULTRA=${METRIC_MODEL_STATION_ULTRA:-TransformersAdaptedTimesFM3Model}
METRIC_MODEL_PROV_ULTRA=${METRIC_MODEL_PROV_ULTRA:-TransformersAdaptedTimesFM3Model}
TODAY=${TODAY:-$(TZ=Asia/Shanghai date +%Y-%m-%d)}
PLOT_FIELDS=${PLOT_FIELDS:-}                  # 每张图画哪些气象字段，写法见 start_daily.sh；空 = general_GHI / general_TEMP
SHORT_EXTRA_ARGS=${SHORT_EXTRA_ARGS:-}        # 原样追加给短期脚本，如 --drop-night
ULTRA_EXTRA_ARGS=${ULTRA_EXTRA_ARGS:-}
PY=${PY:-python3}
WEATHER_RULES_SHORT=${WEATHER_RULES_SHORT:-}  # 分析侧聚合规则文件路径（画 general_* 用）；空 = pvcore 自带 v2_1
WEATHER_RULES_ULTRA=${WEATHER_RULES_ULTRA:-}
WEATHER_ENGINE=${WEATHER_ENGINE:-}            # 分析侧聚合引擎文件路径；空 = pvcore 自带
# ---- 回测重推（backtest），写法与含义见 start_daily.sh
CF_ENABLE=${CF_ENABLE:-0}                     # 1 = 开
CF_PY=${CF_PY:-$PY}                           # 能 import torch / multi_infer 依赖的 python
CF_OUT=${CF_OUT:-$OUT/backtest}               # 回测产物（沙箱），线上目录不会被写
CF_SOURCES=${CF_SOURCES:-}                    # 气象源组："solargis@future ; ec,gdfs@hist"
CF_SCOPE=${CF_SCOPE:-future}                  # 组里没写 @ 时的范围：hist / future / both
CF_NO_BASELINE=${CF_NO_BASELINE:-0}           # 1 = 不跑 baseline（规则原样重推）
CF_INFER_DIR=${CF_INFER_DIR:-}                # multi_infer.py 所在目录；空 = 本项目的 nuoya_infer/
CF_ALGO_HOME=${CF_ALGO_HOME:-/home/nfdw/nuoya}
CF_JTDATA_HOME=${CF_JTDATA_HOME:-/jtdata/products}
CF_LOG_DIR=${CF_LOG_DIR:-}                    # 空 = $CF_OUT/logs
CF_RULES_SHORT=${CF_RULES_SHORT:-}            # 重推用的规则文件；空 = multi_infer 自己导入的（线上 v5_1g）
CF_RULES_ULTRA=${CF_RULES_ULTRA:-}
CF_ENGINE=${CF_ENGINE:-}                      # 重推用的聚合引擎；空 = multi_infer 自己的
CF_ULTRA_TIMES=${CF_ULTRA_TIMES-02:15..19:45}   # 超短期重推哪些起报（步长 15min），如 00:00..23:45；设成空 = 只回测短期
CF_EXTRA_ARGS=${CF_EXTRA_ARGS:-}              # 原样追加给 backtest_infer.py，如 --force
CF_TIMEOUT=${CF_TIMEOUT:-14400}               # 每次回测最多跑几秒，超时记 WARN 继续日报（下次自动接着跑没跑完的）；0 = 不限
# ------------------------------------------------------------------

[ -n "$HIST_ROOT" ] || echo "run_daily.sh: [warn] HIST_ROOT 未设置 -> 功率真值读不到，只画预测"

days_ago() { "$PY" -c "import datetime as d,sys; print((d.date.fromisoformat(sys.argv[1]) - d.timedelta(days=int(sys.argv[2]))).isoformat())" "$TODAY" "$1"; }
NEW=$(days_ago 2) && REFRESH=$(days_ago 5) && ULTRA=$(days_ago 1) || {
    echo "run_daily.sh: 算不出起报日，请检查 TODAY=${TODAY}（应为 YYYY-MM-DD）和 PY=${PY}" >&2; exit 2; }

dir_of() { echo "$TRAIN_ROOT/$1/area=$AREA/predict_type=$2/date=$3"; }
ymd() { echo "${1//-/}"; }

SUMMARY=()
FAILED=0
record() {   # record <任务名> <日期> <退出码> <产物目录>
    if [ "$3" -eq 0 ]; then SUMMARY+=("OK    $1  $2  $4"); else SUMMARY+=("FAIL  $1  $2  (exit $3)"); FAILED=1; fi
}

BT_ROOT_ARG=()
ULTRA_BT_ROOT_ARG=()
if [ "$CF_ENABLE" = "1" ]; then
    BT_ROOT_ARG=(--backtest-root "$CF_OUT")
    if [ -n "$CF_ULTRA_TIMES" ]; then ULTRA_BT_ROOT_ARG=(--backtest-root "$CF_OUT"); fi
fi
backtest_task() {   # backtest_task <short|ultra_short> <起报日> <起报时刻...>；失败只记 WARN
    [ "$CF_ENABLE" = "1" ] || return 0
    local pt=$1 D=$2; shift 2
    local rules=$CF_RULES_SHORT; [ "$pt" = "ultra_short" ] && rules=$CF_RULES_ULTRA
    local base=(); [ "$CF_NO_BASELINE" = "1" ] && base=(--no-baseline)
    echo; echo "==> [backtest-$pt] 起报日 ${D}，组 [${CF_SOURCES:-仅 baseline}]"
    local limit=(); [ "${CF_TIMEOUT:-0}" != "0" ] && command -v timeout >/dev/null && limit=(timeout "$CF_TIMEOUT")
    # shellcheck disable=SC2086
    "${limit[@]}" "$CF_PY" backtest_infer.py --out "$CF_OUT" --predict-type "$pt" --report-time "$@" \
        --sources "$CF_SOURCES" --cf-scope "$CF_SCOPE" "${base[@]}" \
        --algo-home "$CF_ALGO_HOME" --jtdata-home "$CF_JTDATA_HOME" --train-root "$TRAIN_ROOT" \
        ${CF_INFER_DIR:+--infer-dir "$CF_INFER_DIR"} ${CF_LOG_DIR:+--log-dir "$CF_LOG_DIR"} \
        ${rules:+--rules "$rules"} ${CF_ENGINE:+--engine "$CF_ENGINE"} $CF_EXTRA_ARGS
    local rc=$?
    if [ "$rc" -eq 0 ]; then SUMMARY+=("OK    backtest-$pt  $D  $CF_OUT")
    elif [ "$rc" -eq 124 ]; then SUMMARY+=("WARN  backtest-$pt  $D  (超时 ${CF_TIMEOUT}s，已跑完的组照画，下次接着跑)")
    else SUMMARY+=("WARN  backtest-$pt  $D  (exit $rc，图上缺的组不画，日志见上)"); fi
    return 0
}

short_task() {   # short_task <任务名> <起报日> <窗口列表>
    local name=$1 D=$2 windows=$3
    echo; echo "==> [$name] 起报日 ${D}，窗口 ${windows}"
    # shellcheck disable=SC2086
    "$PY" station_analysis_short.py \
        --input "$(dir_of ds_trajectory_input short "$D")" \
        --predict "$(dir_of ds_trajectory_pred_short_station short "$D")" "$(dir_of ds_trajectory_pred_short_prov short "$D")" \
        --metric-model-station "$METRIC_MODEL_STATION_SHORT" --metric-model-prov "$METRIC_MODEL_PROV_SHORT" \
        ${HIST_ROOT:+--hist-root "$HIST_ROOT"} ${GHI_REAL_ROOT:+--ghi-real-root "$GHI_REAL_ROOT"} ${PLOT_FIELDS:+--plot-fields "$PLOT_FIELDS"} \
        ${WEATHER_RULES_SHORT:+--weather-rules "$WEATHER_RULES_SHORT"} ${WEATHER_ENGINE:+--weather-engine "$WEATHER_ENGINE"} \
        "${BT_ROOT_ARG[@]}" --date "$D" --out-dir "$OUT/short" $SHORT_EXTRA_ARGS --windows "$windows"
    record "$name" "$D" $? "$OUT/short/$(ymd "$D")"
}

# 回测：已跑过的 (起报, 组) 自动跳过，所以历史更新那天通常直接复用三天前的结果
backtest_task short "$NEW" "$NEW 10:00"
short_task "short-new" "$NEW" D+1
backtest_task short "$REFRESH" "$REFRESH 10:00"
short_task "short-refresh" "$REFRESH" D+1,D+4
if [ -n "$CF_ULTRA_TIMES" ]; then
    backtest_task ultra_short "$ULTRA" "$ULTRA ${CF_ULTRA_TIMES}/15min"
elif [ "$CF_ENABLE" = "1" ]; then
    echo; echo "==> [backtest-ultra_short] CF_ULTRA_TIMES 为空 -> 只回测短期，超短期不重推"
fi

echo; echo "==> [ultra] 分析日 $ULTRA"
# shellcheck disable=SC2086
"$PY" station_analysis_ultra_short.py \
    --input-dir "$(dir_of ds_trajectory_input ultra_short "$ULTRA")" \
    --predict-dir "$(dir_of ds_trajectory_pred_ultra_short_station ultra_short "$ULTRA")" \
                  "$(dir_of ds_trajectory_pred_ultra_short_prov ultra_short "$ULTRA")" \
    --date "$ULTRA" --metric-model-station "$METRIC_MODEL_STATION_ULTRA" --metric-model-prov "$METRIC_MODEL_PROV_ULTRA" \
    ${HIST_ROOT:+--hist-root "$HIST_ROOT"} ${GHI_REAL_ROOT:+--ghi-real-root "$GHI_REAL_ROOT"} ${PLOT_FIELDS:+--plot-fields "$PLOT_FIELDS"} \
    ${WEATHER_RULES_ULTRA:+--weather-rules "$WEATHER_RULES_ULTRA"} ${WEATHER_ENGINE:+--weather-engine "$WEATHER_ENGINE"} \
    "${ULTRA_BT_ROOT_ARG[@]}" --out-dir "$OUT/ultra" $ULTRA_EXTRA_ARGS
record "ultra" "$ULTRA" $? "$OUT/ultra/$(ymd "$ULTRA")"

echo; echo "==> 汇总（TODAY=${TODAY}）"
for line in "${SUMMARY[@]}"; do echo "    $line"; done
echo; echo "看网页：$PY generate_report.py --out-dir \"$OUT\" --date <起报日>"
exit $FAILED
