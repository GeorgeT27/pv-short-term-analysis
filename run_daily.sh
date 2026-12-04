#!/usr/bin/env bash
# 每日例行：按今天 T 推出 3 个任务，历史目录保留。
#   短期·新报告   起报日 T-2   只生成 D+1
#   短期·历史更新 起报日 T-5   更新 D+1、补充 D+4
#   超短期        起报日 T-1
# 任一任务失败不影响其余任务；结尾打印汇总，有失败则退出码 1。
# 下面 CONFIG 均可用同名环境变量覆盖，例：TODAY=2026-11-11 HIST_ROOT=/data/qy/63/1002 ./run_daily.sh
cd "$(dirname "$0")"

# ------------------------------------------------------------------ CONFIG
TRAIN_ROOT=${TRAIN_ROOT:-/home/nfdw/nuoya/data/train}
AREA=${AREA:-province_guangxi_solar}
HIST_ROOT=${HIST_ROOT:-}                       # 南网宽表根目录（含 YYYY-MM-DD 文件夹那层）【必填】
COVARIATE_REAL_TMPL=${COVARIATE_REAL_TMPL:-}   # 旧格式 input 路径模板，{date} 占位 YYYY-MM-DD；留空不画 GHI 真值
OUT=${OUT:-daily_out}
METRIC_MODEL_STATION_SHORT=${METRIC_MODEL_STATION_SHORT:-TransformersAdaptedM1Model_B}
METRIC_MODEL_PROV_SHORT=${METRIC_MODEL_PROV_SHORT:-TransformersAdaptedM1Model_B}
METRIC_MODEL_STATION_ULTRA=${METRIC_MODEL_STATION_ULTRA:-TransformersAdaptedTimesFM3Model}
METRIC_MODEL_PROV_ULTRA=${METRIC_MODEL_PROV_ULTRA:-TransformersAdaptedTimesFM3Model}
TODAY=${TODAY:-$(TZ=Asia/Shanghai date +%Y-%m-%d)}
SHORT_EXTRA_ARGS=${SHORT_EXTRA_ARGS:-}        # 原样追加给短期脚本，如 --drop-night
ULTRA_EXTRA_ARGS=${ULTRA_EXTRA_ARGS:-}
PY=${PY:-python3}
# ------------------------------------------------------------------

[ -n "$HIST_ROOT" ] || echo "run_daily.sh: [warn] HIST_ROOT 未设置 -> 功率真值读不到，只画预测"

days_ago() { "$PY" -c "import datetime as d,sys; print((d.date.fromisoformat(sys.argv[1]) - d.timedelta(days=int(sys.argv[2]))).isoformat())" "$TODAY" "$1"; }
NEW=$(days_ago 2); REFRESH=$(days_ago 5); ULTRA=$(days_ago 1); ULTRA_PREV=$(days_ago 2)

dir_of() { echo "$TRAIN_ROOT/$1/area=$AREA/predict_type=$2/date=$3"; }
cov_of() { [ -n "$COVARIATE_REAL_TMPL" ] && echo "${COVARIATE_REAL_TMPL//\{date\}/$1}"; }
ymd() { echo "${1//-/}"; }

SUMMARY=()
FAILED=0
HTML_ARGS=()
record() {   # record <任务名> <日期> <退出码> <产物目录>
    if [ "$3" -eq 0 ]; then SUMMARY+=("OK    $1  $2  $4"); else SUMMARY+=("FAIL  $1  $2  (exit $3)"); FAILED=1; fi
}

short_task() {   # short_task <任务名> <起报日> <窗口列表>
    local name=$1 D=$2 windows=$3
    local cov; cov=$(cov_of "$D")
    echo; echo "==> [$name] 起报日 ${D}，窗口 ${windows}"
    # shellcheck disable=SC2086
    "$PY" station_analysis_short.py \
        --input "$(dir_of ds_trajectory_input short "$D")" \
        --predict "$(dir_of ds_trajectory_pred_short_station short "$D")" "$(dir_of ds_trajectory_pred_short_prov short "$D")" \
        --metric-model-station "$METRIC_MODEL_STATION_SHORT" --metric-model-prov "$METRIC_MODEL_PROV_SHORT" \
        ${cov:+--covariate-real "$cov"} ${HIST_ROOT:+--hist-root "$HIST_ROOT"} \
        --date "$D" --out-dir "$OUT/short" $SHORT_EXTRA_ARGS --windows "$windows"
    local rc=$?
    record "$name" "$D" "$rc" "$OUT/short/$(ymd "$D")"
    if [ "$rc" -ne 0 ]; then
        HTML_ARGS+=(--failure "$name $D failed (exit $rc)")
        # 只排除本任务负责的窗口；失败不能隐藏该起报日其他已有窗口。
        local window
        for window in ${windows//,/ }; do
            HTML_ARGS+=(--exclude "short/$(ymd "$D")/$window")
        done
    fi
}

short_task "short-new" "$NEW" D+1
short_task "short-refresh" "$REFRESH" D+1,D+4

echo; echo "==> [ultra] 分析日 $ULTRA"
COV_U=()
if [ -n "$COVARIATE_REAL_TMPL" ]; then COV_U=(--covariate-real "$(cov_of "$ULTRA_PREV")" "$(cov_of "$ULTRA")"); fi
# shellcheck disable=SC2086
"$PY" station_analysis_ultra_short.py \
    --input-dir "$(dir_of ds_trajectory_input ultra_short "$ULTRA")" \
    --predict-dir "$(dir_of ds_trajectory_pred_ultra_short_station ultra_short "$ULTRA")" \
                  "$(dir_of ds_trajectory_pred_ultra_short_prov ultra_short "$ULTRA")" \
    --date "$ULTRA" --metric-model-station "$METRIC_MODEL_STATION_ULTRA" --metric-model-prov "$METRIC_MODEL_PROV_ULTRA" \
    ${COV_U[@]+"${COV_U[@]}"} ${HIST_ROOT:+--hist-root "$HIST_ROOT"} --out-dir "$OUT/ultra" $ULTRA_EXTRA_ARGS
ULTRA_RC=$?
record "ultra" "$ULTRA" "$ULTRA_RC" "$OUT/ultra/$(ymd "$ULTRA")"
if [ "$ULTRA_RC" -ne 0 ]; then
    HTML_ARGS+=(--failure "ultra $ULTRA failed (exit $ULTRA_RC)" --exclude "ultra/$(ymd "$ULTRA")")
fi

"$PY" generate_report.py --out-dir "$OUT" --today "$TODAY" --area "$AREA" "${HTML_ARGS[@]}"
record "html" "$TODAY" $? "$OUT"

echo; echo "==> 汇总（TODAY=${TODAY}）"
for line in "${SUMMARY[@]}"; do echo "    $line"; done
exit $FAILED
