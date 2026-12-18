#!/usr/bin/env bash
# 单次短期正式数据分析。每日短期+超短期请用 run_daily.sh，网页用 generate_report.py。
# INPUT=/data/input PREDICT="/data/station /data/province" HIST_ROOT=/data/truth bash run_short.sh --windows D+1
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
# 兼容以前的 basic 调用方式。
if [ "${1:-}" = "basic" ]; then shift; fi
[ -n "${INPUT:-}" ] || { echo "run_short.sh: 需要 INPUT=<input 目录或文件>" >&2; exit 2; }
# shellcheck disable=SC2086
"$PY" station_analysis_short.py --input "$INPUT" ${PREDICT:+--predict $PREDICT} \
    ${HIST_ROOT:+--hist-root "$HIST_ROOT"} \
    ${PLOT_FIELDS:+--plot-fields "$PLOT_FIELDS"} \
    ${METRIC_MODEL_STATION:+--metric-model-station "$METRIC_MODEL_STATION"} \
    ${METRIC_MODEL_PROV:+--metric-model-prov "$METRIC_MODEL_PROV"} \
    --out-dir "${OUT:-station_analysis_out}" "$@"
