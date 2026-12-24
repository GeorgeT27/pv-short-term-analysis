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

# 场站实测 GHI：<根目录>/YYYYMMDD/guangxi_YYYYMMDD_plants_ghi.parquet 的 final_ghi，画进 GHI 图的历史 7 天和预测侧，只画不打分。
# 从起报前 7 天读到预测结束，一天一份；省级用各站平均。缺文件只告警；设成 '' = 不画。
export GHI_REAL_ROOT='/jtdata/products/govern_data/ghi'

export OUT='/实际路径/日报输出'

# 填 parquet 中实际的模型列名；只决定打分模型，默认仍绘制全部模型。
export METRIC_MODEL_STATION_SHORT='场站短期模型列名'
export METRIC_MODEL_PROV_SHORT='省级短期模型列名'
export METRIC_MODEL_STATION_ULTRA='场站超短期模型列名'
export METRIC_MODEL_PROV_ULTRA='省级超短期模型列名'

# 每张图画哪些气象曲线：一行一张图，“图名 = 字段1, 字段2”，行首加 # 就不画。要多画一条，把字段名加进来即可。
# 只写历史字段名，预测自动用同名加 _predict 的列。PNG 和网页都按这里画；改完后新跑的结果才有新曲线。
# 聚合规则（pvcore/weather_aggregation_rules_v2_1.py，运行时自动执行）生成的字段：
#   general_GHI / general_TEMP                     三个来源合并后的结果
#   GDFS_JTHFGNED_MID_JTNWQISX_GHI / ..._TEMP      GDFS，9 个格点的中位数
#   EC_JTKRD7RO_GHI / EC_JTKRD7RO_TEMP             EC，9 个格点的中位数
#   solar_southern_GHI / solar_southern_TEMP       没有参与合并，数据里有才画得出来
# input 里本来就有的列也能直接写：GHI_SOLARGIS、TEMP_SOLARGIS、EC_JTKRD7RO_GHI_p13（单个格点）等。
export PLOT_FIELDS='
GHI  = general_GHI, GDFS_JTHFGNED_MID_JTNWQISX_GHI, EC_JTKRD7RO_GHI, GHI_SOLARGIS
TEMP = general_TEMP, GDFS_JTHFGNED_MID_JTNWQISX_TEMP, EC_JTKRD7RO_TEMP, TEMP_SOLARGIS
# 风速 = WS_SOLARGIS
'
# 分析侧用线上 v5_1g 规则时（下面 WEATHER_RULES_* 指向它），各气象源是这些字段，回测各组的综合线也要靠它们重算：
# GHI  = general_GHI, solar_southern_GHI, solar_southern_v1_2_GHI, solar_southern_v2_GHI, solargis_nuoya_GHI, ec_nuoya_GHI_p1, gdfs_nuoya_GHI_p1
# TEMP = general_TEMP, solar_southern_TEMP, solar_southern_v2_TEMP, solargis_nuoya_TEMP, ec_nuoya_TEMP_p1, gdfs_nuoya_TEMP_p1

# 分析侧聚合规则 / 引擎（画 general_* 用）。空 = pvcore 自带的 v2_1；想和线上推理一致可指向 nuoya 的文件。
# 开回测（CF_ENABLE=1）时建议指向线上规则：回测每组的综合线按该组规则对源字段（如 solar_southern_GHI）重新聚合，
# v2_1 不生成这些字段时只能用其余字段聚合（日志里有 [warn]）。例如：
#   WEATHER_RULES_SHORT='/home/nfdw/nuoya/weather_aggregation_rules_short_v5_1g.py'
export WEATHER_RULES_SHORT=''
export WEATHER_RULES_ULTRA=''
export WEATHER_ENGINE=''

# ---- 回测重推（backtest）：换一组气象源把某次起报再推一遍，结果以虚线画进同一张图（原线标 online），只画不打分。
# 输入是线上当时存下的轨迹：TRAIN_ROOT 下 ds_trajectory_input，每次起报取第一份，不重新取数。
# 日志会逐组列出气象源在轨迹里有没有、全不全；缺源的组记失败、不画，不会静默走兜底模型。
# 回测任何一步失败只在汇总里记 WARN，不影响日报和退出码。所有写出都在 CF_OUT（放在线上目录里会被拒绝），推理的输出路径全部改到这里。
export CF_ENABLE='0'                          # 1 = 开
export CF_PY=''                               # 能跑 multi_infer.py 的 python（需要 torch 等），空 = 同 PY
# 气象源组：';' 分组（每组重推一次），',' 组内多源（按规则原方法聚合），'@hist|future|both' 替换范围。
# 可选源：solar_southern  solar_southern_v1_2（只有 GHI，TEMP 回退线上字段）  solar_southern_v2  solargis_nuoya(solargis)  ec_nuoya(ec)  gdfs_nuoya(gdfs)
# 另外每次自动带一组 baseline（规则原样），应与线上预测基本重合，不重合说明调用链有问题；CF_NO_BASELINE='1' 关掉。
export CF_SOURCES='solargis@future ; ec,gdfs@future'
export CF_SCOPE='future'                      # 组里没写 @ 时的范围
export CF_NO_BASELINE='0'
export CF_ALGO_HOME='/home/nfdw/nuoya'        # 算法 home（algo/、checkpoints）
export CF_INFER_DIR=''                        # multi_infer.py 所在目录；空 = 本项目的 nuoya_infer/，其余代码仍从 CF_ALGO_HOME 导入
export CF_JTDATA_HOME='/jtdata/products'      # 线上 jtdata 根目录，不会往里写
export CF_RULES_SHORT=''                      # 重推用的规则文件；空 = multi_infer 自己导入的（线上 v5_1g）
export CF_RULES_ULTRA=''
export CF_ENGINE=''                           # 重推用的聚合引擎；空 = multi_infer 自己的
export CF_ULTRA_TIMES='02:15..19:45'          # 超短期重推哪些起报（步长 15min），如 00:00..23:45；设成 '' = 只回测短期
export CF_OUT=''                              # 空 = $OUT/backtest
export CF_LOG_DIR=''                          # 空 = $CF_OUT/logs
export CF_EXTRA_ARGS=''                       # 原样追加给 backtest_infer.py，如 --force
export CF_TIMEOUT='14400'                     # 每次回测最多跑几秒，超时只记 WARN；0 = 不限

# 可以改为虚拟环境 Python 的绝对路径。
export PY='python3'

# 默认北京时间当天；补跑时改成固定日期，例如 '2026-11-11'。
# TODAY 是运行日期，分析日期由 run_daily.sh 自动推算。
export TODAY="$(TZ=Asia/Shanghai date +%Y-%m-%d)"

# 可选参数；例如不生成逐站 PNG（不影响网页，网页不用 PNG）：
# SHORT_EXTRA_ARGS='--no-station-plots' / ULTRA_EXTRA_ARGS='--no-plots'
export SHORT_EXTRA_ARGS=''
export ULTRA_EXTRA_ARGS=''
# ---------------- 配置区结束 ----------------

# 避免忘记替换示例值就运行。
for name in HIST_ROOT OUT METRIC_MODEL_STATION_SHORT METRIC_MODEL_PROV_SHORT METRIC_MODEL_STATION_ULTRA METRIC_MODEL_PROV_ULTRA; do
    case "${!name}" in
        *实际路径*|*模型列名*)
            printf '请先修改 start_daily.sh 中的 %s（当前还是示例值）。\n' "$name" >&2
            exit 2
            ;;
    esac
done
exec bash ./run_daily.sh
