# 短期 / 超短期光伏预测每日分析

每天运行三组任务，生成四份分析快照：T−2 的 D+1，T−5 的 D+1 和 D+4，T−1 的超短期。

> **完全自包含**：只依赖 `pandas / numpy / pyarrow / matplotlib`。把两个入口脚本、`run_daily.sh` 连同 `pvcore/` 一起拷到任何机器都能跑。

## 每天做什么

今天 = T，按北京时间计算。例 T = **2026-11-18**：

| 任务 | 起报日 | 产物 | 说明 |
|---|---|---|---|
| 短期·新报告 | T−2 = 11-16 | `short/20261116/D+1/` | 只跑 D+1，不顺带生成 D+4 |
| 短期·历史更新 | T−5 = 11-13 | `short/20261113/D+1/`、`short/20261113/D+4/` | 更新 D+1，补充或刷新 D+4 |
| 超短期 | T−1 = 11-17 | `ultra/20261117/` | 分析该起报日全天 |

三天后 11-21：生成 11-19 D+1，更新 11-16 D+1 并补充 11-16 D+4，生成 11-20 超短期。每次只重写上述任务负责的目录，其他历史结果保留。分数是否可用取决于实际真值，不能用“已生成快照”代替“真值已齐”。

日调度显式传入窗口，`SHORT_EXTRA_ARGS` 中的 `--windows` 不会改变该调度。

补跑旧报告日：`TODAY=2026-11-17 bash run_daily.sh`（`start_daily.sh` 会自己设置 TODAY，补跑请改其中配置或直接用 `run_daily.sh`）。

窗口：起报 D 10:00；D+1 = `[D+1 00:00, D+2 00:00)`，D+4 = `[D+4 00:00, D+5 00:00)`。

```bash
HIST_ROOT=/path/to/products/data/qy/63/1002 \
METRIC_MODEL_STATION_SHORT=TransformersAdaptedM1Model_B METRIC_MODEL_PROV_SHORT=TransformersAdaptedM1Model_B \
METRIC_MODEL_STATION_ULTRA=TransformersAdaptedTimesFM3Model METRIC_MODEL_PROV_ULTRA=TransformersAdaptedTimesFM3Model \
./run_daily.sh
```

`run_daily.sh` 顶部 CONFIG 段的每一项都可用同名环境变量覆盖（`start_daily.sh` 里每项都有注释）。任一任务失败不影响其余任务，结尾打印汇总，有失败则退出码 1；回测失败只记 WARN，不影响退出码。

| 变量 | 缺省 | 作用 |
|---|---|---|
| `TRAIN_ROOT` | `/home/nfdw/nuoya/data/train` | 线上 input / 预测根目录（只读） |
| `AREA` | `province_guangxi_solar` | 区域分区名 |
| `HIST_ROOT` | 空（必填） | 南网宽表根目录；空则只告警，只画预测、不打分 |
| `GHI_REAL_ROOT` | `/jtdata/products/govern_data/ghi` | 实测 GHI 根目录；设成空 = 不画。缺文件只告警 |
| `OUT` | `daily_out` | 输出目录 |
| `METRIC_MODEL_STATION_SHORT` / `_PROV_SHORT` / `_STATION_ULTRA` / `_PROV_ULTRA` | 见脚本 | 打分模型列名 |
| `TODAY` | 北京时间当天 | 运行日期，补跑某天用 |
| `PY` | `python3` | 分析用的 python |
| `SHORT_EXTRA_ARGS` / `ULTRA_EXTRA_ARGS` | 空 | 原样透传给分析脚本，如 `--drop-night`、`--no-plots` |
| `PLOT_FIELDS` | 空（= `general_GHI` / `general_TEMP` 两张图） | 每张图画哪些气象字段，写法见 `start_daily.sh` |
| `WEATHER_RULES_SHORT` / `WEATHER_RULES_ULTRA` | 空（= `pvcore/weather_aggregation_rules_v2_1.py`） | 分析侧气象聚合规则文件 |
| `WEATHER_ENGINE` | 空（= pvcore 自带） | 分析侧聚合引擎文件 |
| `CF_ENABLE` | `0` | `1` = 开回测重推（见下文“回测重推”一节） |
| `CF_PY` | 同 `PY` | 能跑 multi_infer 的 python（需要 torch） |
| `CF_SOURCES` | 空（= 只跑 baseline） | 气象源组：`;` 分组、`,` 组内多源、`@hist/future/both` 替换范围 |
| `CF_SCOPE` | `future` | 组里没写 `@` 时的替换范围 |
| `CF_NO_BASELINE` | `0` | `1` = 不跑 baseline 组 |
| `CF_ALGO_HOME` | `/home/nfdw/nuoya` | 算法 home（`algo/`、checkpoints） |
| `CF_INFER_DIR` | 空（= 本项目的 `nuoya_infer/`） | `multi_infer.py` 所在目录；其余代码（规则、聚合引擎、模型、编排）都从 `CF_ALGO_HOME` 导入 |
| `CF_JTDATA_HOME` | `/jtdata/products` | 线上 jtdata 根目录；只用来替换源码里的路径、拦住往里写 |
| `CF_RULES_SHORT` / `CF_RULES_ULTRA` | 空（= multi_infer 自己导入的） | 回测用的规则文件 |
| `CF_ENGINE` | 空（= multi_infer 自己的） | 回测用的聚合引擎文件 |
| `CF_ULTRA_TIMES` | `02:15..19:45` | 超短期重推哪些起报（步长 15min）；设成空 = 只回测短期，超短期照常分析、不画回测线 |
| `CF_OUT` | `$OUT/backtest` | 回测沙箱目录，放在线上目录里会被拒绝 |
| `CF_LOG_DIR` | `$CF_OUT/logs` | multi_infer 日志目录 |
| `CF_TIMEOUT` | `14400` | 每次回测最多跑几秒，超时记 WARN；`0` = 不限 |
| `CF_EXTRA_ARGS` | 空 | 原样追加给 `backtest_infer.py`，如 `--force` |


## 数据来源

服务器路径前缀 `/home/nfdw/nuoya/data/train`，`area=province_guangxi_solar`：

| 用途 | 短期 | 超短期 |
|---|---|---|
| input（原始气象格点 + 历史功率 + 容量） | `ds_trajectory_input/…/predict_type=short/date={D}/` | `ds_trajectory_input/…/predict_type=ultra_short/date={D}/`（每次起报一份） |
| 预测·场站 | `ds_trajectory_pred_short_station/…/date={D}/` | `ds_trajectory_pred_ultra_short_station/…/date={D}/` |
| 预测·省级 | `ds_trajectory_pred_short_prov/…/date={D}/` | `ds_trajectory_pred_ultra_short_prov/…/date={D}/` |
| 功率真值 | 南网宽表 `HIST_ROOT` **最新**日期文件夹 | 同左 |

- 文件名 `YYYYMMDDHHMM_<批次>.parquet`，首段 = 起报时刻 = 表里 `timestamp_win`；同一起报多份取 `update_time` 最新。
- 历史 list 反向（`list[-1]` 落在 `timestamp_win`），预测 list 正向（首元素落在 `timestamp_win + 15min`）。
- input 读入后自动按 `pvcore/weather_aggregation_rules_v2_1.py` 聚合：先把 GDFS、EC 各自 9 个格点取中位数，再与 SolarGIS 取中位数得到 `general_GHI` / `general_TEMP`，预测列同名加 `_predict`。不用单独运行这个文件。
- 容量用 input 的 `cap_power_on_val`（不再需要 info.csv）。
- 实测 GHI：`{GHI_REAL_ROOT}/{YYYYMMDD}/guangxi_{YYYYMMDD}_plants_ghi.parquet` 的 `final_ghi`，按 `station_id` 对应场站，画进 GHI 图的历史侧和预测侧（网页叫“实测”，历史部分选“加上历史”才显示），只画不打分。从起报前 7 天读到窗口结束，一天一份；历史部分和输入里的历史一样长。省级用文件里全部场站的平均：每个时刻只算有值的站，不按容量加权。已出过的旧报告要重跑分析才有这条线。
- 南网宽表：`{HIST_ROOT}/{YYYY-MM-DD}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt`；站名含 `province` 的区域伪站读 `IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt`（`--hist-area-id` 选 AREAID）。宽表累积，最新文件夹含全部历史；`--truth-date` 可指定别的文件夹。`--hist-tjlx`：0 调度端 / 1 场站端（缺省）/ 2 限电标志。

## 每站图：每行一个变量，左历史、右未来

| 行 | 左：历史（到起报时刻） | 右：未来窗口 |
|---|---|---|
| GHI | `PLOT_FIELDS` 选的字段，缺省 `general_GHI` | 同名 `_predict`（无真值） |
| TEMP | `PLOT_FIELDS` 选的字段，缺省 `general_TEMP` | 同名 `_predict`（无真值） |
| Power | `observe_power_repaired`、`final_power`、`observe_power` | 全部模型线 vs 宽表真值，打分模型红线，标南网准确率 |

短期右列从 D 10:15 画到窗口末，窗口橙色高亮（D+4 图同时高亮 D+1）。超短期右列为 D 当天；左列历史取当天最早一份 ultra input，气象预测取各次起报的第 1 个点拼接。

### 选择画哪些曲线：`start_daily.sh` 的 `PLOT_FIELDS`

```bash
export PLOT_FIELDS='
GHI  = general_GHI, GDFS_JTHFGNED_MID_JTNWQISX_GHI, EC_JTKRD7RO_GHI, GHI_SOLARGIS
TEMP = general_TEMP
# 风速 = WS_SOLARGIS
'
```

- 一行一张图，`图名 = 字段1, 字段2`；行首加 `#` 就不画，多写一行就多一张图。单行写法用 `;` 隔开。
- 只写历史字段名，右图自动用同名加 `_predict` 的列；同一字段左右同色，同一张图里颜色不重复。
- 可选字段有两类：聚合规则的输出（`general_*`、`GDFS_…_GHI`、`EC_JTKRD7RO_GHI` 等），以及 input 原始列（`GHI_SOLARGIS`、`EC_JTKRD7RO_GHI_p13` 等）。要新的聚合字段，先在规则文件 `RULES` 里加规则，再写进 `PLOT_FIELDS`。
- 名字写错或数据里没有：照常运行，日志会提示哪个字段找不到，图上该线为空。
- `Power = observe_power` 可以挑选左图的历史功率；右图的模型用 `--pred-models` 挑选。
- 短期、超短期共用这份配置；单独运行脚本时用 `--plot-fields`。不写则只画 `general_GHI`、`general_TEMP`。
- **网页有什么画什么**：曲线在分析时写进 `report.json`，改配置后新跑的结果才会有新曲线，旧结果要重跑。

## 指标与产物

**短期**（`short/<起报日>/<D+1|D+4>/`）：
- `station_<站>.png`
- `station_power_rmse.csv`（场站）：`station, model, power_rmse, power_nrmse, nanwang_official_power, capacity, n_points, t_start, t_end`
- `province_power.csv`：省级伪站，同列
- `fleet_ranking.csv` + `fleet_overview.png`：场站排名（含南网 factor 扫描列），省级伪站不进排名

nRMSE = RMSE / `cap_power_on_val`；南网准确率 `(1 − sqrt(mean(((P−p)/max(P, 0.2C))²))) × 100%`，用窗口全部有效配对点（不受 `--drop-night` 影响）。

**超短期**（`ultra/<分析日>/`）：`stations/station_<站>.png`、`station_power_rmse.csv`（`…, nanwang_ultrashort, …`）、`province_power.csv`。

- 目标 t 的 16 个预测来自起报 `t−15min×k`（k=1..16）那份的第 k 个元素；起报只认当天 `[--issue-start, --issue-end]`（缺省 02:15–19:45）：范围外仅画图记 0（打分排除），范围内文件缺失记 NaN。
- 夜间（目标 t 不在 02:15–19:45）有效预测按 0 打分，缺失仍排除；画图保持原夜间展示。
- 画的曲线 = 16 个 lead 等权平均；`power_rmse/nrmse` 用这条曲线（`--drop-night` 生效）。
- `nanwang_ultrashort = (1 − mean_t mean_k |P(t) − p_k(t)| / max(P(t), 0.2C)) × 100%`，逐有效 lead、全天实际有效时刻（最多 96 点）。

**打分模型**：场站与省级分开指定（`--metric-model-station` / `--metric-model-prov`，站名含 `province` 用后者）。某站没有这一列 → 照画、不打分。`--pred-models A,B` 只画这些列。

## 缺数据不报错

- 一段缺 → 线断开；一列缺 → 图例写 `(no data)`；整个面板没线 → `no data`；一个站没数据 → 跳过它。
- 窗口真值还没进宽表 → 只画预测，日志 `truth not available ...`，不写功率 CSV。
- 路径不存在 / 读不动 → `[warn]` 后跳过该来源；单站异常 → `[error] station X` 后继续。
- 只有 input 整份读不到才退出码 1（`run_daily.sh` 会接着跑下一个任务）。

## 单独调用

```bash
python3 station_analysis_short.py --input <input 目录> --predict <场站目录> <省级目录> \
  --metric-model-station M1 --metric-model-prov M2 \
  --hist-root <宽表根> [--date 2026-11-08] [--windows D+1] [--out-dir out] \
  [--pred-models A,B] [--plot-fields "GHI = general_GHI, EC_JTKRD7RO_GHI"] [--truth-date YYYY-MM-DD] [--drop-night] [--worst-only N] [--no-station-plots] [--no-fleet]

python3 station_analysis_ultra_short.py --input-dir <ultra input 目录> --predict-dir <场站目录> <省级目录> \
  --date 2026-11-09 --metric-model-station M1 --metric-model-prov M2 \
  --hist-root <宽表根> [--issue-start 02:15 --issue-end 19:45] \
  [--plot-fields "GHI = general_GHI, EC_JTKRD7RO_GHI"]
```

## 回测重推（backtest）：换一组气象源，把某次起报再推一遍

输入是**线上当时存下的轨迹**：`TRAIN_ROOT/ds_trajectory_input/…/date=D/<起报>_<写入时刻>.parquet`。轨迹可能被刷新，同一次起报有多份时
取第一份（最早写入）。不重新取数，`handle()` 里的 `get_feature_store()` 会被跳过。每组只改 `general_GHI` / `general_TEMP`（及 `_predict`）
规则的字段，再调用线上 `multi_infer.py` 的 `handle()` 推理（`backtest`），所以差别只来自换气象。结果画进 PNG 和网页单站页的「反事实」：

三类线：**online**（线上当时的输入与预测，实线）、**backtest baseline**（规则不变，应与 online 基本重合；
不重合说明调用链有问题，或线上当天重跑过）、
**backtest <组>**（换了气象源组；它与 baseline 之差 = 换气象源的影响）。PNG 里回测线都是虚线，每组一种颜色，各图同组同色；网页的画法见下。

- GHI / TEMP 的综合线（`general_*`）：online 一条，**每组一条**。每组的综合线按该组实际用的规则（runner 写进 meta.json）
  对回测 input 的源字段重新聚合，与模型吃进去的一致——前提是分析侧规则能生成这些源字段，开回测时请把
  `WEATHER_RULES_SHORT` / `WEATHER_RULES_ULTRA` 指向线上 v5_1g（否则只用能找到的字段聚合，日志有 [warn]）。
- 单个气象源（协变量，`PLOT_FIELDS` 里选，见 `start_daily.sh` 里 v5_1g 字段的示例）：online 一条，回测一条，只有旧版网页（`--template classic`）能打开；PNG 和新版网页不画。
- 历史功率：`observe_power_repaired` 加一条回测线。
- 预测：每组每个模型一条 `<模型> (backtest <组>)`。PNG 只画打分模型和集成列 `observe_power_predict_update`；
  网页全部带上，见下。
- 网页单站页分「实时」和「反事实」（地址 `#station` / `#station/cf`）：
  - 实时只画线上轨迹和线上预测，没有回测线。
  - 反事实只画实际、线上原预测和各组的重推结果，一次看一个模型（缺省打分模型，可切换）；方案表同时是三张图的开关。
  - 气象按曲线数值去重：历史段、预测段分开比，数值相同的组只画一条，图例写几个方案共用。颜色 = 气象源；功率图的线型 = 换了哪一段。
  - baseline 与 online 一致时只写一句说明，不一致时单独列出、提醒，并改成各组都跟 baseline 比。
  - 表里的平均误差（MW）只算目标日有实际功率的点，和参照比时只用两条线都有的点；只用来比较方案，不是南网准确率。
- **只画不打分**：CSV、准确率、排名都只看线上预测，与没开回测时完全一样。

日常在 `start_daily.sh` 里设 `CF_ENABLE='1'` 和 `CF_SOURCES`。每天先重推再分析：短期新报告、短期历史更新各一次（10:00），
超短期 `CF_ULTRA_TIMES` 范围内每 15 分钟一次。已跑过的 (起报, 组) 自动跳过；换了规则 / 引擎文件要加 `CF_EXTRA_ARGS='--force'`。
旧版（重新取数）留下的结果会自动重跑，不用加。
**回测任何一步失败只在汇总里记 WARN**，
不影响日报，也不影响退出码；图上缺的组就不画。

气象源组写法：`;` 分组（每组重推一次），`,` 组内多源（按规则原方法聚合，v5_1g 是 mean），`@hist|future|both` 替换范围
（hist 换 `general_GHI` / `general_TEMP`，future 换 `*_predict`）。不写 `@` 用 `CF_SCOPE`（缺省 future）：

```bash
CF_SOURCES='solargis@future ; ec,gdfs@hist ; solar_southern,solar_southern_v2@both'
```

可选源：`solar_southern`、`solar_southern_v1_2`（只有 GHI）、`solar_southern_v2`、`solargis_nuoya`（简写 `solargis`）、
`ec_nuoya`（`ec`）、`gdfs_nuoya`（`gdfs`）。某个变量在组里的源都没有字段时（如只选 v1_2，没有 TEMP），该变量回退线上规则原字段，
并写进日志和 meta.json。另外每次自动带一组 `baseline`：规则原样，用来核对调用链（`CF_NO_BASELINE='1'` 关掉）。
新增气象源：在 `pvcore/backtest_rules.py` 的 `SOURCES` 里加一行。

**气象源检查**：每组推理时，屏幕和 `logs/` 里的推理日志都会列出四条 `general_*` 用了哪些源、在轨迹里有没有、全不全：

```
[backtest]   ===== 组 ec_nuoya@future，起报 2026-12-20 10:00:00 =====
[backtest]     general_GHI_predict: 138/138 站完整，480 点，均值 153.2
[backtest]         <- ec_nuoya_GHI_p1_predict: 138/138 站完整
[backtest]     气象完整、能正常推理的站: 138/138
```

- `缺列` = 轨迹里没有这个字段；`全空` = 有列但没有值；`最少 300/480 点` = 有缺口。
- 四条 `general_*` 只要有一个缺口，线上代码就把该站判为异常、改用不看气象的兜底模型，换气象对它不起作用。
- 所选的源缺列，或没有一个站是完整的：该组记失败，不画。多源组（如 `ec,gdfs`）少一个源也算失败，不会拿剩下的源顶替；要那样就单写 `gdfs`。
- 只有部分站缺：照常跑，日志告警。
- `handle()` 没用上换进去的规则（如线上改了变量名）：该组也记失败。检查结果同时写进 meta.json 的 `runs.<起报>.checks`。

**可插拔**：`multi_infer.py`、规则文件、聚合引擎都按路径加载，只用这几个名字：`MultiInfer(report_time, predict_type)`、
`handle()`、`get_feature_store()`（换成空操作）、模块里的 `RULES_SHORT` / `RULES_ULTRA` / `aggregate_features` / `save_ds_table`，
规则文件的 `RULES`，引擎文件的 `aggregate_features`。换模型或换脚本后只要这些名字不变就能继续跑。

**用哪份 `multi_infer.py`**：缺省用本项目 `nuoya_infer/multi_infer.py`（线上代码的原样副本，随仓库一起下载，不用配置），
只有这一个文件用本地的。要改用线上那份，设 `CF_INFER_DIR='/home/nfdw/nuoya'`。

**不会写线上目录**：实例的输出路径全部改到 `CF_OUT`（缺省 `$OUT/backtest`），`save_ds_table` 不论传什么路径都写沙箱，
跑完对比线上分区目录，有新文件立即告警并记进 meta.json。`CF_ALGO_HOME` / `CF_JTDATA_HOME` 与线上缺省不同时，
`multi_infer.py` 与 `orchestration_inference_plan.py` 源码里写死的 `/home/nfdw/nuoya`、`/jtdata/products` 一并替换（加载时替换，不改原文件）。

单独调用（用能跑模型的 python）：

```bash
python backtest_infer.py --out daily_out/backtest --predict-type short --report-time 2026-11-16 \
    --sources "solargis ; ec,gdfs" [--algo-home /home/nfdw/nuoya] [--infer-dir <multi_infer.py 目录>] \
    [--jtdata-home /jtdata/products] [--train-root /home/nfdw/nuoya/data/train] [--rules <规则.py>] [--engine <feature_aggregation.py>] [--no-baseline] [--force]
python backtest_infer.py --out daily_out/backtest --predict-type ultra_short --report-time "2026-11-17 00:00..23:45/15min" --sources solargis
python3 station_analysis_short.py ... --backtest-root daily_out/backtest      # 分析脚本加这一项就画回测线
```

产物（`--out` 下）：`input/ds_trajectory_input/…`（线上第一份轨迹的副本，各组共用）、`group=<组>/ds_trajectory_pred_*`（与线上同格式）、
`group=<组>/result/`（上报格式，仅留档）、`meta/<type>_<YYYYMMDD>.json`（组定义、实际用的规则、每次起报的轨迹文件、每组状态与气象源检查、路径与 multi_infer 指纹）、`logs/`。
回测 input 与线上 input 用同一套分析侧规则聚合后再画；想和线上推理用同一份规则，设 `WEATHER_RULES_SHORT` / `WEATHER_RULES_ULTRA`
（`--weather-rules`）指向 nuoya 的规则文件。

## 代码结构

```
station_analysis_short.py        短期 CLI
station_analysis_ultra_short.py  超短期 CLI
run_daily.sh                     每日 3 任务，只更新 short/ 与 ultra/
generate_report.py               单独命令：把一个起报日打包成离线网页
backtest_infer.py                回测重推（模型环境的 python 运行），产物给分析脚本 --backtest-root 读
run_short.sh                     单次正式短期分析
pvcore/                          实现（模块清单见 pvcore/__init__.py）
tests/                           全部测试（pytest，正式运行不调用）
demo/                            演示页生成脚本与样例
```

## 离线网页（单独命令）

每日任务只更新 `short/` 与 `ultra/` 文件夹，不出网页。想看某个起报日时：

```bash
python3 generate_report.py --out-dir daily_out --date 2026-11-13
```

得到 `daily_out/广西光伏预测_起报20261113.html`，单文件，离线可看。部署时请完整复制 `pvcore/assets/`。

缺省用新版模板 `pvcore/assets/report_v2.html`（黄色日程条，自绘图，不需要 ECharts；GHI / TEMP 之外 `PLOT_FIELDS` 加的图也会画）。
旧版仍可用：`--template classic`。演示页：`python demo/generate_backtest_demo.py` -> `demo/backtest_demo.html`（模拟数据，含反事实）。

- **只读各文件夹里的 `report.json`**（曲线与评分，分析时和 PNG 一起写出）：不重跑分析、不重新画图，也不用 PNG，加 `--no-plots` 生成的结果一样能看。
- **一个网页只有一个起报日**：短期 D+1、中期 D+4、超短期，文件夹里没有的显示“缺失”，每份标出生成时间。三份都没有则报错退出，不写文件。
- **目标日没过完的不显示**：11-13 的 D+4 是 11-17，11-18 起才有；更早残留的 D+4 按“缺失”处理，不用手工清理。`--today` 可指定按哪天判断，缺省北京时间当天。
- **评分在分析时就定了**：生成时真值没到，重出网页也不会有分，要重跑那天的分析。
- **跨天内容**（逐日趋势、较昨日、7 日稳定性、D+1/D+4 共同样本）从邻近起报日的文件夹里读，没有就留空；趋势最多 14 个起报日。
- 某天某类分析失败时，文件夹里可能还是上一次的结果，请看生成时间和 `run_daily.sh` 结尾的汇总。

## 迁移到新环境

目录已清理模拟数据、历史样例输出、mock 生成器及其端到端测试、旧压缩包和本地虚拟环境。
测试都在 `tests/` 下，正式运行不调用它们。在仓库根目录运行：

```bash
python -m pytest -q            # pytest.ini 指定只收集 tests/；浏览器测试要 playwright 并设 PV_BROWSER_EXECUTABLE=<chrome 路径>，不设则跳过
```

使用 Python 3.10 或更新版本，在目标环境安装运行依赖：

```bash
python3 -m pip install -r requirements.txt
```

完整复制两个 `station_analysis_*.py`、`generate_report.py`、`run_daily.sh`、
`run_short.sh` 与整个 `pvcore/`（包括 `assets/`）。修改 `run_daily.sh` 的 CONFIG 路径和模型名后运行。
相对路径按脚本所在目录解析。HTML 生成、查看均不需要联网，安装依赖则需要可用包源或离线安装包。

## 配置启动脚本

推荐日常使用 `start_daily.sh`：修改其配置区的路径、四个模型列名和 Python 命令，然后执行：

```bash
bash start_daily.sh
```

默认按北京时间当天运行；补跑时修改其中的 `TODAY`。
示例路径或模型名未替换会提示并退出。
迁移时将 `start_daily.sh` 一起复制，与 `run_daily.sh` 放在同一目录。

## 南网准确率展示（2026-11-12 更新）

HTML 与 PNG 的评分展示统一为南网准确率：短期显示“南网短期准确率”，超短期显示“南网超短期准确率”。不再展示 RMSE、nRMSE、GHI 误差评分或偏差百分比；GHI、TEMP 和功率原始曲线仍保留。

站点排名、worst-only 选择及功率 CSV 排序均按南网准确率从低到高，缺评分排在末尾。原有 CSV 文件名及辅助误差列保留，便于兼容既有读取程序。

“准确率分析”显示分小时南网准确率，以及短期按预测天数、超短期按提前量的准确率。分小时数据按对应南网公式重算；全天准确率不会用分小时准确率的平均替代。缺值保持为空，不把旧快照的 nRMSE 当成准确率。

更新后需重新执行分析脚本以生成含 `hourlyAcc`、`decayAcc` 的快照。只重新打包 HTML 可以更新页面布局，但旧快照缺少的新增指标仍会留空。聚合也仅在分析阶段执行，HTML 打包不会重新读取原始 input。

## 2026-11-13：夜间口径与每日分析

短期 D+1、中期 D+4 都用南网短期公式；超短期维持先按有效 lead 取绝对误差均值、再按有效目标时刻取均值。三类打分统一：目标时刻在 **02:15–19:45（含两端）之外**，仅将有效预测按 0 计算。真值不改，缺失真值/预测不补 0、不插值、不前后填充。96 点缺 1 个配对点，短期均值分母就是 95；超短期同时缩减该时刻可用 lead 数和全天可用时刻数。

`--drop-night` 默认关闭；即使手动打开，也只作用于内部 RMSE 统计，南网评分仍包含有效夜间点。CSV `n_points` 与 HTML `by[model].n` 都表示南网实际打分时刻数，`rmse_n_points` / `rmseN` 单独记录辅助误差样本数。

绘图保持原有处理：短期画原始预测，超短期保留原平均曲线与夜间展示零。超短期读取器保存原始有效性：范围外起报构造的展示零不当作真实预测参与评分；范围内缺文件、缺模型、NaN 同样排除。因此只有当天 02:15–19:45 起报时，超短期有效时刻可能少于 96，界面会如实显示，不补满。

网页对所选起报日提供以下分析：

1. 真值点数、实际打分点数、覆盖率与超短期有效 lead 数。
2. D+1 与 D+4 使用同站、同模型、同容量和共同有效样本重算分数；共同点真值不一致时不比较。差值是 D+1 减 D+4，单位百分点。
3. 场站最低准确率 TOP 5、较昨天下降 TOP 5。昨日变化使用各自有效样本，缺昨天或换打分模型则不比较。
4. 当前评估日及之前 6 个自然日的中位数、最低值、标准差、有效天数；缺日不补。仅 1 天时标准差留空。
5. 模型对比先取同类站点全部候选模型的共同样本；超短期还取共同 lead。缺候选模型的站跳过，场站、省级分别统计；并列最佳模型各计一胜。

“每日分析”在总览的可展开区域；胜站数在“模型对比”。没有新增第 6 项缺图诊断。

新快照带 `scorePolicy=nanwang-night-valid-v2`。旧快照仍可查看，但标注旧口径，不进入上述新分析。**只跑 `generate_report.py` 不会重算旧评分**：需先重跑短期/超短期分析，或按现有配置执行 `TODAY=2026-11-13 bash run_daily.sh`。随后生成 HTML：

```bash
python3 generate_report.py --out-dir /你的输出根目录 --date 2026-11-11
```

输出根目录是同时包含 `short/`、`ultra/` 的父目录。完整 7 日统计需要这些评估日的快照均已补跑；日报会如实显示已有天数。

离线模拟预览：`demo/广西光伏预测日报_MOCK.html`。生成命令：`python3 demo/generate_mock_report.py`，其中所有曲线和评分都是模拟数据。

同评估日 D+1/D+4 的共同样本对比会跨起报日，是明确标注日期的辅助分析。

## 同步线上聚合实现与规则（可直接替换的两个文件）

日报绘图前仍自动聚合。聚合代码现在严格分为三层：

| 文件 | 职责 | 更新线上方案时 |
|---|---|---|
| `pvcore/feature_aggregation.py` | 线上完整聚合引擎，保持原文件内容 | 直接覆盖 |
| `pvcore/weather_aggregation_rules_v2_1.py` | 线上完整 RULES，保持原文件内容 | 与引擎成对覆盖 |
| `pvcore/weather_aggregation.py` | 统一调用层；导入上述两份文件、执行聚合、隔离坏行/规则；提供超短期所需源字段列表 | 通常不用修改 |

`pvcore/aggregation.py` 和 `pvcore/weather_rules.py` 仅是旧导入路径兼容层，不再保存算法或规则。不要把新版实现覆盖到这两个旧名称。

在日报项目根目录中执行（将 `/线上代码目录` 换成实际路径）：

```bash
cp /线上代码目录/feature_aggregation.py pvcore/feature_aggregation.py
cp /线上代码目录/weather_aggregation_rules_v2_1.py pvcore/weather_aggregation_rules_v2_1.py
```

随后重新启动并运行短期/超短期分析，再生成 HTML。已生成的 report.json/HTML 不会因替换 Python 文件而自动更新；交互式 Python 会话也需重启以清除模块缓存。

调用路径：`load_input / load_ultra_inputs → input_table.aggregate → weather_aggregation.aggregate → feature_aggregation.aggregate_features(df, weather_aggregation_rules_v2_1.RULES) → 面板时间序列 → 图表`。

保持 `aggregate_features(df, rules)` 返回 DataFrame、规则入口 `RULES` 及规则字段结构兼容，即可直接替换。图表依然引用 `general_GHI`、`general_TEMP`、`general_GHI_predict`、`general_TEMP_predict`；如果线上更名这些输出字段，还需同步 `start_daily.sh` 的 `PLOT_FIELDS` 和 `pvcore/panels.py` 的缺省字段。超短期源字段从新 RULES 提取，不再导入旧规则副本。

本次核对：与本机 NextGenPVForecast/nanwang_online 中的两份源文件逐字节一致。原来的实现也已完整复制线上引擎，并非混入部分聚合方案；仅有说明注释和规则自检代码差异。这次拆分解决更新边界不清晰的问题，尚不能据此认定 11-07 的实际输入一定恢复了曲线。不会自动按 parquet 日期猜测规则版本，使用的是你当前同步的那套线上方案。读取多个 parquet 时选择最新 update_time 的逻辑保持原样。
