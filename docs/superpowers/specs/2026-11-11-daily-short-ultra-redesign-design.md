# 短期 + 超短期每日分析重构 设计

日期：2026-11-11　状态：设计待确认（builder check 已过，问题已由用户回答）

## 1. 为什么做

每天要例行出一批报告，看线上短期、超短期预测与真值的差距。现在的脚本有三个问题：

1. **会报错退出**：短期真值固定读 `{HIST_ROOT}/{D+5}/`，刷新 D+1 时这个文件夹还不存在，整趟 `SystemExit`。
2. **数据格式变了**：线上 input 现在是原始气象字段（9 个格点 × 多源），要先按 `weather_aggregation_rules_v2_1` 聚合出 `general_GHI` / `general_TEMP` 等；预测是 ds 格式、多模型、省级与场站级模型列不同；超短期也改成 ds 格式、每次起报一个文件。
3. **包袱太重**：反事实、K_t 扫描、归因、线上历史、info.csv 都不再需要。

成功标准：每天跑一个脚本出齐 4 份报告；任何一处数据缺失只让对应的线断开 / 不画 / 跳过该站，其余照跑；以后加一个气象字段到某张图上只改一行，加一张新图只加一段配置。

## 2. 每天做什么（用户确认）

> 更新（2026-12-17，用户确认）：最新文件夹 = T−1，数据到 T−1 当天。下表的调度已被 `run_daily.sh` 的 T−2 / T−5 / T−1 取代，以 README 为准。

今天 = T。南网宽表最新文件夹 = T−1，里面最后一个完整日 = T−2。例 T = 2026-11-11：

| 任务 | 起报日 / 分析日 | 产物 | 说明 |
|---|---|---|---|
| 短期·新报告 | D = T−2 = 11-09 | `short/20261109/D+1/`、`D+4/` | 预测已有、真值未到 → 只画预测线，不打分 |
| 短期·刷新 D+1 | D = T−3 = 11-08 | 只重写 `short/20261108/D+1/` | D+1 = 11-09 刚完整 |
| 短期·刷新 D+4 | D = T−6 = 11-05 | 只重写 `short/20261105/D+4/` | D+4 = 11-09 刚完整 |
| 超短期 | D = T−2 = 11-09 | `ultra/20261109/` | 当天 96 点 |

窗口定义不变：起报 D 10:00；D+1 = `[D+1 00:00, D+2 00:00)`，D+4 = `[D+4 00:00, D+5 00:00)`。

## 3. 数据来源（服务器路径，前缀 `/home/nfdw/nuoya/data/train`，`area=province_guangxi_solar`）

| 用途 | 短期 | 超短期 |
|---|---|---|
| input（气象 + 历史功率 + 容量） | `ds_trajectory_input/area=…/predict_type=short/date={D}/` 下唯一 parquet（起报 10:00） | `ds_trajectory_input/area=…/predict_type=ultra_short/date={D}/` 下每次起报一个 parquet |
| 预测·场站 | `ds_trajectory_pred_short_station/area=…/predict_type=short/date={D}/` | `ds_trajectory_pred_ultra_short_station/area=…/predict_type=ultra_short/date={D}/` |
| 预测·省级 | `ds_trajectory_pred_short_prov/…/date={D}/` | `ds_trajectory_pred_ultra_short_prov/…/date={D}/` |
| 功率真值 | 南网宽表 `HIST_ROOT` 最新日期文件夹（见 3.4） | 同左 |
| GHI 真值 | `--covariate-real`：旧格式 input 的 `GHI_real_future`（路径由用户后续填） | 同左 |

文件名形如 `202611091015_20261109110000.parquet`；第一段 `YYYYMMDDHHMM` = 起报时刻 S = 表里的 `timestamp_win`（截图核实：超短期 `…1015…` 文件 `timestamp_win = 10:15`，省级 `…1100…` 为 11:00；短期 `…1000…` 为 10:00），list 首元素落在 S + 15min（用户确认）。时间一律按表里的本地时间（北京时间）处理，不做时区换算。以 `timestamp_win` 为准，文件名只用来找文件。目录参数给目录时取其中 parquet（短期：唯一一个；多于一个取 `update_time` 最大的那份）。

### 3.1 input 表

- 每行一个站（含省级伪站 `province_guangxi_solar`，若存在）；`timestamp_win` = 起报时刻。
- 原始气象字段是 list 列：历史列长 672（反向，`list[-1]` 落在 `timestamp_win`），预测列（`*_predict`）长 480（正向，第 k 个元素落在 `timestamp_win + 15min×(k+1)`）。
- **先聚合**：读入后对整张表跑 `aggregate_features(df, RULES)`（拷自 `NextGenPVForecast/nanwang_online/feature_aggregation.py` 与 `weather_aggregation_rules_v2_1.py`），得到 `general_GHI`、`general_GHI_predict`、`general_TEMP`、`general_TEMP_predict` 等。聚合函数保留原始列，所以 `GHI_real`、`observe_power` 等不受影响。
- 历史功率三列：`observe_power_repaired`、`final_power`、`observe_power`（假定都是 672 反向 list；长度不同照样按 `list[-1] → timestamp_win` 对齐，并告警）。
- 容量：`cap_power_on_val`。标量直接用；若是 list，取最后一个有限值。缺失 → 该站 nRMSE / 南网准确率留空并告警。**替代 `--info-csv` 与 `--capacity`。**
- input 里自带的预测列（`TransformersAdaptedTimesFM3Model`、`tsfm_predict` 等）忽略，预测只从预测表读。

### 3.2 预测表（ds 格式）

- 列：`timestamp_win`、`station`、若干模型列（单元格为 list）、`update_time`。模型列 = 除 `station` / `timestamp_win` / `update_time` 外所有 list 列（含 `observe_power_predict_update`）。
- 短期：list 长 480，首元素 = `timestamp_win + 15min`。
- 超短期：list 长 192，**只取前 16 个**（lead 1..16），首元素 = `timestamp_win + 15min`（用户确认）。
- 场站级与省级可以给多份：行拼起来、模型列取并集；省级与场站级的模型列可以不同。
- `--pred-models`：只画这些列（缺省画全部）。
- 算指标的模型列按「场站 / 省级」分开指定（用户确认）：每个脚本两个参数 `--metric-model-station`、`--metric-model-prov`；`run_daily.sh` 里对应四个配置 `METRIC_MODEL_STATION_SHORT`、`METRIC_MODEL_PROV_SHORT`、`METRIC_MODEL_STATION_ULTRA`、`METRIC_MODEL_PROV_ULTRA`。站名带 `province` 用 prov 那个，其余用 station 那个。该列在这站的文件里不存在 → 照画其余模型线、不打分、告警，不报错。
- 同一起报时刻多个文件 → 取 `update_time` 最大的（用户确认）。

### 3.3 GHI 真值 `--covariate-real`

- 旧格式 input（列 `station`、`timestamp_win`、`GHI_real_future`，480 正向 list），可给多个文件 / 目录。
- 所有文件按站摊平成时间序列，按时间戳拼接；同一时刻多个来源取最新 `timestamp_win` 的值。
- 用法：短期看 D 就给 D 那份（`GHI_real_future` 覆盖 D 10:15 → D+5 10:00）；超短期看 D 全天就给 D−1（和 D）那份。
- 站不在其中（如省级伪站）→ GHI 真值线不画，不告警成错误，只 info。
- TEMP 没有真值（用户确认），TEMP 预测面板只画预测线。

### 3.4 功率真值（南网宽表）

- 解析沿用 `pvcore/history_raw.py`（场站级 / 区域级 AREA 文件、Tjlx、null → NaN 全部不变）。
- **文件夹缺省 = `HIST_ROOT` 下最新的日期文件夹**（用户确认：宽表累积，历史足够长）；`--truth-date` 保留为可选覆盖。不再有「D+5 文件夹不存在 → 退出」。
- 读到的范围不够（文件里还没有窗口那几天）→ 窗口内真值为 NaN，图上只画预测，CSV 该站不打分，日志说明「真值未到」。
- 左下历史面板的南网原始线（橙虚线）**删除**。

## 4. 图：每站一张 3×2

| 行 | 左：历史（到起报时刻） | 右：未来窗口 |
|---|---|---|
| GHI | `general_GHI`、`GHI_real` | `general_GHI_predict` vs `GHI_real_future`（covariate-real），标 RMSE |
| TEMP | `general_TEMP` | `general_TEMP_predict`（无真值） |
| Power | `observe_power_repaired`、`final_power`、`observe_power` | 各模型预测线 vs 宽表真值，metric 模型标 RMSE / 南网准确率 |

- 短期右列 x 轴：从首个预测点到窗口末，窗口橙色高亮（D+4 图同时高亮 D+1），与现在一致；三行右列共用同一 x 范围。
- 超短期右列 x 轴：D 00:00 → 23:45；左列历史取当天**最早**一份 ultra input 的整条反向 list（往前 7 天）。

### 4.1 配置驱动（核心可扩展点）

新文件 `pvcore/panels.py` 只放配置，画图 / 取数代码按配置走，不写死列名：

```python
SHORT_PANELS = [
    Panel(row="GHI", side="hist",   lines=[Col("general_GHI"), Col("GHI_real")]),
    Panel(row="GHI", side="future", lines=[Col("general_GHI_predict", role="pred"),
                                           Col("GHI_real_future", source="covariate_real", role="truth")]),
    Panel(row="TEMP", side="hist",   lines=[Col("general_TEMP")]),
    Panel(row="TEMP", side="future", lines=[Col("general_TEMP_predict", role="pred")]),
    Panel(row="Power", side="hist",  lines=[Col("observe_power_repaired"), Col("final_power"), Col("observe_power")]),
    Panel(row="Power", side="future", lines=[Models(), Col(source="power_truth", role="truth")]),
]
```

- `Col(name, source="input"|"covariate_real"|"power_truth", role="line"|"pred"|"truth", label=None, color=None, ls="-")`：`source="input"` 时按 `side` 决定反向（hist）还是正向（future）展开。
- `Models()`：展开成预测表里的全部（或 `--pred-models` 选中的）模型线。
- 一个 future 面板里同时有 `role="pred"` 与 `role="truth"` → 自动算 RMSE（标题 + `station_feature_rmse.csv`）。Power 行例外：走功率指标（3.2 / 第 5 节）。
- 行数 = 出现过的 `row` 个数，顺序 = 首次出现顺序。
- **扩展方式**：GHI 图多画一个 `GHIxxx` → 在 GHI 那个 Panel 的 `lines` 里加一个 `Col("GHIxxx")`；新的一行图 → 加两个 Panel；新的聚合字段 → 在 `pvcore/weather_rules.py` 的 `RULES` 里加一条规则再引用。
- 超短期用 `ULTRA_PANELS`，结构相同（可直接复用同一份，只是取数方式不同，见第 6 节）。

## 5. 指标与 CSV（短期，每个窗口一份）

- `station_power_rmse.csv`：metric 模型的 RMSE、nRMSE（= RMSE / `cap_power_on_val`，替代原先「峰值代容量」）、`nanwang_official_power`（容量用 `cap_power_on_val`）。
- `fleet_ranking.csv`：保留现有结构（含南网 factor 扫描列），删除反事实 / K_t / city / GCCAPCITY 相关列。
- 省级伪站**不进** `fleet_ranking.csv` 与 `fleet_overview.png` 的排名，单独写 `province_power.csv`（同样的指标列）；`station_power_rmse.csv` 也只放场站（用户确认）。
- `station_feature_rmse.csv`：配置里每个有 pred+truth 的 future 面板一行。
- `fleet_overview.png`：保留（A1 功率 nRMSE 排名、A2 GHI nRMSE 排名、散点、小时热图）；A2 与散点改用 `general_GHI_predict` vs `GHI_real_future`。
- 窗口内没有真值（新报告）→ 不写空 CSV 行，图照出；日志一行汇总「N 站真值未到」。

## 6. 超短期重建（用户确认 + 现有公式）

- 目标网格：D 00:00 … 23:45（96 点）。
- 目标 t 的 16 个预测：来自起报 S = t − 15min×k（k = 1..16）那份文件的第 k 个元素。
- **只认 D 当天 02:15–19:45 的起报**（用户确认）。S 不在这个范围（含前一天）→ 该 (t, k) 预测值记 0；不读前一天、后一天的文件。
- **最终曲线**：每个模型、每个 t 取 16 个值的等权平均。依据是 `pvcore/metrics.py:94` 现有南网超短期公式：
  `Acc = (1 − mean_t mean_k |P(t) − p_k(t)| / max(P(t), 0.2·C)) × 100%`，各 lead 等权。
  准确率仍按公式逐 lead 算（不是用平均后的曲线算），全天 96 点、不受 `--drop-night` 影响，C = `cap_power_on_val`；夜间预测为 0（用户确认）：起报 S 落在 02:15–19:45 之外的 (t, k) 与目标 t 在夜间的整行按 0 计入；范围内起报但文件 / 站 / 模型缺失的 (t, k) 记 NaN（数据缺口，见 §12.3），不冒充 0；现在写入 `station_power_rmse.csv`（以前只打日志）。
- RMSE / nRMSE：用图上那条 16 点平均曲线对真值算，全天 96 点，`--drop-night` 生效（用户确认）。省级伪站同第 5 节，单独写 `province_power.csv`。
- **夜间预测强制置 0**（用户确认）：目标时刻 t 不在 `[--issue-start, --issue-end]`（缺省 02:15–19:45）内的，16 个 lead 的预测一律置 0（不管模型实际输出多少），曲线、RMSE、南网准确率都用置 0 后的值。只作用于超短期。
- 每个模型一条线（不再画 16 条 lead 线）。
- 气象未来面板：每份 ultra input 聚合后取 `general_*_predict` 的第 1 个元素（S+15min），拼成当天曲线（与旧版取 lead-1 的做法一致）。
- 产物 `ultra/YYYYMMDD/`：`stations/station_<站>.png`、`station_power_rmse.csv`、`station_feature_rmse.csv`。无舰队总览（与现在一致）。

## 7. 不报错原则

- 只有参数用法错误（如没给 `--input`）才退出。
- 文件 / 目录不存在、列缺失、站缺失、list 长度不对、全 NaN：一律告警并降级——缺一段断线、缺一列不画该线（图例注明 no data）、整个面板没数据显示 `no data`、一个站完全没数据就跳过该站。
- 每个站的处理包在 try/except 里：单站异常打一行 `[error] station X: <异常>` 后继续下一个站。
- 一份报告的输入完全缺失（如 input 不存在）→ 打一行说明、该任务退出码非 0；每日脚本继续跑下一个任务，最后汇总哪些任务失败。

## 8. 参数

短期 `station_analysis_short.py` 保留 / 新增：
`--input`、`--predict`（多份）、`--metric-model-station`、`--metric-model-prov`、`--pred-models`、`--covariate-real`（多份，新增）、`--hist-root`、`--truth-date`（可选，缺省最新文件夹）、`--hist-area-id`、`--hist-tjlx`、`--date`、`--windows`（新增，`D+1,D+4` 的子集，缺省两个都出）、`--out-dir`、`--drop-night`、`--night-end-hour`、`--tick-hours`、`--top-n`、`--mad-k`、`--worst-only`、`--no-plots`、`--no-station-plots`、`--no-fleet`、`--station-col`、`--win-col`。

删除：`--metric-model`（拆成上面两个）、`--feature-pairs`、`--ghi-pred`、`--ghi-true`（改由面板配置）、`--capacity`、`--info-csv`、`--online-hist`、`--attribution`、`--counterfactual` 及全部 `--cf-*`、`--checkpoints-dir`、`--config`、`--inference-dir`、`--forecasting-type`、`--pred-col-template`、`--dtime-col`。

超短期 `station_analysis_ultra_short.py`：
`--input-dir`（ultra input 当天目录）、`--predict-dir`（场站 / 省级当天目录，多份）、`--date`、`--metric-model-station`、`--metric-model-prov`、`--pred-models`、`--covariate-real`、`--hist-root`、`--truth-date`、`--hist-area-id`、`--hist-tjlx`、`--issue-start`（缺省 02:15）、`--issue-end`（缺省 19:45）、`--out-dir`、`--tick-hours`、`--drop-night`、`--night-end-hour`、`--no-plots`。删除 `--info-csv`、`--pred-col-template`。

## 9. 每日脚本 `run_daily.sh`

- 顶部 CONFIG：数据根前缀、area、HIST_ROOT、COVARIATE_REAL 路径模板（用户后续填；留空则不画 GHI 真值）、OUT 根目录、四个 METRIC_MODEL_*（见 3.2）。
- `TODAY` 可用环境变量覆盖（补跑用），缺省取系统日期；按第 2 节算出 4 个日期、拼出路径、依次调用两个脚本。
- 任何一个任务失败不影响后续任务；最后打印每个任务的成败与产物目录。
- `run_short.sh` 的 mock 模式保留为本地自测入口；其中 cf / kt / nanwang 等模式删除。

## 10. 删除清单

- 模块：`pvcore/counterfactual.py`、`attribution.py`、`plots_attribution.py`、`online_hist.py`、`ultra_loaders.py`（由新 loader 替代）、`inputs.load_station_info` 等 info.csv 相关函数、`plots_short.py` 里 `plot_kt_scan` / `plot_cf_overview`。
- 文件：`inference.py`（只给反事实用）、`test_attribution.py`、`docs/attribution_*.md`。
- `pvcore/solar.py` 保留：`make_mocks.py` 用它造晴空 GHI。
- 测试：`test_history_avail_power.py` 保留；`test_station_analysis_short.py`、`test_station_analysis_ultra_short.py`、`test_ds_predict.py` 按新契约重写。
- `make_mocks.py` 改为产出新格式：带 9 格点原始字段的短期 / 超短期 input、ds 预测（场站 + 省级、模型列不同）、超短期每起报一个文件、旧格式 covariate-real、宽表树（最新文件夹只到 T−2）。
- README 重写对应章节。

## 11. 留给实现者决定

- `Panel` / `Col` 的具体实现形式（dataclass 或 dict）、颜色分配。
- 新 loader 的模块划分。
- 聚合只跑面板用到的规则还是全部规则（性能允许就全跑）。

## 12. 我替用户做的决定（待确认）

1. 聚合代码拷进 `pvcore/`（保持「整个目录拷走就能跑」），不从 NextGenPVForecast 路径 import。
2. nRMSE 分母改为 `cap_power_on_val`（原先是峰值功率代容量）。
3. 超短期：02:15–19:45 范围**内**的起报文件缺失时，该 (t, k) 记 NaN 跳过并告警，不当 0（范围外才按规则记 0）——避免把数据缺口算成预测为 0。
4. 超短期气象预测面板用 lead-1 拼接，不做 16 点平均。
5. 超短期历史面板用当天最早一份 ultra input。
6. `inference.py` 随反事实一起删除。
