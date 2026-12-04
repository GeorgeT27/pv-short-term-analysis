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

三天后 11-21：生成 11-19 D+1，更新 11-16 D+1 并补充 11-16 D+4，生成 11-20 超短期。每次只重写上述任务负责的目录，其他历史结果保留。HTML 继续按起报日选择，切换类型不改变日期；无对应快照显示“暂无数据”。分数是否可用取决于实际真值，不能用“已生成快照”代替“真值已齐”。

日调度显式传入窗口，`SHORT_EXTRA_ARGS` 中的 `--windows` 不会改变该调度。

**旧输出迁移：** 新调度不会删除此前错误提前生成的 D+4，因此旧 `short/20261116/D+4/report.json` 若还在输出目录，HTML 仍会展示它。先备份并将确认错误的整份 `D+4` 目录移出 `short/`，再生成 HTML，才能显示“暂无数据”；不要批量删除历史。11-12 的 D+4 应由报告日 **11-17** 的任务补齐，11-18 的历史更新负责的是 11-13。补跑旧报告日可在配置好的环境下执行 `TODAY=2026-11-17 bash run_daily.sh`，然后以 11-18 重新生成 HTML。`start_daily.sh` 内会设置 TODAY，固定日期补跑请修改其中配置或直接用上述 run_daily.sh 环境变量方式。

窗口：起报 D 10:00；D+1 = `[D+1 00:00, D+2 00:00)`，D+4 = `[D+4 00:00, D+5 00:00)`。

```bash
HIST_ROOT=/path/to/products/data/qy/63/1002 \
COVARIATE_REAL_TMPL='/path/to/old_input/date={date}' \
METRIC_MODEL_STATION_SHORT=TransformersAdaptedM1Model_B METRIC_MODEL_PROV_SHORT=TransformersAdaptedM1Model_B \
METRIC_MODEL_STATION_ULTRA=TransformersAdaptedTimesFM3Model METRIC_MODEL_PROV_ULTRA=TransformersAdaptedTimesFM3Model \
./run_daily.sh
```

`run_daily.sh` 顶部 CONFIG 段的每一项都可用同名环境变量覆盖：`TRAIN_ROOT`（缺省 `/home/nfdw/nuoya/data/train`）、`AREA`、`HIST_ROOT`、`COVARIATE_REAL_TMPL`（`{date}` 占位，留空不画 GHI 真值）、`OUT`（缺省 `daily_out`）、4 个 `METRIC_MODEL_*`、`TODAY`（补跑某天用）、`SHORT_EXTRA_ARGS` / `ULTRA_EXTRA_ARGS`（原样透传，如 `--drop-night`）、`PY`。任一任务失败不影响其余任务，结尾打印汇总，有失败则退出码 1。


## 数据来源

服务器路径前缀 `/home/nfdw/nuoya/data/train`，`area=province_guangxi_solar`：

| 用途 | 短期 | 超短期 |
|---|---|---|
| input（原始气象格点 + 历史功率 + 容量） | `ds_trajectory_input/…/predict_type=short/date={D}/` | `ds_trajectory_input/…/predict_type=ultra_short/date={D}/`（每次起报一份） |
| 预测·场站 | `ds_trajectory_pred_short_station/…/date={D}/` | `ds_trajectory_pred_ultra_short_station/…/date={D}/` |
| 预测·省级 | `ds_trajectory_pred_short_prov/…/date={D}/` | `ds_trajectory_pred_ultra_short_prov/…/date={D}/` |
| 功率真值 | 南网宽表 `HIST_ROOT` **最新**日期文件夹 | 同左 |
| GHI 真值 | `--covariate-real`：旧格式 input 的 `GHI_real_future` | 同左（给 D−1 与 D 两份） |

- 文件名 `YYYYMMDDHHMM_<批次>.parquet`，首段 = 起报时刻 = 表里 `timestamp_win`；同一起报多份取 `update_time` 最新。
- 历史 list 反向（`list[-1]` 落在 `timestamp_win`），预测 list 正向（首元素落在 `timestamp_win + 15min`）。
- input 读入后按 `pvcore/weather_aggregation_rules_v2_1.py`（= `weather_aggregation_rules_v2_1`）聚合出 `general_GHI` / `general_TEMP` 及其 `_predict`。
- 容量用 input 的 `cap_power_on_val`（不再需要 info.csv）。
- 南网宽表：`{HIST_ROOT}/{YYYY-MM-DD}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt`；站名含 `province` 的区域伪站读 `IN/DQYC_AREA_IN_HISTORY_AVAIL_POWER_WIDE.txt`（`--hist-area-id` 选 AREAID）。宽表累积，最新文件夹含全部历史；`--truth-date` 可指定别的文件夹。`--hist-tjlx`：0 调度端 / 1 场站端（缺省）/ 2 限电标志。

## 每站图：3 行 × 2 列

| 行 | 左：历史（到起报时刻） | 右：未来窗口 |
|---|---|---|
| GHI | `general_GHI`、`GHI_real` | `general_GHI_predict`（红）vs `GHI_real_future`（蓝），保留曲线对比 |
| TEMP | `general_TEMP` | `general_TEMP_predict`（无真值） |
| Power | `observe_power_repaired`、`final_power`、`observe_power` | 全部模型线 vs 宽表真值，打分模型红线，标南网准确率 |

短期右列从 D 10:15 画到窗口末，窗口橙色高亮（D+4 图同时高亮 D+1）。超短期右列为 D 当天；左列历史取当天最早一份 ultra input，气象预测取各次起报的第 1 个点拼接。

### 改图：只改 `pvcore/panels.py`

```python
SHORT_PANELS = (
    Panel("GHI", "hist", (Col("general_GHI"), Col("GHI_real"))),
    ...
)
```

- **给 GHI 图多画一条线**：在 `Panel("GHI", "hist", ...)` 的 lines 里加 `Col("GHIxxx")`。
- **加一行新图**：加两个 Panel，例 `Panel("WS", "hist", (Col("WS_SOLARGIS"),))` 与 `Panel("WS", "future", (Col("WS_SOLARGIS_predict", role="pred"),))`，网格自动多一行。
- **新的聚合字段**：先在 `pvcore/weather_aggregation_rules_v2_1.py` 的 `RULES` 里加一条规则，再在 panels 里 `Col("<agg_output_col>")`。
- `Col(source=...)`：`"input"`（缺省）/ `"covariate_real"` / `"power_truth"`；`role="pred"` 与 `role="truth"` 同在一个 future 面板时自动算 RMSE、进 `station_feature_rmse.csv`。

## 指标与产物

**短期**（`short/<起报日>/<D+1|D+4>/`）：
- `station_<站>.png`
- `station_power_rmse.csv`（场站）：`station, model, power_rmse, power_nrmse, nanwang_official_power, capacity, n_points, t_start, t_end`
- `province_power.csv`：省级伪站，同列
- `station_feature_rmse.csv`：每个可打分的气象面板一行
- `fleet_ranking.csv` + `fleet_overview.png`：场站排名（含南网 factor 扫描列），省级伪站不进排名

nRMSE = RMSE / `cap_power_on_val`；南网准确率 `(1 − sqrt(mean(((P−p)/max(P, 0.2C))²))) × 100%`，用窗口全部有效配对点（不受 `--drop-night` 影响）。

**超短期**（`ultra/<分析日>/`）：`stations/station_<站>.png`、`station_power_rmse.csv`（`…, nanwang_ultrashort, …`）、`province_power.csv`、`station_feature_rmse.csv`。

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
  --metric-model-station M1 --metric-model-prov M2 --covariate-real <旧 input> \
  --hist-root <宽表根> [--date 2026-11-08] [--windows D+1] [--out-dir out] \
  [--pred-models A,B] [--truth-date YYYY-MM-DD] [--drop-night] [--worst-only N] [--no-station-plots] [--no-fleet]

python3 station_analysis_ultra_short.py --input-dir <ultra input 目录> --predict-dir <场站目录> <省级目录> \
  --date 2026-11-09 --metric-model-station M1 --metric-model-prov M2 \
  --covariate-real <D-1 旧 input> <D 旧 input> --hist-root <宽表根> [--issue-start 02:15 --issue-end 19:45]
```

## 代码结构

```
station_analysis_short.py        短期 CLI
station_analysis_ultra_short.py  超短期 CLI
run_daily.sh                     每日 4 任务
run_short.sh                     单次正式短期分析
pvcore/                          实现（模块清单见 pvcore/__init__.py）
```

## 每日离线 HTML

`run_daily.sh` 在四个分析任务结束后自动生成 `OUT/广西光伏预测日报_YYYYMMDD.html`。
ECharts、样式、曲线与指标全部内嵌，直接用浏览器打开即可，无需联网或新增 Python 包。
部署时请完整复制 `pvcore/assets/`。文件大小取决于站点、模型和历史快照数量。

已有分析结果可单独重新打包：

```bash
python3 generate_report.py --out-dir daily_out --today 2026-11-11
```

分析输出目录新增 `report.json`，HTML 收集截至报告日最近 14 个已有分析日期的快照。
支持短期/超短期、日期、D+1/D+4、站点搜索、场站/省级和状态筛选；包含单站曲线、
模型对比、误差剖析、趋势及完整性。没有数据时显示空状态，不补造指标或经纬度。
损坏快照会跳过并在日报提示。每日任务失败时排除其旧快照，其他任务仍可生成日报；
完全没有有效快照或内嵌资源损坏时退出码为 1，已有 HTML 不被覆盖。


## 迁移到新环境

目录已清理模拟数据、历史样例输出、mock 生成器及其端到端测试、旧压缩包和本地虚拟环境。
保留的 `test_*.py` 是不依赖 mock 生成器的单元测试，正式运行不调用它们。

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

默认按北京时间当天生成日报；补跑时修改其中的 `TODAY`。
`COVARIATE_REAL_TMPL` 无数据时可设为空字符串。示例路径或模型名未替换会提示并退出。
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

HTML 以起报日为入口，展示该起报日已有的短期 D+1、中期 D+4、超短期快照；切换类型保持日期，未跑的类型显示“暂无数据”。各类型对应的评估日期仅作辅助说明：

1. 真值点数、实际打分点数、覆盖率与超短期有效 lead 数。
2. D+1 与 D+4 使用同站、同模型、同容量和共同有效样本重算分数；共同点真值不一致时不比较。差值是 D+1 减 D+4，单位百分点。
3. 场站最低准确率 TOP 5、较昨天下降 TOP 5。昨日变化使用各自有效样本，缺昨天或换打分模型则不比较。
4. 当前评估日及之前 6 个自然日的中位数、最低值、标准差、有效天数；缺日不补。仅 1 天时标准差留空。
5. 模型对比先取同类站点全部候选模型的共同样本；超短期还取共同 lead。缺候选模型的站跳过，场站、省级分别统计；并列最佳模型各计一胜。

“每日分析”在总览的可展开区域；胜站数在“模型对比”。没有新增第 6 项缺图诊断。

新快照带 `scorePolicy=nanwang-night-valid-v2`。旧快照仍可查看，但标注旧口径，不进入上述新分析。**只跑 `generate_report.py` 不会重算旧评分**：需先重跑短期/超短期分析，或按现有配置执行 `TODAY=2026-11-13 bash run_daily.sh`。随后生成 HTML：

```bash
python3 generate_report.py --out-dir /你的日报输出根目录 --today 2026-11-13
```

输出根目录是同时包含 `short/`、`ultra/` 的父目录。完整 7 日统计需要这些评估日的快照均已补跑；日报会如实显示已有天数。

离线模拟预览：`demo/广西光伏预测日报_MOCK.html`。生成命令：`python3 demo/generate_mock_report.py`，其中所有曲线和评分都是模拟数据。

HTML 日期入口更新：总览三种时效和逐日趋势均按起报日组织；同评估日 D+1/D+4 的共同样本对比保留为明确标注日期的辅助分析，不影响选择器。Mock 中 11-10 仅有短期，11-07 三类均有数据，可验证切换行为。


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

保持 `aggregate_features(df, rules)` 返回 DataFrame、规则入口 `RULES` 及规则字段结构兼容，即可直接替换。图表依然引用 `general_GHI`、`general_TEMP`、`general_GHI_predict`、`general_TEMP_predict`；如果线上更名这些输出字段，还需同步 `pvcore/panels.py` 的列名。超短期源字段从新 RULES 提取，不再导入旧规则副本。

本次核对：与本机 NextGenPVForecast/nanwang_online 中的两份源文件逐字节一致。原来的实现也已完整复制线上引擎，并非混入部分聚合方案；仅有说明注释和规则自检代码差异。这次拆分解决更新边界不清晰的问题，尚不能据此认定 11-07 的实际输入一定恢复了曲线。不会自动按 parquet 日期猜测规则版本，使用的是你当前同步的那套线上方案。读取多个 parquet 时选择最新 update_time 的逻辑保持原样。
