# 短期分析：真值改读南网 TXT 宽表 + ds 格式多模型预测 设计

日期：2026-10-12　状态：已实现（计划 docs/superpowers/plans/2026-10-12-short-txt-truth-multimodel.md）

## 1. 目标

右下角功率面板（预测 vs 真值）换两个来源：

| 原来 | 现在 |
|---|---|
| 真值 = input 表 `observe_power_future` list | 真值 = 南网 IN 侧宽表 `DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt`（与左下角橙线同一种文件、同一套解析） |
| 预测 = `dtime × predict_power_<站>` 宽表，一条线 | 预测 = ds 格式 parquet，每站每模型一个 480 点 list，**多条线**同图 |
| 面板只画切片 24h | 面板从首个预测点画到切片结束，切片日橘色背景高亮 |

用户决定：**旧的 `observe_power_future` 真值提取整条舍弃**，旧的 predict 格式不再支持。CSV 指标只用一个主模型算。

不在范围：超短期脚本；左下角历史面板的逻辑（仍读起报日文件夹）；反事实 / K_t 的推理本身（只换它们吃的真值）。

## 2. 数据契约

### 2.1 predict 表（ds 格式，`--predict`）

- 列：`timestamp_win`、`station`、若干**模型列**（如 `TransformersAdaptedM1Model`、`MoiraiPvForecaster_pred`）。
- 每行一个站；`timestamp_win = D 10:00`（起报时刻固定 10:00）；每个模型列的单元格是长 480 的 list，第 k 个元素落在 `timestamp_win + 15min × (k+1)`，首元素 D 10:15、末元素 D+5 10:00。与 input 表正向列同构，用现成的 `series_from_lists` 摊平。
- **模型列识别**：除 `station`、`timestamp_win` 外所有单元格为 list 的列。`--pred-models A,B,C`（可选）只挑这些列并定画图顺序；列出的名字不在表里 → `SystemExit` 并列出表里实际有哪些模型列。
- **主模型** `--metric-model`：算 CSV 指标、进复现闸 / 反事实 / K_t 的那一个。缺省值 = 代码常量 `METRIC_MODEL_DEFAULT = "TransformersAdaptedM1Model"`（placeholder，用户后续给定）。不在表里 → `SystemExit` 列出可选。
- **同站多行**：只取 `timestamp_win` 落在起报日 D 的那一行，其余行忽略并告警（否则相邻起报日重叠时段会被 groupby 平均掉）。一个站一行都没落在 D → 该站无预测，沿用现在「predict 表无此站」的 warn + skip。
- 索引对照（起报 10:00）：D+1 整天 = `[55:151]`，D+4 整天 = `[343:439]`。代码按绝对时间切，不写死索引。

### 2.2 真值（TXT，`--hist-root` + `--truth-date`）

- `--hist-root` **改为必填**。真值从 `{root}/{truth-date}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt` 读（区域伪站走 AREA 文件 + `--hist-area-id`，与左下角一致）。
- **文件选取完全由起报日 D 推出**（用户确认）：D 来自 `--date`，缺省取 input 表 `timestamp_win` 最早那天（predict 表的 `timestamp_win` 同为 D 10:00）。目录树只有日期一层、每天一份文件，不存在时刻子目录。文件里的时间轴由各行 PDATE 决定，文件夹日期只决定打开哪个文件。例 D = 2026-10-12：

  | 用途 | 打开的文件 | 取哪些行 |
  |---|---|---|
  | 右下角真值 | `root/2026-10-17/IN/1358/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt` | PDATE ∈ [10-12, 10-17]、Tjlx = `--hist-tjlx` |
  | 左下角橙线（不变） | `root/2026-10-12/IN/1358/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt` | PDATE 在 input 历史跨度内 |

  D 10:15 → D 23:45 这段真值也从 D+5 那份取（文件累积）。
- `--truth-date YYYY-MM-DD` 缺省 **D+5**（用户确认）。依据：宽表累积、最后一行 PDATE = 文件夹日期，起报日文件夹拿不到 D+1..D+4；D+4 文件夹当天那行是否满 96 点未知，保守取 D+5。
- 文件夹不存在 → `SystemExit`，列出 root 下实际有哪些日期文件夹。**不**退回起报日文件夹（那样右下角会画一条止于 D 10:00 的真值线，看着像缺数据）。
- 解析走现成 `history_raw.parse_wide_file` / `load_raw_history`，`load_raw_history` 加 `folder_date` 参数（None = 原行为，取 `t_end` 那天）。Tjlx 沿用 `--hist-tjlx`。
- 裁剪范围 `[D 00:00, D+5 00:00]`（从起报日零点起读，比首个预测点多出的上午段被画图窗裁掉，这样不依赖起报时刻恰为 10:00）；补齐 15min 网格，缺测 NaN，**进指标前 `dropna()`**（NaN 混进交集会让 RMSE 变 NaN）。
- 真值只读一次（与切片无关），`D+1` / `D+4` 共用。终端打印一行 `[truth] ...` 说明读了哪个文件夹、Tjlx、时间范围；逐站点名沿用 `history_raw._report`，前缀改为 `[truth]`（与左下角的 `[hist-raw]` 区分）。
- 左下角橙线逻辑不动：仍读起报日文件夹、仍裁到 input 历史起止。两处各开各的文件夹。`--hist-root` 现在必填，所以起报日文件夹不存在时只打一行 `[hist-raw] no <D> folder ...` 并不画橙线，不能整趟报错。

### 2.3 input 表（`--input`）仍必填

还要它提供：站名清单、`timestamp_win`（定 D）、GHI 特征对（右上面板 + 总览散点）、左列历史面板、归因的历史/GHI。

删除参数：`--power-col`。删除代码：`ser(args.power_col)` 这条真值路径及其在归因 `_attr_row` 里的 `fut(args.power_col)`。

## 3. 内部数据流

```
--predict (ds)  ──load_ds_predict──▶  {model: dtime × predict_power_<站> 帧}
                                        ├─ pred   = frames[metric_model]   ← 现有 pred 的位置，下游不改
                                        └─ others = {m: frames[m] for m != metric_model}
--hist-root + --truth-date ──load_truth──▶ {station: Series}   ← 替换 ser(args.power_col)
```

- `load_ds_predict(path, args, D)` 放 `pvcore/inputs.py`：选行（D 那一窗）→ 识别模型列 → 每模型 `series_from_lists` → 拼成 `dtime × predict_power_<站>`。列名模板沿用 `CF_PRED_COL_TEMPLATE`/`--pred-col-template` 默认 `predict_power_{station}`，所以 `resolve_pred_col`、复现闸、`cf_station`、`cf_kt_station`、`local_base_line`、`stations_from_columns` 全部原样工作。
- `run_analysis` 新增入参 `truth_map`（站 → Series）与 `other_preds`（模型 → 帧）。站循环里 `truth = truth_map.get(str(st), 空 Series)`。
- `--predict` 省略 + `--counterfactual` 的「本地基线顶上预测」路径保持：`pred = cf_base`，`other_preds = {}`。

## 4. 功率预测面板（原右下角）

### 4.1 布局改三行（用户确认）

时间线从 24h 拉长到最多 4.6 天，2×2 里半宽的格子塞不下。`plot_station_combined` 改为 **3 行、36×18 英寸**：

| 行 | 左 | 右 |
|---|---|---|
| 1 | GHI 历史（`_draw_hist_panel`） | GHI 切片 24h（`_draw_win_panel`，不变） |
| 2 | 功率历史，**整行通宽**（`_draw_hist_panel`，含橙线/紫线） |
| 3 | 功率预测 vs 真值，**整行通宽**（`_draw_win_panel`，本节以下全是它） |

用 `gridspec`（3 行 2 列，第 2、3 行 `colspan=2`）。两个面板画法函数签名不变，只是摆放变了。文件名仍 `station_<站>.png`。刻度间隔由 `fmt_time_axis` 按跨度自动稀疏，不另改。

### 4.2 内容

- **画图范围**（按绝对时间）：D+1 图 `[D 10:15, D+2 00:00)`；D+4 图 `[D 10:15, D+5 00:00)`。实现：`_display_multi(..., win=display_win)`，`display_win = (主模型帧最早 dtime, 切片 end)`。`--drop-night` 对画图的作用保持现状（现在就会去掉夜间点）。每个切片打印一行 `power panel: <起> -> <止>, highlighted [...]`，人和测试都靠它核对范围。
- **无真值的站**（宽表无文件 / 无该 Tjlx / 与预测无交点）：面板仍画预测线们 + 高亮，走现有 `true_v=None` 的「prediction only」画法，标题写原因；不进 CSV。
- **高亮**：`_draw_win_panel` 的 panel 元组末尾加 `bands=[(start, end), ...]`，每段 `ax.axvspan(start, end, color="#ff7f0e", alpha=0.12, zorder=0)`。D+1 图 `[(D+1, D+2)]`；D+4 图 `[(D+1, D+2), (D+4, D+5)]`。GHI 面板（右上）不变，仍只画切片 24h。
- **线**：蓝 `#1f77b4` = TXT 真值，图例 `avail power (Tjlx=N, truth-date)`；红 `#d62728` = 主模型，图例 = 模型列名；其他模型按固定调色板轮换（避开蓝/红/橙/紫/深灰，这些已被真值、主模型、高亮、线上历史、本地基线占用；绿 `#2ca02c` 是反事实线的，排到最后）：`#17becf #e377c2 #bcbd22 #8c564b #7f7f7f #2ca02c` 循环，实线 lw 1.0。反事实 / K_t / 本地基线的附加线照旧排在后面。
- **RMSE**：主模型 RMSE 进标题（现有位置）；其他模型各在 `_aligned(truth, pred_m, win=切片)` 交集上算一个，以 extras 的 `title_note` 形式写 `  <模型> RMSE=x.xxx`。全部只在切片 24h 内算，与 CSV 一致。
- `fill_between` 只画真值与主模型之间（现状）。

## 5. 指标与 CSV

- 真值 = TXT 序列；预测 = 主模型。`power_rmse / nRMSE / bias / 南网口径 / factor 扫描 / hourly / 反事实 / K_t / 归因` 的计算点集和公式一概不变，只是 `truth` 换了来源。
- CSV 列结构不变。`fleet_ranking.csv` 首行注释不加；终端开头播报一行 `metric model = <名>，plotted models = [...]，truth = <root>/<truth-date>/IN  Tjlx=<n>`。
- 归因：`E_t` 改用 TXT 真值；其余不变。

## 6. 参数变更一览

| 参数 | 变化 |
|---|---|
| `--predict` | 含义改为 ds 格式 parquet；仍可在 `--counterfactual` 下省略 |
| `--hist-root` | **必填** |
| `--truth-date` | 新增，缺省 D+5 |
| `--metric-model` | 新增，缺省 `METRIC_MODEL_DEFAULT` |
| `--pred-models` | 新增，可选 |
| `--power-col` | **删除** |
| `--pred-col-template` | 保留（内部帧列名模板，用户一般不碰） |

`run_short.sh` CONFIG 段加 `HIST_ROOT` 必填校验、`TRUTH_DATE`、`METRIC_MODEL`、`PRED_MODELS`。

## 7. mock

`make_mocks.py` 改为生成：

- `mock_predict.parquet`：ds 格式，每站一行，`timestamp_win = D 10:00`，两个模型列 `TransformersAdaptedM1Model`、`MoiraiPvForecaster_pred`（第二个 = 第一个加噪），各 480 点。
- `mock_hist_root/{D}/IN/{plantid}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt`（D-7..D，Tjlx 0/1 各一行）与 `mock_hist_root/{D+5}/IN/{plantid}/...`（D-7..D+5）。真值 = 原 mock 的 `observe_power_future` 按天折成 V 列，Tjlx=1；Tjlx=0 行乘 1.05 当「原始」。
- `run_short.sh mock` 默认 `HIST_ROOT=mock_hist_root`。
- input 表仍带 `observe_power_future` 列（schema 照抄真实表），脚本不再读它。

## 8. 鲁棒 / 不静默

- 主模型不在 predict 表 / `--pred-models` 列出的名字不在表里 / `--truth-date` 文件夹不存在 → 都是 `SystemExit`，报出实际有什么。
- 某站 TXT 无文件 / 无该 Tjlx 行 / 裁完全空 → 该站真值为空：右下角走现有「prediction only, no truth」画法（只画预测线们 + 高亮），不进 CSV 指标；沿用 `history_raw._report` 的逐站点名。
- 某站某模型 list 为空 / 全 NaN → 该模型线不画并 warn；主模型空 → 该站 skip（现状）。
- predict 表无任何模型列 → `SystemExit`。

## 9. 测试

`test_station_analysis_short.py` 的共用 fixture 改为写 TXT 树（D 与 D+5 两个文件夹）+ ds 格式 predict；现有用例在新 fixture 上应全部保持通过（指标公式没变）。新增：

- ds 加载：模型列自动识别；`--pred-models` 子集与顺序；主模型缺失 → SystemExit 且消息含可选列名；同站多行只取 D 那一窗并告警。
- 真值：`--truth-date` 缺省 = D+5；文件夹不存在 → SystemExit 且列出已有日期；裁剪范围 `[D 10:15, D+5 00:00]`；Tjlx 跟随 `--hist-tjlx`。
- 索引对照：构造 480 点 list，断言 D+1 切片取到的恰是 `[55:151]`、D+4 为 `[343:439]`。
- 面板：D+1 图 x 轴起点 D 10:15、终点 D+2 00:00 前一点；高亮段数 D+1=1、D+4=2（检查 `ax.patches` / 由 `_draw_win_panel` 返回的 bands 数）；额外模型线数 = 模型数 − 1；标题含每个额外模型的 RMSE。
- 布局：`plot_station_combined` 产出的 figure 有 4 个 axes，尺寸 36×18；第 3、4 个 axes 的宽度等于整图可用宽度（通宽）。
- CSV：只有主模型的列；换 `--metric-model` 后 `power_rmse` 随之变化。
- `--power-col` 不再被接受（argparse 报错）。
- `test_history_avail_power.py` 加 `folder_date` 用例：显式给日期时开的是那个文件夹。
- 端到端：`make_mocks.py` + `run_short.sh mock` 跑通，产物含 D+1/D+4 两套图与 CSV。

## 10. 文档

README：数据契约表（predict 行、真值行）、§③ 右下面板描述、§⑥ 补「真值也从这里读、文件夹日期取 `--truth-date`」、命令行参数清单、`run_short.sh` 用法。
