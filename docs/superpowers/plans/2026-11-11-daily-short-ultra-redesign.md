# 短期 + 超短期每日分析重构 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 每天一个 `run_daily.sh` 出齐 4 份报告（短期新报告 / 刷新 D+1 / 刷新 D+4 / 超短期）；输入换成线上 ds 格式（原始气象 → 聚合）、多模型、场站 / 省级分开打分；面板改为配置驱动的 3×2；数据缺失只降级不报错。

**Architecture:** 底层是一组小 loader（`ds_io` 找文件 / `input_table` 读 + 聚合 / `covariate_real` / `history_raw` 宽表真值 / `predict_ds` 短期预测 / `ultra` 超短期 16 lead 矩阵），统一产出「站 → `pd.Series`」。中间层 `panels.py`（配置）+ `panel_data.py`（按配置取线）把每站拼成 `PanelData` 列表，`plots_station.py` 通用渲染成 N×2 网格。两个 CLI 只做编排与 CSV。反事实 / 归因 / 线上历史 / info.csv 整块删除。

**Tech Stack:** Python 3.10+（服务器 3.11），pandas / numpy / pyarrow / matplotlib，pytest。

**Spec:** `docs/superpowers/specs/2026-11-11-daily-short-ultra-redesign-design.md`

## Global Constraints

- 只依赖 `pandas / numpy / pyarrow / matplotlib`；matplotlib 只在函数体内 import 并 `matplotlib.use("Agg")`。整个目录（两个 `.py` 入口 + `pvcore/`）拷走即可跑，不 import `NextGenPVForecast` 下任何东西。
- 时间：一律本地时间，`STEP = 15min`。历史 list 反向（`list[-1]` 落在 `timestamp_win`），预测 list 正向（第 k 个元素落在 `timestamp_win + 15min×(k+1)`）。用现成 `timeseries.series_from_lists_history` / `series_from_lists`。
- 列名：`station`、`timestamp_win`、`update_time`、容量 `cap_power_on_val`、GHI 真值 `GHI_real_future`。
- 区域伪站判据：`history_raw.is_area_station(st)`（站名含 `province`）。
- 超短期：`N_LEADS = 16`；预测 list 只取前 16 个；起报范围缺省 `02:15`–`19:45`（两端含）。
- 颜色：真值 `#1f77b4`、打分模型 `#d62728`、窗口高亮 `#ff7f0e` alpha 0.12；其余线轮换 `#ff7f0e #2ca02c #9467bd #8c564b #e377c2 #17becf #bcbd22 #7f7f7f`。
- **不报错原则**：只有 argparse 级用法错误才退出；文件 / 列 / 站 / 长度 / 全 NaN 一律 `print("  [warn] ...")` 后降级；每站处理包 `try/except Exception`，打印 `  [error] station <st>: <exc>` 后继续。画图一律在 15min 完整网格上 reindex（缺口留 NaN → 断线），**不填 0**。
- 本目录**不是 git 仓库**：没有 commit 步骤，每个 Task 以「全量测试绿」收尾：`.venv/bin/python -m pytest -q`。
- 测试文件放项目根目录 `test_*.py`（沿用现有布局），用 `tmp_path` 造数据。

## Review Focus

1. 一份 ultra 预测文件里同时缺某站、或某模型列只在部分起报文件里出现 → 该站该模型缺的 (t,k) 为 NaN，不丢整个模型（Task 7 `test_model_missing_in_some_issue_files_is_nan_there`）。
2. input parquet 存在但聚合要用的原始字段全缺 → `general_*` 列为全 NaN，面板显示 no data，其余面板照画（Task 3 `test_load_input_without_raw_fields_still_returns_table`）。
3. `HIST_ROOT` 最新文件夹里某站文件缺失 / 窗口日期还没到 → 该站只画预测线、不进 CSV，日志汇总「真值未到」（Task 11 `test_new_report_without_truth_draws_prediction_only`）。
4. `--covariate-real` 指向不存在的路径 → 告警，GHI 真值线不画，不退出（Task 4 `test_missing_covariate_path_warns_and_skips`）。
5. `cap_power_on_val` 缺失或 ≤0 → 该站 nRMSE / 南网准确率留空，RMSE 仍出（Task 11 `test_missing_capacity_leaves_nrmse_blank`）。

---

### Task 1: 聚合代码拷入 pvcore

**Files:**
- Create: `pvcore/aggregation.py`（逐字拷贝 `/Users/tqa946816/Library/CloudStorage/OneDrive-Personal/华为/NextGenPVForecast/nanwang_online/feature_aggregation.py`，文件头加一行注释写明来源与拷贝日期 2026-11-11）
- Create: `pvcore/weather_rules.py`（逐字拷贝同目录 `weather_aggregation_rules_v2_1.py` 的 `POINTS` 与 `RULES`，含注释掉的块；删除 `__main__` 断言）
- Test: `test_aggregation.py`

**Interfaces:**
- Produces: `pvcore.aggregation.aggregate_features(df, rules) -> pd.DataFrame`；`pvcore.weather_rules.RULES: list[dict]`、`POINTS: tuple`

- [ ] **Step 1: 写失败测试**

```python
def _row(n, src):  # src: {field: value or None}，每个字段一个长 n 的 list
    ...
def test_general_ghi_is_median_of_three_sources():
    # 每个 GDFS_JTHFGNED_MID_JTNWQISX_GHI_p{P} = 100、EC_JTKRD7RO_GHI_p{P} = 200（P ∈ POINTS），GHI_SOLARGIS = 400，list 长 4
    out = aggregate_features(df, RULES)
    assert np.allclose(out.loc[0, "general_GHI"], [200.0] * 4)
def test_min_valid_two_gives_nan_with_one_source():
    # 只给 GHI_SOLARGIS
    assert np.isnan(out.loc[0, "general_GHI"]).all()   # 或该列为标量 NaN：断言 np.isnan(np.asarray(v, float)).all()
def test_original_columns_are_kept():
    assert "GHI_real" in out.columns and "observe_power" in out.columns
```

- [ ] **Step 2:** `.venv/bin/python -m pytest test_aggregation.py -q` → FAIL（ImportError）
- [ ] **Step 3:** 拷贝两个文件。
- [ ] **Step 4:** 同上命令 → PASS；全量 `-q` 绿。

---

### Task 2: 文件发现与安全读取 `pvcore/ds_io.py`

**Files:**
- Create: `pvcore/ds_io.py`
- Test: `test_ds_io.py`

**Interfaces:**
- Produces:
  - `read_parquet_safe(path: str, columns: list[str] | None = None) -> pd.DataFrame | None`：读失败 → warn，返回 None；`columns` 里不存在的列忽略（先读 schema 取交集）。`timestamp_win` / `update_time` 存在时转 `datetime64`。
  - `resolve_parquet(path: str, tag: str) -> str | None`：文件存在 → 原样；目录 → 其中 `*.parquet`，一个直接用，多个取 `update_time` 最大值最大的那份（并 warn 列出全部）；不存在 / 空目录 → warn，None。
  - `issue_files(dirpath: str, tag: str) -> dict[pd.Timestamp, str]`：文件名首段 `^(\d{12})_` 解析为起报时刻；同一时刻多份取 `update_time` 最大；解析不了的文件名 warn 跳过；目录不存在 → warn，`{}`。
  - `model_columns(df: pd.DataFrame, exclude=("station", "timestamp_win", "update_time")) -> list[str]`：除 exclude 外至少一个单元格是 list/ndarray 的列，保持表内顺序。

- [ ] **Step 1: 写失败测试**：`test_resolve_dir_with_one_file`、`test_resolve_dir_picks_latest_update_time`（两份文件，`update_time` 分别 10:14 / 10:50 → 选后者）、`test_resolve_missing_returns_none_and_warns`（capsys 含 `[warn]`）、`test_issue_files_parses_token_and_dedups`（`202611090215_x.parquet`、`202611090230_a.parquet`、`202611090230_b.parquet`（后者 update_time 更大）、`readme.txt` → 键 `{02:15, 02:30}`，02:30 对应 `_b`）、`test_model_columns_skips_scalars`（`station`、`timestamp_win`、`update_time`、list 列 `A`、标量列 `cap` → `["A"]`）、`test_read_parquet_safe_ignores_unknown_columns`。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 3: input 表 `pvcore/input_table.py`

**Files:**
- Create: `pvcore/input_table.py`
- Test: `test_input_table.py`

**Interfaces:**
- Consumes: `ds_io.resolve_parquet`、`ds_io.read_parquet_safe`、`aggregation.aggregate_features`、`weather_rules.RULES`
- Produces:
  - `load_input(path: str, tag: str = "input") -> pd.DataFrame | None`：resolve → read → `aggregate_features(df, RULES)`；聚合抛异常 → warn 并返回未聚合的表。
  - `aggregate(df: pd.DataFrame) -> pd.DataFrame`：上面的聚合步骤单独暴露（超短期逐文件用）。
  - `station_rows(df, st) -> pd.DataFrame`：`df[df.station.astype(str) == str(st)]`。
  - `col_series(rows: pd.DataFrame, col: str, side: str) -> pd.Series`：`side="hist"` 反向展开、`"future"` 正向展开；列不存在 → 空 Series。
  - `capacity(rows: pd.DataFrame) -> float | None`：`cap_power_on_val` 标量或 list，取最后一个有限且 >0 的值；没有 → None。

- [ ] **Step 1: 写失败测试**：`test_load_input_aggregates_general_columns`（造含原始字段的表，断言 `general_GHI`、`general_TEMP_predict` 存在且值为中位数）、`test_load_input_without_raw_fields_still_returns_table`（只有 `station`/`timestamp_win`/`observe_power` → 返回非 None，`general_GHI` 列全 NaN 或缺失都可，`col_series(rows, "general_GHI", "hist")` 为空）、`test_col_series_hist_last_element_at_win`（长 672 历史 list，末元素时间 == `timestamp_win`）、`test_col_series_future_first_element_plus_15min`、`test_capacity_scalar_list_and_missing`（`50.0` → 50；`[0, 48.0, nan]` → 48；缺列 → None；`0` → None）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 4: GHI 真值 `pvcore/covariate_real.py`

**Files:**
- Create: `pvcore/covariate_real.py`
- Test: `test_covariate_real.py`

**Interfaces:**
- Consumes: `ds_io.resolve_parquet`、`read_parquet_safe`、`timeseries.series_from_lists`
- Produces: `load_covariate_real(paths: list[str] | None, col: str = "GHI_real_future") -> dict[str, pd.Series]`：每条路径 resolve（目录取其中全部 parquet，不只最新——用户可能把多天放一个目录）；每站把所有来源按 `timestamp_win` 升序摊平，重叠时刻取 `timestamp_win` 最新来源的值（后来者 `combine_first` 覆盖）；NaN 点丢弃。`paths` 为空 → `{}` 且不告警。缺列 → warn 跳过该文件。

- [ ] **Step 1: 写失败测试**：`test_two_files_stitch_and_later_wins`（文件 A win=11-08 10:00 全 1.0，文件 B win=11-09 10:00 全 2.0 → 11-09 10:15 之后为 2.0、之前为 1.0）、`test_missing_covariate_path_warns_and_skips`（一条不存在 + 一条有效 → 结果只来自有效那条，capsys 含 `[warn]`）、`test_station_absent_is_just_absent`、`test_empty_paths_returns_empty_dict`。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 5: 功率真值取最新文件夹、不再硬退出 `pvcore/history_raw.py`

**Files:**
- Modify: `pvcore/history_raw.py`（`load_raw_history` 里 `raise SystemExit(...)` 改为 warn + `return {}`；新增两个函数）
- Modify: `test_history_avail_power.py`（`test_load_raw_history_missing_root_is_a_hard_error` 改名 `test_load_raw_history_missing_root_warns_and_returns_empty`，断言返回 `{}` 且 stdout 含 `[warn]`）

**Interfaces:**
- Produces:
  - `latest_date_folder(root: str) -> pd.Timestamp | None`：`root` 下名字能 `pd.Timestamp(name)` 解析成 `YYYY-MM-DD` 的子目录里最大的；没有 → None。
  - `load_power_truth(root: str | None, stations, t_start, t_end, tjlx: int = 1, area_id=None, truth_date=None) -> dict[str, pd.Series]`：`folder = truth_date or latest_date_folder(root)`；root 为 None / 不存在 / 无日期文件夹 → warn，`{}`；否则调 `load_raw_history(..., folder_date=folder, tag="truth")` 并对每站 `dropna()`。打印一行 `  [truth] folder=<YYYY-MM-DD> Tjlx=<n> window <t_start> -> <t_end>`。

- [ ] **Step 1: 写失败测试**（追加到 `test_history_avail_power.py`）：`test_latest_date_folder_picks_max_and_ignores_junk`（`2026-11-08/`、`2026-11-10/`、`tmp/` → 11-10）、`test_load_power_truth_uses_latest_folder`（11-10 文件夹里 PDate 11-08、11-09 有值、11-10 全 null → 11-09 全天 96 点有值，11-10 无点）、`test_load_power_truth_truth_date_overrides`、修改后的 missing-root 测试。宽表造法复用该文件现有 helper。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿（此时旧短期测试若因 SystemExit 语义改变失败，在本 Task 内把对应断言改成新语义）。

---

### Task 6: 短期 ds 预测 `pvcore/predict_ds.py`

**Files:**
- Create: `pvcore/predict_ds.py`
- Test: `test_predict_ds.py`

**Interfaces:**
- Consumes: `ds_io.resolve_parquet`、`read_parquet_safe`、`model_columns`、`timeseries.series_from_lists`、`history_raw.is_area_station`
- Produces:
  - `load_short_predictions(paths: list[str], report_day, pred_models: list[str] | None = None) -> dict[str, dict[str, pd.Series]]`：`{站: {模型: Series}}`。只收 `timestamp_win` 落在 `report_day` 那天的行（其余 warn 计数）；同站出现在多份文件 → warn，保留先给的那份；`pred_models` 给出时只保留这些模型并按其顺序，任何文件都没有的名字 → warn；全 NaN 的单元格 → 该站该模型不入 dict。
  - `metric_model_for(st, station_model: str | None, prov_model: str | None) -> str | None`：`is_area_station(st)` → `prov_model`，否则 `station_model`。

- [ ] **Step 1: 写失败测试**：`test_station_and_prov_files_merge_with_different_models`（场站文件模型 `A,B`、省级文件模型 `C` → 场站键 `{A,B}`、省级键 `{C}`）、`test_rows_off_report_day_ignored`、`test_duplicate_station_keeps_first_and_warns`、`test_pred_models_filters_and_orders`、`test_all_nan_cell_is_dropped`、`test_metric_model_for_province`。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 7: 超短期 16 lead 重建 `pvcore/ultra.py`

**Files:**
- Create: `pvcore/ultra.py`（替代 `pvcore/ultra_loaders.py`，后者在 Task 14 删除）
- Test: `test_ultra.py`

**Interfaces:**
- Consumes: `ds_io.issue_files`、`read_parquet_safe`、`model_columns`、`input_table.aggregate`
- Produces:
  - `N_LEADS = 16`；`target_grid(D) -> pd.DatetimeIndex`（D 00:00 … 23:45，96 点）。
  - `issue_window(D, start="02:15", end="19:45") -> tuple[pd.Timestamp, pd.Timestamp]`。
  - `load_ultra_predictions(dirs: list[str], D, start="02:15", end="19:45", pred_models=None) -> dict[str, dict[str, pd.DataFrame]]`：`{站: {模型: DataFrame(index=target_grid(D), columns=1..16)}}`，单元 `(t, k)` = 起报 `S = t − 15min×k` 那份文件里该站该模型 list 的第 k 个元素（`list[k-1]`）。规则：S 在 `issue_window` 外 → **0.0**；S 在窗口内但文件缺 / 该站缺 / 该模型列缺 / 值非有限 → **NaN**。只读 date=D 目录（`dirs` 即场站、省级两个当天目录），不读前后一天。多目录同一起报：按站合并（同站重复 → 先给的目录优先）。
  - `apply_night_zero(mat: pd.DataFrame, D, start="02:15", end="19:45") -> pd.DataFrame`：目标 t 不在 `[D start, D end]`（两端含）的整行置 0.0。
  - `lead_average(mat: pd.DataFrame) -> pd.Series`：逐行 `nanmean`，全 NaN 行 → NaN。
  - `load_ultra_inputs(input_dir: str, D, start="02:15", end="19:45") -> list[tuple[pd.Timestamp, pd.DataFrame]]`：窗口内每份 ultra input 读入并 `aggregate`，按 S 升序；读失败的文件 warn 跳过。
  - `lead1_series(inputs, st, col: str) -> pd.Series`：每个 S 取该站 `col` list 的第 1 个元素，落在 `S + 15min`。

  调用顺序（Task 12 用）：`apply_night_zero(load_ultra_predictions(...)[st][m])` → 曲线 `lead_average(...)`；准确率用同一矩阵。

- [ ] **Step 1: 写失败测试**：造 D=2026-11-09、起报 02:15–19:45 每 15min 一份文件，值编码为 `S.hour*100 + S.minute + k/100`。
  - `test_cell_comes_from_issue_t_minus_k`：t=10:00、k=3 → 来自 S=09:15 的 `list[2]`。
  - `test_issue_outside_window_is_zero`：t=02:30、k=2（S=02:00）→ 0.0；t=00:00 整行 0.0。
  - `test_missing_issue_file_inside_window_is_nan`：删掉 12:00 那份 → t=12:15,k=1 为 NaN。
  - `test_model_missing_in_some_issue_files_is_nan_there`：某模型列只在一半文件里 → 其余为 NaN，模型仍在 dict 里。
  - `test_only_first_16_of_192_used`：list 长 192，第 17 个以后的值不出现在矩阵中。
  - `test_apply_night_zero`：20:00 行原本非 0 → 置 0；19:45 行保留。
  - `test_lead_average_nanmean`。
  - `test_lead1_series_maps_to_s_plus_15`。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。按 (S, 文件) 循环一次性读入（每份只读 `station` + 模型列），再填矩阵；不要对 96×16 逐格读文件。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 8: 面板配置与按配置取线 `pvcore/panels.py`、`pvcore/panel_data.py`

**Files:**
- Create: `pvcore/panels.py`、`pvcore/panel_data.py`
- Test: `test_panels.py`

**Interfaces:**
- Produces（`panels.py`，只放定义与配置）：

```python
@dataclass(frozen=True)
class Col:
    name: str = ""
    source: str = "input"        # "input" | "covariate_real" | "power_truth"
    role: str = "line"           # "line" | "pred" | "truth"
    label: str | None = None
    color: str | None = None
    ls: str = "-"

@dataclass(frozen=True)
class Models:                    # 展开为全部（或 --pred-models 选中的）模型线
    pass

@dataclass(frozen=True)
class Panel:
    row: str                     # 行名，如 "GHI"
    side: str                    # "hist" | "future"
    lines: tuple                 # Col / Models

SHORT_PANELS: tuple[Panel, ...]  # 内容 = spec §4.1 那 6 个
ULTRA_PANELS = SHORT_PANELS
def row_names(panels) -> list[str]   # 首次出现顺序
```

- Produces（`panel_data.py`）：

```python
@dataclass
class Line:
    label: str
    series: pd.Series            # 可能为空
    role: str                    # "line" | "pred" | "truth" | "model" | "metric_model"
    color: str | None
    ls: str

@dataclass
class PanelData:
    panel: Panel
    lines: list[Line]
    note: str = ""               # 标题附加（RMSE、准确率、"truth not available" 等），由编排层填

def build_panels(panels, fetch, models: dict[str, pd.Series], metric_model: str | None) -> list[PanelData]
    # fetch(col: Col, side: str) -> pd.Series；Models() 展开为 models 的每一项，
    # metric_model 那条 role="metric_model"，其余 role="model"
def scored_pair(pd_: PanelData) -> tuple[pd.Series, pd.Series] | None
    # 面板里有非空 "pred"/"metric_model" 与非空 "truth" 时返回 (pred, truth)，否则 None
```

- [ ] **Step 1: 写失败测试**：`test_short_panels_layout`（`row_names(SHORT_PANELS) == ["GHI", "TEMP", "Power"]`，每行 hist/future 各一）、`test_build_panels_expands_models_and_marks_metric`、`test_missing_column_gives_empty_line_not_error`（fetch 返回空 Series → Line 仍在、series 为空）、`test_scored_pair_none_without_truth`、`test_adding_a_col_adds_a_line`（往 GHI hist 面板 lines 加 `Col("GHI_SOLARGIS")` 的副本配置 → 该面板多一条线；证明「加一行即可」）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 9: 通用每站图 `pvcore/plots_station.py`

**Files:**
- Create: `pvcore/plots_station.py`
- Test: `test_plots_station.py`

**Interfaces:**
- Consumes: `panel_data.PanelData`、`panels.row_names`、`plotting._cn_font`、`plotting.fmt_time_axis`、`timeseries.sanitize`
- Produces: `plot_station(st, title: str, panel_data: list[PanelData], out_path: str, tick_hours: int, future_range: tuple, bands: list[tuple] = ()) -> str | None`
  - 网格 = `len(row_names) × 2`，左 hist、右 future；`figsize=(22, 5.2 * nrows)`。
  - 每条线：在本面板 x 范围的完整 15min 网格上 `reindex`（hist 面板范围 = 本面板所有线并集的 min..max；future 面板 = `future_range`），NaN 断线。
  - 空线：不画，但图例加 `"<label> (no data)"`（用 `ax.plot([], [], ...)`）。整面板所有线都空 → 面板中央 `no data`。
  - 颜色：`truth` → `#1f77b4` lw 1.4；`metric_model` → `#d62728`；其余按 Global Constraints 轮换；`Col.color` 显式给出时优先。
  - future 面板画 `bands` 橘色背景；标题 = `f"{row} ({side})" + note`。
  - 保存失败 → warn，返回 None。

- [ ] **Step 1: 写失败测试**：`test_plot_station_writes_png`（3 行，含一条带 NaN 缺口的线、一条空线、一个全空面板 → 文件存在且 >0 字节）、`test_gap_is_not_filled`（对 helper `_on_grid(series, t0, t1) -> pd.Series` 断言缺口处为 NaN；把这个 helper 放在本模块并在测试中直接调用）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 10: 新格式 mock `make_mocks.py`

**Files:**
- Modify (rewrite): `make_mocks.py`
- Test: `test_make_mocks.py`

**Interfaces:**
- Consumes: `history_raw.WIDE_FILENAME / AREA_WIDE_FILENAME / station_to_plant_id / is_area_station`、`solar.clear_sky_ghi`、`weather_rules.POINTS`
- Produces: `build_mocks(out_dir: str, today: str = "2026-11-11", n_stations: int = 3, seed: int = 0) -> dict[str, str]`，返回键：`train_root`、`hist_root`、`covariate_root`。CLI：`python make_mocks.py --out-dir DIR [--today ...] [--stations N]`。

产出（`AREA = "area=province_guangxi_solar"`，站 `plant_guangfu1358…` + `province_guangxi_solar`）：

| 路径 | 内容 |
|---|---|
| `{train_root}/ds_trajectory_input/{AREA}/predict_type=short/date={D}/{D:%Y%m%d}1000_{D:%Y%m%d}100000.parquet`，D ∈ T−6…T−2 | 每站一行：9 格点原始字段（规则里引用的全部 `*_p{P}` 与 `*_p{P}_predict`）、`GHI_SOLARGIS`/`TEMP_SOLARGIS`（+`_predict`）、`GHI_real`、`observe_power_repaired`、`final_power`、`observe_power`、`cap_power_on_val`、`lng`、`lat`；历史 672、预测 480 |
| `…/predict_type=ultra_short/date={T−2}/{S}_….parquet`，S = 02:15…19:45 | 同上字段，`timestamp_win = S` |
| `{train_root}/ds_trajectory_pred_short_station/…/date={D}/…parquet` | 场站：`TransformersAdaptedM1Model_B`、`TransformersAdaptedTimesFM3Model`、`observe_power_predict_update`（480）、`update_time` |
| `{train_root}/ds_trajectory_pred_short_prov/…` | 省级一行：`TransformersAdaptedM6Model_B`、`observe_power_predict_update` |
| `{train_root}/ds_trajectory_pred_ultra_short_station/…/predict_type=ultra_short/date={T−2}/{S}_….parquet` | `TransformersAdaptedTimesFM3Model`、`observe_power_predict_update`（192）；**故意缺 S=12:00 那份** |
| `{train_root}/ds_trajectory_pred_ultra_short_prov/…` | 省级：`TransformersAdaptedM7Model`、`observe_power_predict_update` |
| `{covariate_root}/date={D}/old.parquet`，D ∈ T−7…T−2 | `station`、`timestamp_win`、`GHI_real_future`（480）；**不含省级伪站** |
| `{hist_root}/{YYYY-MM-DD}/IN/{plant}/DQYC_IN_HISTORY_AVAIL_POWER_WIDE.txt` + AREA 文件，文件夹 T−8…T−1 | 累积行；最新文件夹 T−1 那一行全 `null` |

另：第一个场站的 `GHI_real` 全 NaN（覆盖「断线 / no data」）。

- [ ] **Step 1: 写失败测试**：`test_build_mocks_tree`（关键文件存在；ultra 场站目录 71 份（缺 12:00）；covariate 无 `province_guangxi_solar`；`latest_date_folder(hist_root) == T−1`）、`test_mock_input_aggregates`（`load_input(短期 input)` 后 `general_GHI` 非全 NaN）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现（造数沿用现有晴空 × 云况的思路，保持数值合理即可）。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 11: 短期编排与 CLI

**Files:**
- Modify (rewrite): `station_analysis_short.py`、`pvcore/short_analysis.py`
- Modify: `pvcore/plots_short.py`（只留 `_barh`、`_scatter`、`_heatmap`、`plot_dashboard`；删 `_station_figure`、`plot_station_combined`、`plot_kt_scan`、`plot_cf_overview`）
- Modify: `pvcore/metrics.py`（删 `cf_decomposition`、`pooled_rmse`；`resolve_cap` 保留给 GHI nRMSE 用）
- Delete: `test_station_analysis_short.py`、`test_ds_predict.py`
- Test: `test_short_e2e.py`

**Interfaces:**
- Consumes: Task 2–9 全部；`metrics.rmse / nanwang_factor_row / hourly_nrmse / flag_outliers / resolve_cap`；`plots_short.plot_dashboard`；`timeseries._aligned / night_mask / window_mask`
- Produces:
  - CLI 参数按 spec §8（短期）。`--date` 缺省 = input `timestamp_win` 最早那天；`--windows` 缺省 `D+1,D+4`，逗号分隔，未知标签 → argparse error。
  - `pvcore.short_analysis.compute_windows(D, wanted: list[str]) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]`
  - `pvcore.short_analysis.run_window(ctx, label, win, out_dir) -> dict`，`ctx` 是 `ShortContext` dataclass：`inp, preds, cov, truth, report_day, args`。

行为：
1. `main` 读一次：`load_input`、`load_short_predictions`、`load_covariate_real`、`load_power_truth(t_start=D, t_end=D+5天)`。input 为 None → 打印一行、`sys.exit(1)`（这是「整份报告输入缺失」的唯一退出口）。
2. 每个窗口写 `{out}/{YYYYMMDD}/{label}/`：每站 `station_<站>.png`（`plot_station`，`future_range = (D 10:15, win_end)`，bands 同旧：D+4 也高亮 D+1）。
3. 每站：`fetch` 用 `col_series` / `cov` / `truth`；`metric = metric_model_for(st, args.metric_model_station, args.metric_model_prov)`；功率打分 = `_aligned(truth, models[metric], drop_night, night_end_hour, win)`，`cap = capacity(rows)`；`nrmse = rmse/cap*100`，`nanwang_factor_row` 用窗口全部点（不去夜间），`gccap = cap`；cap 为 None → 两者留空。GHI：`scored_pair(GHI future)` → `ghi_rmse`、`ghi_nrmse = rmse / resolve_cap(None, truth_vals) * 100`。每个可打分 future 面板一行 `station_feature_rmse.csv`（`feature = row`）。
4. CSV：`station_power_rmse.csv`（场站，列 `station, model, power_rmse, power_nrmse, nanwang_official_power, capacity, n_points, t_start, t_end`，按 `power_rmse` 降序）、`province_power.csv`（区域伪站，同列）、`station_feature_rmse.csv`、`fleet_ranking.csv`（场站，列 `station, power_rmse, power_nrmse, power_bias_pct, capacity, n_points, <nanwang factor 列>, ghi_rmse, ghi_nrmse, power_outlier, power_rank`，有 `nanwang_official_power` 按其升序，否则 `power_nrmse` 降序）、`fleet_overview.png`（`plot_dashboard`，`have_ghi = 任一站有 ghi_nrmse`）。没有任何可打分的站 → 不写空 CSV，打印 `  [<label>] truth not available for N station(s) -> prediction only`。
5. `--worst-only N`：按 `power_nrmse` 排名后只画最差 N 站（沿用旧逻辑）。

- [ ] **Step 1: 写失败测试**（`build_mocks(tmp_path)` 一次，`subprocess.run([sys.executable, "station_analysis_short.py", ...])`）：
  - `test_refresh_d1_writes_only_d1`（D=T−3，`--windows D+1` → 只有 `D+1/`，`station_power_rmse.csv` 有行）。
  - `test_refresh_d4_scores_against_latest_folder`（D=T−6，`--windows D+4` → 有行，`nanwang_official_power` 有限）。
  - `test_new_report_without_truth_draws_prediction_only`（D=T−2 → 退出码 0，PNG 存在，无 `station_power_rmse.csv`，stdout 含 `truth not available`）。
  - `test_province_goes_to_province_csv`（`province_power.csv` 只含 `province_guangxi_solar`，`fleet_ranking.csv` 不含它）。
  - `test_missing_capacity_leaves_nrmse_blank`（改 mock 里一站 `cap_power_on_val` 为 NaN 后跑 → 该站 `power_rmse` 有值、`power_nrmse` 空）。
  - `test_missing_covariate_and_bad_predict_path_do_not_exit`（`--covariate-real /nope --predict /nope2 <有效场站目录>` → 退出码 0）。
  - `test_removed_flags_are_gone`（`--counterfactual` → 退出码 2）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 12: 超短期编排与 CLI

**Files:**
- Modify (rewrite): `station_analysis_ultra_short.py`
- Modify: `pvcore/metrics.py`（`nanwang_ultrashort` 不变，确认它接受 Task 7 的矩阵）
- Delete: `test_station_analysis_ultra_short.py`、`pvcore/plots_ultra.py`
- Test: `test_ultra_e2e.py`

**Interfaces:**
- Consumes: Task 2–9；`ultra.*`；`metrics.rmse / nanwang_ultrashort`
- Produces: CLI 参数按 spec §8（超短期），`--date` 必填。

行为：
1. 读：`load_ultra_inputs(--input-dir)`；历史面板用最早那份（`inputs[0]`）的 `col_series(side="hist")`；未来气象面板用 `lead1_series`。预测：`load_ultra_predictions(--predict-dir 多份)` → 每站每模型 `apply_night_zero` → `lead_average` 作为 `Models()` 的线。真值：`load_power_truth(t_start=D, t_end=D+1天)`；GHI 真值 `load_covariate_real`。
2. `future_range = (D 00:00, D+1 00:00)`，无 bands。图写 `{out}/{YYYYMMDD}/stations/station_<站>.png`。
3. 打分（metric 模型）：`power_rmse` / `power_nrmse` = 平均曲线对真值、96 点、`--drop-night` 生效；`nanwang_ultrashort(truth, 置0后的矩阵, cap)`，96 点不受 `--drop-night` 影响。
4. CSV：`station_power_rmse.csv`（场站，列 `station, model, power_rmse, power_nrmse, nanwang_ultrashort, capacity, n_points`）、`province_power.csv`、`station_feature_rmse.csv`。
5. 某站 input / 预测完全没有 → 跳过并 warn；input 目录整个没有文件 → `sys.exit(1)`。

- [ ] **Step 1: 写失败测试**：
  - `test_ultra_runs_on_mocks`（D=T−2 → 退出码 0，CSV 有场站行，`nanwang_ultrashort` 在 (0,100]）。
  - `test_ultra_night_rows_are_zero_in_curve`（直接调 `ultra` 函数在 mock 上：t=21:00 平均值 == 0）。
  - `test_ultra_missing_issue_does_not_exit`（mock 已缺 12:00；stdout 不含 `Traceback`）。
  - `test_ultra_province_separate_csv`。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 13: 每日脚本

**Files:**
- Create: `run_daily.sh`
- Modify: `run_short.sh`（只留 `mock` 与 `basic` 两个模式；mock 模式改为 `build_mocks` 到 `mock_data/` 后跑 `run_daily.sh`）
- Test: `test_run_daily.py`

**Interfaces:**
- `run_daily.sh` 顶部 CONFIG（均可环境变量覆盖）：`TRAIN_ROOT=/home/nfdw/nuoya/data/train`、`AREA=province_guangxi_solar`、`HIST_ROOT=`（必填）、`COVARIATE_REAL_TMPL=`（含 `{date}` 占位，可空）、`OUT=daily_out`、`METRIC_MODEL_STATION_SHORT`、`METRIC_MODEL_PROV_SHORT`、`METRIC_MODEL_STATION_ULTRA`、`METRIC_MODEL_PROV_ULTRA`、`TODAY`（缺省系统日期）、`PY=python3`。
- 日期用 `"$PY" -c` 计算（不依赖 GNU/BSD `date` 差异）：`NEW=T−2`、`R1=T−3`、`R4=T−6`、`ULTRA=T−2`。
- 任务与参数：
  1. 短期新报告：`--date $NEW`，`--input …/ds_trajectory_input/area=$AREA/predict_type=short/date=$NEW`、`--predict` 场站与省级 `date=$NEW` 目录、`--covariate-real` 模板代入 `$NEW`（模板为空则不传）、`--out-dir $OUT/short`。
  2. 刷新 D+1：同上换 `$R1`，加 `--windows D+1`。
  3. 刷新 D+4：换 `$R4`，加 `--windows D+4`。
  4. 超短期：`--date $ULTRA`、`--input-dir …/predict_type=ultra_short/date=$ULTRA`、`--predict-dir` 场站与省级 ultra 目录、`--covariate-real` 代入 `ULTRA−1` 与 `ULTRA` 两天、`--out-dir $OUT/ultra`。
- 每个任务失败不中断（不用 `set -e` 包住任务调用）；结尾打印表格 `任务 / 日期 / 成败 / 产物目录`，任一失败则脚本退出码 1。

- [ ] **Step 1: 写失败测试**：`test_run_daily_on_mocks`（`build_mocks(tmp_path)`，环境变量 `TODAY=2026-11-11 TRAIN_ROOT=… HIST_ROOT=… COVARIATE_REAL_TMPL=…/date={date} OUT=tmp/out` 跑 `bash run_daily.sh` → 退出码 0；存在 `out/short/20261109/D+1`、`out/short/20261108/D+1`、`out/short/20261105/D+4`、`out/ultra/20261109/stations`；不存在 `out/short/20261108/D+4`）、`test_run_daily_continues_after_failure`（`TRAIN_ROOT` 下删掉 R1 的 input 目录 → 退出码 1，但其余 3 个产物目录都在）。
- [ ] **Step 2:** 跑 → FAIL
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 跑 → PASS；全量绿。

---

### Task 14: 清理与文档

**Files:**
- Delete: `pvcore/counterfactual.py`、`pvcore/attribution.py`、`pvcore/plots_attribution.py`、`pvcore/online_hist.py`、`pvcore/ultra_loaders.py`、`inference.py`、`test_attribution.py`、`docs/attribution_explained.md`、`docs/attribution_stats_explained.md`、旧 mock 产物 `mock_input.parquet`、`mock_predict.parquet`、`mock_predict_prov.parquet`、`mock_info.csv`、`mock_hist_root/`
- Modify: `pvcore/inputs.py`（删 `load_station_info`、`LAT_NAMES`、`LON_NAMES`、`parse_capacity`、`parse_feature_pairs`、`DEFAULT_FEATURE_PAIRS`、`resolve_pred_col`、`stations_from_columns`、`load_ds_predict`、`METRIC_MODEL_DEFAULT`；文件若空则删除）、`pvcore/__init__.py`（模块清单）、`pvcore/timeseries.py`（删只被删除模块用到的 `_has_nan`、`_fillna0`、`hist_span`、`_display`、`_display_multi`——先 grep 确认无引用）
- Modify (rewrite): `README.md`（数据契约、每日流程表、两个脚本参数、面板配置的扩展方法「加一行 / 加一段」示例、不报错原则、代码结构）

- [ ] **Step 1:** `grep -rn "counterfactual\|attribution\|online_hist\|ultra_loaders\|load_station_info\|info_csv" --include=*.py .`（排除 `.venv`）→ 删除前列出引用，逐个清掉。
- [ ] **Step 2:** 删除文件。
- [ ] **Step 3:** 全量 `.venv/bin/python -m pytest -q` 绿；`bash run_short.sh mock` 跑通并列出 4 个产物目录。
- [ ] **Step 4:** 重写 README。
