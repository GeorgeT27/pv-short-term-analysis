"""光伏预测结果分析的实现层。

两个 CLI 入口（station_analysis_short.py / station_analysis_ultra_short.py）只留参数解析与主流程编排，
读数、计算、绘图都在这里。

  ds_io           ds 文件发现（目录 / 起报文件名 / update_time 去重）与安全读取
  feature_aggregation                线上聚合引擎原文件，可直接替换
  weather_aggregation_rules_v2_1      线上规则原文件，可直接替换
  weather_aggregation                日报接入层，导入两份线上文件并隔离异常；--weather-rules / --weather-engine 可按路径替换
  aggregation / weather_rules        仅兼容旧导入路径
  input_table     线上 input：读入 + 聚合 + 按站按列展开 + 容量 cap_power_on_val
  history_raw     南网宽表功率真值（最新日期文件夹）
  predict_ds      短期 ds 预测（场站 / 省级）
  ultra           超短期 16 lead 矩阵、夜间置 0、等权平均、lead-1 气象
  panels          每站图的面板：解析 --plot-fields（加线 / 加图改 start_daily.sh 的 PLOT_FIELDS）
  panel_data      按配置给一个站取线
  plots_station   通用 N×2 每站图（缺口断线）
  plots_short     短期舰队总览
  plotting        matplotlib 共用件（字体、时间轴）
  metrics         RMSE / nRMSE / 南网口径（短期 + 超短期）/ 离群
  short_analysis  短期单窗口编排
  report_data     把面板与打分写成 report.json
  report_analytics   网页用的共同样本对比、7 日统计（只用标准库）
  html_report     把一个起报日的 report.json 打包成离线网页（只用标准库）
  timeseries      list 展平、时间掩码、对齐
  backtest_rules  回测重推：解析气象源组（--sources），改写 general_GHI / general_TEMP（及 _predict）规则的字段（只用标准库）
  backtest_input  回测重推的输入：取线上第一份轨迹、检查每组气象源在不在 / 全不全
  backtest_runner 回测重推：在模型环境里按路径加载 multi_infer.py，输出全部改写到沙箱，逐起报逐组调用 handle()（只用标准库）
  backtest        分析侧读回测产物（meta / 回测 input / 各组预测），给面板加 online / backtest 线

本文件不做任何 re-export：plots_* 会拉起 matplotlib，`import pvcore` 保持零成本。
"""
