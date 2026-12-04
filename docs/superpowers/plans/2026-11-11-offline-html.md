# 离线 HTML 日报实施计划

**目标：** 按用户提供的广西光伏预测日报页面，生成内嵌 ECharts 5.5.0、样式和实际分析数据的单文件 HTML。生成和阅读均不增加服务器依赖。

**设计：** 现有短期、超短期分析在输出 PNG/CSV 的同时，将同一份面板序列和全部模型指标输出为 report.json。run_daily 最后收集这些快照生成一个日报。页面延用六个标签页，替换随机数据层；缺失信息不造数据。时间沿用项目的无时区北京时间，序列化为 UTC 数值仅用于跨浏览器一致显示。

**约束：** ECharts 固定 5.5.0，随 pvcore/assets 分发；所有资源内嵌；无 CDN、网络字体、fetch；只使用 Python 已有依赖与标准库；真实数据会使 HTML 超过 1 MB。项目不是 Git 仓库，不创建提交。

- [ ] 数据导出（pvcore/report_data.py + 两个分析入口）：先以手算指标、缺真值及缺模型测试失败，再接入面板，保持 CSV 口径。
- [ ] 页面（pvcore/assets/report.html + report-model.js）：保留提供页面样式与六个标签，使用快照数据；空集合、单模型、缺省级不崩溃，未知坐标显示缺失。
- [ ] 打包（pvcore/html_report.py + generate_report.py）：先测试内嵌和数据转义，再实现原子输出；固定资源 SHA256，禁止运行时下载。
- [ ] 每日集成（run_daily.sh + README.md）：汇总正常/失败任务，避免旧快照冒充本次成功；说明使用方式。
- [ ] 验证：原有 pytest 全量回归；mock 端到端结果与 CSV 对照；浏览器断网以 file:// 打开并测试六个标签、筛选、空结果、日期窗口、短期超短期和控制台错误。

## 数据边界

每份 report.json：`{schema:1, mode:"short"|"ultra", D:<毫秒>, win:1|4, generated_at:<ISO>, rows:[...], series:{站ID:...}, coverage:{issues:[毫秒],rows:[{st:{id,kind,cap,lat,lon},ok:[bool]}]}, metric:{st:模型或null,prov:模型或null}}`。

rows 沿用示例 PV.report 的字段：`st,models,metric,grid,P,hasTruth,inMiss,by,ghi,hourly,flags,acc,nrmse,bias,best,status`。by 中每模型包含 `pred,leads,acc,nrmse,bias,rmse,leadAcc,n`，无数据为 null；不存在的打分模型由前端安全处理。另有 `truthCount`、`inputPresent`、`ghiTruthPresent`、`decay`（5 个值）。series 沿用 stationSeries：`I,Ih,fg,hist:{行:[{name,role,data:[[毫秒,值]]}]},future:{...}}`；含 `issueStart/issueEnd`（字符串），用于超短期实际窗口。

HTML 输入：`{schema:1,today:"YYYY-MM-DD",area:"province_guangxi_solar",reports:[快照],failures:[字符串]}`，作为 `<script id="pv-data" type="application/json">` 安全写入。模板占位符：`<!-- ECHARTS_INLINE -->`、`<!-- REPORT_DATA -->`、`<!-- REPORT_MODEL -->`。数据适配层读取 pv-data；报告索引按 mode/D/win 选择。
