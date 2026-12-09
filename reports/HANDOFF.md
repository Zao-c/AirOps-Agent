# AirOps-Agent 一页交接

AirOps-Agent 用于复盘 2024 年河南城市空气污染。受控注入复现观测缺失、站点故障和持续偏差，LangGraph 按实际观测质量分流。两套 LightGBM 在同一时间切分上训练，鲁棒模型加入风向距离插值和缺失训练。法规用本地混合检索，预测数值和引用由工具结果生成，文本模型只提供简报引言。

## 三个源码入口

- [scripts/prepare_data.py](../scripts/prepare_data.py) 将三份 Excel 对齐为 18 城逐小时面板，筛出有测量依据的突增候选。
- [backend/agent/graph.py](../backend/agent/graph.py) 的 `AirOpsAgent.run` 调用四节点，按次把工具输入、输出和决策写入 SQLite。
- [eval/run_eval.py](../eval/run_eval.py) 的 `run_cases` 在相同预测起点、故障注入和实测标签下比较两组模型，并运行直答组。

## 实测与复跑

```powershell
.\.venv\Scripts\python.exe -X utf8 eval/run_eval.py --offline-mock
```

| 指标 | 固定常规模型 | AirOps-Agent |
|---|---:|---:|
| 留出集 MAE（µg/m³） | 36.15 | 27.54 |
| 24 小时超限误报 | 13/28 | 8/28 |

路由命中 20/20，异常归因命中 11/12，预案分级条款命中 20/20。离线外部 Token 为零。三组耗时及每条错例见 [评测报告](EVAL_REPORT.md)，启动命令见 [演示指南](../DEMO_GUIDE.md)。

## 一次真实边界回放

焦作 2024-12-21 08:00 注入持续观测偏差后，实际路由为 `standard`、反思为 `none`，规则所需的长短提前量同向证据未齐。可继续用独立站点对照验证漂移证据，同时检查误报。已识别的校准案例也出现了历史残差 MAE 下降而未来实测 MAE 上升。

## 面试追问

- **路由为什么可解释？** `_route` 优先隔离疑似故障，近期缺失率超过 30% 才切到鲁棒模型。
- **训练如何防止时间泄漏？** 每条训练标签必须落在训练分界前，特征时间不超过相应起报时刻，11 月估计区间，12 月回放评测。
- **简报数值和条款怎么追溯？** `_synthesize` 直接格式化曲线和检索条目，`get_trace` 可按 ID 读取计算记录。
