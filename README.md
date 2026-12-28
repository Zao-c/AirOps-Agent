# AirOps-Agent

**城市空气质量预测与污染研判 Agent**

![Python 3.12](https://img.shields.io/badge/Python-3.12-326c99)
![LangGraph](https://img.shields.io/badge/LangGraph-4%2B1_nodes-19675e)
![Function Calling](https://img.shields.io/badge/Function_Calling-2_tools-6554ae)
![Hybrid RAG](https://img.shields.io/badge/Hybrid_RAG-FAISS_%2B_BM25-225b83)
[![MIT](https://img.shields.io/badge/license-MIT-3b485c)](LICENSE)

**监测站突然报出 999 µg/m³，未来 24 小时的预测还可信吗？**

AirOps-Agent 先对照邻城观测检查异常，再选择 LightGBM 模型预测未来 24 或 48 小时的 PM2.5。LangGraph 串起数据体检、模型调度、残差复核和预案检索。在线时，LLM 可以追查上游输送线索或补查法规条款，预测值始终由数值模型和校准算法计算。

[快速启动](#快速启动) · [实验结果](#实验结果) · [系统架构](#系统架构) · [在线工具调用](#在线工具调用) · [源码与文档](#源码与文档)

## 工作台演示

本地具备河南历史数据和实验权重时，可从研判台进入 `/forecast`。在 17 城同一日期切换 LightGBM、ST-NHA 与分时段组合，比较 24 小时或七天预测，查看 3/6 小时突升预警。合成演示模式不提供这些历史接口。

![合成数据工作台回放，从郑州预测请求切换到单站故障，再展开工具记录与法规来源](docs/assets/replay.gif)

*当前工作台实录，使用四城合成数据。可打开 [高清截图](docs/assets/workbench.png) 查看曲线和经验区间。*

在工作台选择 **单站传感器故障**，即可复现图中的郑州案例。

1. 目标站读数跳至 **999 µg/m³**，邻城没有同步升高。体检工具标记异常时点。
2. 系统走 `sensor_cleaned` 路由，隔离故障值后调用鲁棒模型。本次回放的 24 小时预测峰值为 **81.7 µg/m³**。
3. Reflection 保留清洗后的曲线。展开[体检工具入参](docs/assets/trace.png)和[复核决策](docs/assets/reflection.png)，可核对模型版本、处理理由和简报引用的条款。

## 实验结果

2024 年 11–12 月，河南 18 城在 8 个起报时刻各预测未来 24 小时，共 144 城次、3,264 个有效标签小时。下表比较单一常规 LightGBM 与启用动态路由、门控校准的完整离线流程。

| 指标 | 单一常规模型 | AirOps-Agent |
|---|---:|---:|
| 整体 MAE（µg/m³） | 25.05 | **20.90** |
| 单站故障组 MAE（µg/m³） | 36.58 | **18.21** |
| PM2.5 日均超标筛查误报率 | 25/113（22.1%） | **11/113（9.7%）** |

![五种分组的预测误差对照，单站故障改善最大，漂移场景误差上升](docs/assets/forecast.svg)

**收益主要来自故障隔离。** 单站故障组 MAE 下降 50.2%，高缺失组仅从 18.23 降至 18.22，漂移组从 27.93 升至 29.70。固定路由后，关闭校准、旧版校准、门控校准的整体 MAE 依次为 20.44、21.09、20.90。门控方案优于旧版，仍未超过未校准基线。

回测使用真实历史观测，缺失、故障与漂移按固定规则注入起报前的输入。1–9 月训练，10 月验证，冬季冻结模型。误报率仅统计实测未超标且具备足够标签的窗口。详见[完整回测、分城结果与失败案例](reports/ROLLING_BACKTEST_GUARDED_REPORT.md)。

## 系统架构

![四个核心节点和可选在线证据回路，LLM 只负责补充证据](docs/assets/architecture.svg)

同一次预测有两类决策。**用哪个模型、是否校准**取决于观测质量与历史误差。**还需要查什么证据**取决于用户问题和已经得到的结果。在线证据节点位于残差复核和简报生成之间，离线模式直接进入简报。

### 模型路由与 Reflection

| 观测或残差信号 | 处理方式 |
|---|---|
| 常规观测 | `standard` 使用多城时空特征预测 |
| 目标站或邻城区域近 24 小时缺失率超过 30% | `robust` 使用风向、距离加权的区域特征和缺失鲁棒模型 |
| 孤立跳变或持续卡死 | `sensor_cleaned` 隔离异常时点，再调用鲁棒模型 |
| 残差异常且匹配历史事件目录 | 将事件列为候选解释，默认保留预测，避免把事后关联当作污染成因 |
| 1 小时与 24 小时提前量残差持续同向偏移 | 按提前量验证历史残差，结合邻城观测判断是否应用校准 |

### 在线工具调用

以“沙尘是否纳入重污染天气应急预案”为例，模型第一次调用 `search_emergency_plan` 找到河南预案 §1.3，读取结果后再次检索。下图回放的是实际在线评测轨迹。第三轮输出被截断，系统保留已取得的证据，并将状态记为 `provider_incomplete`。

![在线证据节点的三轮交互、两次实际检索、查询参数和命中条款](docs/assets/function-calling.png)

另一个只读工具 `trace_upstream_transport` 根据风向和邻城浓度提供潜在输送线索。每次任务最多 **3 轮、共 3 次工具调用**。系统校验 JSON Schema，拒绝重复请求，并从已验证状态注入城市与起报时间。

### 在线 Agent 带来了多少增量证据？

![固定与在线流程均覆盖七个证据任务，八个预测保持一致，严格协议通过零个](docs/assets/evidence.svg)

在 [10 条合成任务](eval/agent_tasks.json)上，固定流程已覆盖全部 7 条证据任务，本轮没有观察到新增覆盖。8 条范围内任务的预测均保持一致，但模型没有在预算内正常结束，严格协议通过 **0/8**。另外两条范围护栏任务均通过。[评测口径与成本](reports/EVIDENCE_EVAL.md)

### Hybrid RAG 如何支持引用？

系统用 FAISS 检索字符 TF-IDF 向量，用 BM25 匹配关键词，再用倒数排名融合（RRF）合并结果。工作台可展开条款编号、来源文件、行号和检索排名。业务必需条款单独标记，评测时排除这些强制引用。

| 检索方式 | Recall@1 | Recall@3 | MRR@5 | 无匹配时弃答 |
|---|---:|---:|---:|---:|
| FAISS | 92.9% | 100% | 0.976 | 2/3 |
| BM25 | 97.6% | 100% | 1.000 | 1/3 |
| 混合 RRF | 97.6% | 100% | 1.000 | 1/3 |

[公开试验集](eval/rag_queries.json)含 21 条有匹配问题和 3 条无匹配问题。混合检索与 BM25 持平，两条无匹配的自然语言问题均未正确弃答。这组小样本只评价条款检索，不能证明法律解释正确。[完整检索指标](reports/EVIDENCE_EVAL.md#检索方法对照)

## 快速启动

### 四城合成演示

在项目根目录使用 Python 3.12 创建虚拟环境。无需历史数据、已有权重或 API Key。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**安装并启动**

```bash
python -m pip install -r requirements-dev.txt
python -m backend.main --demo
```

打开 [本地工作台](http://127.0.0.1:8000/)，选择预设，或输入 `预测郑州 2024-12-16 08:00 未来 24 小时 PM2.5`。首次运行会在临时目录训练模型。可从 [OpenAPI](http://127.0.0.1:8000/docs) 查看接口。

### 复现实验

```bash
# 公开合成测试与检索消融
python -m pytest -q tests/test_public_demo.py --basetemp=.pytest_tmp
python -m eval.run_rag_eval

# 配置兼容 Function Calling 的模型后运行，可能产生 API 费用
python -m eval.run_agent_eval --online
```

在线评测使用合成数据。按 [环境变量示例](.env.example) 在本地 `.env` 配置 `OPENAI_BASE_URL`、`OPENAI_MODEL` 和 `OPENAI_API_KEY`。结果保存在 `artifacts/agent_eval/`，包含逐任务轨迹，请勿直接公开。

`--demo` 固定离线。运行历史工作台和冬季回测需要先按[数据说明](DATA_SOURCES.md)准备授权数据，再执行以下命令。在线工作台会向模型服务发送问题和研判摘要，请先确认数据使用范围。

```bash
python scripts/prepare_data.py
python scripts/train_models.py
python eval/run_rolling_backtest.py --offline-mock
python -m backend.main --online
```

## 源码与文档

| 从哪里读起 | 实现与验证 |
|---|---|
| 工作流与工具调用 | [建图](backend/agent/graph.py) · [路由](backend/agent/routing.py) · [反思](backend/agent/diagnosis.py) · [证据节点](backend/agent/evidence.py) |
| 模型管理与检索 | [模型注册及版本校验](backend/models/registry.py) · [模型接入](docs/MODEL_INTEGRATION.md) · [混合检索](backend/tools/policy.py) |
| 服务与可观测性 | [FastAPI](backend/main.py) · [SQLite Trace](backend/trace_repository.py) · [工作台](frontend/) · [架构说明](docs/ARCHITECTURE.md) |
| 测试与交付 | [Python 测试](tests/) · [浏览器回放](tests/browser_workbench.py) · [变异测试](eval/check_calibration_mutations.py) · [CI](.github/workflows/ci.yml) · [Docker 部署](docs/DEPLOYMENT.md) |
| 实验与使用边界 | [评测方法](docs/METHODOLOGY.md) · [评测脚本](eval/) · [安全说明](SECURITY.md) |

本项目按 2024 年历史标准回放，PM2.5 日均筛查结果不能代替全污染物 AQI 或正式预警。仓库不分发原始工作簿、历史观测面板或训练权重。

## 许可证

项目代码采用 [MIT License](LICENSE)。前端内置的 ECharts 保留其[原许可证](frontend/vendor/LICENSE)和[版权声明](frontend/vendor/NOTICE)。
