# AirOps-Agent

[![CI](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI + LangGraph](https://img.shields.io/badge/Stack-FastAPI%20%2B%20LangGraph-009688)
![LightGBM](https://img.shields.io/badge/ML-LightGBM%20%2B%20FAISS%20%2B%20BM25-4B8BBE)

[架构说明](docs/ARCHITECTURE.md) · [方法与评测口径](docs/METHODOLOGY.md) · [数据来源与范围](DATA_SOURCES.md) · [安全说明](SECURITY.md)

**面向多城大气污染研判的多模型自适应调度与事件反思型 Agent 系统**。
基于 2024 年河南省 18 个地市逐小时空气质量与气象观测回放，系统先对输入站点执行数据体检与单站传感器故障诊断，再动态路由至适配的预测模型，通过残差反思开展“传感器故障 / 外部事件候选 / 持续分布漂移”三类研判，最终结合国家标准与地方应急预案生成带条款溯源的研判简报。数值由 LightGBM 工具计算，预案由本地 FAISS/BM25 混合检索与模板组织；在线 LLM 通过原生 Function Calling 自主选择补充法规检索与上游输送证据，读取工具结果后可继续调用；预测与安全约束由确定性工具保障。

![AirOps-Agent 空气质量研判看板](reports/airops-screen.png)

*历史版本界面截图；当前工作台新增结构化参数、证据浏览与轨迹恢复。公开合成演示与历史实测回测使用独立数据。*

---

## 系统架构

```mermaid
flowchart LR
    Q[研判请求<br/>城市 · 起报时刻 · 24h/48h] --> N1[Node 1: 意图解析与范围护栏<br/>缺失澄清 · 越界拒答]
    N1 --> N2[Node 2: 数据体检与多模型路由<br/>Standard LGBM / Robust Missing / Fault Clean]
    N2 --> N3[Node 3: 残差反思与三类异常研判<br/>传感器故障 · 外部事件候选 · 分布漂移校准]
    N3 --> E{在线证据 Agent}
    E -->|Function Calling| T[法规检索 / 输送证据]
    T --> E
    E -->|完成或预算耗尽| N4[Node 4: 预案 GroundedRAG<br/>FAISS + BM25 混合检索 · 强制条款引文]
    N3 -->|离线| N4
    N4 --> OUT[结构化研判简报 + SQLite 执行轨迹]
```

---

## 核心工程能力

- **数据体检与确定性多模型路由**：根据起报截止时刻的观测质量自动切换模型分支——常规工况走多城时空 LightGBM（`standard`），高缺失（>30%）切至风向/距离加权区域特征 + 缺失鲁棒模型（`robust`），检出单站传感器卡死或超物理极限跳变则隔离异常时点，由鲁棒模型结合邻城特征预测（`sensor_cleaned`）。预测数值由工具链计算并保留完整轨迹，在线 Agent 负责补充证据选择。
- **残差反思与三类异常研判**：当近期实测残差达到复核阈值时，联动上游风向传输梯度与历史事件候选记录，分别研判：① 单站传感器故障（隔离异常点）、② 外部事件候选（如沙尘/烟花时段，保留候选解释及基线预测，旧版经验事件修正作为显式实验）、③ 持续分布漂移（基于起报前历史残差执行滑动窗口校准，并记录历史窗口校准前后 MAE）。
- **气象输入与经验预测区间**：未来提前量使用起报时刻已知的最新气象观测作为持久性特征；预测区间由验证集残差按提前量分桶，取 5%/95% 分位数构造经验范围。
- **国标与预案 GroundedRAG**：采用 FAISS + `rank_bm25` 混合检索《GB 3095-2012》《HJ 633-2012》与《河南省重污染天气应急预案》，采用独立相关性排序与业务必需条款双通道，记录 FAISS/BM25 排名及来源位置，输出完整条款摘要并附带条款角标（如 `[GB3095-§4.2]`、`[河南预案-§3.2.1]`），并完整落盘节点耗时、工具入参/出参与 Token 轨迹至 SQLite。

---

工作流由独立的意图、路由、诊断、简报和轨迹服务组成，LangGraph 负责装配。详见 [系统架构](docs/ARCHITECTURE.md)。

## 实测基准

以下数值为旧版校准策略和旧版文本引言模式的历史实测记录。新 Function Calling 节点的耗时、Token 与任务表现需要独立复验。当前新增 guarded 逐提前量校准、邻城观测偏移门控与曲线应用契约检查，真实数据效果待复验。事件候选默认保留基线，可通过 `AIROPS_EVENT_CORRECTION=legacy` 或评测参数 `--event-correction legacy` 对照旧版事件调整。执行 `python eval/run_rolling_backtest.py --offline-mock` 可生成新旧策略和同路由基础预测的配对评测报告（默认独立输出）。

### 1. 冬季滚动回测（2024 年 11–12 月，8 起报点 × 18 城 = 144 城次；3,456 预测城市小时，其中 3,264 个有效标签，MAE µg/m³）

| 工况 | 单一常规 LightGBM | 动态路由与校准（AirOps-Agent） | 误差变化 |
| --- | ---: | ---: | --- |
| **全部工况** | 25.05 | **21.09** | **↓15.8%** |
| 常规工况 | 17.47 | 17.47 | 持平 |
| 高缺失工况 | 18.23 | **18.17** | 近似持平 |
| **单站传感器故障** | 36.58 | **18.21** | **↓50.2%** |
| 目标观测持续漂移（诚实边界） | 27.93 | 30.51 | 1h 残差向多提前量迁移仍需校准 |

### 2. 在线三组对照（2024-12 留出集，20 场景 / 672 小时）

| 维度 | 纯 LLM 直答 | 单一常规 LightGBM | AirOps-Agent 完整版 |
| --- | ---: | ---: | ---: |
| 整体 MAE / 故障场景 MAE（µg/m³） | — / — | 36.15 / 55.67 | **27.54（↓23.8%）/ 22.51（↓59.6%）** |
| 纯 LLM 可验证数值覆盖率 | **0/20** | — | — |
| PM2.5 24h 误报数 / 全部可评窗口（历史计数） | — | 13 / 28 | **8 / 28（↓38.5%）** |
| 受控场景路由命中率 / 异常三分类回放标签一致率 | — | — | **20/20（100%）/ 11/12（91.7%）** |
| 平均耗时 / 平均 Token | 3,746.8 ms / 851.6 tok | 22.3 ms / 0 | **438.6 ms / 66.0 tok（快 8.5×，Token ↓92.2%）** |

新留出评测另按实测未超标窗口统计 FPR，并保留原全部窗口误报计数。纯 LLM 组仅接收自然语言指令，未接入观测与模型工具；0/20 表示可验证数值覆盖率，作为无数据控制组，与模型组的 MAE 口径分开解读。

事件类别来自完整 2024 年观测面板离线扫描形成的年度候选目录，季度与冬季样本筛选使用全年候选集合。外部事件分支定位为事后候选关联回放，11/12 衡量历史回放标签一致性；事件候选工况 MAE 为 37.23→37.26 µg/m³，当前版本重点验证候选关联与解释链路，预测增益仍是后续优化方向。在线事件发现与污染源因果归因可在后续版本中结合滚动候选目录、独立排放源清单及人工复核进一步验证。

完整评测见 [冬季滚动回测报告](reports/ROLLING_BACKTEST_REPORT.md) 与 [12 月留出评测报告](reports/EVAL_REPORT.md)。

### 3. RAG 检索消融（公开语料）

执行 `python -m eval.run_rag_eval`，在相同历史条款语料及预先标注的试验问题上比较 FAISS（字符 TF-IDF 内积）、BM25、混合 RRF 的 Recall@1/3/5、MRR@5、nDCG@5 和无匹配查询的弃答率（分别报告自然语言与未知编号）；只统计相关性检索，业务必需条款不计入召回。逐条排名和语料/任务哈希保存至 `artifacts/rag_eval/`。这些是词面检索试验指标，法律语义与原文一致性需要人工复核。

### 4. Agent 专项任务评测（试验集）

配置支持 Function Calling 的在线端点后执行 `python -m eval.run_agent_eval --online`。10 条人工设计任务与条款标签见 [任务集](eval/agent_tasks.json)，共享同一合成模型，对比确定性工作流与在线证据 Agent。报告保存实际工具选择、参数约束、预测不变性、条款召回、引用支持、严格工具协议成功率、双方证据覆盖及配对新增收益、耗时和 Token，以及逐条运行轨迹（默认 `artifacts/agent_eval/`）。此任务集是开发者构建的试验集，当前仓库不预填在线评测成绩。

---

## 快速启动

### 1. 公开合成演示（无需原始数据或 API 密钥）

使用 Python 3.11。公开演示基于固定种子的 4 城合成数据在本地实时训练轻量 LightGBM 模型，完整运行数据体检、多模型路由、预案检索与 SQLite 轨迹记录（与下方历史回测数据相互独立，退出后自动清理临时目录）：

```bash
git clone https://github.com/Zao-c/AirOps-Agent.git
cd AirOps-Agent
# Windows
py -3.11 -m venv .venv
# Linux/macOS
python3.11 -m venv .venv
# Activate the environment:
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python -m pytest -q tests/test_public_demo.py
python -m backend.main --demo
```

访问：`http://127.0.0.1:8000/`（应急值班大屏）· `http://127.0.0.1:8000/docs`（OpenAPI 文档）· `http://127.0.0.1:8000/api/tools`（工具定义）。服务默认绑定本机回环地址；远程监听需显式使用 `--allow-remote`，并部署在具备身份认证与限流的受保护网关后。历史模式默认保留最近 1,000 条 SQLite 推理轨迹，可通过 `AIROPS_TRACE_MAX_ROWS` 调整。严格回放的最早起报时刻取训练摘要的 `testing_start`（区间校准截止边界，默认 2024-12-01 00:00 北京时间，合成演示为 2024-12-12 00:00），API 与看板会展示该边界。起报时刻早于边界的请求在意图节点结束；结构化日期、时长与文本冲突时返回澄清。

模型清单：`GET /api/models` 展示实际加载的常规/鲁棒模型家族、版本哈希、回放边界、提前量能力与区间水平；研判轨迹记录所用模型。新训练默认输出 LightGBM 原生文本模型及版本化 `training_summary.json`，加载时校验 SHA-256、特征顺序、区间分桶与回放边界。可信旧 pickle 仍可读取，建议重新训练迁移。详见 [模型接入说明](docs/MODEL_INTEGRATION.md)。

工作台：预设按需运行，支持自由文本加可选结构化城市/时刻/时长/故障参数；使用 API 返回的城市回放范围。真实模型、反思决策、输送线索与法规来源可展开查看，预测数据支持表格浏览，按 trace_id 恢复历史记录或导出 JSON。等待中的页面明确标注旧结果；停止等待或 180 秒超时仅取消客户端请求，服务端可能继续执行。导出文件含完整研判和工具数据，请按权限保管。

容器与运行环境：见 [交付说明](docs/DEPLOYMENT.md)。Python 3.11 依赖版本约束来自通过 Python 测试的 Linux/Windows CI 安装记录；开发依赖独立，完整测试及容器验证进入 CI。

服务探针：`GET /health/live` 检查进程；`GET /health/ready` 检查模型加载及时间元信息（首次调用会初始化运行时）。已知 HTTP 错误在原 `detail` 之外提供稳定的 `code` 字段。`AIROPS_LLM_TIMEOUT_SECONDS`（默认 45）和 `AIROPS_LLM_MAX_RETRIES`（默认 2）配置在线模型请求预算，详见 `.env.example`。

### 2. 准备本地观测数据与训练模型

将拥有使用权限的三份 2024 年观测工作簿置于 `data/`（详见 [scripts/prepare_data.py](scripts/prepare_data.py)）后执行：

```bash
python scripts/prepare_data.py
python scripts/train_models.py
python -m pytest -q
```

### 3. 启用在线 Function Calling（OpenAI 兼容接口 / Ollama）

选择支持原生 tools/tool_calls 的模型。在线节点最多请求 3 轮模型、接受 3 次工具请求（SDK 重试另计），补充证据工具仅支持已验证城市/时刻的上游查询与法规文本检索。发送给配置的模型服务的数据包括用户问题、城市、历史时刻、预测峰值、诊断分类及工具返回的补充证据；请按数据权限选择服务端点。离线模式保持四节点确定性执行。在线提供方错误时保留基础预测及法规报告。

参考 [.env.example](.env.example) 在根目录创建本地 `.env`（已 `.gitignore` 忽略），配置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL` 并设置 `AIROPS_OFFLINE_MOCK=false`，执行 `python -m backend.main --online`。

```env
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_API_KEY=<YOUR_API_KEY>
OPENAI_MODEL=<YOUR_SUPPORTED_MODEL>
AIROPS_OFFLINE_MOCK=false
```

---

## 项目结构

```text
AirOps-Agent/
├── backend/
│   ├── agent/          # LangGraph 工作流、动态证据工具调用、路由策略与反思
│   ├── models/         # 时空特征工程、时间切分训练、缺失鲁棒与漂移校准模块
│   ├── tools/          # 数据体检、多模型预测、上游风向溯源与国标预案检索工具
│   ├── demo.py         # 隔离的 4 城合成数据实时训练与本地演示入口
│   └── main.py         # FastAPI 服务入口与 SQLite Trace 查询接口
├── frontend/           # 暗色应急值班大屏（ECharts 曲线、经验预测区间与故障标注）
├── data/policies/      # GB 3095-2012、HJ 633-2012 与地方重污染天气应急预案条款知识库
├── docs/               # 系统架构与实验方法说明
├── eval/               # 留出场景评测与 3,264 个有效标签小时的冬季滚动回测脚本
├── tests/              # 公开端到端合成测试、工具契约与历史回放测试
└── reports/            # 回测报告、评测结果与大屏实测截图
```

---

## 数据与合规边界

- 本仓库提供清洗训练管线、法规条款文本与评测代码；原始气象/空气质量 Excel 工作簿、处理后的 Parquet 面板及训练权重由维护者本地准备并按相应授权使用。
- 看板以 2024 历史回放口径下的 GB 3095-2012 二级 PM2.5 日均限值 75 µg/m³ 作为筛查参考线。GB 3095-2026 与 HJ 633-2026 自 2026-03-01 起实施；过渡期（至 2030-12-31）PM2.5 二级日均限值为 60 µg/m³，2031-01-01 起为 50 µg/m³。本项目保留 2024 年适用的历史标准版本，现行运行需升级标准配置与预案版本。详见 [生态环境部 GB 3095-2026 公告](https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202602/t20260224_1144401.html) 与 [HJ 633-2026 公告](https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202602/t20260224_1144403.html)。
