# AirOps-Agent

[![CI](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI + LangGraph](https://img.shields.io/badge/Stack-FastAPI%20%2B%20LangGraph-009688)
![LightGBM](https://img.shields.io/badge/ML-LightGBM%20%2B%20FAISS%20%2B%20BM25-4B8BBE)

[架构说明](docs/ARCHITECTURE.md) · [数据来源与范围](DATA_SOURCES.md) · [安全说明](SECURITY.md)

**面向多城大气污染研判的多模型自适应调度与事件反思型 Agent 系统**。
基于 2024 年河南省 18 个地市逐小时空气质量与气象观测回放，系统先对输入站点执行数据体检与单站传感器故障诊断，再动态路由至最适配的预测模型，通过残差反思区分“传感器故障 / 突发外部事件 / 持续分布漂移”，最终结合国家标准与地方应急预案生成带条款溯源的研判简报。

![AirOps-Agent 空气质量研判看板](reports/airops-screen.png)

---

## 系统架构

```mermaid
flowchart LR
    Q[研判请求<br/>城市 · 起报时刻 · 24h/48h] --> N1[Node 1: 意图解析与范围护栏<br/>缺失澄清 · 越界拒答]
    N1 --> N2[Node 2: 数据体检与多模型路由<br/>Standard LGBM / Robust Missing / Fault Clean]
    N2 --> N3[Node 3: 残差反思与三分类归因<br/>传感器故障 · 突发事件 · 分布漂移校准]
    N3 --> N4[Node 4: 预案 GroundedRAG<br/>FAISS + BM25 混合检索 · 强制条款引文]
    N4 --> OUT[结构化研判简报 + SQLite 执行轨迹]
```

---

## 核心工程能力

- **数据体检与确定性多模型路由**：根据起报截止时刻的观测质量自动切换模型分支——常规工况走多城时空 LightGBM（`standard`），高缺失（>30%）切至风向距离加权 IDW + 缺失鲁棒模型（`robust`），检出单站传感器卡死或超物理极限跳变则隔离异常点并结合邻城替代预测（`sensor_cleaned`）。严禁 LLM 编造或篡改工具返回的数值结果。
- **残差反思与外部事件三分类闭环**：当近期实测残差超阈值时，联动上游风向传输梯度与历史突发事件记录，严格区分：① 单站传感器故障（隔离不改参数）、② 一次性突发外部事件（沙尘/烟花，保留解释不污染基座）、③ 持续分布漂移（触发滑动窗口因果残差校准并记录校准前后 MAE）。
- **国标与预案 GroundedRAG**：采用 FAISS + `rank_bm25` 混合检索《GB 3095-2012》与《河南省重污染天气应急预案》，输出强制附带条款角标（如 `[GB3095-§4.2]`、`[河南预案-§3.2.1]`），并完整落盘节点耗时、工具入参/出参与 Token 轨迹至 SQLite。

---

## 实测基准

### 1. 冬季滚动回测（2024 年 11–12 月，8 起报点 × 18 城 = 3,264 小时，MAE µg/m³）

| 工况 | 单一常规 LightGBM | 动态路由与校准（AirOps-Agent） | 误差变化 |
| --- | ---: | ---: | --- |
| **全部工况** | 25.05 | **21.09** | **↓15.8%** |
| 常规工况 | 17.47 | 17.47 | 持平 |
| 高缺失工况 | 18.23 | **18.17** | 稳健 |
| **单站传感器故障** | 36.58 | **18.21** | **↓50.2%** |
| 目标观测持续漂移（诚实边界） | 27.93 | 30.51 | 持续漂移策略仍需针对性优化 |

### 2. 在线三臂对比（2024-12 留出集，20 场景 / 672 小时）

| 维度 | 纯 LLM 直答 | 单一常规 LightGBM | AirOps-Agent 完整版 |
| --- | ---: | ---: | ---: |
| 整体 MAE / 故障场景 MAE（µg/m³） | 0/20 有效数值 | 36.15 / 55.67 | **27.54（↓23.8%）/ 22.51（↓59.6%）** |
| 24h 超标误报窗口 | — | 13 / 28 | **8 / 28（↓38.5%）** |
| 路由准确率 / 反思三分类准确率 | — | — | **20/20（100%）/ 11/12（91.7%）** |
| 平均耗时 / 平均 Token | 3,746.8 ms / 851.6 tok | 22.3 ms / 0 | **438.6 ms / 66.0 tok（快 8.5×，Token ↓92.2%）** |

完整评测见 [冬季滚动回测报告](reports/ROLLING_BACKTEST_REPORT.md) 与 [12 月留出评测报告](reports/EVAL_REPORT.md)。

---

## 快速启动

### 1. 公开合成演示（无需原始数据或 API 密钥）

使用 Python 3.11。公开演示基于固定种子的 4 城合成数据在本地实时训练轻量 LightGBM 模型，完整运行数据体检、多模型路由、预案检索与 SQLite 轨迹记录（与下方历史回测数据相互独立，退出后自动清理临时目录）：

```bash
git clone https://github.com/Zao-c/AirOps-Agent.git
cd AirOps-Agent
python3.11 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .\.venv\Scripts\activate
python -m pip install -r requirements.txt

python -m pytest -q tests/test_public_demo.py
python -m backend.main --demo
```

访问：`http://127.0.0.1:8000/`（应急值班大屏）· `http://127.0.0.1:8000/docs`（OpenAPI 文档）· `http://127.0.0.1:8000/api/tools`（工具定义）。

### 2. 准备本地观测数据与训练模型

将拥有使用权限的三份 2024 年观测工作簿置于 `data/`（详见 [scripts/prepare_data.py](scripts/prepare_data.py)）后执行：

```bash
python scripts/prepare_data.py
python scripts/train_models.py
python -m pytest -q
```

### 3. 启用在线模型撰写简报（OpenAI 兼容接口 / Ollama）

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
│   ├── agent/          # LangGraph 四节点状态机、路由策略、反思闭环与预设故障场景
│   ├── models/         # 时空特征工程、时间切分训练、缺失鲁棒与漂移校准模块
│   ├── tools/          # 数据体检、多模型预测、上游风向溯源与国标预案检索工具
│   ├── demo.py         # 隔离的 4 城合成数据实时训练与本地演示入口
│   └── main.py         # FastAPI 服务入口与 SQLite Trace 查询接口
├── frontend/           # 暗色应急值班大屏（ECharts 曲线、置信区间与故障标注）
├── data/policies/      # GB 3095-2012 与地方重污染天气应急预案条款知识库
├── docs/               # 系统架构说明（ARCHITECTURE.md）
├── eval/               # 留出场景评测与 3,264 小时冬季滚动回测脚本
├── tests/              # 公开端到端合成测试、工具契约与历史回放测试
└── reports/            # 回测报告、评测结果与大屏实测截图
```

---

## 数据与合规边界

- 本仓库**未分发原始气象/空气质量 Excel 工作簿、处理后的 Parquet 面板及训练权重文件**，仅提供清洗训练管线、法规条款文本与评测代码。
- 看板以 GB 3095-2012 二级 24 小时均值限值 75 µg/m³ 作为筛查参考线，仅用于历史回放与辅助研判，不替代环保部门正式预警发布。
