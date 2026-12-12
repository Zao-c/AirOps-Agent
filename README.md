# AirOps-Agent · 多模型自适应调度与事件反思型大气污染研判 Agent

> 承接 SCI 一区时空预测研究与国家发明专利落地的垂直领域研判 Agent（2024.10–2025.02 生态）：基于 18 个城市 **33.8 万条**真实逐小时监测与气象风场数据，通过 LangGraph 四节点状态机与标准 Function Calling 工具，实现数据体检路由、残差事件三分类反思、在线抗漂移校准与法规预案 GroundedRAG。

## 核心架构与工具链（LangGraph 4 节点闭环）

1. **Node 1 意图解析与范围护栏**：解析目标城市（河南 18 城白名单）、起报时间与步长（24h/48h），超范围直接澄清拒答。
2. **Node 2 数据体检与确定性多模型路由**：调用 `inspect_data_health` 识别缺失率、传感器卡死与物理极限跳变，确定性路由至常规 LightGBM / 高缺失鲁棒模型 / 单站故障清洗分支；**硬护栏严禁 LLM 编造或修改工具数值**。
3. **Node 3 残差反思三分类与在线校准**：联动 `henan_events.json` 与 `trace_upstream_transport` 上游风向梯度区分「传感器故障 / 一次性突发外部事件 / 持续分布漂移」（归因准确率 **91.7%**），仅对持续漂移触发 `calibrate_online_drift` 滑窗在线校准，避免污染基座参数。
4. **Node 4 预案 GroundedRAG 与可观测看板**：FAISS + BM25 混合检索国标《GB 3095-2012》与《河南省重污染天气应急预案》，强制输出条款角标；暗色 ECharts 值班大屏展示曲线、75 µg/m³ 参考线、故障红圈与节点级 Trace。

## 实测指标（在线三臂评测 & 冬季 3,264 小时滚动回测）

| 评测维度 | 对照基线 | AirOps-Agent 实测结果 | 收益 |
| --- | --- | --- | --- |
| **整体预测 MAE（672h 留出集）** | 单一 LightGBM：36.15 µg/m³ | **27.54 µg/m³** | **MAE ↓23.8%** |
| **高缺失场景（45% 遮蔽）** | 单一 LightGBM：30.78 µg/m³ | **22.58 µg/m³** | **MAE ↓26.6%** |
| **传感器故障场景（999 跳变）** | 单一 LightGBM：55.67 µg/m³ | **22.51 µg/m³** | **MAE ↓59.6%** |
| **24h 超标误报率** | 13 / 28 | **8 / 28** | **误报 ↓38.5%** |
| **冬季 144 窗口 / 3,264h 滚动回测** | 基线误报率 22.1% | **MAE ↓15.8%，误报率压至 10.6%** | 长周期稳健性验证 |
| **归因三分类 / 法规引用 / Tool Schema** | 纯 LLM 0/20 条款覆盖 | **归因 91.7% · 引用与工具格式 100% 合法** | **提速 8.5× · Token ↓92.2%** |

> **诚实边界**：12 月末冷空气突变切片上，历史正残差外推导致持续漂移分支未来 MAE（39.44）略高于基线（38.27），已在评测报告中如实披露。

## 快速启动（支持在线真模型 & 离线模式）

在仓库根目录配置已 gitignore 的 `.env`（支持 Google AI Studio OpenAI 兼容端点、DeepSeek 或本地 Ollama）：

```env
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gemini-3.5-flash-lite
AIROPS_OFFLINE_MOCK=false
```

启动服务与打开大屏：

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## 关键源码入口
- Agent 编排与 LLM 适配：[backend/agent/graph.py](backend/agent/graph.py) · [backend/agent/llm.py](backend/agent/llm.py)
- 工具链与预案检索：[backend/tools/__init__.py](backend/tools/__init__.py) · [backend/tools/policy.py](backend/tools/policy.py) · [backend/tools/schemas.py](backend/tools/schemas.py)
- 评测与年代红线检查：[eval/run_eval.py](eval/run_eval.py) · [scripts/check_era.py](scripts/check_era.py)
