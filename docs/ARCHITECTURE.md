# 系统架构

AirOps-Agent 是确定性规则与机器学习协作的空气质量研判工作流。数值由模型工具计算；预案由本地混合检索与模板组织；在线 Agent 通过 Function Calling 选择补充证据工具；离线模式保留四节点工作流，简报采用模板。工具参数由 JSON Schema 校验。

```mermaid
flowchart TD
    A[用户请求] --> B[意图与范围校验]
    B --> C[观测体检]
    C --> D{模型路由}
    D --> E[常规 LightGBM]
    D --> F[鲁棒 LightGBM]
    D --> G[隔离故障后鲁棒预测]
    E --> H[历史残差复核]
    F --> H
    G --> H
    H --> E1{在线模式}
    E1 -->|在线| F1[有界 Function Calling 证据节点]
    F1 --> I[政策混合检索]
    E1 -->|离线| I
    I --> J[模板简报与 SQLite 轨迹]
```

## 工作流服务边界

`backend/agent/graph.py` 是 Agent 门面与 LangGraph 装配层，离线保留四节点顺序，在线增加补充证据节点与附加轨迹字段。各节点通过函数参数接收依赖，允许用轻量替身测试，避免领域服务直接依赖模型加载、LLM 客户端或数据库。

| 模块 | 职责 |
|---|---|
| `agent/state.py` | 工作流状态、节点结果与图表序列转换 |
| `agent/intent.py` | 意图、时间、范围与故障注入护栏 |
| `agent/routing.py` | 体检路由与预测工具调用 |
| `agent/diagnosis.py` | 残差、事件候选及校准决策 |
| `agent/briefing.py` | 预测摘要、预案检索与证据简报 |
| `agent/evidence.py` | 在线补充证据 |
| `agent/graph.py` | 建图、运行、采集节点与工具轨迹并落盘 |

预测及异常诊断规则保持稳定。`agent/evidence.py` 使用原生工具调用协议、每轮工具结果回传、JSON Schema 参数检查、重复调用与预算控制；模型自由文本不进入正式报告。城市与起报时刻由已校验状态注入，模型无法提供观测覆盖值或全污染物 AQI。在线节点只补充证据，不改变模型路由及预测结果。可通过 `python -m pytest -q tests/test_agent_services.py` 独立验证服务逻辑。

## 工程组件

- API 契约：backend/api_contracts.py，Pydantic 区分成功、澄清及范围拒绝响应，并兼容已有轨迹字段。
- 运行配置：backend/config.py，环境变量优先、集中解析轨迹保留和在线请求预算。
- 轨迹持久化：backend/trace_repository.py，独立 SQLite 仓库及可注入接口；API 统一错误编码。
- 服务健康：`/health/live` 仅检查进程，`/health/ready` 检查模型加载及时间元信息；`/api/health` 保留原看板契约。
- 数据处理：scripts/prepare_data.py，逐小时城市面板与源数据审计。
- 模型注册：`backend/models/registry.py`，常规/鲁棒路由槽位、统一批量预测与区间契约、版本化原生 LightGBM 清单、哈希校验及实际模型轨迹。可信替换适配器通过构造参数注册，不改变 Agent 工具协议。
- 特征和训练：backend/models/，按起报可用观测构造特征，按标签时刻划分训练和验证。未来提前量的天气特征采用起报时刻观测持久性输入；预测区间使用验证残差分桶后的 5%/95% 经验分位数。
- 检索：backend/tools/policy.py，字符 TF-IDF/FAISS 与 BM25 排名融合、精确编号查询、独立必需条款通道及可追溯证据摘要；`eval/run_rag_eval.py` 对三种检索配置进行消融。
- 回测：eval/，受控故障与原始实测配对；年度事件目录采用完整面板事后筛选，事件分支结果按候选关联回放解释。历史报告中的漂移退化及候选事件局限均保留。
- 演示：backend/demo.py，独立的合成数据、临时模型、离线模式，专用于体验和工程测试。

历史数据的来源及使用权限由数据持有者核验。实验报告中的指标来自原历史实验，合成数据结果单独使用。正式预警需要当期有效预案及全污染物 AQI。

反思服务采用候选诊断 → 校准工具（统一决策规则）→ 曲线应用契约检查 → 应用/保留基线的有限流程。事件目录默认只提供事后候选解释；在线 Function Calling 接收复核状态，继续执行受限补充检索。模型推理及历史验证依然由确定性算法执行。

前端仍采用原生 JavaScript + ECharts。请求生命周期使用 AbortController 和单次会话标识，避免迟到响应覆盖新任务；状态文本明确标记上次结果。工作台以已完成 API 响应为数据源展示模型、反思、RAG 证据和轨迹，支持恢复和导出，不模拟节点实时进度。Ubuntu CI 使用 Playwright + Chromium 验证真实合成服务和浏览器交互。

交付层采用 Python 3.12 版本约束、独立测试依赖、非 root Docker 运行镜像和标准日志。HTTP 请求 ID 与分析 trace_id 分别记录；SQLite 保存完整证据。CI 单次完整 pytest 发现，另执行浏览器、检索消融、定向变异与真实容器验证。
