# 系统架构

AirOps-Agent 是确定性规则与机器学习协作的空气质量研判工作流。数值由模型工具计算；预案由本地混合检索与模板组织；在线文本模型只选择简报引言，离线模式采用固定引言。工具参数由 JSON Schema 校验。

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
    H --> I[政策混合检索]
    I --> J[模板简报与 SQLite 轨迹]
```

## 工作流服务边界

`backend/agent/graph.py` 是 Agent 门面与 LangGraph 装配层，保留四节点顺序与轨迹契约。各节点通过显式依赖接口运行，允许用轻量替身测试，避免领域服务直接依赖模型加载、LLM 客户端或数据库。

| 模块 | 职责 |
|---|---|
| `agent/state.py` | 工作流状态、节点结果和依赖 Protocol |
| `agent/intent.py` | 意图、时间、范围与故障注入护栏 |
| `agent/routing.py` | 体检路由与预测工具调用 |
| `agent/diagnosis.py` | 残差、事件候选及校准决策 |
| `agent/briefing.py` | 预测摘要、预案检索与证据简报 |
| `agent/series.py` | 图表序列转换 |
| `agent/instrumentation.py` | 节点与工具轨迹采集 |

本轮保持预测算法、工具调用次序、公开 API、事件目录语义和成功轨迹结构；失败轨迹及动态 Agent 规划属于后续迭代。可通过 `python -m pytest -q tests/test_agent_services.py` 独立验证服务逻辑。

## 工程组件

- API 契约：backend/api_contracts.py，Pydantic 区分成功、澄清及范围拒绝响应，并兼容已有轨迹字段。
- 运行配置：backend/config.py，环境变量优先、集中解析轨迹保留和在线请求预算。
- 轨迹持久化：backend/trace_repository.py，独立 SQLite 仓库及可注入接口；API 统一错误编码。
- 服务健康：`/health/live` 仅检查进程，`/health/ready` 检查模型加载及时间元信息；`/api/health` 保留原看板契约。
- 数据处理：scripts/prepare_data.py，逐小时城市面板与源数据审计。
- 特征和训练：backend/models/，按起报可用观测构造特征，按标签时刻划分训练和验证。未来提前量的天气特征采用起报时刻观测持久性输入；预测区间使用验证残差分桶后的 5%/95% 经验分位数。
- 检索：backend/tools/policy.py，字符 TF-IDF、FAISS 内积、BM25 和条款锚点。
- 回测：eval/，受控故障与原始实测配对；年度事件目录采用完整面板事后筛选，事件分支结果按候选关联回放解释。历史报告中的漂移退化及候选事件局限均保留。
- 演示：backend/demo.py，独立的合成数据、临时模型、离线模式，专用于体验和工程测试。

历史数据的来源及使用权限由数据持有者核验。实验报告中的指标来自原历史实验，合成数据结果单独使用。正式预警需要当期有效预案及全污染物 AQI。
