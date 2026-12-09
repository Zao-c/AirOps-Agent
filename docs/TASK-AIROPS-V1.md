# AirOps-Agent 工程任务书 V1（多模型自适应调度与事件反思型大气污染研判 Agent）

- **项目路径**：`d:\work\AI-Development\airops-agent`
- **执行方式**：由项目负责人（或开启多 Agent 并行模式）全权落地，完成后由主负责人统一 Code Review 与独立复跑验收。

---

## 0. 核心工程红线（不可妥协）

1. **严格锁定 2024 年底至 2025 年初技术生态**：
   - 仅使用：`Python 3.10+`（请在本目录建独立 `.venv`，勿污染系统 Python 3.9）、`FastAPI`、`uvicorn`、`LangGraph`、`OpenAI 风格 Function Calling`、`Ollama / OpenAI 兼容接口（默认模型口径 Qwen2.5-7B）`、`FAISS + rank_bm25`、`LightGBM / scikit-learn`、`SQLite`、`pandas / pyarrow / openpyxl`。
   - **全仓库代码、注释、文档、测试、界面与报告中，严禁出现任何 2025 年中之后才发布的新协议名、新框架名或新一代模型代号**（交工前必须全仓检索自检为 0 命中）。
2. **严禁硬编码造假**：所有预测曲线、缺失率路由结果、在线校准前后 MAE 及评测报告指标，必须由脚本在真实 2024 河南数据上训练模型并实跑得出。
3. **LLM 双模式兜底**：支持 `.env` 配置标准 OpenAI 兼容 API 或本地 Ollama（`qwen2.5:7b`），同时必须提供 `--offline-mock` 模式（仅替换 LLM 文本生成层，底层 LightGBM/鲁棒模型推理、FAISS+BM25 检索、路由与反思归因全部真跑），确保离线也可 100% 跑通验收。
4. **产品级工程质量**：高内聚低耦合，核心编排保持清晰克制（不超过 3 个主文件），严禁写死评测特例或删断言凑绿灯。

---

## 1. 真实数据源与预处理管线（`scripts/prepare_data.py`）

已探明项目 `data/` 目录下的真实 2024 河南数据文件（直接作为主数据源，无需编造或替代）：
- **空气质量主表**：`data/2024年河南空气质量数据.xlsx`（172,762 行，`Sheet1`，列：`time, cityname, aqi, pm2_5, pm10, so2, no2, co, o3`）
- **同期气象风场表**：`data/2024年河南气象数据.xlsx`（166,299 行，`Sheet1`，列：`time, cityname, temp, humi, windlevel, windangle, winddirection, pressure, rain`）
- **城市坐标海拔表**：`data/数据/河南城市经纬度海拔数据.xlsx`（18 个河南地级市，`cityname, latitude, longitude, altitude`）

### 管线要求
1. **统一清洗与合并**：
   - 统一城市名、整点时间戳与标准字段名（`timestamp, city, aqi, pm25, pm10, so2, no2, co, o3, temperature_2m, relative_humidity_2m, wind_level, wind_direction_10m, wind_direction_text, pressure, precipitation, latitude, longitude, altitude`），将风级换算/映射为合理风速 `wind_speed_10m`（m/s）。
   - 选取数据最完整的连续 6～12 个月（**必须覆盖 2024 年冬季重污染季**），落盘 `data/processed/henan_aq.parquet` 与元数据摘要 JSON。
   - 同时在 `scripts/fetch_openmeteo_weather.py` 保留可选的免费免 Key Open-Meteo Archive API（`https://archive-api.open-meteo.com/v1/archive`）气象补齐与本地缓存能力，用于局部缺测时段增补。
2. **构建真实外部事件库（`data/events/henan_events.json`）**：
   - 扫描清洗后的 2024 河南真实数据，自动识别 10～15 个 PM2.5 短时剧烈飙升的真实时段，标注时间段、影响城市、事件类型（沙尘过境、春节烟花爆竹、静稳逆温/区域传输等）与简明说明。
3. **评测受控故障注入器**（用于评测切片，不污染主数据文件）：
   - 程序化注入 3 类受控测试故障：高站点缺失（随机 Mask 45% 观测值）、单站传感器故障（突变为 999 或连续 6 小时数值卡死）、持续分布漂移（系统性偏移）。
4. **法规预案知识库（`data/policies/`）**：
   - 编写结构化 Markdown 法规文档：《环境空气质量标准（GB 3095-2012）》污染物限值与 AQI 分级表、《河南省重污染天气应急预案》黄/橙/红预警启动条件及工业源/移动源/扬尘源响应条款；每条规则带明确可引用条款号（如 `[GB3095-§4.2]`、`[河南预案-§3.1.2]`）。

---

## 2. 底层确定性模型与 6 大 Function Calling 工具（`backend/models/` & `backend/tools/`）

在真实 `data/processed/henan_aq.parquet` 上严格按时间切分训练/验证集（防时间穿越泄漏），CPU 数分钟内训练并落盘，推理 <100ms，全部封装为标准 OpenAI JSON Schema Function Calling 工具：

1. `inspect_data_health`：检查目标城及周边城市近期缺失率、传感器卡死（方差为 0）或超物理极限跳变（如 PM2.5 > 800 且邻城无联动），输出体检报告与建议路由标签。
2. `predict_standard_model`（常规多城长时序模型，对应原 ST-NHA 槽位）：基于 **LightGBM** 融合本城滞后（1h/3h/6h/24h）、周边城市空间滞后与气象风场特征，预测未来 24h/48h PM2.5 与置信区间，模型保存至 `artifacts/standard_lgbm.pkl`。
3. `predict_missing_robust_model`（高缺失鲁棒模型，对应原 GSTAIN 槽位）：**风向+距离加权空间插值（IDW）+ 原生支持缺失值的 HistGradientBoosting / LightGBM**，应对 30%～50% 高缺失，保存至 `artifacts/robust_missing_model.pkl`。
4. `calibrate_online_drift`（在线漂移校准工具，对应原 DOCL 槽位）：滑动窗口增量残差校准（EWMA / Ridge 增量更新），在确认持续分布漂移时修正未来预测并返回“校准前 MAE vs 校准后 MAE”。
5. `trace_upstream_transport`（上游风向传输溯源）：结合主导风向、风速、18 城真实经纬度方位角与同期上游城市污染物梯度，计算外部输送贡献并输出嫌疑上游城市及数值证据。
6. `search_emergency_plan`（应急预案 GroundedRAG）：使用 **FAISS（轻量句向量/本地 TF-IDF 稠密向量兜底确保离线可用）+ rank_bm25** 混合检索 `data/policies/`，按预测峰值与持续时长召回预警等级和措施，强制返回条款编号与原文片段。

---

## 3. 核心 LangGraph 4 节点编排（`backend/agent/graph.py`）

使用 **LangGraph `StateGraph`**（核心编排 ≤ 3 个主文件），实现确定性闭环与透明 Trace：
1. **Node 1（Intent & Guard）**：解析城市、时间点、步长与诉求；缺城市或超出河南 18 城覆盖范围直接中止预测并触发澄清/拒答。
2. **Node 2（Health Check & Model Router）**：调用 `inspect_data_health` 确定性路由：传感器故障 → 隔离异常点并走清洗/邻站替代；缺失率 > 30% → `predict_missing_robust_model`；否则 → `predict_standard_model`。**硬护栏：严禁 LLM 自行编造或修改工具返回的预测数值。**
3. **Node 3（Event & Reflection Loop，参考 NeurIPS 2024 *From News to Forecast*）**：计算近期残差，超阈值自动触发反思支路，拉取 `henan_events.json` 与 `trace_upstream_transport` 明确三分类归因：
   - ① **传感器故障**（隔离异常点，不更新模型）；
   - ② **一次性突发外部事件**（沙尘/烟花/限产，保留事件解释并给出受控修正区间，避免污染基座参数）；
   - ③ **持续分布漂移**（调用 `calibrate_online_drift` 执行在线残差适应并记录前后 MAE）。
4. **Node 4（GroundedRAG Synthesis）**：调用 `search_emergency_plan` 整合预测值、路由决策、反思归因与法规条款，输出结构化 JSON + 带条款角标的 Markdown 研判简报（无依据明示“预案库未覆盖”）。
5. **可观测性 Trace**：记录每个节点耗时（ms）、路由决策、Tool 入参/出参、反思分类与 Token 消耗，写入 SQLite 历史表并返回前端。

---

## 4. 轻量演示前端与服务（`backend/main.py` + `frontend/`）

- **FastAPI** 一键 `uvicorn backend.main:app --port 8000` 启动，托管原生 HTML/CSS/JS + ECharts/Chart.js 单页看板（零复杂打包）。
- **左侧控制栏**：5 个一键预设场景按钮（① 常规 48h 预测与预案匹配 · 郑州冬季；② 45% 高缺失自动切鲁棒模型；③ 突发外源事件反思；④ 单站传感器故障拦截；⑤ 缺失城市/超范围越界拒答澄清）+ 自由文本输入框。
- **中间主视觉区**：交互式折线图（历史实测、基线预测、校准/修正后曲线、国标阈值红线）+ 带高亮条款引用的研判简报卡片。
- **右侧 Agent 透明轨迹面板**：按时间轴折叠/展开 LangGraph 每步状态（体检结果 → 路由原因 → Tool JSON 入参/出参 → 反思三分类 → 耗时与 Token 统计）。

---

## 5. 自动化三组对照评测与交付物（`eval/run_eval.py`）

构建 **20 条覆盖 5 类场景的评测集**，实跑 3 组对照并自动输出真实数据到 `reports/EVAL_REPORT.md`：
1. **对照组 1（纯 LLM 直答，无工具）**：数值幻觉率、预案条款准确率；
2. **对照组 2（固定单一常规模型，无动态路由与反思）**：常规/高缺失/漂移三类切片 MAE 与误报情况；
3. **对照组 3（AirOps-Agent 完整版）**：各切片 MAE 对比、路由准确率、反思归因三分类准确率、预案条款引用命中率、Tool Schema 合法率、平均耗时与 Token 消耗；
4. **真实 Bad Case 分析**：在 `reports/EVAL_REPORT.md` 末尾保留至少 **2 个真实暴露的边界失败或主动拒答案例**。

同时交付：
- 全套单元测试 `tests/`（全部通过）；
- 一页式 **`DEMO_GUIDE.md`**（一键安装/预处理/训练/启动/评测命令、≤3 个核心代码入口地图、引用 `EVAL_REPORT.md` 的实测指标摘要表）。
