# AirOps-Agent

[![CI](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zao-c/AirOps-Agent/actions/workflows/ci.yml)

**多模型自适应空气质量预测与可追溯研判工作流**

Python · LangGraph · LightGBM · FastAPI · TF-IDF / FAISS / BM25 · SQLite · ECharts

**18 城 · 158,112 行历史面板 · 144 个回测城次 · 混合工况 MAE 降低 15.8% · 单站故障工况 MAE 降低 50.2%**（合成故障注入、3,264 个有效标签小时，详见下方回测口径）。

[架构说明](docs/ARCHITECTURE.md) · [数据来源与范围](DATA_SOURCES.md) · [安全说明](SECURITY.md)

[看板预览](#preview) · [快速启动](#quickstart) · [数据要求](#data) · [冬季滚动回测](reports/ROLLING_BACKTEST_REPORT.md) · [API 实现](backend/main.py)

AirOps-Agent 用河南 18 城的历史观测回放 PM2.5 预测。给定城市和起报时间，系统先检查观测缺失和传感器异常，再生成未来 24 或 48 小时的逐小时预测、预测区间和相关预案条款。每次分析都保留可查询的执行轨迹。

<a id="preview"></a>

![AirOps-Agent 空气质量研判看板](reports/airops-screen.png)

> **适用范围**　仓库记录的是 2024 年历史回放。看板采用 [GB 3095—2012](data/policies/gb3095.md) 的二级 24 小时均值限值 75 µg/m³ 做筛查。单个小时超过这条线不能据此判定日均超标。正式预警还需核对 AQI、持续时间和当期有效的预案。

## 观测异常时，预测如何变化？

以「预测郑州 2024-12-16 08:00 未来 48 小时 PM2.5 并匹配应急预案」为例，系统将起报时间视为可用观测的截止点。若同一时刻出现单站异常值，分析人员可以沿着 `trace_id` 查看哪些读数被隔离、采用了哪条预测路径，以及简报引用了哪些条款。

| 输入情况 | 处理方式 | 返回值 |
| --- | --- | --- |
| 常规观测 | 调用常规 LightGBM 模型 | `route: standard` |
| 缺失率超过 30%，未判定单站故障 | 切换到缺失鲁棒模型 | `route: robust` |
| 检出单站故障 | 隔离异常时刻，结合邻城信息预测 | `route: sensor_cleaned` |
| 未指定城市或时长不受支持 | 提示补充输入 | `status: clarify` |
| 城市或起报时间超出观测覆盖范围 | 停止预测并说明原因 | `status: refused` |

[LangGraph 工作流](backend/agent/graph.py)负责解析请求、选择工具、检查近期残差和组织简报。[预测工具](backend/tools/__init__.py)计算数值，[政策检索](backend/tools/policy.py)提供条款依据。离线模式使用本地文本模板，仍会执行数据检查、模型推理和检索。

## 回测结果

[冬季滚动回测](reports/ROLLING_BACKTEST_REPORT.md)在 2024 年 11–12 月设置了 8 个起报点，共 144 个城次。模型使用 1–9 月数据训练，10 月用于预验证和区间估计。下表按 3,264 个有实测标签的小时计算平均绝对误差（MAE），单位为 µg/m³，越低越好。

| 工况 | 常规 LightGBM | 动态路由与校准 |
| --- | ---: | ---: |
| 全部工况 | 25.05 | 21.09 |
| 常规 | 17.47 | 17.47 |
| 高缺失 | 18.23 | 18.17 |
| 单站故障 | 36.58 | 18.21 |
| 目标观测漂移 | 27.93 | 30.51 |

误差改善主要来自单站故障场景。**持续漂移时误差反而增加**，需要单独评估校准策略。济源在测试期缺少 PM2.5 实测值，保留预测，但不计入误差统计。突发事件归因另见 [12 月留出评测](reports/EVAL_REPORT.md)，两份报告使用不同的采样方案。

<a id="quickstart"></a>

## 快速启动

使用 Python 3.11。公开演示通过固定种子的 4 城合成数据训练临时模型，执行实际预测、路由、检索和轨迹记录。无需原始工作簿或 API Key，界面标明合成演示；它与下方历史回测结果独立。首次启动会在本地训练两套小模型。

```bash
git clone https://github.com/Zao-c/AirOps-Agent.git
cd AirOps-Agent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_public_demo.py
python -m backend.main --demo
```

打开[看板](http://127.0.0.1:8000/)、[交互式 API 文档](http://127.0.0.1:8000/docs)或[工具定义](http://127.0.0.1:8000/api/tools)。**历史模式**使用另行准备的授权数据和本地训练权重；缺少历史观测面板时，历史服务的 `GET /api/health` 返回 503。合成演示使用临时目录，服务退出后清理。

<a id="data"></a>

## 准备数据和模型

先按 Ctrl+C 停止服务。将有使用权限的三份工作簿放到以下路径，工作表名均为 `Sheet1`。字段含义和清洗规则见[预处理脚本](scripts/prepare_data.py)。

| 相对路径 | 输入字段 |
| --- | --- |
| `data/2024年河南空气质量数据.xlsx` | `time`、`cityname`、`aqi`、`pm2_5`、`pm10`、`so2`、`no2`、`co`、`o3` |
| `data/2024年河南气象数据.xlsx` | `time`、`cityname`、`temp`、`humi`、`pressure`、`windlevel`、`windangle`、`winddirection`、`rain` |
| `data/数据/河南城市经纬度海拔数据.xlsx` | `cityname`、`latitude`、`longitude`、`altitude`，每座城市一行 |

```bash
python scripts/prepare_data.py
python scripts/train_models.py
python -m backend.main --offline-mock
```

预处理按北京时间对齐 18 城 × 8,784 小时，共 158,112 行。可对照[面板元数据](data/processed/henan_aq.metadata.json)核查覆盖范围。训练在 `artifacts/` 下生成 `standard_lgbm.pkl` 和 `robust_missing_model.pkl`。只加载自己训练或来源可信的模型文件。

Windows 用户可在放好三份工作簿后按 [PowerShell 指南](DEMO_GUIDE.md)使用 `scripts/demo.ps1` 完成安装、训练和启动。

## 调用预测接口

服务运行时在另一个终端发送请求。显式传入起报时刻便于复现实验。

```bash
curl -sS http://127.0.0.1:8000/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"query":"预测郑州未来 48 小时 PM2.5 并匹配应急预案","city":"郑州","timestamp":"2024-12-16T08:00:00","hours":48}'
```

先检查 `status`。成功时查看 `route`、`reflection` 和 `trace`。用返回的 `trace_id` 请求 `GET /api/traces/{trace_id}`，可从本地 SQLite 读回本次结果。默认文件为 `artifacts/agent_trace.sqlite`，可通过 `AIROPS_TRACE_DB` 指定路径。

- `GET /api/scenarios` 列出[预设场景](backend/agent/scenarios.py)。使用 `POST /api/scenarios/sensor-fault` 可回放[单站故障](reports/airops-fault.png)。
- 如需模型撰写简报，参照 [.env.example](.env.example) 在本地配置 Ollama 或 OpenAI 兼容接口，使用 `python -m backend.main --online` 启动。不要提交 `.env` 或服务密钥。

## 复现实验

在观测面板和模型均可用后，执行完整测试与两组评测。滚动回测会单独训练模型，下面的命令将报告写入新文件，保留仓库中的对照结果。

```bash
python -m pytest -q
python eval/run_eval.py --offline-mock --output reports/local-holdout.md
python eval/run_rolling_backtest.py --offline-mock --output reports/local-rolling.md
```

可从[特征构造](backend/models/features.py)、[按时间切分训练](backend/models/training.py)、[工具参数约束](backend/tools/schemas.py)和[接口测试](tests/test_agent.py)追踪一次预测。回放数据中的事件标签用于分析候选原因，不能替代独立的污染源调查。


## 在线文本模型模式（Google AI Studio / OpenAI 兼容接口）

准备好历史数据和模型后，在仓库根目录创建已 gitignore 的 `.env` 即可切换为在线文本模式。LLM 仅选择简报引言，数值、路由与政策条款由确定性工具生成。进程环境变量优先于 `.env`，远程接口使用 HTTPS。模型名称按服务商账户支持情况填写：

```env
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=your_supported_model
AIROPS_OFFLINE_MOCK=false
```

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
