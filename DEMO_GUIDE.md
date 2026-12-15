# AirOps-Agent 演示指南

在 Windows PowerShell 中打开项目根目录。保留 `data/` 下的三份原始工作簿，本地安装 `uv` 后运行下面的命令。默认创建独立的 Python 3.11 `.venv`，安装依赖、清洗原表、训练模型、运行评测并启动服务。

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
```

打开 [本机看板](http://127.0.0.1:8000/)，依次点击常规、45% 高缺失、突发事件、单站故障和越界场景。右侧可展开每一步的入参、出参、耗时与 Token。红线对应 GB 3095—2012 二级 PM2.5 **24 小时均值**，小时曲线用来观察变化。自由文本示例为「预测郑州 2024-12-16 08:00 未来 48 小时 PM2.5 并匹配应急预案」。

| 单独执行 | PowerShell 命令 |
|---|---|
| 安装、清洗、真训练 | `powershell -ExecutionPolicy Bypass -File scripts/demo.ps1 -Action Setup` |
| 启动离线服务 | `.\.venv\Scripts\python.exe -m backend.main --offline-mock` |
| 重跑留出评测 | `.\.venv\Scripts\python.exe -X utf8 eval/run_eval.py --offline-mock` |
| 测试与技术口径扫描 | `.\.venv\Scripts\python.exe -m pytest -q`；`.\.venv\Scripts\python.exe scripts/check_era.py` |

在线模式将 `.env.example` 复制为 `.env`，将 `AIROPS_OFFLINE_MOCK` 改为 `false`，配置 Ollama 或 OpenAI 兼容推理地址，并提供服务要求的 API Key。默认模型为 `qwen2.5:7b`。启动和评测命令均支持 `--online`。离线模式只替换文本生成，模型推理、检索和反思仍使用真实数据。

| 12 月留出回放 | 单一常规模型 → AirOps-Agent |
|---|---:|
| 总 MAE | 36.15 → 27.54 µg/m³ |
| 高缺失 MAE | 30.78 → 22.58 µg/m³ |
| 传感器故障 MAE | 55.67 → 22.51 µg/m³ |
| 漂移切片 MAE | 38.27 → 39.44 µg/m³ |
| 路由 / 三类异常归因 / 预案分级条款命中 | 20/20 · 11/12 · 20/20 |

离线直答没有提供可评估的数值或条款。逐条结果、校准历史 MAE 和失败案例见 [评测报告](reports/EVAL_REPORT.md)。

- [scripts/prepare_data.py](scripts/prepare_data.py) 将三份原表统一为小时面板，并扫描实测突增。
- [backend/agent/graph.py](backend/agent/graph.py) 的 `AirOpsAgent.run` 串起体检、模型、反思、法规和 SQLite。
- [backend/main.py](backend/main.py) 的 `create_app` 托管看板、预设接口与轨迹查询。

## 工作台操作

公开演示：`python -m backend.main --demo`。页面就绪后手动点击预设，或展开指定回放参数，使用返回的城市时间范围构造研判任务。右侧推理轨迹展示已完成节点、实际工具次数、耗时、Token 和在线证据调用状态；中部证据工作区提供模型版本、反思决策及可展开的法规摘要和来源。逐小时预测表格与曲线使用同一响应。通过 trace_id 恢复历史记录、导出 JSON 供复验。停止等待仅终止浏览器等待，服务端可能继续执行并保存轨迹；新请求或失败不会将上次结果标成新结果。旧截图对应前序看板。
