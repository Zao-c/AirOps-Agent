# AirOps-Agent 演示指南

## 公开演示（推荐）

在 Python 3.12 环境运行：

```bash
python -m pip install -r requirements.txt
python -m backend.main --demo
```

打开 http://127.0.0.1:8000/。合成模式实时训练两路 LightGBM，使用四城合成数据与临时轨迹库，适用于公开演示和工程验证。

建议演示顺序：

1. 常规预测：查看预测曲线、模型版本、经验区间与法规条款。
2. 高缺失：检查鲁棒路由与实际工具入参。
3. 观测异常：查看故障清洗与反思决策。
4. 自由研判：选择城市、起报、24/48 小时及受控漂移。
5. 范围校验：展示澄清/拒绝节点。
6. 展开证据与工具轨迹，按 trace_id 恢复，导出 JSON。

红线为 2024 历史标准 PM2.5 二级日均限值。停止等待只取消浏览器请求，服务端可能继续计算并保存轨迹。

## 授权历史数据

Windows PowerShell 执行 `powershell -ExecutionPolicy Bypass -File scripts/demo.ps1`。提前准备授权工作簿及 uv；脚本依次准备环境、清洗、训练、评测、启动服务。

在线模式参考 `.env.example` 配置支持原生 tools/tool_calls 的模型服务，使用 `python -m backend.main --online`。公开 demo 固定离线。在线 Agent 自主选择补充证据工具。原历史指标见 [留出报告](reports/EVAL_REPORT.md)，新增在线能力以 [专项评测](eval/run_agent_eval.py) 为准。

开发验证：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs
python -m eval.run_rag_eval
python -m eval.check_calibration_mutations
```

浏览器与容器交付见 [DEPLOYMENT.md](docs/DEPLOYMENT.md)。
