# 开发与运行交付

Python 3.11：创建并激活虚拟环境后，运行：

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q -rs
python -m backend.main --demo
```

运行环境仅需 requirements.txt。constraints.txt 依据 2026-12-15 Linux/Windows CI 安装记录整理，固定该次依赖解析版本；属于版本约束而非 wheel 哈希锁。升级时同步更新约束并复验。浏览器测试单独安装 `python -m pip install -c constraints.txt playwright` 和 `python -m playwright install chromium`，Linux 缺少系统库时使用 --with-deps。

## Docker（Linux x86_64）

```bash
docker build -t airops-agent .
docker run --rm --network host airops-agent
```

默认只监听回环的公开合成 demo，访问 http://127.0.0.1:8000/ 。Linux host 网络保留原 CLI 回环约束；Windows/macOS 优先使用 Python 环境，或配置受支持的 Docker Desktop host 网络。

授权历史回放：

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount type=bind,src="$PWD/data/processed",dst=/app/data/processed,readonly \
  --mount type=bind,src="$PWD/artifacts",dst=/app/artifacts \
  airops-agent --offline-mock --host 0.0.0.0 --allow-remote
```

提前训练并确保 UID 10001 可读取数据及模型、写入 SQLite。镜像只包含公开代码与语料。线上模式通过运行时环境变量配置 HTTPS 模型端点，跨主机服务需认证、授权、限流与审计网关。当前单进程运行，服务端取消及多租户隔离属于后续范围。

## 诊断与验证

/health/live 检查进程；/health/ready 初始化并检查模型；/api/models 显示版本。X-Request-ID 对应请求摘要日志，分析 trace_id 对应已持久化研判。导出含研究数据，按授权保管。CI 固定 Ubuntu 24.04 执行 Chromium、公开 RAG 与定向变异，Linux/Windows 执行完整 Python 测试，独立容器任务验证真实合成预测及非 root UID。执行结果以 Actions 为准。
