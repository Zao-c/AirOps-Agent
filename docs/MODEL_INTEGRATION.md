# 模型接入与版本管理

Agent 的数据质量路由选择两个业务槽位：`standard`（常规）与 `robust`（缺失增强训练；故障隔离后也使用该槽位）。预测、一步残差、24h 残差及多提前量校准共用同一路由的注册模型。模型家族与路由名独立，工具名称和预测响应保持兼容。

## 原生 LightGBM 交付

运行 `python scripts/train_models.py`。新产物为每个路由的 `*_forecaster.lgb.txt`、`*_one_step.lgb.txt` 和 `training_summary.json`（format_version=2）。清单在模型文件写入后发布；如果中断造成哈希不匹配，服务就绪检查失败并要求重新训练。运行时检查实际模型特征名称及顺序，读取有序区间分桶，记录模型版本。旧版可信 pickle 支持历史实验兼容；重新训练可迁移至原生格式。模型和清单仅从可信目录加载。

`GET /api/models` 返回实际加载的模型信息；`forecast_model` 及路由轨迹指明本次选用的模型版本。模型文件更换后应重启服务，运行中的注册实例保持固定版本。

## 科研模型接入

`backend/models/registry.py` 定义 `ForecastModel` 和 `ModelInfo`。适配器通过可信 Python 对象显式注入 `AirQualityTools(..., model_adapters={"standard": adapter})`；不接受客户端指定权重路径。契约为：

- `info`：业务槽位、真实模型家族、权重/配置版本、特征契约、最早可回放时刻、鲁棒训练能力、最大提前量及区间水平。
- `predict(features, one_step=False)`：输入按 `backend.models.features.FEATURES` 顺序排列的起报可用二维特征矩阵（允许缺失输入），返回每行一个有限、非负 PM2.5 预测。one_step=True 用于独立一步残差；普通预测及逐提前量校准共用其主预测器。
- `interval_for(lead)`：对应提前量验证残差的下/上偏差，必须有限且包含 0。

注册检查回放时间与能力；推理检查输出长度、有限性及非负约束。替换常规模型后需按相同回放条件比较 MAE、误报、区间覆盖和延迟。鲁棒槽位需有真实缺失训练与验证证据。

原 ST-NHA 代码、权重、时空张量定义及归一化参数尚需科研方提供。本接口已支持共享表格特征契约的真实替换；如果 ST-NHA 使用原始多城时序张量，需要在取得原模型输入规范后扩展点时安全的序列输入适配层，并重新训练或加载授权权重、计算独立预测区间、执行配对回测。当前公开模型家族始终标记为 LightGBM，测试替身不代表 ST-NHA。
