"""Replay fixed pre-winter models on November and December 2024 observations."""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agent.graph import AirOpsAgent
from backend.agent.series import chart_series
from backend.standards import HISTORICAL_PM25_DAILY_LIMIT as THRESHOLD, HISTORICAL_PM25_MIN_DAILY_HOURS
from backend.agent.scenarios import inject_fault
from backend.models.features import DATA_PATH
from backend.models.training import train
from backend.tools import AirQualityTools


VALIDATION_START = "2024-10-01T00:00:00"
TEST_START = "2024-11-01T00:00:00"
TEST_END = pd.Timestamp("2024-12-31T23:00:00")
ORIGINS = pd.to_datetime([
    "2024-11-01 08:00", "2024-11-09 08:00", "2024-11-17 08:00", "2024-11-25 08:00",
    "2024-12-03 08:00", "2024-12-11 08:00", "2024-12-19 08:00", "2024-12-30 08:00",
])
SCENARIOS = {
    "normal": "常规",
    "high_missing": "高缺失",
    "sensor_fault": "单站故障",
    "drift": "目标观测漂移",
}
RATES = (0, 10, 30, 50)
HORIZON = 24


@dataclass(frozen=True)
class ForecastScore:
    errors: np.ndarray
    actual_mean: float
    predicted_mean: float
    lead_errors: np.ndarray
    interval_hits: int
    interval_width_sum: float

    @property
    def mae(self):
        return float(np.abs(self.errors).mean()) if self.errors.size else float("nan")


def score(forecast, expected, actual):
    values = np.asarray(forecast["values"], dtype=float)
    lower, upper = (np.asarray(forecast[key], dtype=float) for key in ("lower", "upper"))
    if (not pd.DatetimeIndex(forecast["timestamps"]).equals(expected)
            or values.shape != actual.shape or lower.shape != values.shape or upper.shape != values.shape
            or not np.isfinite([values, lower, upper]).all()
            or not ((0 <= lower) & (lower <= values) & (values <= upper)).all()):
        raise ValueError(f"预测时轴或数值不完整：{expected[0]}")
    valid = np.isfinite(actual)
    paired = valid.sum() >= HISTORICAL_PM25_MIN_DAILY_HOURS
    return ForecastScore(
        values[valid] - actual[valid],
        float(actual[valid].mean()) if paired else float("nan"),
        float(values[valid].mean()) if paired else float("nan"),
        np.where(valid, values - actual, np.nan),
        int(((lower[valid] <= actual[valid]) & (actual[valid] <= upper[valid])).sum()),
        float((upper[valid] - lower[valid]).sum()),
    )


def missing_masks(store, origin, seed):
    """Drop nested samples of originally available regional PM2.5 observations."""
    end = store.time_index(origin)
    start = end - 47
    hours, cities = np.where(np.isfinite(store.pm25[start:end + 1]))
    permutation = np.random.default_rng(seed).permutation(len(hours))
    candidates = [
        {"city": store.cities[cities[i]], "timestamp": store.times[start + hours[i]].isoformat(), "pm25": None}
        for i in permutation
    ]
    return {rate: candidates[:round(len(candidates) * rate / 100)] for rate in RATES}


def run_windows(agent, legacy_agent):
    tools = agent.tools
    store = tools.store
    if len(store.cities) != 18 or store.times[-1] < TEST_END:
        raise ValueError("回测需要覆盖至 2024-12-31 23:00 的河南 18 城小时数据")
    if ORIGINS[0] < pd.Timestamp(TEST_START) or ORIGINS[-1] + pd.Timedelta(hours=HORIZON) > TEST_END:
        raise ValueError("回测起点或标签超出冬季留出段")

    mixed, decay = [], []
    categories = tuple(SCENARIOS)
    for date_index, origin in enumerate(ORIGINS):
        expected = pd.date_range(origin + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
        first_label = store.time_index(expected[0])
        for city_index, city in enumerate(store.cities):
            category = categories[(date_index + city_index) % len(categories)]
            seed = 2024 + date_index * len(store.cities) + city_index
            actual = store.pm25[first_label:first_label + HORIZON, city_index].astype(float)
            timestamp = origin.isoformat()
            observations = [] if category == "normal" else inject_fault(store.frame, city, origin, category, seed)
            arguments = {"city": city, "as_of": timestamp, "horizon": HORIZON}

            def predict(model, overrides):
                forecast = tools.execute(model, {**arguments, "observations": overrides})
                return score(chart_series(forecast["forecast"]), expected, actual)

            baseline = predict("predict_standard_model", observations)
            result = agent.run(
                f"预测{city}未来24小时 PM2.5", city=city, timestamp=timestamp,
                hours=HORIZON, observations=observations,
            )
            if result["status"] != "ok":
                raise RuntimeError(f"{city} {timestamp} 回放失败：{result['status']}")
            legacy = legacy_agent.run(f"预测{city}未来24小时 PM2.5", city=city, timestamp=timestamp,
                                      hours=HORIZON, observations=observations)
            if legacy["status"] != "ok":
                raise RuntimeError("旧版校准对照运行失败")
            # Calibration is the only intended difference between these two arms.
            if any(result[key] != legacy[key] for key in ("route", "forecast_model", "prediction", "health")):
                raise RuntimeError(f"{city} {timestamp} 校准消融的基础预测或路由不一致")
            mixed.append({
                "city": city, "origin": origin, "category": category, "baseline": baseline,
                "agent": score(result["corrected"] or result["prediction"], expected, actual),
                "legacy": score(legacy["corrected"] or legacy["prediction"], expected, actual),
                "raw": score(result["prediction"], expected, actual), "route": result["route"],
                "health": result["health"], "reflection": result["reflection"],
                "legacy_reflection": legacy["reflection"],
                "injected": len(observations), "tokens": result["tokens"],
            })

            for rate, overrides in missing_masks(store, origin, seed).items():
                decay.append({
                    "rate": rate,
                    "baseline": baseline if rate == 0 and category == "normal" else
                    predict("predict_standard_model", overrides),
                    "robust": predict("predict_missing_robust_model", overrides),
                })
        print(f"{origin:%Y-%m-%d %H:%M}：完成 {len(mixed)} 个城次", flush=True)
    return mixed, decay


def summarize(rows, key):
    scores = [row[key] for row in rows]
    errors = np.concatenate([item.errors for item in scores])
    eligible = [item for item in scores if np.isfinite(item.actual_mean)]
    negatives = [item for item in eligible if item.actual_mean <= THRESHOLD]
    false_positives = sum(item.predicted_mean > THRESHOLD for item in negatives)
    mae = float(np.abs(errors).mean()) if errors.size else float("nan")
    rmse = float(np.sqrt(np.mean(errors ** 2))) if errors.size else float("nan")
    return mae, rmse, errors.size, len(eligible), false_positives, len(negatives)


def interval_metrics(rows, key):
    scores = [row[key] for row in rows]
    count = sum(item.errors.size for item in scores)
    if not count:
        return count, float("nan"), float("nan")
    return count, sum(item.interval_hits for item in scores) / count, sum(item.interval_width_sum for item in scores) / count


def calibration_outcomes(rows, key):
    applied = [r for r in rows if r["reflection" if key == "agent" else "legacy_reflection"].get("calibration_applied")]
    paired = [r for r in applied if r["raw"].errors.size]
    differences = np.asarray([r[key].mae - r["raw"].mae for r in paired])
    return {"applied": len(applied), "scored": len(paired),
            "improved": int((differences < -1e-9).sum()),
            "worsened": int((differences > 1e-9).sum()),
            "tied": int((np.abs(differences) <= 1e-9).sum())}


def fmt(value):
    return f"{value:.2f}" if np.isfinite(value) else "—"


def metrics_row(label, rows):
    base = summarize(rows, "baseline")
    agent = summarize(rows, "agent")

    def fpr(metrics):
        fp, negatives = metrics[-2:]
        return f"{fp}/{negatives}（{fp / negatives:.1%}）" if negatives else "—"

    return (f"| {label} | {len(rows)} | {base[2]} | {base[3]} | {fmt(base[0])} | {fmt(agent[0])} | "
            f"{fmt(base[1])} | {fmt(agent[1])} | {fpr(base)} | {fpr(agent)} |")


def bad_cases(mixed):
    normal = [row for row in mixed if row["category"] == "normal" and row["agent"].errors.size]
    worst = max(normal, key=lambda row: row["agent"].mae)
    model, agent = worst["baseline"], worst["agent"]
    lines = [
        f"- **原始观测回放，{worst['city']} {worst['origin']:%m-%d %H:%M}。** "
        f"常规场景中完整链路 MAE 最高的城次，路由为 `{worst['route']}`，"
        f"反思为 `{worst['reflection']['classification']}`，"
        f"目标近 24 小时缺失率为 {worst['health']['target_missing_rate']:.1%}。"
        f"随后 24 小时的有效标签均值为 {fmt(agent.actual_mean)}，"
        f"常规模型与完整链路的预测均值为 {fmt(model.predicted_mean)} 和 {fmt(agent.predicted_mean)}，"
        f"MAE 为 {fmt(model.mae)} 和 {fmt(agent.mae)}。"
        "体检与反思主要依赖起报前的观测和残差，后续浓度走势偏离时，误差仍可能累积。",
    ]
    calibrated = [
        row for row in mixed
        if row["reflection"].get("calibration_applied") and row["agent"].errors.size
    ]
    if calibrated:
        worst = max(calibrated, key=lambda row: row["agent"].mae - row["raw"].mae)
        calibration = worst["reflection"]["calibration"]
        lines.append(
            f"- **漂移校准边界，{worst['city']} {worst['origin']:%m-%d %H:%M}。** "
            f"场景为{SCENARIOS[worst['category']]}，覆盖 {worst['injected']} 条起报前观测。"
            f"近期逐点残差校准检验的 MAE 从 {calibration['before_mae']:.2f} 变为 "
            f"{calibration['after_mae']:.2f}，偏差估计为 {calibration['bias']:+.2f}。"
            f"同一路由在随后真实标签上的 MAE 从 {worst['raw'].mae:.2f} 变为 {worst['agent'].mae:.2f}，"
            f"常规模型 MAE 为 {worst['baseline'].mae:.2f}。校准依赖近期偏差在未来仍有一定持续性。",
        )
    return lines


def write_report(path, mixed, decay, cities):
    base = summarize(mixed, "baseline")
    if base[2] < 2500 or any(sum(row["city"] == city for row in mixed) < 6 for city in cities):
        raise RuntimeError("回测有效标签小时或每城起报数未达最低要求")
    header = [
        "| 分组 | 起报 | 真实标签小时 | 24h 可评窗口 | 常规 MAE | 完整 MAE | 常规 RMSE | 完整 RMSE | 常规误报率 | 完整误报率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines = [
        "# A4 · 河南 18 城冬季滚动回测", "", "标准口径为 2024 年适用的 GB 3095-2012 / HJ 633-2012。", "",
        f"2024 年 11–12 月，{len(cities)} 城各 {len(ORIGINS)} 个起报点，共 **{len(mixed)}** 个城次。"
        f"未来 24 小时的 {len(mixed) * HORIZON:,} 个城市小时中，**{base[2]:,}** 个有实测标签。"
        "济源整个测试段缺少 PM2.5 实测，保留起报和推理，其误差与误报率记为缺测。"
        "下文浓度及误差单位均为 µg/m³。", "",
        "## 一键复跑", "",
        "```powershell",
        r".\.venv\Scripts\python.exe eval/run_rolling_backtest.py --offline-mock",
        "```", "",
        "使用本地 `data/processed/henan_aq.parquet`，以 1–9 月训练、10 月预验证并估计经验预测区间（按提前量分桶的验证残差 5%/95% 分位数）。"
        "入冬后固定树模型，逐次更新起报前的观测和可用残差。未来提前量的天气特征使用起报时刻观测作为持久性输入。旧版按 1 小时残差衰减校准，新版按提前量独立验证并通过邻城证据门控；两者使用相同数据。每次复跑在临时目录重训两套模型并生成本报告。"
        "离线模式替换简报引言，LightGBM、体检路由、反思校准和预案检索均实际执行。"
        f"外部文本模型消耗 {sum(row['tokens'] for row in mixed)} Token。"
        "回测未接入事后筛选的事件目录，污染事件归因分支未纳入本实验。", "",
        "起报时间（北京时间 08:00）为 "
        + "、".join(f"{origin:%m-%d}" for origin in ORIGINS)
        + "。每城四种工况轮换两遍，注入限于起报前 48 个小时（含起报时刻）的 PM2.5。"
        "常规保留原始观测，高缺失遮蔽区域可用观测的 45%，单站故障把目标站最近一条可用值设为 999，"
        "漂移从观测窗首小时起，在目标站逐步叠加偏差，第 8 小时后达到 +60 并保持。"
        "目标站无可用观测时，单站故障和漂移无可注入值。"
        "三种校准对照的输入及真实标签逐窗配对，并核验基础预测、模型版本、路由和体检一致。", "",
        "## 混合工况 · 常规 LightGBM 与动态路由加反思", "",
        f"MAE 与 RMSE 汇总所有可配对的小时。24h 可评窗口需至少 {HISTORICAL_PM25_MIN_DAILY_HOURS} 个真实标签小时，"
        f"在同一批小时上算预测与实测均值。误报率是实测均值 ≤{THRESHOLD} 的窗口中预测均值 >{THRESHOLD} 的比例。"
        "该阈值用于 PM2.5 超标筛查。", "",
        *header,
        metrics_row("整体", mixed),
    ]
    for category, label in SCENARIOS.items():
        lines.append(metrics_row(label, [row for row in mixed if row["category"] == category]))
    routes = Counter(row["route"] for row in mixed)
    calibrations = sum(bool(row["reflection"].get("calibration_applied")) for row in mixed)
    lines.extend([
        "", "完整链路实际路由为 "
        + "、".join(f"`{route}` {count} 次" for route, count in sorted(routes.items()))
        + f"，其中实际应用漂移校准 {calibrations} 次。", "",
        "### 按城市", "", *header,
    ])
    for city in cities:
        lines.append(metrics_row(city, [row for row in mixed if row["city"] == city]))

    lines.extend([
        "", "## 校准消融 · 同路由基础预测、旧版与新版", "",
        "所有组使用相同的起报、输入和真实标签；历史验证门控与未来实测误差分别评价。", "",
        "| 工况 | 基础 MAE | 旧版 MAE | 门控校准 MAE |", "|---|---:|---:|---:|",
    ])
    groups = [("整体", mixed)] + [(label, [r for r in mixed if r["category"] == key])
                                  for key, label in SCENARIOS.items()]
    for label, group in groups:
        lines.append("| " + label + " | " + " | ".join(fmt(summarize(group, key)[0]) for key in ("raw", "legacy", "agent")) + " |")
    lines.extend(["", "### 实际应用校准的配对结果", "",
                  "按同一路由基础预测比较未来实测 MAE，仅在存在有效标签的已应用城次计算改善、退化和平局。", "",
                  "| 校准策略 | 应用城次 | 有标签城次 | 改善 | 退化 | 持平 |", "|---|---:|---:|---:|---:|---:|"])
    for key, label in (("legacy", "旧版"), ("agent", "门控")):
        outcome = calibration_outcomes(mixed, key)
        lines.append("| " + label + " | " + " | ".join(str(outcome[k]) for k in ("applied", "scored", "improved", "worsened", "tied")) + " |")
    lines.extend(["", "### 经验预测区间的实际覆盖与宽度", "",
                  "按相同有效实测小时汇总，目标覆盖水平为 90%；平移区间的实测覆盖须单独验证。", "",
                  "| 预测组 | 有效标签小时 | 实测覆盖率 | 平均区间宽度 |", "|---|---:|---:|---:|"])
    for key, label in (("baseline", "单一常规"), ("raw", "同路由基础"), ("legacy", "旧版校准"), ("agent", "门控校准")):
        count, coverage, width = interval_metrics(mixed, key)
        lines.append(f"| {label} | {count} | {fmt(100 * coverage)}% | {fmt(width)} |")
    lines.extend(["", "### 漂移工况按提前量分组", "",
                  "| 提前量 | 有效标签 | 基础 MAE | 旧版 MAE | 门控校准 MAE |", "|---|---:|---:|---:|---:|"])
    drift_rows = [r for r in mixed if r["category"] == "drift"]
    for start, end in ((0, 6), (6, 12), (12, 24)):
        values = [np.concatenate([r[key].lead_errors[start:end] for r in drift_rows]) for key in ("raw", "legacy", "agent")]
        count = int(np.isfinite(values[0]).sum())
        metrics = [fmt(float(np.mean(np.abs(x[np.isfinite(x)])))) if count else "—" for x in values]
        lines.append(f"| {start + 1}–{end}h | {count} | " + " | ".join(metrics) + " |")
    lines.extend([
        "", "## 随机缺失率衰减 · 常规模型与鲁棒模型", "",
        "复用同一批起报点与标签，每档从区域 48 小时有值的城市小时中无放回随机遮蔽。"
        "同一城次的遮蔽集合逐档嵌套，两模型共用同一份遮蔽输入。0% 保留原始缺失。"
        "鲁棒模型使用缺失增强训练，两套树模型均有邻城反距离平方加权（IDW）特征。"
        "这组固定模型对照衡量缺失增强对 MAE 的影响，误差增量以各自 0% 为基准。", "",
        "| 新增缺失率 | 真实标签小时 | 常规 MAE | 常规 MAE 增量 | 鲁棒 MAE | 鲁棒 MAE 增量 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    zero = [row for row in decay if row["rate"] == 0]
    base_zero, robust_zero = (summarize(zero, key)[0] for key in ("baseline", "robust"))
    for rate in RATES:
        group = [row for row in decay if row["rate"] == rate]
        standard, robust = (summarize(group, key) for key in ("baseline", "robust"))
        lines.append(f"| {rate}% | {standard[2]} | {fmt(standard[0])} | {standard[0] - base_zero:+.2f} | "
                     f"{fmt(robust[0])} | {robust[0] - robust_zero:+.2f} |")

    lines.extend([
        "", "## Bad Cases", "", *bad_cases(mixed),
        "", "## 复盘要点", "",
        "- **怎样隔离未来信息？** `backend/models/training.py::train` 按目标时刻切分，"
        "`eval/run_rolling_backtest.py::run_windows` 从原始数据读取起报后的标签，仅修改传入预测工具的历史覆盖值。",
        "- **路由和校准由谁决定？** `backend/agent/graph.py` 先体检选模型，再用 1h 与 24h 提前量残差"
        "核验持续偏差，历史残差检验改善后才应用校准。",
        "- **怎么解读 18 城结果？** 18 城均参加推理，只有有实测的城次进入误差分母。"
        "合成故障衡量固定注入条件下的表现，独立真实故障记录仍需另行验证。",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-mock", action="store_true", default=True, help="Use the local briefing text (default)")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ROLLING_BACKTEST_GUARDED_REPORT.md")
    args = parser.parse_args()
    started = perf_counter()
    with TemporaryDirectory(prefix="airops-rolling-", dir=ROOT / "artifacts") as temporary:
        directory = Path(temporary)
        train(DATA_PATH, directory, validation_start=VALIDATION_START, testing_start=TEST_START)
        tools = AirQualityTools(data_path=DATA_PATH, artifacts_dir=directory)
        agent = AirOpsAgent(offline_mock=args.offline_mock, tools=tools,
                            events=[], trace_db=directory / "rolling.sqlite", calibration_mode="guarded")
        legacy = AirOpsAgent(offline_mock=args.offline_mock, tools=tools,
                             events=[], trace_db=directory / "legacy.sqlite", calibration_mode="legacy")
        mixed, decay = run_windows(agent, legacy)
        write_report(args.output, mixed, decay, tools.store.cities)
    print(f"{args.output} ({perf_counter() - started:.1f} s)")


if __name__ == "__main__":
    main()
