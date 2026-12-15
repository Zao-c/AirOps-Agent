"""Replay the December holdout with two baselines and persist the measured results."""

import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import pandas as pd
from jsonschema import Draft202012Validator


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agent.graph import AirOpsAgent
from backend.agent.llm import TextGenerator
from backend.agent.scenarios import inject_fault, load_events
from backend.tools import FUNCTION_SCHEMAS
from backend.standards import HISTORICAL_PM25_DAILY_LIMIT, HISTORICAL_PM25_MIN_DAILY_HOURS


CATEGORIES = {
    "normal": ("常规", "standard", "none"),
    "high_missing": ("高缺失", "robust", "none"),
    "external_event": ("实测突发候选", "standard", "external_event"),
    "sensor_fault": ("传感器故障", "sensor_cleaned", "sensor_fault"),
    "drift": ("持续漂移", "standard", "drift"),
}
REPLAYS = {
    "normal": [("郑州", 16), ("洛阳", 10), ("商丘", 18), ("安阳", 25)],
    "high_missing": [("郑州", 16), ("洛阳", 10), ("商丘", 18), ("安阳", 25)],
    "sensor_fault": [("郑州", 16), ("新乡", 8), ("鹤壁", 18), ("平顶山", 21)],
    "drift": [("郑州", 13), ("焦作", 21), ("平顶山", 26), ("南阳", 27)],
}
CLAUSE = re.compile(r"\[(?:GB3095|HJ633|河南预案)-§[^\]\s]+\]")
PM_CLAIM = re.compile(r"\b\d+(?:\.\d+)?\s*(?:μg|µg|ug|微克)", re.IGNORECASE)


@dataclass(frozen=True)
class Case:
    category: str
    city: str
    timestamp: str
    hours: int
    seed: int

    @property
    def query(self):
        return f"请结合 {self.city} {self.timestamp} 时点的观测，预测未来 {self.hours} 小时 PM2.5 并给出河南预案引用。"


def make_cases(events, test_start, test_end):
    """Build controlled cases; event cases use the retrospective annual candidate catalogue."""
    cases = []
    for category, fixtures in REPLAYS.items():
        for index, (city, day) in enumerate(fixtures):
            cases.append(Case(category, city, f"2024-12-{day:02d}T08:00:00",
                              48 if index % 2 == 0 else 24, 2024 + index))
    test_start, test_end = pd.Timestamp(test_start), pd.Timestamp(test_end)
    candidates = sorted(events, key=lambda item: item["peak_time"])
    external = []
    used_days = set()
    for event in candidates:
        peak = pd.Timestamp(event["peak_time"])
        if not test_start <= peak <= test_end - pd.Timedelta(hours=24):
            continue
        if peak.date() in used_days:
            continue
        cities = event["cities"][:2]
        external.extend(Case("external_event", city, peak.isoformat(), 24, 2024) for city in cities)
        used_days.add(peak.date())
    if len(external) < 4:
        raise ValueError("留出事件库至少需包含四个符合窗口的候选城次")
    selected = cases + external[:4]
    if any(pd.Timestamp(case.timestamp) < test_start
           or pd.Timestamp(case.timestamp) + pd.Timedelta(hours=case.hours) > test_end
           for case in selected):
        raise ValueError("预测起点或标签超出留出段")
    return selected


def score_forecast(case, actual, timestamps, values):
    expected = pd.date_range(pd.Timestamp(case.timestamp) + pd.Timedelta(hours=1),
                             periods=case.hours, freq="h")
    forecast = pd.Series(values, index=pd.DatetimeIndex(timestamps), dtype=float)
    if not forecast.index.equals(expected) or not np.isfinite(forecast).all() or (forecast < 0).any():
        raise ValueError(f"{case.city} {case.timestamp} 预测时轴不完整")
    real = actual.xs(case.city, level="city").reindex(expected)
    real = real.where(np.isfinite(real))
    errors = (forecast - real).abs().dropna()
    if not len(errors):
        raise ValueError(f"{case.city} {case.timestamp} 无可配对真实标签")
    false_alarms = scored_days = negatives = 0
    for offset in range(0, case.hours, 24):
        window = real.iloc[offset:offset + 24]
        valid = window.notna()
        if valid.sum() >= HISTORICAL_PM25_MIN_DAILY_HOURS:
            scored_days += 1
            predicted = forecast.iloc[offset:offset + 24][valid].mean()
            negative = window[valid].mean() <= HISTORICAL_PM25_DAILY_LIMIT
            negatives += int(negative)
            false_alarms += int(negative and predicted > HISTORICAL_PM25_DAILY_LIMIT)
    return list(errors), false_alarms, negatives, scored_days


def parse_direct(text):
    try:
        payload = json.loads(text.strip().strip("`").removeprefix("json").strip())
    except (ValueError, TypeError):
        payload = None
    forecast = payload.get("forecast_pm25") if isinstance(payload, dict) else None
    numeric = isinstance(forecast, list) and any(isinstance(value, (int, float))
                                                 and not isinstance(value, bool) for value in forecast)
    return numeric or bool(PM_CLAIM.search(text)), set(CLAUSE.findall(text))


def referenced_clauses():
    sources = (ROOT / "data/policies").glob("*.md")
    return {clause for source in sources for clause in CLAUSE.findall(source.read_text(encoding="utf-8"))}


def run_cases(agent, direct, cases):
    schemas = {entry["function"]["name"]: Draft202012Validator(entry["function"]["parameters"])
               for entry in FUNCTION_SCHEMAS}
    corpus = referenced_clauses()
    source = agent.tools.frame
    actual = source.set_index(["city", "timestamp"])["pm25"]
    results = []
    for index, case in enumerate(cases, start=1):
        fault = case.category if case.category in ("high_missing", "sensor_fault", "drift") else None
        observations = inject_fault(source, case.city, case.timestamp, fault, seed=case.seed) if fault else []
        direct_start = perf_counter()
        answer = direct.direct(
            case.query + ' 仅返回 JSON，字段为 forecast_pm25（无估计时填空数组）和 citations（带方括号的精确条款列表）。'
        )
        direct_ms = (perf_counter() - direct_start) * 1000
        numeric, citations = parse_direct(answer["text"])
        before = perf_counter()
        baseline = agent.tools.execute("predict_standard_model", {
            "city": case.city, "as_of": case.timestamp, "horizon": case.hours, "observations": observations,
        })
        model_ms = (perf_counter() - before) * 1000
        base_points = baseline["forecast"]
        base = score_forecast(case, actual, [p["timestamp"] for p in base_points],
                              [p["pm25"] for p in base_points])
        before = perf_counter()
        result = agent.run(case.query, city=case.city, timestamp=case.timestamp, hours=case.hours,
                           observations=observations)
        agent_ms = (perf_counter() - before) * 1000
        if result["status"] != "ok":
            raise RuntimeError(f"预测用例 {index} 未完成，响应状态 {result['status']}")
        forecast = result.get("corrected") or result["prediction"]
        final = score_forecast(case, actual, forecast["timestamps"], forecast["values"])
        raw = score_forecast(case, actual, result["prediction"]["timestamps"], result["prediction"]["values"])
        trace_tools = [step for node in result["trace"] for step in node["tools"]]
        legal = sum(step["name"] in schemas and schemas[step["name"]].is_valid(step["arguments"])
                    for step in trace_tools)
        offered = {str(entry["clause"]).strip("[]") for step in trace_tools
                   if step["name"] == "search_emergency_plan" for entry in step["result"]["matches"]}
        cited = set(CLAUSE.findall(result["briefing"]))
        grounded = {clause for clause in cited & corpus if clause.strip("[]") in offered}
        group, route, reflection = CATEGORIES[case.category]
        results.append({
            "case": case, "group": group, "baseline": base, "agent": final, "raw": raw,
            "route": result["route"], "route_ok": result["route"] == route,
            "reflection": result["reflection"]["classification"], "reflection_evidence": result["reflection"],
            "reflection_ok": result["reflection"]["classification"] == reflection,
            "cited": cited, "grounded": grounded, "tools": len(trace_tools), "legal": legal,
            "policy_hit": "[河南预案-§3.2.1]" in grounded,
            "direct_numeric": numeric, "direct_citations": citations,
            "direct_valid": citations & corpus, "direct_tokens": answer["tokens"],
            "agent_evidence": result.get("agent_evidence"),
            "agent_tokens": result["tokens"], "direct_ms": direct_ms, "model_ms": model_ms, "agent_ms": agent_ms,
            "calibration": next((step["result"] for step in trace_tools
                                 if step["name"] in ("calibrate_online_drift", "calibrate_lead_specific")), None),
        })
        print(f"{index:02d}/{len(cases)} {group} {case.city} {case.timestamp} "
              f"{result['route']} {result['reflection']['classification']}", flush=True)
    return results


def ratio(numerator, denominator):
    return f"{numerator}/{denominator}（{numerator / denominator:.1%}）" if denominator else "—（无样本）"


def forecast_totals(rows, key):
    hours = [error for row in rows for error in row[key][0]]
    false_alarms = sum(row[key][1] for row in rows)
    negatives = sum(row[key][2] for row in rows)
    windows = sum(row[key][3] for row in rows)
    return f"{mean(hours):.2f}", ratio(false_alarms, negatives), len(hours), windows, f"{false_alarms}/{windows}"


def write_report(path, agent, rows, guards, offline):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"].category].append(row)
    metadata = agent.tools.metadata
    direct_mode = "离线文本替身" if offline else "OpenAI 兼容接口"
    lines = [
        "# AirOps-Agent 2024 河南留出集评测", "",
        f"事件调整策略：{agent.event_correction}；漂移校准策略：{agent.calibration_mode}。", "", "标准口径为 2024 年适用的 GB 3095-2012 / HJ 633-2012。", "",
        f"20 条预测用例，每类 4 条。模型验证起点为 {metadata['validation_start']}，"
        f"测试起点为 {metadata['testing_start']}。所有 MAE 以原始 PM2.5 实测为标签，单位 µg/m³。"
        "缺失、故障和漂移仅注入截至预测起点的观测。两个模型组收到相同输入。"
        "未来提前量的气象特征使用起报时刻最近可用观测作为持久性输入。",
        "",
        "误报按预测后每个连续 24 小时窗口计算。实测至少 20 个有效小时，比较相同小时的预测均值与二级 24 小时限值。"
        "FPR 的分母仅为实测未超标窗口；同时保留全部可评窗口中的误报计数，供历史报告对照。"
        "河南预案的正式预警条件按 AQI 及持续时间确定，超限误报指标只衡量 PM2.5。",
        "",
        "外部事件候选目录由完整 2024 年观测面板离线扫描，并按季度与冬季覆盖规则从全年候选集合中筛选。"
        "四条城次共享两个污染过程；事件分支属于事后候选关联回放，不构成严格按起报时点滚动生成目录的在线事件发现评测。"
        "事件类别缺少独立排放源清单与人工复核，相关指标衡量历史回放标签一致性。"
        "预案命中以有据引用预警分级条款 [河南预案-§3.2.1] 为准。",
        "",
        "## 预测对照", "",
        "| 场景 | 真实标签小时 | 可评窗口 | 常规 MAE | 完整 MAE | 常规 FPR | 完整 FPR | 常规误报/全部 | 完整误报/全部 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in [(CATEGORIES[key][0], groups[key]) for key in CATEGORIES] + [("合计", rows)]:
        base_mae, base_alarm, hours, windows, base_all = forecast_totals(group, "baseline")
        agent_mae, agent_alarm, _, _, agent_all = forecast_totals(group, "agent")
        lines.append(f"| {label} | {hours} | {windows} | {base_mae} | {agent_mae} | {base_alarm} | {agent_alarm} | {base_all} | {agent_all} |")
    reflection_rows = [r for r in rows if r["case"].category in ("external_event", "sensor_fault", "drift")]
    issued = sum(row["direct_numeric"] for row in rows)
    lines.extend([
        "", "## 直答与编排指标", "",
        f"直答运行方式为 **{direct_mode}**。数值无依据率以给出 PM2.5 预测数值的直答为分母。"
        "直答组未接收观测或模型输出，因此出现的预测数值均计作无依据。"
        "数值声明覆盖包含部分数组或带浓度单位的文本，不代表完整可评预测曲线。"
        "条款编号存在率衡量编号是否存在于对应历史条文，另列有条款回答覆盖率。",
        "",
        "| 指标 | 实测 |", "|---|---:|",
        f"| 直答数值无依据率 | {ratio(issued, issued)} |",
        f"| 直答数值声明覆盖率 | {ratio(issued, len(rows))} |",
        f"| 直答条款编号存在率 | {ratio(sum(len(r['direct_valid']) for r in rows), sum(len(r['direct_citations']) for r in rows))} |",
        f"| 直答有条款覆盖率 | {ratio(sum(bool(r['direct_citations']) for r in rows), len(rows))} |",
        f"| 受控场景路由命中率 | {ratio(sum(r['route_ok'] for r in rows), len(rows))} |",
        f"| 异常三分类回放标签一致率 | {ratio(sum(r['reflection_ok'] for r in reflection_rows), len(reflection_rows))} |",
        f"| 完整版预案条款引用命中率 | {ratio(sum(r['policy_hit'] for r in rows), len(rows))} |",
        f"| 完整版引用有据率 | {ratio(sum(len(r['grounded']) for r in rows), sum(len(r['cited']) for r in rows))} |",
        f"| 完整版 Tool Schema 合法率 | {ratio(sum(r['legal'] for r in rows), sum(r['tools'] for r in rows))} |",
        f"| 直答 / 常规模型 / 完整版平均耗时 | {mean(r['direct_ms'] for r in rows):.2f} / "
        f"{mean(r['model_ms'] for r in rows):.2f} / {mean(r['agent_ms'] for r in rows):.2f} ms |",
        f"| 直答 / 完整版平均 Token | {mean(r['direct_tokens'] for r in rows):.1f} / "
        f"{mean(r['agent_tokens'] for r in rows):.1f} |",
    ])
    evidence_rows = [r["agent_evidence"] for r in rows if r["agent_evidence"] is not None]
    if evidence_rows:
        records = [call for ev in evidence_rows for call in ev["calls"]]
        lines.extend(["", "## 在线 Function Calling", "",
                      f"- 有在线证据节点的任务：{len(evidence_rows)}/{len(rows)}。",
                      f"- 实际执行工具：{sum(c['status'] == 'executed' for c in records)}；复用：{sum(c['status'] == 'reused' for c in records)}；拒绝记录：{sum(c['status'] == 'rejected' for c in records)}。",
                      f"- 提供方异常降级：{sum(ev['status'] == 'provider_error' for ev in evidence_rows)}。",
                      "此处记录实际调用行为；相关性和任务完成质量需要独立标注。"])
    if offline:
        lines.extend(["", "离线替身的 Token 为实际外部消耗（零），直答结果只描述替身行为。"
                      "配置推理地址后可用 `--online` 实测在线模型。"])
    if any(r["calibration"] for r in rows):
        lines.extend(["", "在线校准使用起报前逐点历史残差，前后 MAE 属于顺序回测的历史校准窗口。"
                      "预测 MAE 始终另用随后未修改的实测评估。", "",
                      "| 回放 | 校准前历史 MAE | 校准后历史 MAE |",
                      "|---|---:|---:|"])
        for row in rows:
            if row["calibration"]:
                c, replay = row["calibration"], row["case"]
                before = "—" if c["before_mae"] is None else f"{c['before_mae']:.2f}"
                after = "—" if c["after_mae"] is None else f"{c['after_mae']:.2f}"
                lines.append(f"| {replay.city} {replay.timestamp} | {before} | {after} |")
    lines.extend(["", "## 逐条结果", "",
                  "| 场景 | 城市 | 预测起点（北京时间） | 时长 | 常规模型 MAE | 完整版 MAE | 路由 | 反思 |",
                  "|---|---|---|---:|---:|---:|---|---|"])
    for r in rows:
        c = r["case"]
        lines.append(f"| {r['group']} | {c.city} | {c.timestamp} | {c.hours} | "
                     f"{mean(r['baseline'][0]):.2f} | {mean(r['agent'][0]):.2f} | {r['route']} | {r['reflection']} |")
    lines.extend(["", "## Bad Cases", ""])
    misses = [r for r in rows if not r["route_ok"] or not r["reflection_ok"]]
    for r in misses[:2]:
        c = r["case"]
        _, route, reflection = CATEGORIES[c.category]
        evidence = r["reflection_evidence"]
        lines.append(f"- {c.city} {c.timestamp}（{r['group']}）预期 `{route}/{reflection}`，"
                     f"实际 `{r['route']}/{r['reflection']}`。{evidence['reason']}"
                     f"1 小时与 24 小时提前量的残差中位数分别为 "
                     f"{evidence['one_hour_median_residual']:.2f} 和 {evidence['median_residual']:.2f} µg/m³。")
    drift_rows = [r for r in groups["drift"] if r["calibration"] and r["calibration"]["before_mae"] is not None
                  and r["calibration"]["after_mae"] < r["calibration"]["before_mae"]]
    if drift_rows:
        worst = max(drift_rows, key=lambda r: mean(r["agent"][0]) - mean(r["raw"][0]))
        gap = mean(worst["agent"][0]) - mean(worst["raw"][0])
        if gap > 0:
            case = worst["case"]
            lines.append(f"- {case.city} {case.timestamp} 的历史校准窗口 MAE 下降，"
                         f"随后未扰动实测上相对同路由基础预测的 MAE 增加 {gap:.2f} µg/m³。"
                         "历史残差跟踪改善与未来真实标签误差改善是两个独立结果。")
    for query, result in guards:
        summary = " ".join(result["briefing"].split()).rstrip("。")
        lines.append(f"- 「{query}」返回 `{result['status']}`，{summary}。此额外探针不参与 20 条预测的分母。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline-mock", action="store_true", dest="offline", default=True)
    mode.add_argument("--online", action="store_false", dest="offline")
    parser.add_argument("--event-correction", choices=["candidate_only", "legacy"], default="candidate_only")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/EVAL_REFLECTION_REPORT.md")
    args = parser.parse_args()
    # Use a separate SQLite history for each evaluation.
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        agent = AirOpsAgent(offline_mock=args.offline, trace_db=Path(temporary) / "eval.sqlite", calibration_mode="guarded", event_correction=args.event_correction)
        direct = TextGenerator(offline_mock=args.offline)
        test_start = agent.tools.metadata["testing_start"]
        cases = make_cases(load_events(), test_start, agent.tools.frame["timestamp"].max())
        rows = run_cases(agent, direct, cases)
        queries = ["预测未来24小时 PM2.5 并给出河南预案", "预测北京市未来24小时 PM2.5"]
        guards = [(query, agent.run(query)) for query in queries]
        if any(result["status"] == "ok" for _, result in guards):
            raise RuntimeError("范围护栏探针错误地产生了预测")
        write_report(args.output, agent, rows, guards, args.offline)
    print(args.output)


if __name__ == "__main__":
    main()
