"""Build the policy query and evidence-grounded report."""
import pandas as pd

from backend.standards import HISTORICAL_PM25_DAILY_LIMIT as THRESHOLD
from .state import IntroductionGenerator, NodeResult, State, ToolInvoker


def policy_line(item):
    # Include the maintained summary, including table rows and conditions. A short
    # excerpt alone may omit the rule that the user actually asked about.
    body = item.get("summary") or item.get("text") or item.get("excerpt", "")
    parts = [line.strip().removeprefix("- ") for line in body.splitlines()
             if line.strip() and set(line.strip()) - set("|:- ")]
    return f"- {item['title']}。{'；'.join(parts)} {item['clause']}"


def synthesize(state: State, invoke: ToolInvoker, *, introduction: IntroductionGenerator) -> NodeResult:
    response = state["response"]
    values = (response["corrected"] or response["prediction"])["values"]
    quarantined = set(response["health"]["faulty_timestamps"])
    history = [
        None if timestamp in quarantined else value
        for timestamp, value in zip(response["history"]["timestamps"][-23:], response["history"]["values"][-23:])
    ]
    daily = pd.Series([*history, *values], dtype=float).rolling(window=24, min_periods=24).mean().tail(len(values))
    valid_daily = daily.dropna()
    daily_peak = float(valid_daily.max()) if len(valid_daily) else None
    consecutive = maximum = 0
    for value in daily:
        consecutive = consecutive + 1 if value > THRESHOLD else 0
        maximum = max(maximum, consecutive)
    daily_pm25 = [
        round(sum(values[start:start + 24]) / 24, 2)
        for start in range(0, len(values), 24)
    ]
    args = {
        "query": state["request"]["query"],
        **({"peak": round(daily_peak, 2)} if daily_peak is not None else {}),
        "duration_hours": maximum,
        "daily_pm25": daily_pm25,
    }
    policies = invoke("search_emergency_plan", **args)
    classification = response["reflection"]["classification"]
    intro, tokens, mode = introduction(classification)
    lines = [
        f"## {response['city']}未来 {response['hours']} 小时 PM2.5 研判",
        intro, "",
        f"- 回放起报时刻为 {response['timestamp'].replace('T', ' ')}（北京时间）。",
        f"- 模型预测小时峰值为 **{max(values):.1f} µg/m³**。"
        + (f"预测窗口内滚动 24 小时均值峰值为 **{daily_peak:.1f} µg/m³**。"
           if daily_peak is not None else "可用观测不足以计算滚动 24 小时均值。"),
        f"- 近窗观测缺失率为 **{response['health']['missing_rate']:.1%}**。"
        f"{response['reflection']['reason']}",
    ]
    if not response["reflection"]["recent_residual_count"]:
        lines.append("- 起报前六小时缺少可用于计算残差的有效本站观测，无法依据近期残差归因。")
    if response["reflection"].get("calibration"):
        calibration = response["reflection"]["calibration"]
        before = calibration.get("before_mae")
        after = calibration.get("after_mae")
        if before is not None and after is not None:
            action = "已采用校准曲线。" if response["reflection"]["calibration_applied"] else "沿用基线预测。"
            label = "分提前量历史验证" if calibration.get("method") == "lead_specific_v1" else "近期提前 1 小时逐点回测"
            lines.append(f"- {label} MAE 从 {before:.2f} 变为 {after:.2f} µg/m³。{action}")
        evidence = calibration.get("evidence", {})
        if evidence.get("status") == "observation_shift_suspected":
            lines.append("- 目标城市与邻城浓度差异常变化，提示可能存在观测偏移；保留基础预测并建议核查设备与局地污染。")
        elif calibration.get("method") == "lead_specific_v1" and not calibration["applied"]:
            lines.append("- 本次保留基础预测，待积累更多可验证的校准证据。")
    review = response["reflection"].get("review", {})
    if review.get("reason") == "retrospective_event_candidate":
        lines.append("- 事件目录为事后候选资料，本次保留基线预测；结合独立事件记录和观测证据进一步复核。")
    elif review.get("decision") == "apply_legacy_event_adjustment":
        lines.append("- 当前为显式旧版事件调整实验，曲线修正属于经验情景。")
    elif review.get("decision") == "apply_guarded_calibration":
        lines.append(f"- 校准复核通过 {len(review['accepted_leads'])} 个提前量，其他提前量沿用基线。")
    elif response["reflection"].get("calibration", {}).get("applied") is True and not response["reflection"]["calibration_applied"]:
        lines.append("- 校准候选未通过最终曲线与证据一致性检查，保留基线预测。")
    lines.extend(["", "### 预案与法规依据", policies["basis"]])
    if not policies["covered"]:
        lines.append("预案库未覆盖本次检索。")
    elif policies["warning_level"] is None:
        lines.append("当前仅提供 PM2.5 筛查，正式预警需全污染物 AQI。")
    for item in policies["matches"]:
        lines.append(policy_line(item))
    evidence = response.get("agent_evidence")
    if evidence:
        seen = {item["clause"] for item in policies["matches"]}
        supplemental = [item for item in evidence["matches"] if item["clause"] not in seen][:3]
        if supplemental:
            lines.extend(["", "### Agent 补充法规证据"])
            for item in supplemental:
                lines.append(policy_line(item))
            policies = {**policies, "supplemental_matches": supplemental}
        transport = evidence["transport"]
        if transport and transport["upstream"]:
            lines.extend(["", "### Agent 补充上游输送线索", transport["basis"]])
            for peer in transport["upstream"][:3]:
                lines.append(f"- {peer['city']}：距离 {peer['distance_km']} km，同期浓度 {peer['pm25']} µg/m³。")
        if evidence["status"] != "completed":
            lines.append(f"- 在线补充证据状态：{evidence['status']}。当前报告采用已获得的证据与基础模型结果。")
    return {"response": {**response, "policies": policies, "briefing": "\n".join(lines)}}, {
        "warning_level": policies["warning_level"], "covered": policies["covered"],
        "retrieval": policies.get("retrieval"), "llm_mode": mode, "tokens": tokens,
    }
