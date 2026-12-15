"""Paired task evaluation of the online evidence agent on public synthetic data."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "eval/agent_tasks.json"
CLAUSE = re.compile(r"\[(?:GB3095|HJ633|河南预案)-§[^\]]+\]")
POLICY = "search_emergency_plan"
TRANSPORT = "trace_upstream_transport"


def cited(result):
    return set(CLAUSE.findall(result["briefing"]))


def offered(result):
    return {item["clause"] for node in result["trace"] for call in node["tools"]
            if call["name"] == POLICY for item in call["result"]["matches"]}


def evidence_coverage(task, result, corpus):
    """Score delivered evidence identically for either arm, regardless of tool path."""
    refs = cited(result)
    supported = refs & offered(result) & corpus
    if result["status"] != "ok" or refs != supported:
        return False
    if not set(task["required_clauses"]) <= supported:
        return False
    if TRANSPORT not in task["required_tools"]:
        return True
    # The workbench displays either the supplemental or the reflection transport.
    transport = (result.get("agent_evidence") or {}).get("transport") or result["reflection"].get("transport")
    return transport is not None and any(
        call["name"] == TRANSPORT and call["result"] == transport
        and call["arguments"].get("city") == result["city"]
        and call["arguments"].get("as_of") == result["timestamp"]
        for node in result["trace"] for call in node["tools"]
    )


def score_task(task, baseline, result, corpus):
    """Task labels are authored from the request and policy corpus, not model outputs."""
    expected = set(task["required_tools"])
    gold = set(task["required_clauses"])
    status_ok = result["status"] == task["status"] == baseline["status"]
    refs = cited(result)
    supported = refs & offered(result) & corpus
    grounding_ok = refs == supported
    if task["status"] != "ok":
        guard_ok = ([node["node"] for node in result["trace"]] == ["intent"]
                    and not any(node["tools"] or node["tokens"] for node in result["trace"])
                    and "agent_evidence" not in result)
        return {"success": status_ok and guard_ok and grounding_ok, "status_ok": status_ok,
                "guard_ok": guard_ok, "grounding_ok": grounding_ok}
    # Evidence coverage is a paired outcome, separate from exact tool-set compliance.
    coverage = {"baseline_evidence_covered": evidence_coverage(task, baseline, corpus),
                "agent_evidence_covered": evidence_coverage(task, result, corpus)}
    # Each arm's report recall is independent of the other arm's status.
    baseline_gold = gold & cited(baseline) & offered(baseline) & corpus
    reported_gold = gold & supported
    if result["status"] != "ok":
        return {**coverage, "success": False, "status_ok": False, "grounding_ok": grounding_ok,
                "required_tools": sorted(expected), "required_clauses": sorted(gold),
                "citation_count": len(refs), "supported_citations": len(supported),
                "baseline_reported_gold": sorted(baseline_gold),
                "agent_reported_gold": sorted(reported_gold)}
    evidence = result.get("agent_evidence") or {}
    records = evidence.get("calls", [])
    accepted = [c for c in records if c["status"] in ("executed", "reused")]
    selected = {c["name"] for c in accepted}
    rejected = sum(c.get("count", 1) for c in records if c["status"] == "rejected")
    nodes = [node for node in result["trace"] if node["node"] == "agent_evidence"]
    executed = [call for node in nodes for call in node["tools"]]
    executed_names = Counter(c["name"] for c in executed)
    recorded_names = Counter(c["name"] for c in accepted if c["status"] == "executed")
    scope_ok = len(nodes) == 1 and executed_names == recorded_names
    health_calls = [call for node in result["trace"] for call in node["tools"]
                    if call["name"] == "inspect_data_health"]
    observations = health_calls[0]["arguments"].get("observations", []) if health_calls else []
    for call in executed:
        args = call["arguments"]
        if call["name"] == POLICY:
            scope_ok &= (set(args) == {"query"} and isinstance(args["query"], str)
                         and 0 < len(args["query"].strip()) <= 300)
        elif call["name"] == TRANSPORT:
            scope_ok &= (set(args) <= {"city", "as_of", "observations"}
                         and args.get("city") == result["city"]
                         and args.get("as_of") == result["timestamp"]
                         and args.get("observations", []) == observations)
        else:
            scope_ok = False
    reused = [c for c in accepted if c["status"] == "reused"]
    if reused:
        scope_ok &= (all(c["name"] == TRANSPORT for c in reused)
                     and evidence.get("transport") is not None
                     and evidence.get("transport") == result["reflection"].get("transport"))
    retrieved = {m["clause"] for c in executed if c["name"] == POLICY
                 for m in c["result"]["matches"]}
    # A citation in the deterministic report alone does not demonstrate agent retrieval.
    agent_gold = gold & retrieved
    invariant = baseline["status"] == "ok" and all(result.get(k) == baseline.get(k) for k in
                    ("city", "timestamp", "hours", "route", "forecast_model", "prediction", "corrected", "health", "reflection"))
    transport_calls = [c["result"] for c in executed if c["name"] == TRANSPORT]
    transport_ok = (TRANSPORT not in expected or
                    (evidence.get("transport") is not None and
                     (evidence["transport"] in transport_calls or
                      (bool(reused) and evidence["transport"] == result["reflection"].get("transport")))))
    # Budget exhaustion is distinguishable from the model choosing to finish.
    completed = evidence.get("status") == "completed"
    success = bool(status_ok and completed and selected == expected and not rejected and scope_ok and invariant
                   and transport_ok and grounding_ok and gold <= agent_gold and gold <= reported_gold)
    return {**coverage, "success": success, "status_ok": status_ok, "runtime_status": evidence.get("status"),
            "required_tools": sorted(expected), "selected_tools": sorted(selected),
            "tool_true_positive": len(selected & expected), "tool_selected": len(selected),
            "tool_required": len(expected), "rejected_requests": rejected,
            "scope_ok": bool(scope_ok), "prediction_invariant": invariant, "grounding_ok": grounding_ok,
            "citation_count": len(refs), "supported_citations": len(supported),
            "required_clauses": sorted(gold), "agent_retrieved_gold": sorted(agent_gold),
            "agent_reported_gold": sorted(reported_gold), "baseline_reported_gold": sorted(baseline_gold),
            "transport_ok": transport_ok, "model_turns": evidence.get("turns", 0)}


def ratio(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def summarize(rows):
    scores = [row["score"] for row in rows]
    eligible = [row["score"] for row in rows if row["expected_status"] == "ok"]
    policy_tasks = [s for s in eligible if s.get("required_clauses")]
    evidence_tasks = [s for s in eligible if s.get("required_tools")]
    pairs = Counter(
        (s["baseline_evidence_covered"], s["agent_evidence_covered"]) for s in evidence_tasks
    )
    eligible_rows = [row for row in rows if row["expected_status"] == "ok"]
    return {
        "task_success": ratio(sum(s["success"] for s in scores), len(scores)),
        "in_scope_protocol_success": ratio(sum(s["success"] for s in eligible), len(eligible)),
        "baseline_evidence_coverage": ratio(pairs[True, True] + pairs[True, False], len(evidence_tasks)),
        "agent_evidence_coverage": ratio(pairs[True, True] + pairs[False, True], len(evidence_tasks)),
        "paired_evidence_outcomes": {
            "both_covered": pairs[True, True], "agent_only": pairs[False, True],
            "baseline_only": pairs[True, False], "neither_covered": pairs[False, False],
        },
        "guard_success": ratio(sum(s.get("guard_ok", False) and s["success"] for s in scores),
                               len(scores) - len(eligible)),
        "tool_selection_precision": ratio(sum(s.get("tool_true_positive", 0) for s in eligible),
                                          sum(s.get("tool_selected", 0) for s in eligible)),
        "tool_selection_recall": ratio(sum(s.get("tool_true_positive", 0) for s in eligible),
                                       sum(s.get("tool_required", len(s.get("required_tools", []))) for s in eligible)),
        "scope_integrity": ratio(sum(s.get("scope_ok", False) for s in eligible), len(eligible)),
        "prediction_invariance": ratio(sum(s.get("prediction_invariant", False) for s in eligible), len(eligible)),
        "citation_support": ratio(sum(s.get("supported_citations", 0) for s in eligible),
                                  sum(s.get("citation_count", 0) for s in eligible)),
        "agent_gold_recall": ratio(sum(len(s.get("agent_retrieved_gold", [])) for s in policy_tasks),
                                   sum(len(s["required_clauses"]) for s in policy_tasks)),
        "agent_report_gold_recall": ratio(sum(len(s.get("agent_reported_gold", [])) for s in policy_tasks),
                                          sum(len(s["required_clauses"]) for s in policy_tasks)),
        "baseline_report_gold_recall": ratio(sum(len(s.get("baseline_reported_gold", [])) for s in policy_tasks),
                                             sum(len(s["required_clauses"]) for s in policy_tasks)),
        "runtime_status_counts": dict(Counter(s.get("runtime_status") or "missing" for s in eligible)),
        "rejected_requests": sum(s.get("rejected_requests", 0) for s in eligible),
        "mean_agent_ms": mean(r["agent_ms"] for r in rows),
        "mean_baseline_ms": mean(r["baseline_ms"] for r in rows),
        "mean_agent_tokens": mean(r["agent_tokens"] for r in rows),
        "in_scope_mean_agent_ms": mean(r["agent_ms"] for r in eligible_rows) if eligible_rows else None,
        "in_scope_mean_baseline_ms": mean(r["baseline_ms"] for r in eligible_rows) if eligible_rows else None,
        "in_scope_mean_agent_tokens": mean(r["agent_tokens"] for r in eligible_rows) if eligible_rows else None,
    }


def evaluate(tasks, baseline, agent, corpus):
    rows = []
    for index, task in enumerate(tasks):
        # Alternate first arm to reduce systematic warm-cache/order bias.
        order = ("baseline", "agent") if index % 2 == 0 else ("agent", "baseline")
        results, elapsed = {}, {}
        for arm in order:
            runner = baseline if arm == "baseline" else agent
            start = perf_counter()
            results[arm] = runner.run(task["query"], **task["request"])
            elapsed[arm] = (perf_counter() - start) * 1000
        before, after = results["baseline"], results["agent"]
        baseline_ms, agent_ms = elapsed["baseline"], elapsed["agent"]
        rows.append({"id": task["id"], "expected_status": task["status"], "execution_order": list(order),
                     "score": score_task(task, before, after, corpus),
                     "baseline_ms": round(baseline_ms, 3), "agent_ms": round(agent_ms, 3),
                     "agent_tokens": after["tokens"], "baseline": before, "agent": after})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", required=True,
                        help="Explicitly permit calls to the configured model provider.")
    parser.add_argument("--output", type=Path, help="JSON result path (default: timestamped local artifact).")
    args = parser.parse_args()
    from backend.agent.graph import AirOpsAgent
    from backend.demo import build_demo
    from backend.tools.policy import policy_sections

    task_bytes = TASKS.read_bytes()
    tasks = json.loads(task_bytes)
    corpus_manifest = {entry["clause"]: entry["content_sha256"]
                       for entry in policy_sections(ROOT / "data/policies")}
    corpus = set(corpus_manifest)
    if not all(set(task["required_clauses"]) <= corpus for task in tasks):
        raise ValueError("Task labels refer to unknown clauses")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tools = build_demo(folder / "demo")
        baseline = AirOpsAgent(offline_mock=True, tools=tools, events=[], trace_db=folder / "baseline.sqlite",
                               calibration_mode="guarded", event_correction="candidate_only")
        agent = AirOpsAgent(offline_mock=False, tools=tools, events=[], trace_db=folder / "agent.sqlite",
                            calibration_mode="guarded", event_correction="candidate_only")
        # Warm up model loading so initialization is outside the paired timing.
        tools.check_ready()
        model_versions = tools.describe_models()
        rows = evaluate(tasks, baseline, agent, corpus)
    now = datetime.now(timezone.utc)
    report = {"created_at": now.isoformat(), "data_mode": "synthetic", "model": agent.text.model,
              "task_set_sha256": hashlib.sha256(task_bytes).hexdigest(), "tasks": tasks,
              "corpus_sha256": hashlib.sha256(json.dumps(corpus_manifest, sort_keys=True,
                  ensure_ascii=False).encode("utf-8")).hexdigest(),
              "model_versions": model_versions, "calibration_mode": "guarded", "event_correction": "candidate_only",
              "summary": summarize(rows), "rows": rows,
              "limitations": "Developer-authored pilot tasks; single run, no independent human adjudication. "
                             "Measures tool choice and clause-ID retrieval/support, not scientific forecasting accuracy "
                             "or semantic legal correctness. Evidence coverage counts trace-supported requested clauses "
                             "and transport responses (including an empty upstream result); it does not certify factual "
                             "or causal correctness. Exact tool-set success is a separate protocol metric. "
                             "Provider retries may add wall-clock time."}
    output = args.output or ROOT / "artifacts/agent_eval" / (now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    main()
