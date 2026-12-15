"""Score known counterexamples, including a falsely grounded successful-looking run."""
from copy import deepcopy
import json

from eval.run_agent_eval import TASKS, score_task, summarize

POLICY = "search_emergency_plan"
GOLD = "[河南预案-§1.3]"
OTHER = "[河南预案-§3.2.1]"
CORPUS = {GOLD, OTHER}


def example():
    task = {"status": "ok", "required_tools": [POLICY], "required_clauses": [GOLD]}
    base = {"status": "ok", "city": "郑州", "timestamp": "2024-12-16T08:00:00", "hours": 24,
            "route": "standard", "prediction": {"values": [50] * 24}, "corrected": None,
            "health": {}, "reflection": {}, "briefing": OTHER,
            "trace": [{"node": "synthesize", "tools": [
                {"name": POLICY, "arguments": {"query": "预警"}, "result": {"matches": [{"clause": OTHER}]}}]}]}
    result = deepcopy(base)
    result["trace"].insert(0, {"node": "agent_evidence", "tools": [
        {"name": POLICY, "arguments": {"query": "沙尘"}, "result": {"matches": [{"clause": GOLD}]}}]})
    result["agent_evidence"] = {"status": "completed", "turns": 2,
                                "calls": [{"name": POLICY, "status": "executed"}]}
    result["briefing"] = OTHER + GOLD
    return task, base, result


def test_scoring_requires_real_retrieval_and_final_citation():
    task, base, result = example()
    score = score_task(task, base, result, CORPUS)
    assert score["success"] and score["agent_retrieved_gold"] == [GOLD]
    assert score["baseline_reported_gold"] == []
    # Grounded citations from the mandatory default search are insufficient for agent recall.
    result["trace"][0]["tools"][0]["result"]["matches"] = [{"clause": OTHER}]
    result["trace"][1]["tools"][0]["result"]["matches"].append({"clause": GOLD})
    score = score_task(task, base, result, CORPUS)
    assert score["grounding_ok"] and not score["success"]
    assert score["agent_retrieved_gold"] == []


def test_scoring_rejects_unsupported_citation_scope_change_and_provider_fallback():
    task, base, result = example()
    result["briefing"] += "[河南预案-§999]"
    assert not score_task(task, base, result, CORPUS)["grounding_ok"]
    task, base, result = example()
    result["trace"][0]["tools"][0]["arguments"]["daily_aqi"] = [500]
    assert not score_task(task, base, result, CORPUS)["scope_ok"]
    task, base, result = example()
    result["prediction"]["values"][0] = 500
    assert not score_task(task, base, result, CORPUS)["prediction_invariant"]
    task, base, result = example()
    result["agent_evidence"]["status"] = "provider_error"
    assert not score_task(task, base, result, CORPUS)["success"]


def test_guard_requires_no_model_or_tool_execution():
    task = {"status": "refused", "required_tools": [], "required_clauses": []}
    result = {"status": "refused", "briefing": "范围拒绝", "trace": [
        {"node": "intent", "tokens": 0, "tools": []}]}
    assert score_task(task, result, result, CORPUS)["success"]
    altered = deepcopy(result)
    altered["trace"][0]["tokens"] = 1
    assert not score_task(task, result, altered, CORPUS)["success"]


def test_failure_remains_in_recall_denominator():
    task, base, result = example()
    failed = {"status": "refused", "briefing": "拒绝", "trace": []}
    rows = [{"score": score_task(task, base, r, CORPUS), "expected_status": "ok",
             "agent_ms": 1, "baseline_ms": 1, "agent_tokens": 0} for r in (result, failed)]
    summary = summarize(rows)
    assert summary["task_success"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert summary["tool_selection_recall"]["rate"] == 0.5
    assert summary["agent_gold_recall"]["rate"] == 0.5


def test_task_labels_reference_actual_policy_corpus():
    from backend.tools.policy import policy_sections
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    corpus = {item["clause"] for item in policy_sections(TASKS.parents[1] / "data/policies")}
    assert len({t["id"] for t in tasks}) == len(tasks)
    for t in tasks:
        assert set(t["required_clauses"]) <= corpus
        assert set(t["required_tools"]) <= {POLICY, "trace_upstream_transport"}
        if t["required_clauses"]:
            assert POLICY in t["required_tools"]


def test_transport_requires_matching_executed_or_reused_evidence():
    task, base, result = example()
    task["required_tools"] = ["trace_upstream_transport"]
    task["required_clauses"] = []
    result["briefing"] = OTHER
    evidence = result["agent_evidence"]
    evidence["calls"] = [{"name": "trace_upstream_transport", "status": "executed"}]
    evidence["transport"] = {"upstream": [], "basis": "同期证据"}
    call = {"name": "trace_upstream_transport", "arguments": {"city": "郑州", "as_of": result["timestamp"]},
            "result": deepcopy(evidence["transport"])}
    result["trace"][0]["tools"] = [call]
    assert score_task(task, base, result, CORPUS)["success"]
    call["arguments"]["observations"] = [{"city": "郑州", "pm25": 9999}]
    assert not score_task(task, base, result, CORPUS)["scope_ok"]
    call["arguments"].pop("observations")
    evidence["transport"]["basis"] = "fabricated evidence"
    assert not score_task(task, base, result, CORPUS)["transport_ok"]


def test_report_recall_is_independent_when_other_arm_stops():
    task, base, result = example()
    base["trace"][0]["tools"][0]["result"]["matches"].append({"clause": GOLD})
    base["briefing"] += GOLD
    stopped = {"status": "refused", "briefing": "范围拒绝", "trace": []}
    score = score_task(task, base, stopped, CORPUS)
    assert not score["success"]
    assert score["baseline_reported_gold"] == [GOLD]
    assert score["agent_reported_gold"] == []
    score = score_task(task, stopped, result, CORPUS)
    assert not score["success"]
    assert score["agent_reported_gold"] == [GOLD]
    assert score["agent_retrieved_gold"] == [GOLD]
    assert not score["prediction_invariant"]


def test_all_pilot_tasks_run_against_real_synthetic_workflow(tmp_path):
    from backend.agent.graph import AirOpsAgent
    from backend.demo import build_demo
    from backend.tools.policy import policy_sections

    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    corpus = {entry["clause"] for entry in policy_sections(TASKS.parents[1] / "data/policies")}
    tools = build_demo(tmp_path / "pilot")
    baseline = AirOpsAgent(offline_mock=True, tools=tools, events=[], trace_db=tmp_path / "baseline.sqlite")
    # An explicit scripted tool-choice fixture, NOT an online model performance measurement.
    current = None
    invocations = []

    def scripted_model(messages, schemas):
        invocations.append(current["id"])
        if len(messages) != 2:
            return {"tool_calls": [], "tokens": 0, "finish_reason": "stop"}
        calls = []
        for name in current["required_tools"]:
            args = {"query": " ".join(current["required_clauses"])} if name == POLICY else {}
            calls.append({"id": "fixture-" + str(len(calls)), "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        return {"tool_calls": calls, "tokens": 0, "finish_reason": "tool_calls" if calls else "stop"}

    agent = AirOpsAgent(offline_mock=True, tools=tools, events=[], trace_db=tmp_path / "agent.sqlite",
                       evidence_model=scripted_model)
    for task in tasks:
        current = task
        before = baseline.run(task["query"], **task["request"])
        after = agent.run(task["query"], **task["request"])
        assert before["status"] == task["status"], task["id"]
        assert after["status"] == task["status"], task["id"]
        score = score_task(task, before, after, corpus)
        assert score["success"], (task["id"], score)
    assert set(invocations) == {task["id"] for task in tasks if task["status"] == "ok"}


def test_paired_evidence_coverage_separates_protocol_from_incremental_value():
    task, base, result = example()
    score = score_task(task, base, result, CORPUS)
    assert not score["baseline_evidence_covered"] and score["agent_evidence_covered"]
    # Both arms already deliver the requested clause: another retrieval is protocol
    # compliance rather than an incremental evidence benefit.
    base["trace"][0]["tools"][0]["result"]["matches"].append({"clause": GOLD})
    base["briefing"] += GOLD
    score_both = score_task(task, base, result, CORPUS)
    assert score_both["success"] and score_both["baseline_evidence_covered"] and score_both["agent_evidence_covered"]
    no_extra = deepcopy(base)
    no_extra["trace"].insert(0, {"node": "agent_evidence", "tools": []})
    no_extra["agent_evidence"] = {"status": "completed", "turns": 1, "calls": []}
    score_same = score_task(task, base, no_extra, CORPUS)
    assert not score_same["success"] and score_same["agent_evidence_covered"]
    rows = [{"score": s, "expected_status": "ok", "agent_ms": 2, "baseline_ms": 1, "agent_tokens": 10}
            for s in (score, score_both, score_same)]
    summary = summarize(rows)
    assert summary["paired_evidence_outcomes"] == {
        "both_covered": 2, "agent_only": 1, "baseline_only": 0, "neither_covered": 0}
    assert summary["baseline_evidence_coverage"]["rate"] == 2 / 3
    assert summary["agent_evidence_coverage"]["rate"] == 1
    assert summary["in_scope_protocol_success"]["rate"] == 2 / 3


def test_paired_timing_alternates_arm_order():
    from eval.run_agent_eval import evaluate

    task, base, result = example()
    task = {**task, "id": "first", "query": "测试", "request": {}}
    order = []

    class Runner:
        def __init__(self, name, output):
            self.name, self.output = name, {**output, "tokens": 0}
        def run(self, query, **request):
            order.append(self.name)
            return self.output

    rows = evaluate([task, {**task, "id": "second"}], Runner("baseline", base), Runner("agent", result), CORPUS)
    assert order == ["baseline", "agent", "agent", "baseline"]
    assert rows[1]["execution_order"] == ["agent", "baseline"]
    assert all(row["score"]["success"] for row in rows)
