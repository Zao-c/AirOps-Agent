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
