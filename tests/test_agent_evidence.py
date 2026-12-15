"""Verify the actual SDK wire protocol, tool boundaries and evidence flow."""
import json

import httpx
import pytest
from openai import OpenAI, APIConnectionError

from backend.agent.evidence import collect_evidence
from backend.agent.llm import TextGenerator


def state():
    return {"request": {"query": "预测郑州并研判工业源措施"},
            "observations": [{"city": "郑州", "timestamp": "2024-12-16T08:00:00", "pm25": 120}],
            "response": {"city": "郑州", "timestamp": "2024-12-16T08:00:00", "hours": 24,
                         "route": "standard", "corrected": None, "prediction": {"values": [80] * 24},
                         "reflection": {"classification": "none"}}}


def call(name, args, id="call1"):
    return {"id": id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def policy_result():
    return {"matches": [{"clause": "[test-1]", "title": "工业源", "excerpt": "措施",
                         "source": "https://example.test/policy", "text": "措施"}], "basis": "历史法规"}


def test_sdk_roundtrip_uses_real_tool_messages_and_model_selected_query():
    requests, executed = [], []

    def respond(req):
        body = json.loads(req.content)
        requests.append(body)
        if len(requests) == 1:
            assert body["tool_choice"] == "auto"
            assert {x["function"]["name"] for x in body["tools"]} == {
                "search_emergency_plan", "trace_upstream_transport"}
            message = {"role": "assistant", "content": None, "tool_calls": [
                call("search_emergency_plan", {"query": "工业源差异化管控"})]}
            finish = "tool_calls"
        else:
            assert body["messages"][-2]["tool_calls"][0]["id"] == "call1"
            assert body["messages"][-1]["role"] == "tool"
            assert body["messages"][-1]["tool_call_id"] == "call1"
            assert json.loads(body["messages"][-1]["content"])["matches"][0]["clause"] == "[test-1]"
            message, finish = {"role": "assistant", "content": "任意自由文本"}, "stop"
        return httpx.Response(200, json={"id": "completion", "object": "chat.completion",
            "created": 1, "model": "test", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    def invoke(name, **args):
        executed.append((name, args))
        return policy_result()

    generator = TextGenerator(offline_mock=True)
    with OpenAI(api_key="test", base_url="https://example.test/v1", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        generator.client = client
        update, detail = collect_evidence(state(), invoke, model=generator.tool_turn)
    assert executed == [("search_emergency_plan", {"query": "工业源差异化管控"})]
    assert detail["tokens"] == 30 and detail["model_turns"] == 2
    evidence = update["response"]["agent_evidence"]
    assert evidence["status"] == "completed" and evidence["matches"] == policy_result()["matches"]
    assert "任意自由文本" not in json.dumps(update, ensure_ascii=False)


def test_scope_and_numeric_overrides_are_rejected_before_execution():
    requests = [
        call("trace_upstream_transport", {"city": "北京"}, "a"),
        call("search_emergency_plan", {"query": "预警", "daily_aqi": [500]}, "b"),
        call("predict_standard_model", {}, "c"),
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("unsafe call was executed")

    update, detail = collect_evidence(state(), forbidden,
        model=lambda messages, tools: {"tool_calls": requests, "tokens": 3})
    assert [x["reason"] for x in detail["calls"]] == ["invalid_arguments", "invalid_arguments", "unknown_tool"]
    assert update["response"]["agent_evidence"]["matches"] == []
    assert detail["status"] == "call_budget"


def test_scope_is_injected_and_duplicate_calls_are_blocked():
    executed = []

    def invoke(name, **args):
        executed.append((name, args))
        return {"upstream": [], "basis": "test"}

    rounds = iter([{"tool_calls": [call("trace_upstream_transport", {}, "a")], "tokens": 2},
                   {"tool_calls": [call("trace_upstream_transport", {}, "b")], "tokens": 3},
                   {"tool_calls": [], "tokens": 4}])
    original = state()
    update, detail = collect_evidence(original, invoke, model=lambda messages, tools: next(rounds))
    assert executed == [("trace_upstream_transport", {"city": "郑州", "as_of": "2024-12-16T08:00:00",
                                                     "observations": original["observations"]})]
    assert detail["calls"][1]["reason"] == "duplicate_call"
    assert detail["tokens"] == 9
    assert update["response"]["prediction"] == original["response"]["prediction"]


def test_batch_budget_and_provider_error_preserve_base_response():
    original = state()

    def forbidden(*args, **kwargs):
        raise AssertionError("tool executed despite budget")

    update, detail = collect_evidence(original, forbidden, model=lambda messages, tools: {
        "tool_calls": [call("trace_upstream_transport", {}, str(i)) for i in range(4)], "tokens": 5})
    assert detail["status"] == "call_budget" and detail["requested_calls"] == 0

    def fail(messages, tools):
        raise APIConnectionError(request=httpx.Request("POST", "https://example.test/v1"))

    update, detail = collect_evidence(original, forbidden, model=fail)
    assert detail["status"] == "provider_error"
    assert update["response"]["prediction"] == original["response"]["prediction"]


def test_tool_output_can_inform_second_distinct_call():
    seen = []

    def invoke(name, **args):
        seen.append(name)
        return policy_result() if name == "search_emergency_plan" else {"upstream": [], "basis": "test"}

    def model(messages, tools):
        if len(messages) == 2:
            return {"tool_calls": [call("search_emergency_plan", {"query": "工业源"}, "a")], "tokens": 1}
        if messages[-1]["tool_call_id"] == "a":
            assert json.loads(messages[-1]["content"])["matches"][0]["clause"] == "[test-1]"
            return {"tool_calls": [call("trace_upstream_transport", {}, "b")], "tokens": 2}
        return {"tool_calls": [], "tokens": 3}

    update, detail = collect_evidence(state(), invoke, model=model)
    assert seen == ["search_emergency_plan", "trace_upstream_transport"]
    assert detail["status"] == "completed" and detail["model_turns"] == 3
    assert update["response"]["agent_evidence"]["transport"]["basis"] == "test"

def test_reused_transport_is_not_executed_again():
    original = state()
    original["response"]["reflection"]["transport"] = {"upstream": [], "basis": "existing evidence"}
    rounds = iter([{"tool_calls": [call("trace_upstream_transport", {})], "tokens": 2},
                   {"tool_calls": [], "tokens": 1}])

    def forbidden(*args, **kwargs):
        raise AssertionError("already collected evidence was requested again")

    update, detail = collect_evidence(original, forbidden, model=lambda messages, tools: next(rounds))
    assert detail["calls"][0]["status"] == "reused"
    assert update["response"]["agent_evidence"]["transport"] == original["response"]["reflection"]["transport"]


@pytest.mark.parametrize("finish,has_calls,status", [
    ("length", False, "provider_incomplete"),
    ("length", True, "provider_incomplete"),
    ("content_filter", False, "provider_incomplete"),
    ("stop", True, "provider_error"),
    ("tool_calls", False, "provider_error"),
])
def test_sdk_incomplete_or_inconsistent_finish_cannot_execute_or_complete(finish, has_calls, status):
    def respond(req):
        message = {"role": "assistant", "content": None}
        if has_calls:
            message["tool_calls"] = [call("search_emergency_plan", {"query": "预警"})]
        return httpx.Response(200, json={"id": "completion", "object": "chat.completion",
            "created": 1, "model": "test", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    def forbidden(*args, **kwargs):
        pytest.fail("incomplete provider response executed a tool")

    generator = TextGenerator(offline_mock=True)
    with OpenAI(api_key="test", base_url="https://example.test/v1", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        generator.client = client
        original = state()
        update, detail = collect_evidence(original, forbidden, model=generator.tool_turn)
    assert detail["status"] == status
    assert detail["finish_reason"] == finish
    assert detail["tokens"] == 15
    assert update["response"]["prediction"] == original["response"]["prediction"]
    assert update["response"]["agent_evidence"]["matches"] == []


def test_duplicate_json_keys_and_invalid_usage_are_rejected():
    proposal = call("search_emergency_plan", {"query": "预警"})
    proposal["function"]["arguments"] = '{"query":"沙尘","query":"预警"}'
    rounds = iter([{"tool_calls": [proposal], "tokens": 5}, {"tool_calls": [], "tokens": -1}])

    def forbidden(*args, **kwargs):
        pytest.fail("ambiguous JSON executed")

    _, detail = collect_evidence(state(), forbidden, model=lambda messages, tools: next(rounds))
    assert detail["calls"][0]["reason"] == "invalid_arguments"
    assert detail["status"] == "provider_error"
    assert detail["tokens"] == 5
