"""Exercise real FAISS/BM25 retrieval and evidence contracts without trained models."""
import hashlib
import json
from pathlib import Path

import pytest

from backend.agent.briefing import policy_line
from backend.tools.policy import METHODS, PolicyIndex
from eval.run_rag_eval import TASKS, evaluate, score_ranking

POLICIES = Path(__file__).resolve().parents[1] / "data/policies"


@pytest.fixture(scope="module")
def index():
    return PolicyIndex(POLICIES)


def test_source_manifest_and_exact_reference(index):
    clause = "[GB3095-§6.4]"
    result = index.rank(clause)
    assert [m["clause"] for m in result] == [clause]
    entry = result[0]
    assert entry["match_type"] == "exact_reference"
    assert "20 个有效小时" in entry["summary"]
    assert entry["source"].startswith("https://www.mee.gov.cn/")
    text = (POLICIES / entry["source_file"]).read_text(encoding="utf-8")
    assert clause in text.splitlines()[entry["source_line"] - 1]
    assert entry["content_sha256"] == hashlib.sha256(entry["text"].encode("utf-8")).hexdigest()
    assert index.rank("[GB3095-§999]") == []


def test_required_evidence_and_topical_capacity_are_independent(index):
    query = "沙尘引起的重污染是否纳入应急预案"
    pure = index.rank(query, limit=len(index.documents))
    result = index.search(query, daily_aqi=[310, 230, 230], daily_pm25=[100, 100, 100])
    assert result["warning_level"] == "红色"
    anchors = result["retrieval"]["required_clauses"]
    required = [m for m in result["matches"] if m["match_type"] == "required"]
    topical = [m for m in result["matches"] if m["match_type"] != "required"]
    assert [m["clause"] for m in required] == anchors
    assert result["retrieval"]["missing_required_clauses"] == []
    assert len(anchors) > 5
    assert topical and topical == [m for m in pure if m["clause"] not in anchors][:3]
    assert len({m["clause"] for m in result["matches"]}) == len(result["matches"])


def test_missing_required_policy_withholds_warning(tmp_path):
    (tmp_path / "partial.md").write_text(
        "## [河南预案-§3.2.1] 预警\n历史预警条件。来源：[示例](https://example.test/policy)。",
        encoding="utf-8")
    index = PolicyIndex(tmp_path)
    result = index.search("预警", daily_aqi=[250, 250])
    assert result["covered"]
    assert result["warning_level"] is None
    assert "[河南预案-§4.1.2]" in result["retrieval"]["missing_required_clauses"]


@pytest.mark.parametrize("bad", ["duplicate", "missing_source"])
def test_invalid_corpus_provenance_is_rejected(tmp_path, bad):
    body = "## [河南预案-§1.3] 沙尘\n沙尘条款。来源：[示例](https://example.test/policy)。\n"
    (tmp_path / "a.md").write_text(body if bad == "duplicate" else body.split("来源")[0], encoding="utf-8")
    if bad == "duplicate":
        (tmp_path / "b.md").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError):
        PolicyIndex(tmp_path)


def test_full_summary_preserves_rule_beyond_excerpt(index):
    entry = index.rank("[河南预案-§3.2.1]")[0]
    line = policy_line(entry)
    assert "黄色" in line and "橙色" in line and "红色" in line
    assert "72 小时" in line
    assert entry["clause"] in line
    assert entry["source"] not in line


def test_hybrid_fusion_matches_independent_channel_ranks(index):
    query = "PM2.5 日均数据有效性 小时"
    channels = [index.rank(query, method=method, limit=len(index.documents)) for method in ("faiss", "bm25")]
    expected = {}
    for ranked in channels:
        for rank, entry in enumerate(ranked, 1):
            expected[entry["clause"]] = expected.get(entry["clause"], 0) + 1 / (15 + rank)
    hybrid = index.rank(query, limit=len(index.documents))
    assert {m["clause"] for m in hybrid} == set(expected)
    assert all(m["score"] == pytest.approx(expected[m["clause"]], abs=1e-6) for m in hybrid)
    assert [m["score"] for m in hybrid] == sorted((m["score"] for m in hybrid), reverse=True)
    assert index.rank("ＰＭ２．５ 日均数据有效性 小时", limit=len(index.documents)) == hybrid


def test_retrieval_scoring_known_counterexample():
    score = score_ranking(["unrelated", "a", "a", "b"], ["a", "b"])
    assert score["recall@1"] == 0
    assert score["recall@3"] == 1
    assert score["mrr@5"] == 0.5
    assert 0 < score["ndcg@5"] < 1
    assert score_ranking([], ["a"])["recall@5"] == 0
    assert score_ranking([], []) == {"abstained": True}


def test_public_ablation_uses_same_tasks_and_excludes_anchors(index):
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert all(set(t["relevant"]) <= set(index.by_clause) for t in tasks)
    for method in METHODS:
        result = evaluate(index, tasks, method)
        assert len(result["rows"]) == len(tasks)
        assert result["summary"]["positive_queries"] == sum(bool(t["relevant"]) for t in tasks)
        for row in result["rows"]:
            assert len(row["ranked"]) <= 5
            assert all(item["retrieval"]["method"] in (method, "exact") for item in row["evidence"])
    # Strong, distinctive lexical query should retrieve the corresponding rule.
    assert "[GB3095-§6.4]" in [m["clause"] for m in index.rank("PM2.5 日均数据有效性 20 个有效小时", limit=3)]


def test_abstention_separates_unknown_reference_from_natural_language(index):
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    for method in METHODS:
        report = evaluate(index, tasks, method)
        summary = report["summary"]
        assert summary["natural_language_negative_queries"] == 2
        assert summary["explicit_reference_negative_queries"] == 1
        assert summary["explicit_reference_abstention_rate"] == 1
        assert summary["abstention_rate"] == pytest.approx(
            (2 * summary["natural_language_abstention_rate"] + 1) / 3)
