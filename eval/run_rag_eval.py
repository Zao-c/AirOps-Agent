"""Public corpus retrieval ablation; no model API or historical observations needed."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import log2
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "eval/rag_queries.json"


def score_ranking(ranked, relevant):
    gold = set(relevant)
    # First occurrence only; duplicate results must never inflate recall.
    ranked = list(dict.fromkeys(ranked))[:5]
    if not gold:
        return {"abstained": not ranked}
    hits = [int(clause in gold) for clause in ranked]
    ideal = sum(1 / log2(i + 2) for i in range(min(5, len(gold))))
    return {**{f"recall@{k}": sum(hits[:k]) / len(gold) for k in (1, 3, 5)},
            "mrr@5": next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0),
            "ndcg@5": sum(hit / log2(i + 2) for i, hit in enumerate(hits)) / ideal}


def evaluate(index, tasks, method):
    from unicodedata import normalize
    from backend.tools.policy import CLAUSE_REF

    rows = []
    for task in tasks:
        matches = index.rank(task["query"], method=method, limit=5)
        ranks = [entry["clause"] for entry in matches]
        query_type = "explicit_reference" if CLAUSE_REF.search(normalize("NFKC", task["query"])) else "natural_language"
        rows.append({**task, "query_type": query_type, "ranked": ranks, "score": score_ranking(ranks, task["relevant"]),
                     "evidence": [{"clause": entry["clause"], "retrieval": entry["retrieval"],
                                   "score": entry["score"]} for entry in matches]})
    positive = [row["score"] for row in rows if row["relevant"]]
    negative = [row["score"] for row in rows if not row["relevant"]]
    summary = {metric: mean(row[metric] for row in positive) if positive else None
               for metric in ("recall@1", "recall@3", "recall@5", "mrr@5", "ndcg@5")}
    summary.update(positive_queries=len(positive), negative_queries=len(negative),
                   abstention_rate=mean(row["abstained"] for row in negative) if negative else None)
    for kind in ("natural_language", "explicit_reference"):
        group = [row["score"] for row in rows if not row["relevant"] and row["query_type"] == kind]
        summary[kind + "_negative_queries"] = len(group)
        summary[kind + "_abstention_rate"] = mean(row["abstained"] for row in group) if group else None
    return {"summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from backend.tools.policy import METHODS, PolicyIndex

    task_bytes = TASKS.read_bytes()
    tasks = json.loads(task_bytes)
    index = PolicyIndex(ROOT / "data/policies")
    if any(not set(task["relevant"]) <= set(index.by_clause) for task in tasks):
        raise ValueError("Unknown relevant clause in retrieval labels")
    now = datetime.now(timezone.utc)
    corpus_manifest = {entry["clause"]: {"content_sha256": entry["content_sha256"],
                                        "source": entry["source"], "source_file": entry["source_file"],
                                        "source_line": entry["source_line"]} for entry in index.documents}
    results = {method: evaluate(index, tasks, method) for method in METHODS}
    report = {"created_at": now.isoformat(), "task_sha256": hashlib.sha256(task_bytes).hexdigest(),
              "corpus_sha256": hashlib.sha256(json.dumps(corpus_manifest, sort_keys=True,
                    ensure_ascii=False).encode("utf-8")).hexdigest(), "corpus": corpus_manifest,
              "results": results, "limitations": "Developer-authored pilot on repository policy summaries; "
              "relevance labels are not independent legal review. Required business clauses are excluded."}
    output = args.output or ROOT / "artifacts/rag_eval" / (now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({method: result["summary"] for method, result in results.items()},
                     ensure_ascii=False, indent=2))
    print(output)


if __name__ == "__main__":
    main()
