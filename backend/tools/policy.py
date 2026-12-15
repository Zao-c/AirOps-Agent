import hashlib
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.standards import (
    HISTORICAL_PM25_IAQI_CONCENTRATIONS,
    HISTORICAL_PM25_IAQI_VALUES,
)


SECTION = re.compile(r"^##\s+(\[(?:GB3095|HJ633|河南预案)-§[^\]]+\])\s*(.*)$", re.MULTILINE)
CLAUSE_REF = re.compile(r"\[(?:GB3095|HJ633|河南预案)-§[^\]]+\]")
SOURCE = re.compile(r"来源[：:]\s*\[[^\]]+\]\((https?://[^)]+)\)[。.]?")
METHODS = ("faiss", "bm25", "hybrid")
WARNING_CLAUSE = "[河南预案-§3.2.1]"
AQI_CLAUSE = "[HJ633-§4.1]"
TIME_BASIS_CLAUSE = "[河南预案-§3.2.2]"
DAILY_LIMIT_CLAUSE = "[GB3095-§4.2]"
RESPONSE_CLAUSES = {
    "黄色": ("[河南预案-§4.1.1]", "[河南预案-§4.2.2]"),
    "橙色": ("[河南预案-§4.1.2]", "[河南预案-§4.2.3]"),
    "红色": ("[河南预案-§4.1.3]", "[河南预案-§4.2.4]"),
}


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).lower().split())


def tokenize(value):
    return re.findall(r"[a-z0-9.]+|[\u3400-\u9fff]", normalize(value))


def policy_sections(directory):
    for path in sorted(Path(directory).glob("*.md")):
        document = path.read_text(encoding="utf-8")
        sections = list(SECTION.finditer(document))
        for index, section in enumerate(sections):
            end = sections[index + 1].start() if index + 1 < len(sections) else len(document)
            body = document[section.end():end].strip()
            excerpt = re.search(r"原文摘录[：:][ \t]*(.+?)(?=来源[：:]|\n|$)", body)
            source = SOURCE.search(body)
            summary = SOURCE.sub("", body).strip()
            yield {"clause": section[1], "title": section[2], "text": body,
                   "excerpt": excerpt[1].strip() if excerpt else "", "source": source[1] if source else "",
                   "summary": summary, "source_file": path.name,
                   "source_line": document.count("\n", 0, section.start()) + 1,
                   "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}


def sustained(values, threshold, days):
    return any(all(value > threshold for value in values[index:index + days])
               for index in range(len(values) - days + 1))


def warning_level(values):
    if any(min(values[i:i + 3]) > 200 and max(values[i:i + 3]) > 300 for i in range(len(values) - 2)):
        return "红色"
    if sustained(values, 200, 2) or sustained(values, 150, 3):
        return "橙色"
    if sustained(values, 200, 1) or sustained(values, 150, 2):
        return "黄色"
    return "未达到"


class PolicyIndex:
    def __init__(self, directory):
        self.documents = list(policy_sections(directory))
        self.by_clause = {entry["clause"]: entry for entry in self.documents}
        if len(self.by_clause) != len(self.documents):
            raise ValueError("Duplicate policy clause identifiers")
        for entry in self.documents:
            source = urlsplit(entry["source"])
            if not entry["summary"] or source.scheme not in ("http", "https") or not source.hostname:
                raise ValueError(f"Policy clause missing content or source: {entry['clause']}")
        if not self.documents:
            return
        # Exclude URLs and source labels from relevance scoring. Preserve them in evidence.
        corpus = [normalize(f"{entry['title']} {entry['summary']}") for entry in self.documents]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
        vectors = self.vectorizer.fit_transform(corpus).toarray().astype(np.float32)
        self.vectors = faiss.IndexFlatIP(vectors.shape[1])
        self.vectors.add(vectors)
        self.bm25 = BM25Okapi([tokenize(document) for document in corpus])

    def rank(self, query, *, method="hybrid", limit=5):
        """Relevance-only search. Required business clauses are handled separately."""
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method: {method}")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not self.documents or not query.strip():
            return []
        # Explicit references select exact corpus entries; unknown IDs are not approximated.
        references = list(dict.fromkeys(CLAUSE_REF.findall(unicodedata.normalize("NFKC", query))))
        if references:
            return [{**self.by_clause[clause], "score": 0.0, "match_type": "exact_reference",
                     "retrieval": {"method": "exact", "rank": rank}}
                    for rank, clause in enumerate((c for c in references if c in self.by_clause), 1)][:limit]

        request = normalize(query)
        count = len(self.documents)
        scores = np.zeros(count)
        channels = [{} for _ in range(count)]
        if method in ("faiss", "hybrid"):
            vector = self.vectorizer.transform([request]).toarray().astype(np.float32)
            distances, ids = self.vectors.search(vector, count)
            ranked = sorted(((int(index), float(similarity))
                             for index, similarity in zip(ids[0], distances[0], strict=True)
                             if index >= 0 and similarity > 0.04),
                            key=lambda pair: (-pair[1], pair[0]))
            for rank, (index, similarity) in enumerate(ranked, 1):
                channels[index].update(faiss_rank=rank, faiss_similarity=round(similarity, 6))
                scores[index] += 1 / (15 + rank)
        if method in ("bm25", "hybrid"):
            keyword = self.bm25.get_scores(tokenize(request))
            ranked = [int(index) for index in np.argsort(-keyword, kind="stable") if keyword[index] > 0]
            for rank, index in enumerate(ranked, 1):
                channels[index].update(bm25_rank=rank, bm25_score=round(float(keyword[index]), 6))
                scores[index] += 1 / (15 + rank)

        order = [int(index) for index in np.argsort(-scores, kind="stable") if scores[index] > 0][:limit]
        return [{**self.documents[index], "score": round(float(scores[index]), 6),
                 "match_type": "retrieved",
                 "retrieval": {"method": method, "rank": rank, **channels[index]}}
                for rank, index in enumerate(order, 1)]

    def search(self, query, peak=None, duration_hours=None, daily_aqi=None, daily_pm25=None):
        candidate = None
        screening = []
        if daily_aqi:
            candidate = warning_level(daily_aqi)
            basis = "使用入参提供的逐日 AQI。24 小时块边界由调用方提供，正式发布以主管部门为准。"
        elif daily_pm25:
            estimate = np.interp(
                daily_pm25, HISTORICAL_PM25_IAQI_CONCENTRATIONS, HISTORICAL_PM25_IAQI_VALUES
            )
            screening = np.ceil(estimate).astype(int).tolist()
            basis = "逐 24 小时 PM2.5 均值仅用于 IAQI 筛查，预警分级还需逐日全污染物 AQI。"
        else:
            basis = "正式预警分级需逐日 AQI，并按连续天数判定。"

        # Required clauses are contractual context, not evidence of retrieval relevance.
        anchors = []
        if daily_aqi or daily_pm25 or peak is not None or duration_hours is not None:
            anchors.extend([WARNING_CLAUSE, TIME_BASIS_CLAUSE])
        if daily_pm25 or peak is not None:
            anchors.append(DAILY_LIMIT_CLAUSE)
        if daily_pm25:
            anchors.append(AQI_CLAUSE)
        if daily_aqi or daily_pm25:
            anchors.append("[HJ633-§4.4]")
        anchors.extend(RESPONSE_CLAUSES.get(candidate, ()))
        anchors = list(dict.fromkeys(anchors))

        ranked = self.rank(query, limit=max(5, len(self.documents)))
        by_rank = {entry["clause"]: entry for entry in ranked}
        missing = [clause for clause in anchors if clause not in self.by_clause]
        matches = []
        for clause in anchors:
            if clause in self.by_clause:
                match = by_rank.get(clause, {**self.by_clause[clause], "score": 0.0,
                                             "retrieval": {"method": "hybrid", "rank": None}})
                matches.append({**match, "match_type": "required"})
        # Reserve separate capacity for topical results; anchors can never crowd them out.
        topical = [entry for entry in ranked if entry["clause"] not in anchors][:3 if anchors else 5]
        matches.extend(topical)
        if missing:
            candidate = None
            basis += " 必需条款缺失，预警分级待补齐证据。"
        if not matches:
            basis = "预案库未覆盖本次检索。"
        return {"matches": matches, "warning_level": candidate, "basis": basis,
                "covered": bool(matches), "pm25_iaqi_screening": screening,
                "retrieval": {"method": "hybrid", "query": query, "required_clauses": anchors,
                              "missing_required_clauses": missing, "query_covered": bool(ranked),
                              "topical_count": len(topical)}}
