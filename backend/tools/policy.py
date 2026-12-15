import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.standards import (
    HISTORICAL_PM25_DAILY_LIMIT,
    HISTORICAL_PM25_IAQI_CONCENTRATIONS,
    HISTORICAL_PM25_IAQI_VALUES,
)


SECTION = re.compile(r"^##\s+(\[(?:GB3095|HJ633|河南预案)-§[^\]]+\])\s*(.*)$", re.MULTILINE)
WARNING_CLAUSE = "[河南预案-§3.2.1]"
AQI_CLAUSE = "[HJ633-§4.1]"
TIME_BASIS_CLAUSE = "[河南预案-§3.2.2]"
DAILY_LIMIT_CLAUSE = "[GB3095-§4.2]"
RESPONSE_CLAUSES = {
    "黄色": ("[河南预案-§4.1.1]", "[河南预案-§4.2.2]"),
    "橙色": ("[河南预案-§4.1.2]", "[河南预案-§4.2.3]"),
    "红色": ("[河南预案-§4.1.3]", "[河南预案-§4.2.4]"),
}


def tokenize(value):
    return re.findall(r"[a-z0-9.]+|[\u3400-\u9fff]", value.lower())


def policy_sections(directory):
    for path in sorted(Path(directory).glob("*.md")):
        document = path.read_text(encoding="utf-8")
        sections = list(SECTION.finditer(document))
        for index, section in enumerate(sections):
            end = sections[index + 1].start() if index + 1 < len(sections) else len(document)
            body = document[section.end():end].strip()
            excerpt = re.search(r"原文摘录[：:][ \t]*(.+?)(?=来源[：:]|\n|$)", body)
            source = re.search(r"\[[^\]]+\]\((https?://[^)]+)\)", body)
            yield {"clause": section[1], "title": section[2], "text": body,
                   "excerpt": excerpt[1] if excerpt else "", "source": source[1] if source else ""}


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
        if not self.documents:
            return
        corpus = [f"{entry['title']} {entry['text']}" for entry in self.documents]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
        vectors = self.vectorizer.fit_transform(corpus).toarray().astype(np.float32)
        self.vectors = faiss.IndexFlatIP(vectors.shape[1])
        self.vectors.add(vectors)
        self.bm25 = BM25Okapi([tokenize(document) for document in corpus])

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

        if not self.documents:
            return {"matches": [], "warning_level": None, "basis": "预案库未覆盖", "covered": False,
                    "pm25_iaqi_screening": screening}

        request = query.strip()
        if daily_aqi or daily_pm25 or peak is not None or duration_hours is not None:
            request += " PM2.5 AQI 限值 重污染预警 条件"
        if peak is not None and peak > HISTORICAL_PM25_DAILY_LIMIT:
            request += " 二级日均浓度 超过限值"
        if duration_hours:
            request += " 持续时间 持续超过阈值"
        if candidate in RESPONSE_CLAUSES:
            request += f" {candidate}预警 {candidate}应急响应"
        vector = self.vectorizer.transform([request]).toarray().astype(np.float32)
        distances, ids = self.vectors.search(vector, len(self.documents))
        keyword = self.bm25.get_scores(tokenize(request))
        # Rank fusion preserves both semantic overlap and exact keyword matches.
        scores = np.zeros(len(self.documents))
        for rank, (index, similarity) in enumerate(zip(ids[0], distances[0], strict=True), 1):
            if similarity > 0.04:
                scores[index] += 1 / (15 + rank)
        for rank, index in enumerate(np.argsort(-keyword, kind="stable"), 1):
            if keyword[index] > 0:
                scores[index] += 1 / (15 + rank)

        anchors = []
        if daily_aqi or daily_pm25 or peak is not None:
            anchors.extend([WARNING_CLAUSE, TIME_BASIS_CLAUSE])
        if daily_pm25 or peak is not None:
            anchors.append(DAILY_LIMIT_CLAUSE)
        if daily_pm25:
            anchors.append(AQI_CLAUSE)
        anchors.extend(RESPONSE_CLAUSES.get(candidate, ()))
        for index, document in enumerate(self.documents):
            if document["clause"] in anchors:
                scores[index] += 0.1
        matches = [{**self.documents[index], "score": round(float(scores[index]), 6)}
                   for index in np.argsort(-scores, kind="stable")[:5] if scores[index] > 0]
        return {"matches": matches, "warning_level": candidate, "basis": basis if matches else "预案库未覆盖",
                "covered": bool(matches), "pm25_iaqi_screening": screening}
