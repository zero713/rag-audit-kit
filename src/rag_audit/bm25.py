"""BM25 基线检索器（开箱即用，无需下载模型）。

限制声明（须写进客户报告）：
简单字符级中文分词仅适合作为可运行基线，不代表企业中文 RAG 的最佳
检索策略。正式诊断时，应评估客户原有分词器、Embedding 和 Hybrid
Search 的表现（通过 adapters.py 接入客户自己的检索系统）。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .schemas import Document

_ASCII_WORD = re.compile(r"[a-z0-9]+")
_CJK_CHAR = re.compile(r"[一-鿿]")


def tokenize(text: str) -> list[str]:
    """英文按词、中文按字的基线分词。"""
    text = text.lower()
    tokens = _ASCII_WORD.findall(text)
    tokens.extend(_CJK_CHAR.findall(text))
    return tokens


class BM25Retriever:
    """Okapi BM25，纯 Python 实现，k1=1.5，b=0.75。"""

    name = "bm25"

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = [d.doc_id for d in documents]
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d.text) for d in documents]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(documents)
        self.idf = {
            term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_tokens = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            dl = self.doc_lens[i]
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                score += idf * freq * (self.k1 + 1) / denom
            scores.append(score)
        ranked = sorted(zip(self.doc_ids, scores), key=lambda x: x[1], reverse=True)
        # 分数为 0 的文档不算召回结果
        return [(d, s) for d, s in ranked[:top_k] if s > 0]