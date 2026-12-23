"""数据结构定义与 JSONL 加载。

重要设计：relevant_docs 使用相关性等级（graded relevance），而不是 True/False：
    3 = 高度相关；2 = 相关；1 = 部分相关；不存在 = 不相关。
只有分级标注才能计算有实际意义的 NDCG。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Query:
    query_id: str
    text: str
    # doc_id -> 相关性等级（1/2/3）；未出现的 doc_id 视为不相关
    relevant_docs: dict[str, int]
    category: str = ""

    def relevant_ids(self, min_grade: int = 1) -> set[str]:
        return {d for d, g in self.relevant_docs.items() if g >= min_grade}


@dataclass
class QueryResult:
    """单条 Query 的评测结果。"""

    query_id: str
    query_text: str
    retrieved: list[str]              # 按排名排序的 doc_id
    scores: list[float]
    metrics: dict[str, float | None]  # 如 recall@10 / ndcg@10 / rr
    first_relevant_rank: int | None   # 首个相关文档排名（1-based），无则 None
    missing_doc_ids: list[str]        # 标注相关但未被召回（top_k 内）的 doc_id
    failure_type: str                 # ok / no_hit / rank_low / partial_hit


def load_documents(path: str | Path) -> list[Document]:
    docs = []
    for line in _read_jsonl(path):
        docs.append(Document(
            doc_id=str(line["doc_id"]),
            text=line["text"],
            metadata=line.get("metadata", {}),
        ))
    if not docs:
        raise ValueError(f"文档文件为空: {path}")
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("documents 中存在重复 doc_id")
    return docs


def load_queries(path: str | Path) -> list[Query]:
    queries = []
    for line in _read_jsonl(path):
        rel = {str(k): int(v) for k, v in line["relevant_docs"].items()}
        bad = {g for g in rel.values() if g not in (1, 2, 3)}
        if bad:
            raise ValueError(f"query {line['query_id']} 的相关性等级必须为 1/2/3，发现: {bad}")
        queries.append(Query(
            query_id=str(line["query_id"]),
            text=line["text"],
            relevant_docs=rel,
            category=line.get("category", ""),
        ))
    if not queries:
        raise ValueError(f"查询文件为空: {path}")
    return queries


def validate_mapping(documents: list[Document], queries: list[Query]) -> list[str]:
    """校验标注集 doc_id 与文档集是否同一套映射。

    客户返回 Chunk ID 而标注用 Parent Document ID 时，必须先定义
    Chunk -> Parent 映射规则，否则 Recall / NDCG 会失真。
    """
    doc_ids = {d.doc_id for d in documents}
    warnings = []
    for q in queries:
        unknown = set(q.relevant_docs) - doc_ids
        if unknown:
            warnings.append(
                f"query {q.query_id} 标注了文档集中不存在的 doc_id: {sorted(unknown)}"
            )
    return warnings


def _read_jsonl(path: str | Path):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} 第 {i} 行不是合法 JSON: {e}") from e