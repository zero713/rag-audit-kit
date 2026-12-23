"""评测指标：Recall@K / Precision@K / MRR / NDCG@K。

口径约定（写进客户报告，避免歧义）：
- Recall@K：top-K 中命中的相关文档数 / 标注相关文档总数（grade >= 1 视为相关）。
- Precision@K：分母固定为 K，即使实际返回不足 K 条——避免不同检索器
  因返回数量不同而产生不一致口径。
- MRR：首个相关文档排名的倒数（在返回的完整列表内计算），无命中为 0。
- NDCG@K：增益 2^grade - 1，位置折扣 log2(rank + 1)，理想排序取标注等级降序。
- 无标注相关文档的 Query 返回 None，由评测引擎跳过（不计入宏平均）。
"""

from __future__ import annotations

import math


def recall_at_k(relevant: dict[str, int], retrieved: list[str], k: int) -> float | None:
    rel = {d for d, g in relevant.items() if g >= 1}
    if not rel:
        return None
    hit = len(rel.intersection(retrieved[:k]))
    return hit / len(rel)


def precision_at_k(relevant: dict[str, int], retrieved: list[str], k: int) -> float | None:
    if not any(g >= 1 for g in relevant.values()):
        return None
    if k <= 0:
        raise ValueError("k 必须为正整数")
    rel = {d for d, g in relevant.items() if g >= 1}
    hit = len(rel.intersection(retrieved[:k]))
    return hit / k  # 分母固定为 K


def reciprocal_rank(relevant: dict[str, int], retrieved: list[str]) -> float | None:
    rel = {d for d, g in relevant.items() if g >= 1}
    if not rel:
        return None
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def dcg_at_k(gains: list[float], k: int) -> float:
    return sum(g / math.log2(rank + 1) for rank, g in enumerate(gains[:k], 1))


def ndcg_at_k(relevant: dict[str, int], retrieved: list[str], k: int) -> float | None:
    ideal_gains = sorted((2**g - 1 for g in relevant.values() if g >= 1), reverse=True)
    idcg = dcg_at_k(ideal_gains, k)
    if idcg == 0:
        return None
    gains = [2 ** relevant.get(d, 0) - 1 if relevant.get(d, 0) >= 1 else 0.0
             for d in retrieved[:k]]
    return dcg_at_k(gains, k) / idcg


def first_relevant_rank(relevant: dict[str, int], retrieved: list[str]) -> int | None:
    rel = {d for d, g in relevant.items() if g >= 1}
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in rel:
            return rank
    return None