"""统一检索评测引擎。

采用 Macro Average：每条 Query 等权重平均（无标注相关文档的 Query
在对应指标上跳过）。后续可扩展：按业务场景/难度/文档类型分组统计、
Bootstrap 置信区间、检索器间显著性对比——可作为收费高级功能。
"""

from __future__ import annotations

from . import metrics as M
from .schemas import Query, QueryResult

DEFAULT_K_VALUES = (1, 3, 5, 10)


def evaluate_retriever(
    retriever,
    queries: list[Query],
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    top_k: int | None = None,
) -> dict:
    """对单个检索器跑全量 Query，返回 {summary, per_query, retriever_name}。"""
    top_k = top_k or max(k_values)
    per_query: list[QueryResult] = []

    for q in queries:
        hits = retriever.search(q.text, top_k)
        retrieved = [d for d, _ in hits]
        scores = [s for _, s in hits]

        values: dict[str, float | None] = {}
        for k in k_values:
            values[f"recall@{k}"] = M.recall_at_k(q.relevant_docs, retrieved, k)
            values[f"precision@{k}"] = M.precision_at_k(q.relevant_docs, retrieved, k)
            values[f"ndcg@{k}"] = M.ndcg_at_k(q.relevant_docs, retrieved, k)
        values["mrr"] = M.reciprocal_rank(q.relevant_docs, retrieved)

        frr = M.first_relevant_rank(q.relevant_docs, retrieved)
        max_k = max(k_values)
        rel = q.relevant_ids()
        missing = sorted(rel - set(retrieved[:max_k]))
        recall_max = values[f"recall@{max_k}"]

        if frr is None:
            failure = "no_hit"
        elif frr > 3:
            failure = "rank_low"
        elif recall_max is not None and recall_max < 1.0:
            failure = "partial_hit"
        else:
            failure = "ok"

        per_query.append(QueryResult(
            query_id=q.query_id,
            query_text=q.text,
            retrieved=retrieved,
            scores=scores,
            metrics=values,
            first_relevant_rank=frr,
            missing_doc_ids=missing,
            failure_type=failure,
        ))

    summary: dict[str, float | None] = {}
    metric_names = list(per_query[0].metrics) if per_query else []
    for name in metric_names:
        vals = [r.metrics[name] for r in per_query if r.metrics[name] is not None]
        summary[name] = sum(vals) / len(vals) if vals else None

    failure_counts: dict[str, int] = {}
    for r in per_query:
        failure_counts[r.failure_type] = failure_counts.get(r.failure_type, 0) + 1
    summary["num_queries"] = len(per_query)
    summary["failure_counts"] = failure_counts

    return {
        "retriever_name": retriever.name,
        "k_values": list(k_values),
        "top_k": top_k,
        "summary": summary,
        "per_query": per_query,
    }


def compare_retrievers(
    retrievers: list,
    queries: list[Query],
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    top_k: int | None = None,
) -> dict:
    """多检索器对比评测。第一个检索器作为 Baseline。"""
    results = [evaluate_retriever(r, queries, k_values, top_k) for r in retrievers]
    baseline = results[0]
    comparison = []
    for res in results:
        row = {"retriever": res["retriever_name"], "deltas_vs_baseline": {}}
        for name, val in res["summary"].items():
            base_val = baseline["summary"].get(name)
            if isinstance(val, float) and isinstance(base_val, float):
                row["deltas_vs_baseline"][name] = val - base_val
        comparison.append(row)
    return {
        "baseline": baseline["retriever_name"],
        "results": results,
        "comparison": comparison,
    }