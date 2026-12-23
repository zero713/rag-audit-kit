"""自动诊断分析：和普通开源评测脚本拉开差距的地方。

重要声明：以下阈值只是 Demo 的默认告警阈值，不能当作行业标准。
真实项目必须根据客户的标注集、业务容忍度和基线进行校准。
自动评测可以发现异常，但不能仅凭一个指标断言根因——根因需要结合
原始文档、检索结果、Chunk、Query 和人工检查确认。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

# Demo 默认告警阈值（真实项目须校准）
DEMO_THRESHOLDS = {
    "recall@10_low": 0.60,       # 召回覆盖不足
    "ndcg@10_low": 0.50,         # 排序质量差
    "recall_high_for_rank": 0.80,  # 召回够但排序差的前提
    "precision@3_low": 0.40,     # 头部噪声大
    "no_hit_rate_high": 0.10,    # 完全未命中 Query 占比
}


@dataclass
class Finding:
    severity: str          # high / medium / low / info
    code: str
    title: str
    evidence: str
    suggestion: str
    affected_queries: list[str]


def analyze(evaluation: dict, thresholds: dict | None = None) -> list[Finding]:
    th = {**DEMO_THRESHOLDS, **(thresholds or {})}
    summary = evaluation["summary"]
    per_query = evaluation["per_query"]
    n = summary["num_queries"]
    findings: list[Finding] = []
    if n == 0:
        return findings

    def qids(pred) -> list[str]:
        return [r.query_id for r in per_query if pred(r)]

    recall10 = summary.get("recall@10")
    ndcg10 = summary.get("ndcg@10")
    precision3 = summary.get("precision@3")
    no_hit = qids(lambda r: r.failure_type == "no_hit")
    rank_low = qids(lambda r: r.failure_type == "rank_low")
    partial = qids(lambda r: r.failure_type == "partial_hit")

    if no_hit and len(no_hit) / n >= th["no_hit_rate_high"]:
        findings.append(Finding(
            severity="high", code="NO_HIT",
            title="存在完全未命中的 Query（词汇失配嫌疑）",
            evidence=f"{len(no_hit)}/{n} 条 Query 在 top-K 内未召回任何标注相关文档: {', '.join(no_hit)}",
            suggestion="检查分词/Embedding 与查询用语的匹配（同义词、口语化表达）；"
                       "尝试 Hybrid Retrieval 或查询改写。需人工核对原始文档确认根因。",
            affected_queries=no_hit,
        ))

    if recall10 is not None and recall10 < th["recall@10_low"]:
        findings.append(Finding(
            severity="high", code="LOW_RECALL",
            title="Recall@10 偏低：召回覆盖不足",
            evidence=f"宏平均 Recall@10 = {recall10:.3f}（Demo 阈值 {th['recall@10_low']}）",
            suggestion="优先排查 Chunking 策略与 Embedding 模型；确认标注 doc_id 与"
                       "检索返回 ID 的映射一致（Chunk vs Parent）。",
            affected_queries=qids(lambda r: (r.metrics.get("recall@10") or 0) < th["recall@10_low"]),
        ))

    if (recall10 is not None and ndcg10 is not None
            and recall10 >= th["recall_high_for_rank"] and ndcg10 < th["ndcg@10_low"]):
        findings.append(Finding(
            severity="high", code="RANKING_ISSUE",
            title="召回充分但排序质量差：Reranker 收益空间大",
            evidence=f"Recall@10 = {recall10:.3f} 但 NDCG@10 = {ndcg10:.3f}",
            suggestion="相关文档已被召回但排名靠后。建议引入/调优 Cross-Encoder Reranker，"
                       "并对比排序前后的 NDCG 与 MRR。",
            affected_queries=rank_low,
        ))
    elif rank_low:
        findings.append(Finding(
            severity="medium", code="RANK_LOW",
            title="部分 Query 的相关文档排名过低（首命中 > 3）",
            evidence=f"{len(rank_low)} 条 Query 首个相关文档排在第 3 名之后: {', '.join(rank_low)}",
            suggestion="若下游只取 top-3 上下文，这些 Query 大概率生成失败。"
                       "评估 Reranker 或调整 Top-K。",
            affected_queries=rank_low,
        ))

    if precision3 is not None and precision3 < th["precision@3_low"]:
        findings.append(Finding(
            severity="medium", code="NOISY_TOP",
            title="Precision@3 偏低：头部结果噪声大",
            evidence=f"宏平均 Precision@3 = {precision3:.3f}（分母固定为 3）",
            suggestion="头部混入不相关文档会稀释 LLM 上下文并诱发幻觉。"
                       "检查相似度阈值过滤与 Reranker。",
            affected_queries=qids(lambda r: (r.metrics.get("precision@3") or 0) < th["precision@3_low"]),
        ))

    if partial:
        findings.append(Finding(
            severity="low", code="PARTIAL_HIT",
            title="部分 Query 只召回了部分相关文档",
            evidence=f"{len(partial)} 条 Query 存在漏召回: {', '.join(partial)}",
            suggestion="多文档答案场景（对比类/汇总类问题）会受影响。"
                       "检查文档切分粒度与 Top-K 设置。",
            affected_queries=partial,
        ))

    if not findings:
        findings.append(Finding(
            severity="info", code="HEALTHY",
            title="当前评测集上未发现明显异常",
            evidence=f"{n} 条 Query 全部通过 Demo 阈值检查",
            suggestion="评测集规模较小时结论置信度有限。建议扩充标注集并加入"
                       "更难/更长尾的 Query 后复测。",
            affected_queries=[],
        ))
    return findings


def analyze_comparison(comparison: dict) -> list[Finding]:
    """多检索器对比：相对 Baseline 的变化（客户最关心的'有没有变好'）。"""
    findings = []
    baseline = comparison["baseline"]
    for row in comparison["comparison"]:
        if row["retriever"] == baseline:
            continue
        deltas = row["deltas_vs_baseline"]
        parts = [f"{k}: {v:+.3f}" for k, v in deltas.items()
                 if k in ("recall@10", "ndcg@10", "mrr", "precision@3")]
        improved = deltas.get("ndcg@10", 0) > 0.01 or deltas.get("recall@10", 0) > 0.01
        findings.append(Finding(
            severity="info", code="BASELINE_DELTA",
            title=f"{row['retriever']} vs Baseline（{baseline}）",
            evidence="; ".join(parts) if parts else "无可比指标",
            suggestion="方案整体优于 Baseline，可进入线上验证。" if improved
                       else "方案未显著优于 Baseline，不建议为此增加系统复杂度。",
            affected_queries=[],
        ))
    return findings


def findings_to_dicts(findings: list[Finding]) -> list[dict]:
    return [asdict(f) for f in findings]