"""报告生成：HTML（可直接发客户/打印 PDF）+ JSON（原始指标）+ CSV（逐 Query 明细）。

输出：
    reports/audit.html
    reports/audit.json
    reports/per_query.csv          逐 Query 评测明细
    reports/failure_analysis.csv   失败 Query 归因明细（首单最重要交付物之一）
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from jinja2 import Template

from .analyzer import Finding

HTML_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>RAG 检索质量诊断报告</title>
<style>
  body { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; margin: 2rem auto;
         max-width: 1080px; color: #1f2937; line-height: 1.6; padding: 0 1rem; }
  h1 { border-bottom: 3px solid #2563eb; padding-bottom: .5rem; }
  h2 { margin-top: 2rem; color: #1e40af; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .9rem; }
  th, td { border: 1px solid #d1d5db; padding: .45rem .6rem; text-align: left; }
  th { background: #eff6ff; }
  tr:nth-child(even) { background: #f9fafb; }
  .sev-high { color: #b91c1c; font-weight: bold; }
  .sev-medium { color: #b45309; font-weight: bold; }
  .sev-low { color: #4d7c0f; }
  .sev-info { color: #1d4ed8; }
  .finding { border: 1px solid #e5e7eb; border-left: 4px solid #2563eb;
             padding: .8rem 1rem; margin: .8rem 0; border-radius: 4px; }
  .disclaimer { background: #fefce8; border: 1px solid #fde047; padding: .8rem 1rem;
                border-radius: 4px; font-size: .9rem; }
  .meta { color: #6b7280; font-size: .9rem; }
  .pos { color: #15803d; } .neg { color: #b91c1c; }
  code { background: #f3f4f6; padding: .1rem .3rem; border-radius: 3px; }
</style>
</head>
<body>
<h1>RAG 检索质量诊断报告</h1>
<p class="meta">生成日期：{{ today }} ｜ 工具：RAG Audit Kit v{{ version }} ｜
Query 数：{{ num_queries }} ｜ 文档数：{{ num_documents }} ｜ 检索方案：{{ retriever_names }}</p>

<div class="disclaimer">
<b>口径与限制声明：</b>
① Precision@K 分母固定为 K；② 指标为 Query 等权宏平均；
③ 相关性采用 1/2/3 分级标注，NDCG 增益为 2^grade−1；
④ 告警阈值为演示默认值，正式结论须按业务基线校准；
⑤ 自动评测发现异常，但根因需结合原始文档与人工检查确认；
⑥ 基线 BM25 使用字符级中文分词，仅作可运行基线，不代表最佳中文检索策略。
</div>

<h2>一、指标汇总</h2>
<table>
<tr><th>检索方案</th>{% for m in metric_cols %}<th>{{ m }}</th>{% endfor %}</tr>
{% for res in results %}
<tr><td>{{ res.retriever_name }}{% if res.retriever_name == baseline %}（Baseline）{% endif %}</td>
{% for m in metric_cols %}<td>{{ fmt(res.summary.get(m)) }}</td>{% endfor %}</tr>
{% endfor %}
</table>

{% if comparison %}
<h2>二、Baseline 对比（优化前后到底有没有变好？）</h2>
<table>
<tr><th>方案</th>{% for m in delta_cols %}<th>Δ {{ m }}</th>{% endfor %}</tr>
{% for row in comparison %}
<tr><td>{{ row.retriever }}</td>
{% for m in delta_cols %}{% set d = row.deltas_vs_baseline.get(m) %}
<td class="{{ 'pos' if d and d > 0 else 'neg' if d and d < 0 else '' }}">{{ '%+.3f'|format(d) if d is not none else '—' }}</td>
{% endfor %}</tr>
{% endfor %}
</table>
{% endif %}

<h2>三、自动诊断发现</h2>
{% for f in findings %}
<div class="finding">
<span class="sev-{{ f.severity }}">[{{ f.severity | upper }}]</span> <b>{{ f.title }}</b>
<p><b>证据：</b>{{ f.evidence }}</p>
<p><b>建议：</b>{{ f.suggestion }}</p>
</div>
{% endfor %}

<h2>四、失败 Query 明细（Top {{ failure_limit }}）</h2>
<table>
<tr><th>方案</th><th>Query</th><th>类型</th><th>Recall@{{ max_k }}</th><th>NDCG@{{ max_k }}</th>
<th>首命中排名</th><th>漏召回文档</th></tr>
{% for row in failure_rows %}
<tr><td>{{ row.retriever }}</td><td>{{ row.query_text }}</td><td>{{ row.failure_type }}</td>
<td>{{ fmt(row.recall) }}</td><td>{{ fmt(row.ndcg) }}</td>
<td>{{ row.first_relevant_rank if row.first_relevant_rank is not none else '未命中' }}</td>
<td>{{ row.missing_doc_ids | join(', ') }}</td></tr>
{% endfor %}
</table>
<p class="meta">完整逐 Query 明细见 <code>per_query.csv</code> 与 <code>failure_analysis.csv</code>。</p>

<h2>五、方法说明</h2>
<ul>
<li>评测为可复现的离线检索评测；Faithfulness / Answer Correctness 等生成质量指标属第二阶段。</li>
<li>接入客户线上系统时，通过统一 Retriever Adapter 调用客户自己的检索函数，评测结果代表客户真实检索链路。</li>
<li>doc_id 映射（Chunk → Parent）已在数据校验阶段检查。</li>
</ul>
</body>
</html>
""")


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else ("—" if v is None else str(v))


def write_reports(
    out_dir: str | Path,
    comparison: dict,
    findings: list[Finding],
    num_documents: int,
    version: str = "0.1.0",
    failure_limit: int = 20,
    mapping_warnings: list[str] | None = None,
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = comparison["results"]
    baseline = comparison["baseline"]
    max_k = max(results[0]["k_values"])

    metric_cols = [f"{m}@{k}" for k in results[0]["k_values"]
                   for m in ("recall", "precision", "ndcg")] + ["mrr"]
    delta_cols = [f"recall@{max_k}", f"ndcg@{max_k}", "mrr", "precision@3"]

    failure_rows = []
    for res in results:
        for r in res["per_query"]:
            if r.failure_type != "ok":
                failure_rows.append({
                    "retriever": res["retriever_name"],
                    "query_id": r.query_id,
                    "query_text": r.query_text,
                    "failure_type": r.failure_type,
                    "recall": r.metrics.get(f"recall@{max_k}"),
                    "ndcg": r.metrics.get(f"ndcg@{max_k}"),
                    "first_relevant_rank": r.first_relevant_rank,
                    "missing_doc_ids": r.missing_doc_ids,
                })
    failure_rows.sort(key=lambda x: (x["recall"] or 0, x["ndcg"] or 0))

    html = HTML_TEMPLATE.render(
        today=date.today().isoformat(), version=version,
        num_queries=results[0]["summary"]["num_queries"],
        num_documents=num_documents,
        retriever_names=", ".join(r["retriever_name"] for r in results),
        metric_cols=metric_cols, delta_cols=delta_cols,
        results=results, baseline=baseline,
        comparison=comparison["comparison"] if len(results) > 1 else None,
        findings=[asdict(f) for f in findings],
        failure_rows=failure_rows[:failure_limit], failure_limit=failure_limit,
        max_k=max_k, fmt=fmt,
    )
    html_path = out / "audit.html"
    html_path.write_text(html, encoding="utf-8")

    payload = {
        "tool": "rag-audit-kit", "version": version,
        "date": date.today().isoformat(),
        "num_documents": num_documents,
        "baseline": baseline,
        "mapping_warnings": mapping_warnings or [],
        "results": [
            {
                "retriever_name": res["retriever_name"],
                "summary": res["summary"],
                "per_query": [
                    {**asdict(r), "query_text": r.query_text} for r in res["per_query"]
                ],
            } for res in results
        ],
        "comparison": comparison["comparison"],
        "findings": [asdict(f) for f in findings],
    }
    json_path = out / "audit.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    per_query_path = out / "per_query.csv"
    with open(per_query_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["retriever", "query_id", "query_text", "failure_type",
                  "first_relevant_rank"] + metric_cols + ["retrieved", "missing_doc_ids"]
        writer.writerow(header)
        for res in results:
            for r in res["per_query"]:
                writer.writerow(
                    [res["retriever_name"], r.query_id, r.query_text, r.failure_type,
                     r.first_relevant_rank]
                    + [fmt(r.metrics.get(m)) for m in metric_cols]
                    + ["|".join(r.retrieved), "|".join(r.missing_doc_ids)]
                )

    failure_path = out / "failure_analysis.csv"
    with open(failure_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["retriever", "query_id", "query_text", "failure_type",
                         f"recall@{max_k}", f"ndcg@{max_k}", "first_relevant_rank",
                         "missing_doc_ids", "root_cause_confirmed_by_human"])
        for row in failure_rows:
            writer.writerow([
                row["retriever"], row["query_id"], row["query_text"], row["failure_type"],
                fmt(row["recall"]), fmt(row["ndcg"]),
                row["first_relevant_rank"] if row["first_relevant_rank"] is not None else "未命中",
                "|".join(row["missing_doc_ids"]),
                "",  # 根因须人工检查后填写，自动评测不下根因结论
            ])

    return {"html": html_path, "json": json_path,
            "per_query": per_query_path, "failure_analysis": failure_path}