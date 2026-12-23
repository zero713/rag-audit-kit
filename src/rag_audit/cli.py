"""CLI 命令行入口。

用法示例：
    rag-audit --documents data/documents.jsonl --queries data/queries.jsonl
    rag-audit --retrievers bm25,dense,hybrid --top-k 10 --out reports
    rag-audit --retrievers bm25 --adapter customer_retriever.py
    rag-audit --retrievers bm25 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="rag-audit",
        description="RAG Audit Kit: 检索质量评测、失败定位与诊断报告",
    )
    parser.add_argument("--documents", default="data/documents.jsonl", help="文档 JSONL")
    parser.add_argument("--queries", default="data/queries.jsonl", help="查询+分级标注 JSONL")
    parser.add_argument("--retrievers", default="bm25",
                        help="逗号分隔：bm25,dense,hybrid（第一个为 Baseline）")
    parser.add_argument("--adapter", default=None,
                        help="客户检索适配器 .py 文件（定义 retrieve(query, top_k)）")
    parser.add_argument("--embedding-model", default=None, help="Dense Embedding 模型名")
    parser.add_argument("--reranker", default=None,
                        help="可选 Cross-Encoder 模型名，对每个检索器追加 +rerank 对比")
    parser.add_argument("--k-values", default="1,3,5,10", help="逗号分隔的 K 值")
    parser.add_argument("--top-k", type=int, default=None, help="检索返回条数（默认 max(K)）")
    parser.add_argument("--out", default="reports", help="报告输出目录")
    parser.add_argument("--version", action="version", version=f"rag-audit-kit {__version__}")
    args = parser.parse_args(argv)

    names = [s.strip() for s in args.retrievers.split(",") if s.strip()]
    k_values = tuple(int(s) for s in args.k_values.split(",") if s.strip())

    result = run_pipeline(
        documents_path=args.documents,
        queries_path=args.queries,
        retriever_names=names,
        adapter_path=args.adapter,
        k_values=k_values,
        top_k=args.top_k,
        out_dir=args.out,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker,
    )

    for w in result["mapping_warnings"]:
        print(f"[映射警告] {w}")
    for res in result["comparison"]["results"]:
        s = res["summary"]
        print(f"\n=== {res['retriever_name']} （{s['num_queries']} 条 Query，宏平均）===")
        for key, val in s.items():
            if isinstance(val, float):
                print(f"  {key:<14} {val:.3f}")
        print(f"  失败分布: {s['failure_counts']}")
    print(f"\n诊断发现 {len(result['findings'])} 条：")
    for f in result["findings"]:
        print(f"  [{f.severity.upper()}] {f.title}")
    print("\n报告已生成：")
    for kind, path in result["paths"].items():
        print(f"  {kind:<18} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())