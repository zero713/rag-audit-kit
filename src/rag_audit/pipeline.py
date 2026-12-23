"""评测 Pipeline：读取数据 → 构建检索器 → 评测 → 诊断 → 生成报告。"""

from __future__ import annotations

from pathlib import Path

from . import schemas
from .analyzer import analyze, analyze_comparison
from .bm25 import BM25Retriever
from .evaluator import DEFAULT_K_VALUES, compare_retrievers
from .report import write_reports


def build_retrievers(names: list[str], documents, embedding_model: str | None = None):
    retrievers = []
    bm25 = None
    dense = None
    for name in names:
        if name == "bm25":
            bm25 = bm25 or BM25Retriever(documents)
            retrievers.append(bm25)
        elif name == "dense":
            from .dense import DenseRetriever, DEFAULT_MODEL
            dense = dense or DenseRetriever(documents, embedding_model or DEFAULT_MODEL)
            retrievers.append(dense)
        elif name == "hybrid":
            from .dense import DenseRetriever, HybridRetriever, DEFAULT_MODEL
            bm25 = bm25 or BM25Retriever(documents)
            dense = dense or DenseRetriever(documents, embedding_model or DEFAULT_MODEL)
            retrievers.append(HybridRetriever(bm25, dense))
        else:
            raise ValueError(f"未知检索器: {name}（可选 bm25 / dense / hybrid，客户系统用 --adapter）")
    return retrievers


def run_pipeline(
    documents_path: str | Path,
    queries_path: str | Path,
    retriever_names: list[str] | None = None,
    adapter_path: str | Path | None = None,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    top_k: int | None = None,
    out_dir: str | Path = "reports",
    embedding_model: str | None = None,
    reranker_model: str | None = None,
) -> dict:
    documents = schemas.load_documents(documents_path)
    queries = schemas.load_queries(queries_path)
    warnings = schemas.validate_mapping(documents, queries)

    retrievers = build_retrievers(retriever_names or ["bm25"], documents, embedding_model)
    if adapter_path:
        from .adapters import load_adapter
        retrievers.append(load_adapter(adapter_path))
    if reranker_model:
        from .rerank import RerankedRetriever
        retrievers = retrievers + [
            RerankedRetriever(r, documents, reranker_model) for r in retrievers
        ]

    comparison = compare_retrievers(retrievers, queries, k_values, top_k)

    findings = []
    for res in comparison["results"]:
        findings.extend(analyze(res))
    if len(comparison["results"]) > 1:
        findings.extend(analyze_comparison(comparison))

    paths = write_reports(out_dir, comparison, findings,
                          num_documents=len(documents), mapping_warnings=warnings)
    return {"comparison": comparison, "findings": findings,
            "paths": paths, "mapping_warnings": warnings}