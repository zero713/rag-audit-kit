"""评测引擎与端到端测试：用可控的 stub 检索器验证口径。"""

import json

from rag_audit.adapters import CallableRetriever
from rag_audit.bm25 import BM25Retriever, tokenize
from rag_audit.evaluator import compare_retrievers, evaluate_retriever
from rag_audit.schemas import Document, Query, validate_mapping

DOCS = [
    Document("a", "退货政策说明"),
    Document("b", "退款时效说明"),
    Document("c", "物流查询指南"),
]
QUERIES = [
    Query("q1", "退货", {"a": 3, "b": 1}),
    Query("q2", "物流", {"c": 3}),
]


class PerfectRetriever:
    name = "perfect"

    def search(self, query, top_k=10):
        ideal = {"退货": ["a", "b"], "物流": ["c"]}[query]
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(ideal[:top_k])]


class MissRetriever:
    name = "miss"

    def search(self, query, top_k=10):
        return [("zzz", 0.1)]


class TestEvaluator:
    def test_perfect_retriever(self):
        res = evaluate_retriever(PerfectRetriever(), QUERIES)
        s = res["summary"]
        assert s["recall@10"] == 1.0
        assert s["ndcg@10"] == 1.0
        assert s["mrr"] == 1.0
        assert s["failure_counts"] == {"ok": 2}

    def test_miss_retriever(self):
        res = evaluate_retriever(MissRetriever(), QUERIES)
        s = res["summary"]
        assert s["recall@10"] == 0.0
        assert s["mrr"] == 0.0
        assert s["failure_counts"] == {"no_hit": 2}
        assert all(r.missing_doc_ids for r in res["per_query"])

    def test_macro_average(self):
        # q1 recall@1 = 0.5，q2 recall@1 = 1.0 → 宏平均 0.75
        res = evaluate_retriever(PerfectRetriever(), QUERIES)
        assert res["summary"]["recall@1"] == 0.75

    def test_compare_baseline_deltas(self):
        cmp = compare_retrievers([PerfectRetriever(), MissRetriever()], QUERIES)
        assert cmp["baseline"] == "perfect"
        delta = cmp["comparison"][1]["deltas_vs_baseline"]
        assert delta["recall@10"] == -1.0


class TestAdapters:
    def test_callable_id_list(self):
        r = CallableRetriever(lambda q, k: ["a", "b"][:k])
        hits = r.search("退货", 1)
        assert hits[0][0] == "a"

    def test_chunk_to_parent_dedup(self):
        # 两个 chunk 映射到同一 parent，应去重保最高排名
        r = CallableRetriever(
            lambda q, k: ["a_chunk1", "a_chunk2", "b"],
            chunk_to_parent={"a_chunk1": "a", "a_chunk2": "a"},
        )
        ids = [d for d, _ in r.search("x", 10)]
        assert ids == ["a", "b"]

    def test_mapping_warning(self):
        warnings = validate_mapping(DOCS, [Query("q", "x", {"not_exist": 3})])
        assert warnings and "not_exist" in warnings[0]


class TestBM25:
    def test_tokenize_mixed(self):
        tokens = tokenize("iPhone15 退货")
        assert "iphone15" in tokens
        assert "退" in tokens and "货" in tokens

    def test_ranks_relevant_first(self):
        r = BM25Retriever(DOCS)
        hits = r.search("退款时效", 3)
        assert hits and hits[0][0] == "b"

    def test_zero_score_excluded(self):
        r = BM25Retriever(DOCS)
        hits = r.search("完全无关词汇zzzz", 3)
        assert all(s > 0 for _, s in hits)


class TestEndToEnd:
    def test_pipeline_reports(self, tmp_path):
        from rag_audit.pipeline import run_pipeline

        docs_p = tmp_path / "docs.jsonl"
        qs_p = tmp_path / "queries.jsonl"
        docs_p.write_text("\n".join(
            json.dumps({"doc_id": d.doc_id, "text": d.text}, ensure_ascii=False) for d in DOCS
        ), encoding="utf-8")
        qs_p.write_text("\n".join(
            json.dumps({"query_id": q.query_id, "text": q.text,
                        "relevant_docs": q.relevant_docs}, ensure_ascii=False) for q in QUERIES
        ), encoding="utf-8")

        result = run_pipeline(docs_p, qs_p, out_dir=tmp_path / "reports")
        paths = result["paths"]
        assert paths["html"].exists()
        payload = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert payload["results"][0]["summary"]["num_queries"] == 2
        assert paths["per_query"].exists()
        assert paths["failure_analysis"].exists()
        html = paths["html"].read_text(encoding="utf-8")
        assert "RAG 检索质量诊断报告" in html