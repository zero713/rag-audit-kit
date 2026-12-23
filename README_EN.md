# RAG Audit Kit

**Production-oriented RAG evaluation toolkit** — reproducible retrieval-quality evaluation, failure analysis, and client-ready audit reports for teams running RAG in production.

> Not another RAG framework. It plugs into **your existing retrieval system** — LangChain, LlamaIndex, Qdrant, Milvus, Elasticsearch, pgvector, or custom — via a unified adapter, without refactoring your code. v0.1 focuses on offline **retrieval** quality; generation metrics (faithfulness, answer correctness) are phase 2.

## Architecture

```
Your dataset (documents.jsonl / queries.jsonl with graded relevance labels)
        │
        ▼
Retrievers:  BM25 (built-in baseline) │ Dense (optional) │ Hybrid RRF │ YOUR system via adapter
        │                          optional cross-encoder reranker
        ▼
Evaluation:  Recall@K / Precision@K / NDCG@K / MRR  (macro-averaged per query)
        │
        ▼
Analyzer:  failure taxonomy (no_hit / rank_low / partial_hit) + rule-based findings + baseline deltas
        │
        ▼
Reports:  audit.html (client-ready) │ audit.json │ per_query.csv │ failure_analysis.csv
```

Four decoupled layers — **Retriever / Evaluator / Analyzer / Reporter**. Adding a new vector store or a custom search service means writing one adapter, never touching the evaluation engine.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e .[dev]

pytest          # 28 unit tests
rag-audit       # evaluate the demo dataset with the BM25 baseline → reports/
```

Open `reports/audit.html`: metric summary, automated findings, failed-query breakdown, optimization suggestions.

### Optional: Dense / Hybrid / Reranker comparison

```bash
pip install -e .[dense]
rag-audit --retrievers bm25,dense,hybrid
rag-audit --retrievers bm25 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
```

For Chinese workloads use a validated multilingual/Chinese embedding model (default: `paraphrase-multilingual-MiniLM-L12-v2`) — never default to an English-only model.

### Evaluate YOUR retrieval system (the point of this tool)

Provide a Python file (see `examples/customer_adapter.py`):

```python
def retrieve(query: str, top_k: int) -> list[str]:
    # call your production search API; return ranked doc_ids (or chunk ids)
    ...

CHUNK_TO_PARENT = {"chunk_001": "doc_a"}  # optional id mapping
```

```bash
rag-audit --retrievers bm25 --adapter customer_adapter.py
```

Results reflect **your real retrieval pipeline**, not a toy benchmark. Run it locally — your documents and queries never leave your environment.

## Data format

`documents.jsonl`:
```json
{"doc_id": "d01", "text": "...", "metadata": {"type": "policy"}}
```

`queries.jsonl` — **graded relevance** (3 = highly relevant, 2 = relevant, 1 = partially relevant, absent = irrelevant), so NDCG is meaningful:
```json
{"query_id": "q01", "text": "...", "relevant_docs": {"d01": 3, "d04": 1}, "category": "returns"}
```

## Metric definitions (stated in every report)

| Metric | Definition |
| --- | --- |
| Recall@K | relevant docs found in top-K / total labeled relevant docs |
| Precision@K | **denominator fixed at K** even if fewer results are returned — consistent across retrievers |
| NDCG@K | gain 2^grade−1, discount log2(rank+1), ideal order from labeled grades |
| MRR | reciprocal rank of first relevant hit within the returned list |
| Aggregation | equal-weight macro average; queries without relevant labels are skipped |

## Honest limitations

- Built-in BM25 uses character-level Chinese tokenization — a runnable **baseline**, not best practice for production Chinese RAG;
- Diagnostic thresholds are **demo defaults**; calibrate against your labels and business tolerance;
- Automated evaluation flags anomalies; **root causes require human inspection** (`failure_analysis.csv` has a human-confirmation column);
- `data/` is demo data, not a real business eval set.

## Roadmap

- **P0 (shipped)**: baseline comparison, customer adapter, per-query failure analysis, HTML/CSV reports, id-mapping validation
- **P1**: chunking-strategy comparison, multi-embedding benchmarks, query-type segmentation, bootstrap confidence intervals, significance testing
- **P2 (not building yet)**: hosted API, multi-tenancy, scheduled evals, version history, on-prem enterprise deployment

## Services

I run a standardized **$499 retrieval-quality audit (5 days)** on your existing RAG system using this toolkit: full metrics report, per-query failure analysis, and prioritized optimization recommendations. See the Chinese service page or reach out via Upwork.

Independently developed — no employer code, data, prompts, or internal architecture involved.