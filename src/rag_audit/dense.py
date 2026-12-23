"""Dense Retriever 插件（可选依赖：pip install rag-audit-kit[dense]）。

使用 Sentence Transformers 实现向量检索。
中文客户建议使用经过验证的中文或多语言 Embedding 模型，
不要直接把英文模型作为中文业务默认配置。
默认模型：paraphrase-multilingual-MiniLM-L12-v2（多语言，体积较小）。
"""

from __future__ import annotations

from .schemas import Document

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class DenseRetriever:
    name = "dense"

    def __init__(self, documents: list[Document], model_name: str = DEFAULT_MODEL):
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Dense 检索需要可选依赖：pip install rag-audit-kit[dense] "
                "（sentence-transformers + numpy）。BM25 基线无需这些依赖。"
            ) from e
        self._np = np
        self.doc_ids = [d.doc_id for d in documents]
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        emb = self.model.encode([d.text for d in documents], normalize_embeddings=True)
        self.doc_emb = np.asarray(emb)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        np = self._np
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.doc_emb @ np.asarray(q_emb)
        order = np.argsort(-sims)[:top_k]
        return [(self.doc_ids[i], float(sims[i])) for i in order]


class HybridRetriever:
    """BM25 + Dense 的 RRF（Reciprocal Rank Fusion）融合。"""

    name = "hybrid"

    def __init__(self, bm25, dense, rrf_k: int = 60):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        fused: dict[str, float] = {}
        for retriever in (self.bm25, self.dense):
            # 各路多取一些候选再融合
            for rank, (doc_id, _score) in enumerate(retriever.search(query, top_k * 3), 1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]