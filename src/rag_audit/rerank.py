"""可选 Cross-Encoder Reranker 插件（依赖 rag-audit-kit[dense]）。

对基线检索器的 top-N 候选重排序，用于 Reranker 效果对比。
中文业务建议选用经过验证的多语言/中文 Cross-Encoder。
"""

from __future__ import annotations

from .schemas import Document

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankedRetriever:
    def __init__(self, base, documents: list[Document],
                 model_name: str = DEFAULT_RERANKER, candidate_k: int = 30):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "Reranker 需要可选依赖：pip install rag-audit-kit[dense]"
            ) from e
        self.base = base
        self.name = f"{base.name}+rerank"
        self.model_name = model_name
        self.candidate_k = candidate_k
        self.texts = {d.doc_id: d.text for d in documents}
        self.model = CrossEncoder(model_name)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        candidates = self.base.search(query, self.candidate_k)
        if not candidates:
            return []
        pairs = [(query, self.texts[doc_id]) for doc_id, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip((d for d, _ in candidates), scores),
                        key=lambda x: x[1], reverse=True)
        return [(d, float(s)) for d, s in ranked[:top_k]]