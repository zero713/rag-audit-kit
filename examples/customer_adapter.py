"""客户检索适配器示例。

正式接单时，把 retrieve() 换成调用客户线上检索服务
（LangChain / LlamaIndex / Qdrant / Milvus / Elasticsearch / pgvector / 自研）。
本示例用本地 stub 模拟，便于演示接入方式。
"""

RETRIEVER_NAME = "customer_system"

# 客户返回 Chunk ID 而标注用 Parent Document ID 时，在此定义映射
CHUNK_TO_PARENT = {
    # "chunk_001": "d01",
}


def retrieve(query: str, top_k: int) -> list[str]:
    """调用客户检索服务，返回按相关性排序的 doc_id（或 Chunk ID）列表。

    示例实现：requests.post("http://customer-rag/search", json={...})
    这里用关键词命中模拟。
    """
    import json
    from pathlib import Path

    data_dir = Path(__file__).resolve().parent.parent / "data"
    docs = [json.loads(line) for line in
            (data_dir / "documents.jsonl").read_text(encoding="utf-8").splitlines() if line]
    scored = []
    for d in docs:
        overlap = sum(1 for ch in set(query) if ch in d["text"])
        if overlap:
            scored.append((d["doc_id"], overlap))
    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in scored[:top_k]]