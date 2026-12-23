"""统一 Retriever Adapter：接入客户现有 RAG 系统。

不要把 LangChain / LlamaIndex / Qdrant / Milvus / Elasticsearch / pgvector
全部写进核心评测引擎——客户只需提供一个检索函数：

    def retrieve(query: str, top_k: int) -> list[str]:
        # 调用客户自己的检索服务，返回按相关性排序的 doc_id 列表
        ...

或返回 (doc_id, score) 元组列表。两种形式都接受。

注意：客户返回的 doc_id 必须和标注集使用同一套映射。如果客户返回
Chunk ID 而标注是 Parent Document ID，需先定义 Chunk -> Parent 映射
（用 chunk_to_parent 参数传入），否则 Recall / NDCG 会失真。

正式接单建议客户在本地运行本工具，避免企业文档与查询数据外传。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, Protocol


class Retriever(Protocol):
    name: str

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]: ...


class CallableRetriever:
    """把客户提供的检索函数包装成统一接口。"""

    def __init__(
        self,
        fn: Callable[[str, int], list],
        name: str = "customer",
        chunk_to_parent: dict[str, str] | None = None,
    ):
        self.fn = fn
        self.name = name
        self.chunk_to_parent = chunk_to_parent or {}

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        raw = self.fn(query, top_k)
        results: list[tuple[str, float]] = []
        seen: set[str] = set()
        for rank, item in enumerate(raw, 1):
            if isinstance(item, (tuple, list)):
                doc_id, score = str(item[0]), float(item[1])
            else:
                doc_id, score = str(item), float(len(raw) - rank + 1)
            doc_id = self.chunk_to_parent.get(doc_id, doc_id)
            # Chunk -> Parent 映射后去重，保留最高排名
            if doc_id in seen:
                continue
            seen.add(doc_id)
            results.append((doc_id, score))
        return results[:top_k]


def load_adapter(path: str | Path, name: str = "customer") -> CallableRetriever:
    """从客户提供的 Python 文件加载检索函数。

    文件需定义 retrieve(query: str, top_k: int)，可选定义
    CHUNK_TO_PARENT: dict[str, str] 与 RETRIEVER_NAME: str。
    """
    path = Path(path)
    spec = importlib.util.spec_from_file_location("customer_adapter", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载 adapter 文件: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "retrieve"):
        raise AttributeError(f"{path} 必须定义 retrieve(query, top_k) 函数")
    return CallableRetriever(
        module.retrieve,
        name=getattr(module, "RETRIEVER_NAME", name),
        chunk_to_parent=getattr(module, "CHUNK_TO_PARENT", None),
    )