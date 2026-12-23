# RAG Audit Kit

Production-oriented RAG Evaluation Toolkit —— 面向已上线 RAG 系统的企业，提供**可复现的检索质量评测、失败定位与可交付的诊断报告**。

English version: [README_EN.md](README_EN.md)

> 定位：不是另一个 RAG 框架，而是兼容客户现有 RAG 系统的评测与诊断工具。
> 第一版聚焦离线**检索**质量；Faithfulness / Answer Correctness 等生成质量指标属第二阶段。

## 架构

```
Customer Dataset (documents.jsonl / queries.jsonl 分级标注)
        │
        ▼
Retrievers:  BM25（内置基线） │ Dense（可选插件） │ Hybrid RRF（可选） │ Customer Adapter
        │                                    可选 Cross-Encoder Reranker
        ▼
Evaluation Engine:  Recall@K / Precision@K / NDCG@K / MRR（Query 等权宏平均）
        │
        ▼
Analyzer:  失败分类（no_hit / rank_low / partial_hit）+ 规则诊断 + Baseline 对比
        │
        ▼
Reporter:  audit.html（客户报告） │ audit.json │ per_query.csv │ failure_analysis.csv
```

四层分离：**Retriever / Evaluator / Analyzer / Reporter**。接入 Elasticsearch、Milvus、Qdrant 或自研检索服务时只需新增 Adapter，不改评测引擎。

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -e .[dev]

pytest                        # 运行自动化测试
rag-audit                     # BM25 基线评测示例数据，生成 reports/
```

打开 `reports/audit.html` 查看：指标汇总、自动诊断、失败 Query 明细、优化建议。

### 可选：Dense / Hybrid / Reranker 对比

```bash
pip install -e .[dense]       # 需下载 Embedding 模型
rag-audit --retrievers bm25,dense,hybrid
rag-audit --retrievers bm25 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2
```

中文业务请使用经过验证的中文/多语言 Embedding 模型（默认 `paraphrase-multilingual-MiniLM-L12-v2`），不要把英文模型当作中文默认配置。

### 接入客户自己的检索系统（关键能力）

客户提供一个 Python 文件（参见 `examples/customer_adapter.py`）：

```python
def retrieve(query: str, top_k: int) -> list[str]:
    # 调用客户线上检索服务，返回排序后的 doc_id
    ...

# 可选：Chunk ID -> Parent Document ID 映射
CHUNK_TO_PARENT = {"chunk_001": "doc_a"}
```

```bash
rag-audit --retrievers bm25 --adapter customer_adapter.py
```

这样评测结果代表**客户真实检索链路**，而不是工具自带的检索库。建议客户在本地运行，企业文档与查询数据不出客户环境。

## 数据格式

`documents.jsonl`：
```json
{"doc_id": "d01", "text": "……", "metadata": {"type": "policy"}}
```

`queries.jsonl`（**分级相关性标注**，NDCG 才有意义）：
```json
{"query_id": "q01", "text": "……", "relevant_docs": {"d01": 3, "d04": 1}, "category": "退换货"}
```

等级：3 高度相关 / 2 相关 / 1 部分相关 / 未标注 = 不相关。

## 指标口径（写进客户报告）

| 指标 | 口径 |
| --- | --- |
| Recall@K | top-K 命中的相关文档数 / 标注相关文档总数 |
| Precision@K | **分母固定为 K**（返回不足 K 条也一样，保证跨检索器口径一致） |
| NDCG@K | 增益 2^grade−1，折扣 log2(rank+1)，理想序取标注等级降序 |
| MRR | 首个相关文档排名倒数（返回列表内） |
| 汇总 | Query 等权宏平均；无标注相关文档的 Query 跳过 |

## 诚实声明

- 内置 BM25 使用**字符级中文分词**，仅为可运行基线，不代表企业中文 RAG 最佳实践；
- 自动诊断阈值是 **Demo 默认值**，正式项目须按客户标注集与业务容忍度校准；
- 自动评测发现异常，**根因须结合原始文档与人工检查确认**（`failure_analysis.csv` 留有人工确认列）;
- `data/` 为演示数据，不是真实业务评测集；示例报告中的数字来自演示数据。

## 路线图

- **P0（首单）**：Baseline 对比 ✅、客户 Adapter ✅、逐 Query 失败分析 ✅、HTML/CSV 报告 ✅、数据映射校验 ✅
- **P1**：Chunking 策略对比、多 Embedding 对比、查询类型分组统计、Bootstrap 置信区间、显著性检验
- **P2（SaaS 化，暂不开发）**：服务端 API、多租户、任务队列、定时评测、历史版本比较、私有化部署

## License

独立开发，未使用任何雇主内部代码、数据、Prompt 或架构文档。