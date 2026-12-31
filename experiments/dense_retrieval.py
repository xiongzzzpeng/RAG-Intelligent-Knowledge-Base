"""实验：Dense Retrieval —— 把 chunk 向量化入库，检索并输出带页码来源的结果。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.retriever import DenseRetriever

PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
TOP_K = 3

QUERIES = [
    "Transformer 的核心架构是什么？",
    "RAG 为什么必须保留文档名和页码？",
    "BGE-Small 输出的向量是多少维？",
    "相邻 chunk 之间为什么要保留重叠？",
    "检索结果怎么变成带引用的回答？",
    "余弦相似度和点积是什么关系？",
]


def load_chunks():
    chunks_path = PROCESSED_DIR / "chunks.jsonl"
    if not chunks_path.is_file():
        raise FileNotFoundError(
            "缺少 data/processed/chunks.jsonl，请先运行：python -m src.pipeline"
        )
    with chunks_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    chunks = load_chunks()
    retriever = DenseRetriever.from_chunks(chunks)

    print(f"语料：{len(chunks)} 个 chunk，向量维度：{retriever.dimension}，"
          f"已入库：{len(retriever.store)} 条")
    print()

    all_results = []
    for query in QUERIES:
        hits = retriever.retrieve(query, top_k=TOP_K)
        print(f"问题：{query}")
        for hit in hits:
            snippet = hit["text"].replace("\n", " ")[:60]
            print(f"  #{hit['rank']}  score={hit['score']:.4f}  "
                  f"来源：{hit['document']} 第 {hit['page']} 页  ({hit['chunk_id']})")
            print(f"      {snippet}...")
        print()
        all_results.append({"query": query, "top_k": TOP_K, "results": hits})

    out = {
        "model": retriever.embedder.model_name,
        "dimension": retriever.dimension,
        "chunk_count": len(chunks),
        "top_k": TOP_K,
        "queries": all_results,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "dense_retrieval.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入：{out_path}")


if __name__ == "__main__":
    main()
