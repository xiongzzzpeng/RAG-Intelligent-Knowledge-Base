"""retriever 模块单元测试（依赖本地 BGE-Small 模型缓存）。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import BGEEmbedder
from src.retriever import DenseRetriever

CHUNKS = [
    {
        "chunk_id": "A.pdf-p1-c0",
        "document": "A.pdf",
        "page": 1,
        "text": "Transformer 是一种基于自注意力机制的深度学习模型。",
    },
    {
        "chunk_id": "B.pdf-p3-c0",
        "document": "B.pdf",
        "page": 3,
        "text": "今天中午食堂的红烧肉味道不错，大家都吃得很开心。",
    },
    {
        "chunk_id": "C.pdf-p2-c0",
        "document": "C.pdf",
        "page": 2,
        "text": "相邻文本块之间保留重叠，可以减少关键信息被切断的风险。",
    },
]


class TestDenseRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            embedder = BGEEmbedder(local_files_only=True)
        except OSError as exc:
            raise unittest.SkipTest(f"本地无 BGE 模型缓存，跳过：{exc}")
        cls.retriever = DenseRetriever.from_chunks(CHUNKS, embedder=embedder)

    def test_index_stats(self):
        self.assertEqual(self.retriever.dimension, 512)
        self.assertEqual(len(self.retriever.store), 3)
        self.assertEqual(
            self.retriever.store.metadatas[0],
            {
                "chunk_id": "A.pdf-p1-c0",
                "document": "A.pdf",
                "page": 1,
                "text": CHUNKS[0]["text"],
            },
        )

    def test_retrieve_returns_most_relevant_with_source(self):
        hits = self.retriever.retrieve("Transformer 模型的核心机制是什么？", top_k=3)
        self.assertEqual(len(hits), 3)
        self.assertEqual([h["rank"] for h in hits], [1, 2, 3])
        self.assertEqual(hits[0]["chunk_id"], "A.pdf-p1-c0")
        self.assertEqual(hits[0]["document"], "A.pdf")
        self.assertEqual(hits[0]["page"], 1)
        self.assertGreater(hits[0]["score"], hits[1]["score"])
        self.assertTrue(0.0 <= hits[-1]["score"] <= hits[0]["score"] <= 1.0)
        for key in ("rank", "score", "chunk_id", "document", "page", "text", "index"):
            self.assertIn(key, hits[0])

    def test_top_k_larger_than_store_and_empty_inputs(self):
        hits = self.retriever.retrieve("红烧肉好吃吗？", top_k=10)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["chunk_id"], "B.pdf-p3-c0")

        with self.assertRaises(ValueError):
            self.retriever.retrieve("  ")

        empty = DenseRetriever(embedder=BGEEmbedder(local_files_only=True))
        self.assertEqual(empty.retrieve("任意问题"), [])
        self.assertEqual(empty.index_chunks([]), 0)
        self.assertEqual(len(empty.store), 0)


if __name__ == "__main__":
    unittest.main()
