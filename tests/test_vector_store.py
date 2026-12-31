"""vector_store 模块单元测试。"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vector_store import VectorStore

METAS = [
    {"chunk_id": "a-p1-c0", "document": "A.pdf", "page": 1, "text": "甲"},
    {"chunk_id": "b-p2-c0", "document": "B.pdf", "page": 2, "text": "乙"},
    {"chunk_id": "c-p3-c0", "document": "C.pdf", "page": 3, "text": "丙"},
]


class TestVectorStore(unittest.TestCase):
    def _build(self):
        store = VectorStore()
        # 未归一化的向量也会被自动归一化
        store.add(
            np.array([
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 4.0],
            ], dtype=np.float32),
            METAS,
        )
        return store

    def test_add_and_search(self):
        store = self._build()
        self.assertEqual(len(store), 3)
        self.assertEqual(store.dimension, 3)

        hits = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["chunk_id"], "a-p1-c0")
        self.assertEqual(hits[0]["page"], 1)
        self.assertAlmostEqual(hits[0]["score"], 1.0, places=5)

        # 带噪声的查询仍应把第一个当作文档排在前面（余弦 = 0.9/√0.82 ≈ 0.9939）
        hits = store.search(np.array([0.9, 0.1, 0.0], dtype=np.float32), top_k=2)
        self.assertEqual([h["chunk_id"] for h in hits], ["a-p1-c0", "b-p2-c0"])
        self.assertAlmostEqual(hits[0]["score"], 0.9939, places=3)
        # 归一化后 L2 范数为 1
        norms = np.linalg.norm(store.vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], atol=1e-6)

    def test_empty_store_and_validation(self):
        empty = VectorStore()
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.search(np.array([1.0, 0.0], dtype=np.float32)), [])

        store = self._build()
        with self.assertRaises(ValueError):
            store.search(np.array([1.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            store.add(np.ones((1, 4), dtype=np.float32), [{}])
        with self.assertRaises(ValueError):
            store.add(np.ones((2, 3), dtype=np.float32), [{}])

    def test_add_metadata_default(self):
        store = VectorStore()
        store.add(np.ones((2, 3), dtype=np.float32))
        self.assertEqual(len(store), 2)
        self.assertEqual(store.metadatas, [{}, {}])

    def test_save_and_load_roundtrip(self):
        store = self._build()
        with tempfile.TemporaryDirectory() as tmp:
            store.save(tmp)
            self.assertTrue((Path(tmp) / "vectors.npy").is_file())
            self.assertTrue((Path(tmp) / "metadatas.json").is_file())

            loaded = VectorStore.load(tmp)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(loaded.dimension, 3)
            self.assertEqual(loaded.metadatas, METAS)
            hits = loaded.search(np.array([0.0, 0.0, 1.0], dtype=np.float32), top_k=1)
            self.assertEqual(hits[0]["chunk_id"], "c-p3-c0")
            np.testing.assert_allclose(loaded.vectors, store.vectors, atol=1e-6)

            with self.assertRaises(FileNotFoundError):
                VectorStore.load(Path(tmp) / "not_exists")


if __name__ == "__main__":
    unittest.main()
