"""embedding 模块单元测试（依赖本地 BGE-Small 模型缓存）。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embedding import DEFAULT_QUERY_INSTRUCTION, BGEEmbedder


class TestBGEEmbedder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.embedder = BGEEmbedder(local_files_only=True)
        except OSError as exc:
            raise unittest.SkipTest(f"本地无 BGE 模型缓存，跳过：{exc}")

    def test_dimension_and_document_embeddings(self):
        self.assertEqual(self.embedder.dimension, 512)

        vectors = self.embedder.embed_documents(["第一段文本", "第二段文本"])
        self.assertEqual(vectors.shape, (2, 512))
        self.assertEqual(vectors.dtype, np.float32)
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)

    def test_empty_and_invalid_documents(self):
        empty = self.embedder.embed_documents([])
        self.assertEqual(empty.shape, (0, 512))
        self.assertEqual(empty.dtype, np.float32)
        with self.assertRaises(TypeError):
            self.embedder.embed_documents("单个字符串")

    def test_query_instruction_and_validation(self):
        raw = self.embedder.embed_query("什么是 RAG？", use_instruction=False)
        with_ins = self.embedder.embed_query("什么是 RAG？", use_instruction=True)
        self.assertEqual(raw.shape, (512,))
        self.assertEqual(raw.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(with_ins)), 1.0, places=5)
        self.assertFalse(np.allclose(raw, with_ins))
        # 已带指令前缀时不会重复拼接
        prefixed = self.embedder.embed_query(DEFAULT_QUERY_INSTRUCTION + "什么是 RAG？")
        np.testing.assert_allclose(prefixed, with_ins, atol=1e-5)
        with self.assertRaises(ValueError):
            self.embedder.embed_query("   ")


if __name__ == "__main__":
    unittest.main()
