"""similarity 模块单元测试。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.similarity import (
    cosine_similarity,
    cosine_similarity_matrix,
    l2_normalize,
    top_k,
)


class TestNormalize(unittest.TestCase):
    def test_1d_and_2d(self):
        vec = np.array([3.0, 4.0], dtype=np.float32)
        np.testing.assert_allclose(l2_normalize(vec), [0.6, 0.8], atol=1e-6)

        mat = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
        norms = np.linalg.norm(l2_normalize(mat), axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-6)

    def test_zero_vector_stays_zero(self):
        np.testing.assert_allclose(l2_normalize(np.zeros(4, dtype=np.float32)), np.zeros(4))


class TestCosineSimilarity(unittest.TestCase):
    def test_basic_values(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, -a), -1.0, places=5)
        self.assertAlmostEqual(cosine_similarity(a, np.array([0.0, 1.0])), 0.0, places=5)

    def test_scale_invariant_and_zero_vector(self):
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([2.0, 4.0, 6.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0, places=5)
        self.assertEqual(cosine_similarity(a, np.zeros(3, dtype=np.float32)), 0.0)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            cosine_similarity(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            cosine_similarity(np.ones((2, 2)), np.ones((2, 2)))

    def test_matrix(self):
        a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0]], dtype=np.float32)
        sim = cosine_similarity_matrix(a, b)
        self.assertEqual(sim.shape, (2, 1))
        np.testing.assert_allclose(sim, [[1.0], [0.0]], atol=1e-6)


class TestTopK(unittest.TestCase):
    def test_descending_order_and_limit(self):
        # 选用 float32 可精确表示的数值，避免浮点误差干扰断言
        scores = np.array([0.25, 0.875, 0.5, 0.75], dtype=np.float32)
        self.assertEqual(top_k(scores, 3), [(1, 0.875), (3, 0.75), (2, 0.5)])
        self.assertEqual(len(top_k(scores, 10)), 4)

    def test_tie_is_stable_and_invalid_k(self):
        scores = np.array([0.5, 0.5, 0.1], dtype=np.float32)
        self.assertEqual([i for i, _ in top_k(scores, 2)], [0, 1])
        with self.assertRaises(ValueError):
            top_k(scores, 0)


if __name__ == "__main__":
    unittest.main()
