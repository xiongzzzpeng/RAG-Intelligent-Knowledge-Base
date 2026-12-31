"""相似度计算：向量归一化、余弦相似度与 Top-K 选择。"""

import numpy as np


def l2_normalize(vectors, eps=1e-12):
    """把向量或向量矩阵按行归一化为单位长度（float32）。

    兼容一维向量与二维矩阵；零向量保持原样，避免除零产生 NaN。
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > eps else arr
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe = np.where(norms > eps, norms, 1.0)
        return arr / safe
    raise ValueError(f"仅支持一维或二维向量，收到 {arr.ndim} 维")


def cosine_similarity(a, b):
    """计算两个一维向量的余弦相似度，返回 float，范围 [-1, 1]。

    零向量与任何向量的相似度定义为 0.0。
    """
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if va.ndim != 1 or vb.ndim != 1:
        raise ValueError("cosine_similarity 仅接受一维向量")
    if va.shape != vb.shape:
        raise ValueError(f"向量维度不一致：{va.shape} vs {vb.shape}")

    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def cosine_similarity_matrix(a, b):
    """计算两组向量的两两余弦相似度，返回 shape=(len(a), len(b)) 的矩阵。"""
    ma = np.asarray(a, dtype=np.float32)
    mb = np.asarray(b, dtype=np.float32)
    if ma.ndim == 1:
        ma = ma.reshape(1, -1)
    if mb.ndim == 1:
        mb = mb.reshape(1, -1)
    if ma.ndim != 2 or mb.ndim != 2:
        raise ValueError("cosine_similarity_matrix 仅接受一维或二维数组")
    if ma.shape[1] != mb.shape[1]:
        raise ValueError(f"向量维度不一致：{ma.shape[1]} vs {mb.shape[1]}")
    return l2_normalize(ma) @ l2_normalize(mb).T


def top_k(scores, k):
    """按分数降序返回前 k 个 (下标, 分数)；k 超过长度时返回全部。"""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError("scores 必须是一维数组")
    if k <= 0:
        raise ValueError("k must be positive")
    order = np.argsort(-arr, kind="stable")[:k]
    return [(int(i), float(arr[i])) for i in order]
