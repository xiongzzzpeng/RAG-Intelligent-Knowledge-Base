"""向量存储：内存向量矩阵 + 溯源元数据，支持 Top-K 余弦检索与磁盘持久化。"""

import json
from pathlib import Path

import numpy as np

from src.similarity import l2_normalize, top_k as select_top_k


class VectorStore:
    """保存归一化向量与对应元数据（document / page / chunk_id / text）。

    检索时用点积代替余弦相似度（向量已单位化，二者等价），
    小规模语料下暴力扫描即可，后续可无缝替换为 FAISS 索引。
    """

    def __init__(self, dimension=None):
        self.dimension = dimension
        self._vectors = None  # shape (n, dimension) 的 float32 归一化向量
        self._metadatas = []

    def __len__(self):
        return len(self._metadatas)

    @property
    def vectors(self):
        return self._vectors

    @property
    def metadatas(self):
        return self._metadatas

    def add(self, vectors, metadatas=None):
        """追加向量及其元数据；向量会自动做 L2 归一化。"""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            if arr.size == 0:
                return
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"vectors 必须是一维或二维数组，收到 {arr.ndim} 维")
        if arr.shape[0] == 0:
            return

        if metadatas is None:
            metadatas = [{} for _ in range(arr.shape[0])]
        metadatas = list(metadatas)
        if len(metadatas) != arr.shape[0]:
            raise ValueError(
                f"vectors 与 metadatas 数量不一致：{arr.shape[0]} vs {len(metadatas)}"
            )

        if self.dimension is None:
            self.dimension = arr.shape[1]
        elif arr.shape[1] != self.dimension:
            raise ValueError(
                f"向量维度不一致：期望 {self.dimension}，收到 {arr.shape[1]}"
            )

        arr = l2_normalize(arr)
        self._vectors = arr if self._vectors is None else np.vstack([self._vectors, arr])
        self._metadatas.extend(dict(m) for m in metadatas)

    def search(self, query_vector, top_k=5):
        """返回与查询向量最相似的 Top-K 条记录（含 score 与元数据）。"""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(self) == 0:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self.dimension:
            raise ValueError(
                f"查询向量维度不匹配：期望 ({self.dimension},)，收到 {query.shape}"
            )

        scores = self._vectors @ l2_normalize(query)
        results = []
        for index, score in select_top_k(scores, min(top_k, len(self))):
            item = dict(self._metadatas[index])
            item["index"] = index
            item["score"] = round(score, 6)
            results.append(item)
        return results

    def save(self, directory):
        """把向量与元数据写入目录（vectors.npy + metadatas.json）。"""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        vectors = (
            self._vectors
            if self._vectors is not None
            else np.zeros((0, self.dimension or 0), dtype=np.float32)
        )
        np.save(directory / "vectors.npy", vectors)
        payload = {
            "dimension": self.dimension,
            "count": len(self),
            "metadatas": self._metadatas,
        }
        (directory / "metadatas.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory):
        """从目录恢复 VectorStore。"""
        directory = Path(directory)
        vectors_path = directory / "vectors.npy"
        meta_path = directory / "metadatas.json"
        if not vectors_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"向量存储文件不存在（需要 vectors.npy 与 metadatas.json）：{directory}"
            )

        vectors = np.load(vectors_path).astype(np.float32)
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(dimension=payload.get("dimension"))
        if vectors.size > 0:
            store._vectors = vectors
        store._metadatas = payload.get("metadatas", [])
        return store
