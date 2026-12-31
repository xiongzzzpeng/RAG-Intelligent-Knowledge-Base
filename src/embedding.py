"""文本向量化：封装 BGE-Small（BAAI/bge-small-zh-v1.5）。"""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
# BGE v1.5 官方推荐：短问题检索长段落时，在问题前加该指令；文档端不加
DEFAULT_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def _load_model(model_name, local_files_only):
    """优先读本地缓存，未命中时再联网下载（可通过 local_files_only 强制离线）。"""
    if local_files_only:
        return SentenceTransformer(model_name, local_files_only=True)
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name)


class BGEEmbedder:
    """把文本编码成 BGE-Small 向量（512 维、float32、默认归一化）。"""

    def __init__(
        self,
        model_name=MODEL_NAME,
        query_instruction=DEFAULT_QUERY_INSTRUCTION,
        local_files_only=False,
    ):
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.model = _load_model(model_name, local_files_only)
        self.dimension = int(self.model.get_embedding_dimension())

    def embed_documents(self, texts, batch_size=32, normalize=True):
        """批量编码文档片段，返回 shape=(len(texts), dimension) 的 float32 数组。"""
        if isinstance(texts, str):
            raise TypeError("texts 应为字符串列表，单个文本请传入 [text]")
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text, use_instruction=True, normalize=True):
        """编码单条查询，返回 shape=(dimension,) 的 float32 向量。

        use_instruction=True 时自动拼接 BGE 检索指令前缀，适用于"短问题查长段落"。
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("查询文本不能为空")
        if use_instruction and self.query_instruction and not text.startswith(
            self.query_instruction
        ):
            text = f"{self.query_instruction}{text}"

        vector = self.model.encode(
            [text],
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vector[0], dtype=np.float32)
