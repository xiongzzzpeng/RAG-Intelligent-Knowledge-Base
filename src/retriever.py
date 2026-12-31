"""Dense Retrieval：把 chunk 向量化入库，并按问题检索最相关的片段。"""

from src.embedding import BGEEmbedder
from src.vector_store import VectorStore


class DenseRetriever:
    """基于 BGE 向量与余弦相似度的检索器。

    入库时编码 chunk["text"]，并把 document / page / chunk_id 一起存入向量存储，
    保证检索结果可以直接用于答案引用溯源。
    """

    def __init__(self, embedder=None, store=None):
        self.embedder = embedder or BGEEmbedder()
        self.store = store if store is not None else VectorStore()

    @property
    def dimension(self):
        return self.embedder.dimension

    def index_chunks(self, chunks, batch_size=32):
        """向量化并写入一批 chunk，返回入库数量。"""
        chunks = list(chunks)
        if not chunks:
            return 0

        vectors = self.embedder.embed_documents(
            [chunk["text"] for chunk in chunks], batch_size=batch_size
        )
        metadatas = [
            {
                "chunk_id": chunk.get("chunk_id", f"chunk-{i}"),
                "document": chunk["document"],
                "page": chunk["page"],
                "text": chunk["text"],
            }
            for i, chunk in enumerate(chunks)
        ]
        self.store.add(vectors, metadatas)
        return len(chunks)

    @classmethod
    def from_chunks(cls, chunks, embedder=None, batch_size=32):
        """一步完成构建：向量化 + 入库。"""
        retriever = cls(embedder=embedder)
        retriever.index_chunks(chunks, batch_size=batch_size)
        return retriever

    def retrieve(self, query, top_k=5):
        """检索与问题最相关的 Top-K 片段，按相似度降序返回。

        每条结果包含 rank、score、chunk_id、document、page、text、index。
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不能为空")
        if len(self.store) == 0:
            return []

        query_vector = self.embedder.embed_query(query)
        hits = self.store.search(query_vector, top_k=top_k)
        return [{"rank": rank, **hit} for rank, hit in enumerate(hits, start=1)]
