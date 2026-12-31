"""实验：用 BGE-Small 把一句话编码成向量，观察维度、数据类型与数值。"""

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS_DIR = Path(__file__).resolve().parent / "results"

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
SENTENCE = "RAG 的答案必须能够溯源到原文的文档名和页码。"

SIMILARITY_SENTENCES = [
    SENTENCE,
    "生成答案时要标注引用来自哪份文档、第几页。",
    "今天中午食堂的红烧肉味道不错。",
]


def load_model():
    """优先用本地缓存，未下载时再联网拉取。"""
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    except OSError:
        return SentenceTransformer(MODEL_NAME)


def main():
    model = load_model()
    print(f"模型：{MODEL_NAME}")
    print(f"向量维度：{model.get_embedding_dimension()}")
    print(f"最大输入长度：{model.max_seq_length}")
    print()

    vector = model.encode(SENTENCE, normalize_embeddings=True, show_progress_bar=False)

    print(f"句子：{SENTENCE}")
    print(f"向量类型：{type(vector).__name__}")
    print(f"向量 shape：{vector.shape}")
    print(f"向量 dtype：{vector.dtype}")
    print(f"前 16 个数值：{np.round(vector[:16], 6).tolist()}")
    print(f"最后 4 个数值：{np.round(vector[-4:], 6).tolist()}")
    print(f"最小值：{vector.min():.6f}，最大值：{vector.max():.6f}")
    print(f"均值：{vector.mean():.6f}，标准差：{vector.std():.6f}")
    print(f"L2 范数：{np.linalg.norm(vector):.6f}")
    print(f"负值个数：{int((vector < 0).sum())}，零值个数：{int((vector == 0).sum())}")
    print()

    # 观察向量是否表达语义：与两句相近 / 不相近的话做余弦相似度对比
    embeddings = model.encode(
        SIMILARITY_SENTENCES, normalize_embeddings=True, show_progress_bar=False
    )
    similarities = embeddings @ embeddings[0]
    print("余弦相似度（以第一句为基准，已归一化，点积即余弦）：")
    for sentence, score in zip(SIMILARITY_SENTENCES, similarities):
        print(f"  {score:.4f}  {sentence}")

    result = {
        "model": MODEL_NAME,
        "sentence": SENTENCE,
        "dimension": int(vector.shape[0]),
        "shape": list(vector.shape),
        "dtype": str(vector.dtype),
        "l2_norm": round(float(np.linalg.norm(vector)), 6),
        "min": round(float(vector.min()), 6),
        "max": round(float(vector.max()), 6),
        "mean": round(float(vector.mean()), 6),
        "std": round(float(vector.std()), 6),
        "first_16_values": [round(float(v), 6) for v in vector[:16]],
        "similarity_demo": [
            {"sentence": s, "cosine": round(float(score), 4)}
            for s, score in zip(SIMILARITY_SENTENCES, similarities)
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "bge_embedding.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入：{out_path}")


if __name__ == "__main__":
    main()
