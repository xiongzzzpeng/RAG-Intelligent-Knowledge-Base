"""实验：用 BGE-Small 分词器处理中文文本，观察 Token、Token ID 与 Token 数量。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS_DIR = Path(__file__).resolve().parent / "results"

from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
TEXT = "RAG（检索增强生成）把文档切成片段，再用 BGE 向量检索找出最相关的上下文。"


def load_tokenizer():
    """优先用本地缓存，未下载时再联网拉取。"""
    try:
        return AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(MODEL_NAME)


def main():
    tokenizer = load_tokenizer()
    encoded = tokenizer(TEXT)
    input_ids = encoded["input_ids"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    content_tokens = tokenizer.tokenize(TEXT)

    print(f"模型：{MODEL_NAME}")
    print(f"词表大小：{tokenizer.vocab_size}")
    print(f"原文：{TEXT}")
    print(f"原文字符数：{len(TEXT)}")
    print(f"Token 数量（含 [CLS] / [SEP]）：{len(input_ids)}")
    print(f"Token 数量（仅正文，不含特殊符号）：{len(content_tokens)}")
    print(f"特殊符号：[CLS]={tokenizer.cls_token_id}, [SEP]={tokenizer.sep_token_id}, "
          f"[PAD]={tokenizer.pad_token_id}, [UNK]={tokenizer.unk_token_id}")
    print()
    print(f"{'序号':<6}{'Token':<12}{'Token ID':<10}")
    print("-" * 32)
    for index, (token, token_id) in enumerate(zip(tokens, input_ids)):
        print(f"{index:<8}{token:<14}{token_id:<10}")

    print()
    print("input_ids 前 10 个：", input_ids[:10])
    print(f"attention_mask 长度：{len(encoded['attention_mask'])}，求和：{sum(encoded['attention_mask'])}")

    unk_tokens = [t for t in tokens if t == tokenizer.unk_token]
    print(f"被切成 [UNK] 的数量：{len(unk_tokens)}")

    # 对比：大写英文与转小写后的分词差异
    lowercase_text = TEXT.lower()
    lowercase_ids = tokenizer(lowercase_text)["input_ids"]
    lowercase_unk = sum(
        1 for t in tokenizer.convert_ids_to_tokens(lowercase_ids) if t == tokenizer.unk_token
    )
    print(f"原文转小写后 Token 数：{len(lowercase_ids)}，[UNK] 数量：{lowercase_unk}")

    result = {
        "model": MODEL_NAME,
        "vocab_size": tokenizer.vocab_size,
        "text": TEXT,
        "char_count": len(TEXT),
        "token_count_with_special": len(input_ids),
        "token_count_without_special": len(content_tokens),
        "unk_count": len(unk_tokens),
        "lowercase_text": lowercase_text,
        "lowercase_token_count": len(lowercase_ids),
        "lowercase_unk_count": lowercase_unk,
        "tokens": [
            {"index": i, "token": t, "id": tid}
            for i, (t, tid) in enumerate(zip(tokens, input_ids))
        ],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "bge_tokenization.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入：{out_path}")


if __name__ == "__main__":
    main()
