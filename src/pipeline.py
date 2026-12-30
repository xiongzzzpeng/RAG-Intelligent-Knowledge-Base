"""离线处理流水线：加载 → 清洗 → 分块 → 写入 data/processed。"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.document_loader import load_directory
from src.text_cleaner import clean_pages
from src.text_splitter import split_pages

DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"


def process_directory(
    raw_dir=DEFAULT_RAW_DIR,
    processed_dir=DEFAULT_PROCESSED_DIR,
    chunk_size=300,
    overlap=50,
    clean=True,
):
    """处理原始目录中的 PDF/TXT，返回 chunk 列表并写出结果文件。

    产出：
        - chunks.jsonl：逐行 JSON，可直接导入向量数据库
        - stats.json：文档数、页数、chunk 数与参数摘要
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    pages = load_directory(raw_dir)
    if clean:
        pages = clean_pages(pages)
    chunks = split_pages(pages, chunk_size=chunk_size, overlap=overlap)

    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    stats = {
        "raw_dir": str(raw_dir),
        "documents": len({p["document"] for p in pages}),
        "pages": len(pages),
        "chunks": len(chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "cleaned": clean,
    }
    (processed_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return chunks


def main():
    parser = argparse.ArgumentParser(description="RAG 文档加载、清洗与分块")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    chunks = process_directory(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        clean=not args.no_clean,
    )
    print(f"完成：生成 {len(chunks)} 个 chunk，输出至 {args.processed_dir}")


if __name__ == "__main__":
    main()
