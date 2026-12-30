"""分块参数对比实验：把结果写入 experiments/results/。"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.document_loader import load_directory
from src.text_cleaner import clean_pages
from src.text_splitter import split_pages

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

COMBINATIONS = [
    (200, 40),
    (300, 50),
    (300, 100),
    (500, 50),
]


def main():
    pages = clean_pages(load_directory(RAW_DIR))
    results = []
    for chunk_size, overlap in COMBINATIONS:
        chunks = split_pages(pages, chunk_size=chunk_size, overlap=overlap)
        lengths = [len(c["text"]) for c in chunks]
        results.append({
            "chunk_size": chunk_size,
            "overlap": overlap,
            "chunk_count": len(chunks),
            "avg_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
            "min_length": min(lengths) if lengths else 0,
            "max_length": max(lengths) if lengths else 0,
            "short_chunks_under_20": sum(1 for n in lengths if n < 20),
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "chunk_experiment.json"
    out_path.write_text(
        json.dumps({"source_pages": len(pages), "results": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"实验完成，结果写入 {out_path}")
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
