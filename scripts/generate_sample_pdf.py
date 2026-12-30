"""生成用于开发和测试的中文示例 PDF（2 页）。"""

from pathlib import Path
import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

PAGES = [
    [
        "人工智能基础",
        "",
        "Transformer 是一种基于自注意力机制的深度学习模型，",
        "由 Vaswani 等人于 2017 年提出。它摒弃了循环与卷积结构，",
        "依靠多头注意力捕捉任意位置间的依赖，成为大模型的核心架构。",
        "",
        "在 RAG（检索增强生成）系统中，文档解析是第一步。",
        "只有把文本与文档名称、页码一起保存，回答才可追溯、可核验。",
    ],
    [
        "向量检索与引用溯源",
        "",
        "文本分块后会被编码为向量并存入向量数据库。",
        "检索时返回 Top-K 相关片段，每个片段都应携带",
        "document 和 page 元数据。",
        "",
        "生成答案时据此标注引用来源：",
        "例如「人工智能基础.pdf 第 1 页」。",
    ],
]


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for lines in PAGES:
        page = doc.new_page()
        y = 72
        for line in lines:
            if line:
                page.insert_text((72, y), line, fontname="china-s", fontsize=11)
            y += 20
    for name in ("人工智能基础.pdf", "test.pdf"):
        doc.save(str(RAW_DIR / name))
    doc.close()
    print(f"已生成示例 PDF：{RAW_DIR / '人工智能基础.pdf'}、{RAW_DIR / 'test.pdf'}")


if __name__ == "__main__":
    main()
