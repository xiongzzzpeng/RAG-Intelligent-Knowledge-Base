"""文档加载：支持 PDF 与 TXT，逐页返回带溯源元数据的文本。

统一输出结构（每个元素对应 PDF 的一页，或 TXT 的单个文本单元）：
    {
        "document": "人工智能基础.pdf",
        "page": 1,
        "text": "Transformer 是一种..."
    }
"""

from pathlib import Path

import pymupdf as fitz  # PyMuPDF 新版推荐 import pymupdf；fitz 是官方兼容别名

SUPPORTED_SUFFIXES = {".pdf", ".txt"}


def load_pdf(file_path):
    """用 PyMuPDF 读取 PDF，逐页提取文本。

    设计约定：
        - document 仅取文件名，不把本机绝对路径写入知识库或提示词。
        - page 为 PDF 物理页码（从 1 开始），始终等于页下标 + 1。
        - 不跳过空白页，否则页码会整体前移，导致引用指向错误的页。
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF 文件不存在：{path}")

    document = path.name
    pages = []
    try:
        with fitz.open(str(path)) as doc:
            if not doc.is_pdf:
                raise ValueError(f"不是有效的 PDF 文件：{path}")

            for page_num, page in enumerate(doc):
                text = page.get_text("text").strip()
                pages.append({
                    "document": document,
                    "page": page_num + 1,
                    "text": text,
                })
    except fitz.FileDataError as exc:
        raise ValueError(f"PDF 文件已损坏或无法解析：{path}") from exc

    return pages


def load_txt(file_path, encoding="utf-8"):
    """读取 TXT 文件，作为单个文本单元返回（page 固定为 1）。

    TXT 没有物理分页，因此引用时以 document 定位；page=1 仅用于保持
    与 PDF 一致的下游数据结构。默认 utf-8，失败时回退 gbk。
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"TXT 文件不存在：{path}")

    try:
        text = path.read_text(encoding=encoding)
    except UnicodeDecodeError:
        if encoding.lower() not in {"utf-8", "utf-8-sig"}:
            raise
        text = path.read_text(encoding="gbk")

    return [{
        "document": path.name,
        "page": 1,
        "text": text.strip(),
    }]


def load_document(file_path):
    """按扩展名自动分派到 PDF / TXT 加载器。"""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".txt":
        return load_txt(path)
    raise ValueError(f"不支持的文件类型 {suffix}（仅支持 PDF、TXT）：{path}")


def load_directory(dir_path, recursive=False):
    """加载目录下所有支持的文档，按文件名排序后合并返回。"""
    directory = Path(dir_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"目录不存在：{directory}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        (p for p in directory.glob(pattern) if p.is_file()
         and p.suffix.lower() in SUPPORTED_SUFFIXES),
        key=lambda p: str(p).lower(),
    )
    pages = []
    for file_path in files:
        pages.extend(load_document(file_path))
    return pages
