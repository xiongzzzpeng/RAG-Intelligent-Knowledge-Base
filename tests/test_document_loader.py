"""document_loader 单元测试。"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf as fitz

from src.document_loader import load_directory, load_document, load_pdf, load_txt

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = ROOT / "data" / "raw" / "人工智能基础.pdf"


class TestLoadPdf(unittest.TestCase):
    def test_returns_document_page_and_text(self):
        pages = load_pdf(SAMPLE_PDF)

        self.assertEqual(len(pages), 2)
        self.assertEqual([p["page"] for p in pages], [1, 2])
        self.assertEqual({p["document"] for p in pages}, {"人工智能基础.pdf"})
        self.assertEqual(set(pages[0].keys()), {"document", "page", "text"})
        self.assertIn("Transformer", pages[0]["text"])
        self.assertIn("自注意力", pages[0]["text"])
        self.assertIn("2017 年提出", pages[0]["text"])
        self.assertIn("引用溯源", pages[1]["text"])

    def test_blank_page_does_not_shift_page_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "空白页测试.pdf"
            doc = fitz.open()
            doc.new_page().insert_text((72, 72), "第一页", fontname="china-s")
            doc.new_page()  # 空白页
            doc.new_page().insert_text((72, 72), "第三页", fontname="china-s")
            doc.save(str(pdf_path))
            doc.close()

            pages = load_pdf(pdf_path)
            self.assertEqual([p["page"] for p in pages], [1, 2, 3])
            self.assertEqual(pages[1]["document"], "空白页测试.pdf")
            self.assertEqual(pages[1]["text"], "")
            self.assertIn("第三页", pages[2]["text"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_pdf("data/raw/not_exists.pdf")


class TestLoadTxtAndDispatch(unittest.TestCase):
    def test_load_txt_utf8_and_gbk_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            utf8_path = Path(tmp) / "笔记.txt"
            utf8_path.write_text("  RAG 由检索与生成组成。  ", encoding="utf-8")
            result = load_txt(utf8_path)
            self.assertEqual(result, [{
                "document": "笔记.txt",
                "page": 1,
                "text": "RAG 由检索与生成组成。",
            }])

            gbk_path = Path(tmp) / "旧编码.txt"
            gbk_path.write_text("中文 GBK 编码", encoding="gbk")
            self.assertEqual(load_txt(gbk_path)[0]["text"], "中文 GBK 编码")

    def test_load_document_dispatch(self):
        pdf_pages = load_document(SAMPLE_PDF)
        self.assertEqual(pdf_pages[0]["document"], "人工智能基础.pdf")
        with self.assertRaises(ValueError):
            load_document("data/raw/image.png")

    def test_load_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "b.txt").write_text("乙", encoding="utf-8")
            (Path(tmp) / "a.txt").write_text("甲", encoding="utf-8")
            (Path(tmp) / "ignore.md").write_text("忽略", encoding="utf-8")
            pages = load_directory(tmp)
            self.assertEqual([p["document"] for p in pages], ["a.txt", "b.txt"])

        with self.assertRaises(FileNotFoundError):
            load_directory("data/not_exists")


if __name__ == "__main__":
    unittest.main()
