"""text_cleaner 单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text_cleaner import clean_pages, clean_text


class TestCleanText(unittest.TestCase):
    def test_normalizes_whitespace_and_control_chars(self):
        raw = "第一行  \r\n\r\n\r\n\t第二行\u00a0内容\u200b\r第三行\x00"
        self.assertEqual(clean_text(raw), "第一行\n\n第二行 内容\n第三行")

    def test_empty_and_blank(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   \n\r\n  \t "), "")


class TestCleanPages(unittest.TestCase):
    def test_keeps_document_and_page_including_blank_pages(self):
        pages = [
            {"document": "人工智能基础.pdf", "page": 1, "text": "  A \r\n\r\n\r\n B "},
            {"document": "人工智能基础.pdf", "page": 2, "text": " \r\n "},
            {"document": "人工智能基础.pdf", "page": 3, "text": "C\u200b"},
        ]
        cleaned = clean_pages(pages)
        self.assertEqual([p["page"] for p in cleaned], [1, 2, 3])
        self.assertEqual(cleaned[0]["text"], "A\n\nB")
        self.assertEqual(cleaned[1]["text"], "")
        self.assertEqual(cleaned[2]["text"], "C")
        self.assertEqual({p["document"] for p in cleaned}, {"人工智能基础.pdf"})


if __name__ == "__main__":
    unittest.main()
