"""text_splitter 单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.text_splitter import split_documents, split_pages, split_text


class TestSplitText(unittest.TestCase):
    def test_fixed_window_and_overlap(self):
        text = "人工智能和自然语言处理。" * 200  # 12 * 200 = 2400 字符
        self.assertEqual(len(text), 2400)

        chunks = split_text(text, chunk_size=300, overlap=50)

        self.assertEqual(len(chunks), 10)
        self.assertEqual([len(c) for c in chunks], [300] * 9 + [150])
        for prev, curr in zip(chunks, chunks[1:]):
            self.assertEqual(prev[-50:], curr[:50])
        self.assertEqual("".join(chunks[i][:250] for i in range(9)) + chunks[9], text)

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "chunk_size must be positive"):
            split_text("abc", chunk_size=0)
        with self.assertRaisesRegex(ValueError, "chunk_size must be positive"):
            split_text("abc", chunk_size=-1)
        with self.assertRaisesRegex(ValueError, "overlap must be in"):
            split_text("abc", chunk_size=10, overlap=-1)
        with self.assertRaisesRegex(ValueError, "overlap must be in"):
            split_text("abc", chunk_size=10, overlap=10)

    def test_empty_and_short_text(self):
        self.assertEqual(split_text(""), [])
        self.assertEqual(split_text("短文本", chunk_size=300, overlap=50), ["短文本"])

    def test_zero_overlap(self):
        self.assertEqual(
            split_text("abcdef", chunk_size=2, overlap=0),
            ["ab", "cd", "ef"],
        )


class TestSplitPages(unittest.TestCase):
    def test_keeps_document_and_page_without_crossing_pages(self):
        pages = [
            {"document": "人工智能基础.pdf", "page": 1, "text": "甲" * 250},
            {"document": "人工智能基础.pdf", "page": 2, "text": "乙" * 30},
        ]
        chunks = split_pages(pages, chunk_size=100, overlap=20)

        # 250 字符按 step=80 → 起点 0/80/160/240，共 4 块；第 2 页 1 块
        self.assertEqual([c["page"] for c in chunks], [1, 1, 1, 1, 2])
        self.assertEqual({c["document"] for c in chunks}, {"人工智能基础.pdf"})
        self.assertEqual(len(chunks), 5)
        self.assertEqual(chunks[0]["text"], "甲" * 100)
        self.assertEqual(chunks[-1]["text"], "乙" * 30)
        self.assertEqual(
            [c["chunk_id"] for c in chunks],
            [f"人工智能基础.pdf-p1-c{i}" for i in range(4)]
            + ["人工智能基础.pdf-p2-c0"],
        )

    def test_split_documents_alias(self):
        self.assertIs(split_documents, split_pages)


if __name__ == "__main__":
    unittest.main()
