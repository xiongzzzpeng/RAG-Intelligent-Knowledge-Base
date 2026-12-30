"""文本清洗：规范化空白与不可见字符，同时保持页码溯源不变。"""


def clean_text(text):
    """清洗单页文本。

    处理内容：
        - 统一 \\r\\n / \\r 为 \\n
        - 去除控制字符、零宽字符与 BOM
        - 将不换行空格转为普通空格，压缩行内连续空格/制表符
        - 去除行尾空白，将连续 3 个以上换行压缩为 1 个空行
        - 去除首尾空白
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    # 保留 \n，移除其余控制字符及零宽字符 / BOM
    chars = [
        ch for ch in text
        if (ch == "\n" or (ord(ch) >= 32 and ord(ch) != 127))
        and ch not in {"\u200b", "\u200c", "\u200d", "\ufeff"}
    ]
    text = "".join(chars)
    lines = [" ".join(line.split()) for line in text.split("\n")]
    text = "\n".join(lines)

    # 超过 2 个连续换行 → 保留一个空行
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def clean_pages(pages):
    """对 load_document / load_pdf 的逐页结果做清洗，原样保留 document 和 page。

    同样不丢弃空白页，保证页码与 PDF 物理页始终一一对应。
    """
    return [
        {
            "document": item["document"],
            "page": item["page"],
            "text": clean_text(item["text"]),
        }
        for item in pages
    ]
