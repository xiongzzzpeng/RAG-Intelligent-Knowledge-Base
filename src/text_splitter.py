"""文本分块：字符级固定窗口（baseline）。

后续可替换为按段落、句子或语义边界切分，接口保持不变。
"""


def split_text(text, chunk_size=300, overlap=50):
    """用固定长度滑窗把文本切成 chunk，相邻 chunk 保留 overlap 个字符。

    Args:
        text: 待切分文本，长度按 Python 字符数计算（中文一个字算 1）。
        chunk_size: 单个 chunk 的最大字符数，必须 > 0。
        overlap: 相邻 chunk 的重叠字符数，必须满足 0 <= overlap < chunk_size。

    Returns:
        字符串列表。
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if chunk:
            chunks.append(chunk)
    return chunks


def split_pages(pages, chunk_size=300, overlap=50):
    """对逐页结果切块，并继承 document / page 溯源元数据。

    逐页独立切分，不跨页拼接：每个 chunk 只对应一页，引用位置始终精确。
    """
    chunks = []
    for item in pages:
        for index, piece in enumerate(split_text(item["text"], chunk_size, overlap)):
            chunks.append({
                "document": item["document"],
                "page": item["page"],
                "chunk_id": f"{item['document']}-p{item['page']}-c{index}",
                "text": piece,
            })
    return chunks


# 对 TXT / PDF 统一入口的语义别名
split_documents = split_pages
