# RAG Intelligent Knowledge Base

从零搭建的 RAG 知识库项目，当前已完成「文档加载 → 文本清洗 → 文本分块」的离线处理链路。所有环节都保留 `document` 与 `page`，为最终答案的引用溯源打基础。

## 目录结构

```
├── data/
│   ├── raw/                  # 原始 PDF、TXT
│   └── processed/            # 清洗、分块后的数据（chunks.jsonl / stats.json）
│
├── src/
│   ├── __init__.py
│   ├── document_loader.py    # 文档加载（PDF / TXT）
│   ├── text_cleaner.py       # 文本清洗
│   ├── text_splitter.py      # 文本分块
│   └── pipeline.py           # 加载→清洗→分块→落盘编排
│
├── tests/
│   ├── test_document_loader.py
│   ├── test_text_cleaner.py
│   └── test_text_splitter.py
│
├── experiments/
│   ├── run_chunk_experiment.py
│   └── results/              # 分块参数实验结果
│
├── scripts/
│   └── generate_sample_pdf.py # 生成中文示例 PDF
│
├── requirements.txt
└── README.md
```

## 环境准备

```bash
pip install -r requirements.txt
```

本项目已验证的解释器为 `C:\python\python3.12.1\python.exe`（该环境同时装有 faiss、sentence-transformers 等后续 RAG 依赖）。如使用其他环境，请统一用同一个 Python 解释器执行下面所有命令。

## 快速开始

把 PDF / TXT 放入 `data/raw/`，运行：

```bash
C:\python\python3.12.1\python.exe -m src.pipeline
# 或直接运行脚本
C:\python\python3.12.1\python.exe src\pipeline.py
```

即可在 `data/processed/chunks.jsonl` 得到清洗分块后的结果，每行一条 JSON。可调参数：

```bash
C:\python\python3.12.1\python.exe -m src.pipeline --chunk-size 300 --overlap 50
```

### 在代码中单独调用

```python
from src.document_loader import load_document
from src.text_cleaner import clean_pages
from src.text_splitter import split_pages

pages = clean_pages(load_document("data/raw/人工智能基础.pdf"))
chunks = split_pages(pages, chunk_size=300, overlap=50)

for chunk in chunks:
    print(f"[{chunk['document']} 第 {chunk['page']} 页] {chunk['text'][:60]}")
```

## 核心数据格式

加载与清洗阶段的逐页结构：

```json
{"document": "人工智能基础.pdf", "page": 1, "text": "Transformer 是一种..."}
```

分块后的结构（多出 `chunk_id`）：

```json
{"document": "人工智能基础.pdf", "page": 1, "chunk_id": "人工智能基础.pdf-p1-c0", "text": "..."}
```

**为什么必须保留 document 和 page：** 文本一旦脱离文档名和页码，就无法在检索片段与最终回答之间建立可核验的引用链。实现上有三条硬约定：

1. `document` 只取文件名，不把本机绝对路径写进知识库。
2. `page` 为 PDF 物理页码（从 1 开始），始终等于页下标 + 1。
3. 加载和清洗都**不跳过空白页**，否则页码会整体前移，导致引用指向错误的页；分块也**不跨页拼接**，保证一个 chunk 只归属一页。

TXT 没有物理分页，统一记为 `page = 1`，引用时以 `document` 定位；编码默认 UTF-8，失败时自动回退 GBK。

## 分块策略

当前是字符级固定窗口 baseline：`split_text(text, chunk_size=300, overlap=50)`，步长 `chunk_size - overlap`，参数校验为 `chunk_size > 0` 且 `0 <= overlap < chunk_size`。长度按 Python 字符数计算，中文一个字算 1。

已知局限：可能在词/句中间切开，尾部可能产生很短的重叠块。可用下面命令对比不同参数的表现：

```bash
C:\python\python3.12.1\python.exe experiments/run_chunk_experiment.py
```

结果写入 `experiments/results/chunk_experiment.json`。

## 测试

```bash
# 运行全部测试
C:\python\python3.12.1\python.exe -m unittest discover -s tests -v

# 也可以直接运行单个测试文件（测试文件已自带项目根目录路径注入）
C:\python\python3.12.1\python.exe tests\test_text_cleaner.py -v
```

覆盖 PDF/TXT 加载与目录遍历、空白页不错位、文本清洗、窗口重叠与全量覆盖、参数校验、分块元数据继承。

## 后续计划

- 按段落 / 句子 / 语义边界切分，替换 `split_text` 实现（接口不变）
- 向量化（embedding）与 FAISS 索引构建
- 检索 + 带引用标注的答案生成
