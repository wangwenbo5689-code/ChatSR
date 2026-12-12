"""个人知识库结构化解析与分块器。

针对个人文稿、Markdown 笔记、技术文档、Word 与 PDF 资料设计：
1. 标题层级面包屑追踪（如 `# 架构 > ## 缓存策略` → `架构 > 缓存策略`），保留上下文定位；
2. 代码块（```...```）与 Markdown 表格作为原子块保护，绝不在块中间截断；
3. 超长正文按段落/句子边界切分并保留重叠窗口；
4. 为每个分块生成 Contextual Embedding 前缀（标题 + 分类 + 路径），同时保留纯净展示正文。
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

SUPPORTED_PERSONAL_EXTS: tuple[str, ...] = (
    ".md",
    ".markdown",
    ".txt",
    ".pdf",
    ".docx",
    ".tex",
    ".py",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
)

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+")


def extract_text_from_bytes(filename: str, raw: bytes) -> str:
    """根据扩展名提取纯文本 / Markdown，保留标题与表格结构。"""
    ext = Path(filename or "").suffix.lower()
    if ext == ".docx":
        return _extract_docx(raw)
    if ext == ".pdf":
        return _extract_pdf(raw)
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx(raw: bytes) -> str:
    try:
        from docx import Document  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("未安装 python-docx，无法解析 .docx 文件") from exc

    doc = Document(io.BytesIO(raw))
    lines: list[str] = []
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style_name = str(getattr(getattr(para, "style", None), "name", "") or "").lower()
        if "heading 1" in style_name or style_name == "title":
            lines.append(f"# {text}")
        elif "heading 2" in style_name:
            lines.append(f"## {text}")
        elif "heading 3" in style_name:
            lines.append(f"### {text}")
        elif "heading 4" in style_name:
            lines.append(f"#### {text}")
        else:
            lines.append(text)
    for table in doc.tables:
        rows_md: list[str] = []
        for r_idx, row in enumerate(table.rows):
            cells = [" ".join((c.text or "").split()).replace("|", "\\|") for c in row.cells]
            rows_md.append("| " + " | ".join(cells) + " |")
            if r_idx == 0:
                rows_md.append("| " + " | ".join("---" for _ in cells) + " |")
        if rows_md:
            lines.append("\n".join(rows_md))
    return "\n\n".join(lines).strip()


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("未安装 pypdf，无法解析 .pdf 文件") from exc

    reader = PdfReader(io.BytesIO(raw))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## 第 {idx} 页\n\n{text}")
    return "\n\n".join(pages).strip()


def _split_blocks(text: str) -> list[dict[str, Any]]:
    """把文本拆成带 heading_path 的原子块（heading / code / table / prose）。"""
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    blocks: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []

    def current_path() -> str:
        return " > ".join(title for _, title in heading_stack) if heading_stack else "正文"

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # 1) Markdown 标题
        h_match = _HEADING_RE.match(stripped)
        if h_match:
            level = len(h_match.group(1))
            title = h_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            i += 1
            continue

        # 2) 围栏代码块（原子保护）
        f_match = _FENCE_RE.match(line)
        if f_match:
            fence = f_match.group(1)
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if lines[i].strip().startswith(fence):
                    i += 1
                    break
                i += 1
            blocks.append(
                {
                    "kind": "code",
                    "heading_path": current_path(),
                    "text": "\n".join(code_lines).strip(),
                }
            )
            continue

        # 3) Markdown 表格（原子保护）
        if stripped.startswith("|") and i + 1 < n and "|" in lines[i + 1]:
            tbl_lines = [line]
            i += 1
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            blocks.append(
                {
                    "kind": "table",
                    "heading_path": current_path(),
                    "text": "\n".join(tbl_lines).strip(),
                }
            )
            continue

        # 4) 普通段落（遇到空行、标题、代码块或表格停止）
        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_stripped = nxt.strip()
            if (
                not nxt_stripped
                or _HEADING_RE.match(nxt_stripped)
                or _FENCE_RE.match(nxt)
                or (nxt_stripped.startswith("|") and i + 1 < n and "|" in lines[i + 1])
            ):
                break
            para_lines.append(nxt)
            i += 1
        para_text = "\n".join(para_lines).strip()
        if para_text:
            blocks.append(
                {
                    "kind": "prose",
                    "heading_path": current_path(),
                    "text": para_text,
                }
            )
    return blocks


def _split_long_prose(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # 无明显句号时按固定窗口 + 重叠切分
        step = max(120, target_chars - overlap_chars)
        return [text[pos : pos + target_chars].strip() for pos in range(0, len(text), step) if text[pos : pos + target_chars].strip()]

    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        if buf and buf_len + len(sent) + 1 > target_chars:
            pieces.append(" ".join(buf))
            # 保留尾部重叠句子
            overlap_buf: list[str] = []
            overlap_len = 0
            for prev in reversed(buf):
                if overlap_len + len(prev) + 1 > overlap_chars:
                    break
                overlap_buf.insert(0, prev)
                overlap_len += len(prev) + 1
            buf = overlap_buf
            buf_len = overlap_len
        buf.append(sent)
        buf_len += len(sent) + 1
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def chunk_personal_document(
    text: str,
    *,
    title: str,
    category: str = "通用笔记",
    target_chars: int = 520,
    overlap_chars: int = 80,
) -> list[dict[str, Any]]:
    """将个人文稿按结构切分为带面包屑路径与 Contextual 前缀的分块。"""
    clean_title = str(title or "未命名文稿").strip()
    clean_category = str(category or "通用笔记").strip()
    raw_blocks = _split_blocks(text)
    if not raw_blocks:
        stripped = str(text or "").strip()
        if not stripped:
            return []
        raw_blocks = [{"kind": "prose", "heading_path": "正文", "text": stripped}]

    # 先将超长 prose 拆成子块，code / table 保持原子性
    atomic_units: list[dict[str, str]] = []
    for blk in raw_blocks:
        if blk["kind"] == "prose" and len(blk["text"]) > target_chars:
            for piece in _split_long_prose(blk["text"], target_chars, overlap_chars):
                atomic_units.append({"heading_path": blk["heading_path"], "text": piece})
        else:
            atomic_units.append({"heading_path": blk["heading_path"], "text": blk["text"]})

    # 同 heading_path 下的相邻短块合并到 target_chars 以内
    merged: list[dict[str, str]] = []
    for unit in atomic_units:
        if (
            merged
            and merged[-1]["heading_path"] == unit["heading_path"]
            and len(merged[-1]["text"]) + len(unit["text"]) + 2 <= target_chars
        ):
            merged[-1]["text"] = f"{merged[-1]['text']}\n\n{unit['text']}"
        else:
            merged.append(dict(unit))

    chunks: list[dict[str, Any]] = []
    for idx, item in enumerate(merged):
        body = item["text"].strip()
        if not body:
            continue
        heading_path = item["heading_path"]
        indexed_text = (
            f"【个人资料：{clean_title} | 分类：{clean_category} | 位置：{heading_path}】\n{body}"
        )
        chunks.append(
            {
                "chunk_index": idx,
                "heading_path": heading_path,
                "text": body,
                "indexed_text": indexed_text,
                "char_count": len(body),
            }
        )
    return chunks
