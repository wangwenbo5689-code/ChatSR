"""从文献首屏内容中提取真实标题。

文献清单与向量库的 ``paper_title`` 都需要真实论文标题，而不是文件名。
本模块从 Docling 首页标题或 PDF / DOCX 首屏文本推断标题，供展示层与
分层索引共同使用；标题本身不参与正文向量化。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

NOISE_PATTERNS = (
    re.compile(r"^provided proper attribution", re.I),
    re.compile(r"^reproduce the tables and figures", re.I),
    re.compile(r"^scholarly works", re.I),
    re.compile(r"^published as a conference paper", re.I),
    re.compile(r"^preprint", re.I),
    re.compile(r"^under review", re.I),
    re.compile(r"^arxiv", re.I),
    re.compile(r"^doi", re.I),
    re.compile(r"^copyright", re.I),
    re.compile(r"^©", re.I),
    re.compile(r"^all rights reserved", re.I),
)

AUTHOR_SIGNAL = re.compile(
    r"@|\*|∗|†|‡|§|\{[^}]*\}|university|institute|college|research|laboratory|department|"
    r"google|openai|microsoft|meta ai|brain team|team\b|inc\.|corp\.|ltd\.|berkeley|mit|cmu",
    re.I,
)

LOWERCASE_WORDS = re.compile(
    r"\b(of|for|the|and|in|on|with|to|a|an|via|using|from|by|is|are|"
    r"through|towards|toward|into|over|under|between)\b",
    re.I,
)

CONNECTOR_END = re.compile(
    r"(\b(of|for|the|and|in|on|with|to|a|an|via|using|from|by|into|over|under|between|"
    r"through|towards|toward|at|as|or|nor|but)\b|:)\s*$",
    re.I,
)

SECTION_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*|[IVXLC]+)\.?\s+\S")
GENERIC_HEADINGS = {
    "document",
    "abstract",
    "a b s t r a c t",
    "contents",
    "table of contents",
    "preprint",
    "references",
    "bibliography",
}

SMALL_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
    "nor", "of", "on", "onto", "or", "over", "per", "so", "the", "to",
    "up", "via", "with",
}


def _looks_like_author_line(line: str, *, previous: str = "") -> bool:
    """判断一行是否更像作者/单位，而不是标题。"""
    if AUTHOR_SIGNAL.search(line):
        return True
    if line.count(",") >= 3:
        return True
    if previous and CONNECTOR_END.search(previous):
        return False
    if previous and re.fullmatch(r"[A-Z][\w.'’-]*(\s+[A-Z][\w.'’-]*){1,2}", line):
        return True
    words = line.split()
    if len(words) < 3:
        return False
    caps = sum(1 for word in words if word[:1].isupper())
    if caps >= 3 and not LOWERCASE_WORDS.search(line) and len(words) <= 12:
        # 首行没有上文时优先当作标题，避免单行标题被作者启发式吞掉。
        return bool(previous)
    return False


def _title_from_lines(lines: Iterable[str]) -> str:
    kept: list[str] = []
    for raw in list(lines)[:14]:
        line = " ".join(raw.split())
        if not line:
            continue
        if any(pattern.search(line) for pattern in NOISE_PATTERNS):
            continue
        if re.fullmatch(r"\d{1,3}", line):
            continue
        if line.strip().lower() in GENERIC_HEADINGS:
            continue
        if re.match(r"^abstract$|^a\s*b\s*s\s*t\s*r\s*a\s*c\s*t$", line, re.I):
            break
        previous = kept[-1] if kept else ""
        # OCR 版面偶尔会把下一行作者/团队的首字母并进标题末尾，
        # 例如 "ATTENTION RESIDUALS K" + "Kimi Team"。
        if previous:
            previous_words = previous.split()
            if (
                len(previous_words) >= 2
                and len(previous_words[-1]) == 1
                and previous_words[-1].isalpha()
                and line[:1].casefold() == previous_words[-1].casefold()
            ):
                previous = " ".join(previous_words[:-1])
                kept[-1] = previous
        if previous and SECTION_HEADING.search(line):
            break
        if _looks_like_author_line(line, previous=previous):
            break
        if kept and len(kept) == 1 and line.upper().startswith("TECHNICAL REPORT"):
            continue
        kept.append(line)
        if len(kept) >= 3:
            break
    if not kept:
        return ""
    title = ""
    for line in kept:
        if title.endswith("-") and line[:1].islower():
            title += line
        else:
            title += (" " if title else "") + line
    return title.strip()


def _smart_title(title: str) -> str:
    words = title.lower().split()
    rendered_words: list[str] = []
    for index, word in enumerate(words):
        prefix = word[: len(word) - len(word.lstrip("([{"))]
        suffix = word[len(word.rstrip(")]}.:,?!")) :]
        core = word.strip("()[]{}.:,?!")
        if not core:
            rendered_words.append(word)
            continue
        parts = core.split("-")
        rendered_parts: list[str] = []
        for part in parts:
            if not part:
                rendered_parts.append(part)
            elif part in SMALL_WORDS and index not in (0, len(words) - 1):
                rendered_parts.append(part)
            else:
                rendered_parts.append(part[:1].upper() + part[1:])
        rendered_words.append(prefix + "-".join(rendered_parts) + suffix)
    text = " ".join(rendered_words)
    text = text.replace("Reac T", "ReAct")
    text = re.sub(r"\bReact\b", "ReAct", text)
    text = re.sub(r"\bSelf-Rag\b", "SELF-RAG", text)
    text = re.sub(r"\bBert\b", "BERT", text)
    text = re.sub(r"\bRag\b", "RAG", text)
    text = re.sub(r"\bLlm\b", "LLM", text)
    return text


def _normalize_title(title: str) -> str:
    title = " ".join(title.split())
    if not title:
        return ""
    if title.isupper() and len(title) > 12:
        title = _smart_title(title)
    return title.strip(" \t\r\n\"'“”")


def _docling_page(item: object) -> int | None:
    prov = getattr(item, "prov", None)
    if not isinstance(prov, (list, tuple)):
        return None
    for entry in prov:
        page_no = getattr(entry, "page_no", None)
        if isinstance(page_no, int):
            return page_no
    return None


def extract_docling_title(doc: object) -> str:
    """从 DoclingDocument 的首页标题候选中提取论文标题。

    Docling 的版面模型有时把论文标题标记为 ``title``，更多时候标记为
    ``section_header``；本函数同时接受两种标签，并过滤 ``Document``、
    ``Abstract`` 等结构性标题。
    """
    texts = getattr(doc, "texts", None)
    if not isinstance(texts, (list, tuple)):
        return ""
    headers: list[str] = []
    for item in texts:
        page = _docling_page(item)
        if page not in (None, 1):
            continue
        text = " ".join((getattr(item, "text", "") or "").split())
        if not text or text.strip().lower() in GENERIC_HEADINGS:
            continue
        label = str(getattr(item, "label", "") or "").strip().lower()
        if label == "title" or label.endswith(".title"):
            return _normalize_title(text)
        if "section_header" in label:
            headers.append(text)
    if not headers:
        return ""
    return _normalize_title(_title_from_lines(headers))


def _pdf_first_page_lines(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[0]
        try:
            text = page.get_textpage().get_text_bounded()
        finally:
            page.close()
    finally:
        pdf.close()
    return [line for line in (text or "").splitlines() if line.strip()]


def _docx_title(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    candidates: list[str] = []
    for paragraph in document.paragraphs[:12]:
        text = " ".join((paragraph.text or "").split())
        if not text:
            continue
        style = str(getattr(paragraph.style, "name", "") or "").lower()
        candidates.append(text)
        if style.startswith("title") or style.startswith("heading 1"):
            return _normalize_title(text)
    if not candidates:
        return ""
    for text in candidates:
        if len(text) <= 200:
            return _normalize_title(text)
    return ""


def _pdf_title(path: Path) -> str:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
        try:
            metadata = pdf.get_metadata_dict() or {}
        finally:
            pdf.close()
    except Exception:  # noqa: BLE001 - 元数据不可用不应阻断首屏提取
        metadata = {}
    meta_title = _normalize_title(str(metadata.get("Title") or ""))
    if meta_title and meta_title.lower() not in {"untitled", "unknown"}:
        return meta_title
    return _normalize_title(_title_from_lines(_pdf_first_page_lines(path)))


def extract_document_title(path: str | Path) -> str:
    """从 PDF / DOCX 提取真实文献标题，失败时返回空字符串。

    只读取首屏文本，不触发 Docling、OCR 或向量化。
    """
    resolved = Path(path)
    if not resolved.is_file():
        return ""
    suffix = resolved.suffix.lower()
    try:
        if suffix == ".pdf":
            return _pdf_title(resolved)
        if suffix == ".docx":
            return _docx_title(resolved)
    except Exception:  # noqa: BLE001 - 标题提取失败时由调用方回退文件名
        return ""
    return ""
