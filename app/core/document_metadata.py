"""从文献首屏提取作者、年份与期刊/会议。

该模块只做轻量规则抽取，不触发 Docling、OCR 或向量化：
1. 用 ``extract_document_title`` 定位标题，避免把标题行误判为作者；
2. 截取标题之后、Abstract 之前的第一页文本；
3. 过滤邮箱、机构、URL、arXiv/会议页脚等噪声行；
4. 从剩余行中按英文姓名模式抽取作者；
5. 优先从会议/期刊行取年份，其次从 arXiv 版本行取年份。

抽取结果只用于回填登记表缺失字段，人工标注优先，不会覆盖已有值。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from app.core.document_title import extract_document_title

NOISE_LINE = re.compile(
    r"@|https?://|www\.|doi|copyright|all rights reserved|"
    r"university|institute|college|laboratory|department|school of|"
    r"google|openai|microsoft|meta ai|deepmind|brain team|research team|\bresearch\b|"
    r"inc\.|corp\.|ltd\.|berkeley|mit|cmu|stanford|harvard|"
    r"arxiv|conference|proceedings|preprint|under review|published as|"
    r"abstract|equal contribution|author contributions",
    re.I,
)
ABSTRACT_LINE = re.compile(r"^(?:abstract|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t)\b", re.I)
VENUE = re.compile(
    r"(ICLR|NeurIPS|NIPS|ICML|CVPR|ICCV|ECCV|ACL|EMNLP|NAACL|COLING|"
    r"AAAI|IJCAI|KDD|SIGIR|WWW|WSDM|CIKM|ICRA|IROS|MICCAI|"
    r"Nature|Science|Cell|JMLR|TPAMI)\s*[’']?\s*(?:(?:19|20)\d{2})?",
    re.I,
)
ARXIV = re.compile(r"arxiv\s*:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
DATE_YEAR = re.compile(
    r"\b(?:"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}"
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
    r")\s+(\d{4})\b",
    re.I,
)
WORD = r"[A-Z][a-z]*(?:[A-Z][a-z]+)*(?:-[A-Z][a-z]+)*"
PERSON = re.compile(rf"{WORD}(?:\s+[A-Z]\.)?\s+{WORD}")
AFFILIATION_MARKER = re.compile(r"^([a-z])[A-Z]")


def _first_page_lines(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        page = pdf[0]
        try:
            text = page.get_textpage().get_text_range()
        finally:
            page.close()
    finally:
        pdf.close()
    return [line.strip() for line in (text or "").splitlines() if line.strip()]


def _title_span(lines: list[str], title: str) -> int:
    """返回标题在首屏行中的结束下标，找不到时返回 0。"""
    title_words = {word for word in re.findall(r"\w+", title.casefold()) if len(word) > 1}
    if not title_words:
        return 0
    best_end = 0
    best_coverage = 0.0
    max_start = min(len(lines), 16)
    for start in range(max_start):
        for span in range(1, 5):
            if start + span > len(lines):
                break
            combined = {w for w in re.findall(r"\w+", " ".join(lines[start : start + span]).casefold())}
            coverage = len(combined & title_words) / len(title_words)
            if coverage > best_coverage:
                best_coverage = coverage
                best_end = start + span
    if best_coverage >= 0.5:
        # 标题在 PDF 中常被拆成多行，继续吞并仍含标题词的后继行。
        while best_end < len(lines):
            next_words = {
                word for word in re.findall(r"\w+", lines[best_end].casefold()) if len(word) > 1
            }
            if len(next_words & title_words) < min(2, len(title_words)):
                break
            best_end += 1
        return best_end
    return 0


def _normalize_author(name: str, markers: set[str]) -> str:
    name = " ".join(name.split())
    name = re.sub(r"[∗†‡§*]+", "", name).strip(" ,;")
    last = name.split()[-1] if name.split() else ""
    # 中文期刊常见 “Yunfan Gaoa / Yuxi Bic” 形式的单位上标字母。
    if last and last[-1] in markers and len(last) >= 3:
        name = name[:-1]
    return name.strip()


def _extract_authors(lines: list[str], start: int, markers: set[str]) -> list[str]:
    authors: list[str] = []
    index = start
    while index < len(lines):
        raw = lines[index]
        # 双栏 PDF 有时把“Meng / Wangc”拆成两行，这里在作者区间内重新拼接。
        single_word = raw.lstrip(",; ")
        if (
            re.fullmatch(WORD, single_word)
            and index + 1 < len(lines)
            and re.fullmatch(WORD, lines[index + 1])
            and not NOISE_LINE.search(single_word)
            and not NOISE_LINE.search(lines[index + 1])
        ):
            raw = f"{raw} {lines[index + 1]}"
            index += 1
        index += 1
        if ABSTRACT_LINE.match(raw):
            break
        line = re.sub(r"^\d+\s+", "", raw)
        line = re.sub(r"[∗†‡§*]+", " ", line)
        line = re.sub(r"\s+\d+(?:\s*,\s*\d+)*\s*$", "", line)
        if line.isupper() and len(line.split()) >= 2:
            continue
        if not line or NOISE_LINE.search(line):
            # “Kimi Team” 这类以团队署名的作者行保留。
            if not re.fullmatch(r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+Team", line):
                continue
        names = [match.group(0) for match in PERSON.finditer(line)]
        if not names:
            continue
        for name in names:
            normalized = _normalize_author(name, markers)
            if normalized and normalized.casefold() not in {item.casefold() for item in authors}:
                authors.append(normalized)
        if len(authors) >= 40:
            break
    return authors


def _extract_venue(lines: list[str]) -> tuple[str, int | None]:
    for line in lines:
        if not re.search(r"conference|proceedings|published|preprint|journal", line, re.I):
            continue
        match = VENUE.search(line)
        if not match:
            continue
        name = match.group(1)
        if name.upper() == "NIPS":
            name = "NeurIPS"
        year_match = re.search(r"\b(19|20)\d{2}\b", line)
        year = int(year_match.group(0)) if year_match else None
        return name, year
    for line in lines:
        if not ARXIV.search(line):
            continue
        year_match = DATE_YEAR.search(line)
        return "arXiv", int(year_match.group(1)) if year_match else None
    return "", None


def extract_metadata_from_lines(
    lines: Iterable[str], title: str
) -> dict[str, object]:
    """对首屏文本行做作者/年份/会议抽取，便于单测。"""
    resolved_lines = [str(line).strip() for line in lines if str(line).strip()]
    start = _title_span(resolved_lines, title)
    markers = {
        match.group(1)
        for line in resolved_lines
        for match in [AFFILIATION_MARKER.match(line)]
        if match
    }
    authors = _extract_authors(resolved_lines, start, markers)
    venue, year = _extract_venue(resolved_lines)
    return {
        "authors": ", ".join(authors),
        "year": year,
        "venue": venue,
        "metadata_source": "pdf_first_page" if authors or venue or year else "",
    }


def extract_document_metadata(path: str | Path) -> dict[str, object]:
    """从 PDF 首屏提取作者、年份与期刊/会议，失败时返回空字段。"""
    resolved = Path(path)
    empty = {"authors": "", "year": None, "venue": "", "metadata_source": ""}
    if not resolved.is_file() or resolved.suffix.lower() != ".pdf":
        return empty
    try:
        lines = _first_page_lines(resolved)
        title = extract_document_title(resolved)
        return extract_metadata_from_lines(lines, title)
    except Exception:  # noqa: BLE001 - 元数据抽取失败不能阻断知识库维护
        return empty
