"""Markdown 与 Word (.docx) 导出服务。

优先使用开源的 `pypandoc-binary`（Pandoc 引擎）将 Markdown、LaTeX 公式
（转换为 Word 原生 OMML 公式）、GFM 表格、列表与代码块高保真转为 `.docx`，
并通过 `python-docx` 进行中文字体与表格边框美化；若 Pandoc 不可用则回退到
`markdown-it-py` + `python-docx` 纯 Python 渲染。
"""

from __future__ import annotations

import logging
import re
import tempfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import quote

from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

logger = logging.getLogger(__name__)

_ILLEGAL_FILENAME_RE = re.compile(r'[\\/:*?"<>|\r\n\t]+')
_FENCE_RE = re.compile(r"(^```[\s\S]*?^```|^~~~[\s\S]*?^~~~)", re.MULTILINE)
_DISPLAY_BRACKET_MATH_RE = re.compile(r"\\\[([\s\S]*?)\\\]")
_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")


def sanitize_filename(name: str, ext: str, default: str = "chatsr-export") -> str:
    """清理文件名中的非法字符并附加指定扩展名。"""
    clean_ext = ext.lstrip(".").lower() or "md"
    raw = _ILLEGAL_FILENAME_RE.sub("_", (name or "").strip()).strip(" ._")
    if not raw:
        raw = default
    if raw.lower().endswith(f".{clean_ext}"):
        raw = raw[: -(len(clean_ext) + 1)].strip(" ._") or default
    raw = raw[:80].rstrip(" ._") or default
    return f"{raw}.{clean_ext}"


def build_content_disposition(filename: str) -> str:
    """生成兼容中文文件名的 RFC 5987 Content-Disposition 响应头。"""
    ext = Path(filename).suffix.lstrip(".") or "bin"
    ascii_fallback = f"chatsr-export.{ext}"
    encoded = quote(filename, safe="")
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"


def normalize_markdown_for_pandoc(markdown_text: str) -> str:
    """将 `\\[...\\]` 与 `\\(...\\)` 规范化为 Pandoc 原生支持的 `$`/`$$` 语法（跳过代码块）。"""
    text = (markdown_text or "").replace("\r\n", "\n")
    parts = _FENCE_RE.split(text)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        seg = _DISPLAY_BRACKET_MATH_RE.sub(
            lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n",
            seg,
        )
        seg = _INLINE_PAREN_MATH_RE.sub(
            lambda m: f"${m.group(1).strip()}$",
            seg,
        )
        parts[idx] = seg
    return "".join(parts)


def _set_east_asia_font(style_or_run, font_name: str = "微软雅黑") -> None:
    r_pr = style_or_run.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = style_or_run._element.makeelement(qn("w:rFonts"), {})
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:eastAsia"), font_name)


def _polish_docx(path: Path) -> None:
    """使用 python-docx 统一 A4 页面边距、学术中英文字体、标题层级与表格样式。"""
    try:
        doc = Document(str(path))
        for section in doc.sections:
            section.page_width = Cm(21.0)
            section.page_height = Cm(29.7)
            section.top_margin = Cm(2.54)
            section.bottom_margin = Cm(2.54)
            section.left_margin = Cm(2.54)
            section.right_margin = Cm(2.54)

        normal_style = doc.styles["Normal"]
        normal_style.font.name = "Calibri"
        normal_style.font.size = Pt(10.5)
        normal_style.paragraph_format.line_spacing = 1.25
        normal_style.paragraph_format.space_after = Pt(6)
        _set_east_asia_font(normal_style, "微软雅黑")

        heading_specs = {
            "Heading 1": (16, RGBColor(0x1E, 0x3A, 0x5F), 14, 6),
            "Heading 2": (13.5, RGBColor(0x2C, 0x4A, 0x6E), 12, 4),
            "Heading 3": (11.5, RGBColor(0x33, 0x41, 0x55), 8, 4),
        }
        for style_name, (size_pt, color, before_pt, after_pt) in heading_specs.items():
            if style_name not in doc.styles:
                continue
            h_style = doc.styles[style_name]
            h_style.font.name = "Calibri"
            h_style.font.size = Pt(size_pt)
            h_style.font.bold = True
            h_style.font.color.rgb = color
            h_style.paragraph_format.space_before = Pt(before_pt)
            h_style.paragraph_format.space_after = Pt(after_pt)
            _set_east_asia_font(h_style, "微软雅黑")

        for table in doc.tables:
            try:
                table.style = "Table Grid"
            except KeyError:
                pass
            if table.rows:
                for cell in table.rows[0].cells:
                    tc_pr = cell._tc.get_or_add_tcPr()
                    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.bold = True
        doc.save(str(path))
    except Exception as exc:  # noqa: BLE001 - 美化失败不阻断导出
        logger.debug("docx 后处理跳过: %s", exc)


def _fallback_markdown_to_docx_bytes(markdown_text: str) -> bytes:
    """当 Pandoc 不可用时，基于 markdown-it-py + python-docx 生成基础 Word 文档。"""
    from markdown_it import MarkdownIt

    doc = Document()
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(markdown_text or "")

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open":
            level = min(int(tok.tag[1:]) if len(tok.tag) > 1 and tok.tag[1:].isdigit() else 1, 4)
            text = tokens[i + 1].content if i + 1 < len(tokens) else ""
            doc.add_heading(text, level=level)
            i += 3
            continue
        if tok.type == "paragraph_open":
            text = tokens[i + 1].content if i + 1 < len(tokens) else ""
            if text.strip():
                doc.add_paragraph(text)
            i += 3
            continue
        if tok.type in {"fence", "code_block"}:
            p = doc.add_paragraph()
            run = p.add_run(tok.content.rstrip("\n"))
            run.font.name = "Consolas"
            i += 1
            continue
        if tok.type == "list_item_open":
            j = i + 1
            chunks: list[str] = []
            while j < len(tokens) and tokens[j].type != "list_item_close":
                if tokens[j].type == "inline" and tokens[j].content:
                    chunks.append(tokens[j].content)
                j += 1
            if chunks:
                doc.add_paragraph(" ".join(chunks), style="List Bullet")
            i = j + 1
            continue
        i += 1

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def markdown_to_docx_bytes(markdown_text: str, title: str = "") -> bytes:
    """将 Markdown 文本（含 LaTeX 公式与表格）转换为 Word (.docx) 字节流。"""
    content = (markdown_text or "").strip()
    clean_title = (title or "").strip()
    if clean_title and not content.lstrip().startswith("# "):
        content = f"# {clean_title}\n\n{content}" if content else f"# {clean_title}"

    normalized = normalize_markdown_for_pandoc(content)

    try:
        import pypandoc

        with tempfile.TemporaryDirectory(prefix="chatsr_docx_") as tmpdir:
            out_path = Path(tmpdir) / "export.docx"
            pypandoc.convert_text(
                normalized,
                "docx",
                format="markdown+tex_math_dollars+pipe_tables+fenced_code_blocks+strikeout+task_lists",
                outputfile=str(out_path),
            )
            _polish_docx(out_path)
            return out_path.read_bytes()
    except Exception as exc:  # noqa: BLE001 - 回退到纯 Python 方案
        logger.warning("pypandoc 转换 docx 失败，回退到 python-docx: %s", exc)
        return _fallback_markdown_to_docx_bytes(content)


def session_to_markdown(session: dict[str, Any]) -> str:
    """将完整对话会话整理为结构化 Markdown 文档。"""
    title = str(session.get("title") or "ChatSR 对话记录").strip()
    updated_ms = session.get("updated_at") or session.get("created_at") or 0
    lines: list[str] = [f"# {title}", ""]
    if updated_ms:
        try:
            dt = datetime.fromtimestamp(float(updated_ms) / 1000.0)
            lines.append(f"> 导出时间：{dt.strftime('%Y-%m-%d %H:%M')}")
            lines.append("")
        except (OSError, ValueError, TypeError):
            pass

    messages = session.get("messages") or []
    turn = 0
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            turn += 1
            lines.append(f"## 问题 {turn}")
            lines.append("")
            lines.append(content)
            lines.append("")
        elif role == "assistant":
            lines.append("### 回答")
            lines.append("")
            lines.append(content)
            lines.append("")
            sources = msg.get("sources") or []
            if sources:
                lines.append("#### 引用来源")
                lines.append("")
                for src in sources:
                    idx = src.get("index", "")
                    doc_title = src.get("doc_title") or "未命名文献"
                    sec = src.get("section_title") or ""
                    page = src.get("page")
                    page_part = f" · 第 {page} 页" if page else ""
                    sec_part = f" · {sec}" if sec else ""
                    lines.append(f"- [{idx}] {doc_title}{sec_part}{page_part}")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"
