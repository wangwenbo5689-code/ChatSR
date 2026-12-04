"""把精读 Agent 的结果转成问答页可直接渲染的回答。

输出与常规问答保持一致：Markdown 正文（模块归纳，末尾 `[n]` 引用编号）
+ 「回答引用内容」清单（前端解析为 REFERENCES 区块）+ 文献配图。
"""

from __future__ import annotations

import re
from typing import Any

CATEGORY_ORDER = ["contributions", "method", "experiments", "limitations"]
CATEGORY_LABELS = {
    "contributions": "贡献与主张",
    "method": "方法与机制",
    "experiments": "实验与结果",
    "limitations": "局限与未来工作",
}

READING_INTENT_PATTERN = re.compile(
    r"(精读|细读|通读|深读|逐节|逐段|通篇|全文总结|读一遍|帮我读|详细读|"
    r"逐章|总结(一下)?这(篇|篇论文|篇文章)|这(篇|篇论文|篇文章)(主要)?(讲|说))"
)


def detect_reading_intent(message: str) -> bool:
    return bool(READING_INTENT_PATTERN.search(str(message or "")))


def build_reading_answer(
    result: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 (markdown, sources, images)，字段形状与 /api/chat/stream 现有事件一致。"""

    notes = result.get("notes") or {}
    summaries = result.get("summaries") or {}
    sources: list[dict[str, Any]] = []
    citation_lines: list[str] = []
    index_of: dict[str, int] = {}

    for category in CATEGORY_ORDER:
        for item in notes.get(category, []) or []:
            evidence_id = str(item.get("evidence_id") or "")
            if not evidence_id or evidence_id in index_of:
                continue
            index = len(sources) + 1
            index_of[evidence_id] = index
            sources.append(
                {
                    "index": index,
                    "source": "reading_agent",
                    "doc_title": result.get("title") or "",
                    "section_title": item.get("section_title") or "",
                    "page": item.get("page_start"),
                    "element_type": item.get("element_type") or "text",
                    "text": item.get("text") or "",
                }
            )
            citation_lines.append(f"[{index}] {item.get('citation') or ''}")

    def map_marks(text: str) -> str:
        def repl(match: re.Match) -> str:
            index = index_of.get(match.group(1))
            return f"[{index}]" if index else ""

        return re.sub(r"\[(E\d+)\]", repl, str(text or ""))

    lines: list[str] = []
    fallback_reason = str(result.get("fallback_reason") or "").strip()
    if fallback_reason:
        lines.append(
            "> 本次自主精读没有完成，已切换为快速精读模式；"
            "换个更具体的问法（点明小节或公式）再试，通常会得到更细的归纳。"
        )
        lines.append("")
    if result.get("cached"):
        lines.append("> 以下为刚才同一问题的精读结果。")
        lines.append("")
    for category in CATEGORY_ORDER:
        label = CATEGORY_LABELS[category]
        summary = summaries.get(category) or {}
        text = map_marks(summary.get("text") or "").strip()
        lines.append(f"### {label}")
        if text:
            lines.append(text)
        else:
            items = notes.get(category, []) or []
            if items:
                first = index_of.get(str(items[0].get("evidence_id") or ""))
                tail = f"，原文见 [{first}]" if first else ""
                lines.append(f"模型判定该模块证据不足以归纳{tail}。")
            else:
                lines.append("本轮精读未取得该模块的可核验引文。")
        lines.append("")

    citations = citation_lines
    markdown = "\n".join(lines).rstrip()
    if citations:
        markdown += "\n\n回答引用内容：\n" + "\n".join(citations)
    else:
        markdown += "\n\n本次精读没有产生可核验的原文引用。"

    images: list[dict[str, Any]] = []
    for image in result.get("images") or []:
        images.append(
            {
                "url": image.get("url"),
                "caption": image.get("caption") or "",
                "page": image.get("page"),
                "doc_title": result.get("title") or "",
            }
        )
    return markdown, sources, images


def chunk_markdown(text: str, size: int = 120) -> list[str]:
    """按段落切块，让前端逐段渲染而不是一次性吐出。"""
    chunks: list[str] = []
    buffer = ""
    for line in str(text or "").splitlines(keepends=True):
        if len(buffer) + len(line) > size and buffer:
            chunks.append(buffer)
            buffer = ""
        buffer += line
    if buffer:
        chunks.append(buffer)
    return chunks or [""]
