"""把多文献对比 Agent（ComparisonAgent）接入对话流式链路的适配层。

职责：
1. 识别对话中的多文献对比意图（选中 2–5 篇文献时触发）；
2. 将六维矩阵中的原文证据规整为 ChatSource 列表（保留 doc_hash、页码与 PDF bboxes）；
3. 基于矩阵中的冲突维度、缺失维度与核心论文生成可点击的后续追问建议。
"""

from __future__ import annotations

import re
from typing import Any

COMPARISON_INTENT_PATTERN = re.compile(
    r"(对比|比较|差异|区别|优劣|异同|横向|哪个更好|各自|"
    r"\bvs\.?\b|\bversus\b|\bcompare\b|\bcomparison\b|\bdifference\b)",
    re.IGNORECASE,
)


def detect_comparison_intent(message: str) -> bool:
    return bool(COMPARISON_INTENT_PATTERN.search(str(message or "")))


def build_comparison_sources(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    """把对比矩阵中的已核验原文证据规整为标准 ChatSource 列表（含 PDF bboxes）。"""
    documents = matrix.get("documents") or []
    title_by_hash = {
        str(doc.get("doc_hash") or "").strip().lower(): str(doc.get("title") or "").strip()
        for doc in documents
        if isinstance(doc, dict)
    }
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in matrix.get("rows") or []:
        if not isinstance(row, dict):
            continue
        for cell in row.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            doc_hash = str(cell.get("doc_hash") or "").strip().lower()
            doc_title = title_by_hash.get(doc_hash) or doc_hash[:8]
            for item in cell.get("evidence") or []:
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text") or "").strip()
                section_title = str(item.get("section_title") or "").strip()
                if not text:
                    continue
                key = (doc_hash, section_title, text[:120])
                if key in seen:
                    continue
                seen.add(key)
                entry: dict[str, Any] = {
                    "index": len(sources) + 1,
                    "source": "comparison_agent",
                    "doc_hash": doc_hash,
                    "doc_title": doc_title,
                    "section_title": section_title,
                    "page": item.get("page_start"),
                    "element_type": "table" if item.get("kind") == "table" else "text",
                    "text": text,
                }
                if item.get("bboxes"):
                    entry["bboxes"] = list(item["bboxes"])
                sources.append(entry)
    return sources


def build_comparison_followups(matrix: dict[str, Any]) -> list[str]:
    """针对本次多文献对比结果生成 3 条高价值追问建议。"""
    documents = [doc for doc in (matrix.get("documents") or []) if isinstance(doc, dict)]
    titles = [str(doc.get("title") or "").strip() for doc in documents if doc.get("title")]
    short_a = titles[0][:28] if titles else "第一篇论文"
    short_b = titles[1][:28] if len(titles) > 1 else "第二篇论文"

    suggestions: list[str] = []
    conflicts = matrix.get("conflict_aspects") or []
    if conflicts:
        label = str((conflicts[0] or {}).get("label") or "结果")
        suggestions.append(f"展开分析这些论文在「{label}」维度出现相反结论的具体原因是什么？")

    missing = matrix.get("missing_cells") or []
    if missing:
        first_miss = missing[0] if isinstance(missing[0], dict) else {}
        miss_title = str(first_miss.get("title") or short_a)[:28]
        suggestions.append(f"《{miss_title}》未报告的维度在原文其他章节有间接讨论吗？")

    suggestions.append(f"对比《{short_a}》与《{short_b}》在核心方法架构与计算开销上的取舍？")
    suggestions.append("如果要在实际项目中二选一或结合使用，这些方法各自的适用边界是什么？")

    deduped: list[str] = []
    seen: set[str] = set()
    for item in suggestions:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
        if len(deduped) >= 3:
            break
    return deduped
