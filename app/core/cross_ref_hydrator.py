"""跨章节内部引用自动回补器（2-Hop Cross-Reference Hydration）。

论文段落经常出现“简化目标 (14) 丢弃了式 (12) 中的权重项”“见 Algorithm 1”“如 Table 2 所示”
等内部交叉引用，而被引用的公式/算法/表格往往位于同论文的另一个章节，普通窗口扩展（仅限同 section_id）
无法覆盖。本模块在检索后、生成前做毫秒级本地扫描，把缺失的公式/算法/表格/章节定义自动回补进上下文。
"""

from __future__ import annotations

import json
import re
from typing import Any

from loguru import logger

from app.core.rag_common import strip_formula_placeholders

# 匹配显式公式编号引用：Eq. (12), Equation (14), 式(12), 公式 (3), 简化目标(14), in (12) 等
_EQ_EXPLICIT_RE = re.compile(
    r"(?:Eq(?:uation)?s?\.?|formula|objective|bound|loss|term|variant|expression|式|公式|方程|目标)"
    r"\s*[（(]?\s*(\d{1,3})\s*[）)]?",
    re.IGNORECASE,
)
_EQ_PREP_RE = re.compile(
    r"\b(?:in|from|of|by|using|via|into|see|cf\.?)\s*\(\s*(\d{1,3})\s*\)",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(r"(?:\bTable|\bTab\.?|表)\s*(\d{1,2})\b", re.IGNORECASE)
_ALGO_REF_RE = re.compile(r"(?:\bAlgorithm|\bAlg\.?|算法)\s*(\d{1,2})\b", re.IGNORECASE)
_SECTION_REF_RE = re.compile(
    r"(?:\bSection|\bSec\.?)\s*(\d+(?:\.\d+)?)|第\s*(\d+(?:\.\d+)?)\s*节",
    re.IGNORECASE,
)

# 排除年份误判，如 (2020)
_MATH_DEF_HINTS = (
    "=",
    "≈",
    "≤",
    "≥",
    "\\mathbb",
    "\\sum",
    "\\frac",
    "\\log",
    "\\epsilon",
    "\\theta",
    "\\alpha",
    "\\beta",
    "d_kl",
    "l_simple",
    "q(",
    "p_",
    "argmin",
    "argmax",
    "loss",
    "objective",
    "bound",
)


def extract_cross_references(text: str) -> list[tuple[str, str]]:
    """从文本中抽取内部交叉引用，返回去重后的 (kind, identifier) 列表。

    kind ∈ {"equation", "table", "algorithm", "section"}
    """
    src = str(text or "")
    if not src:
        return []

    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, ident: str) -> None:
        cleaned = str(ident or "").strip()
        if not cleaned:
            return
        if kind == "equation":
            try:
                num = int(cleaned)
            except ValueError:
                return
            if num <= 0 or num > 150:
                return
        key = (kind, cleaned)
        if key not in seen:
            seen.add(key)
            found.append(key)

    for match in _EQ_EXPLICIT_RE.finditer(src):
        _add("equation", match.group(1))
    for match in _EQ_PREP_RE.finditer(src):
        _add("equation", match.group(1))
    for match in _TABLE_REF_RE.finditer(src):
        _add("table", match.group(1))
    for match in _ALGO_REF_RE.finditer(src):
        _add("algorithm", match.group(1))
    for match in _SECTION_REF_RE.finditer(src):
        _add("section", match.group(1) or match.group(2) or "")

    return found


def _looks_like_equation_definition(text: str, eq_num: str) -> int:
    """对候选分块是否为公式 (eq_num) 的定义位置打分；越高越像真实定义处。"""
    src = str(text or "")
    marker_re = re.compile(rf"[（(]\s*{re.escape(eq_num)}\s*[）)]")
    if not marker_re.search(src):
        return 0

    lowered = src.lower()
    score = 1
    # 出现在行尾或独立公式附近：(12) 常见于公式末尾
    if re.search(rf"(?:[=\}}\]])\s*[（(]\s*{re.escape(eq_num)}\s*[）)]", src):
        score += 5
    if re.search(rf"[（(]\s*{re.escape(eq_num)}\s*[）)]\s*(?:$|\n|where\b|with\b|这里|其中)", lowered):
        score += 4
    math_hits = sum(1 for hint in _MATH_DEF_HINTS if hint in lowered)
    score += min(math_hits, 4)

    # 如果仅仅是 “in (12)” / “from (12)” / “discard ... (12)” 的纯引用句，降权
    cite_only = re.search(
        rf"(?:in|from|by|of|see|discard\w*\s+[^.\n]{{0,24}})\s*[（(]\s*{re.escape(eq_num)}\s*[）)]",
        lowered,
    )
    if cite_only and score <= 3:
        score -= 2
    return max(0, score)


def _looks_like_named_target(text: str, kind: str, ident: str, element_type: str) -> int:
    src = str(text or "")
    lowered = src.lower()
    if kind == "table":
        if not re.search(rf"(?:\btable|\btab\.?|表)\s*{re.escape(ident)}\b", lowered):
            return 0
        score = 3 if element_type == "table" else 1
        if "|" in src or "caption" in lowered or re.search(rf"(?:^|\n)\s*table\s*{re.escape(ident)}\s*[:.]", lowered):
            score += 4
        return score
    if kind == "algorithm":
        if not re.search(rf"(?:\balgorithm|\balg\.?|算法)\s*{re.escape(ident)}\b", lowered):
            return 0
        score = 2
        if re.search(r"\b(?:input|output|repeat|until|for\s+t|return|step)\b", lowered):
            score += 4
        return score
    return 0


def _parse_bboxes(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except json.JSONDecodeError:
            return []
    return []


def _extract_doc_hash(meta: dict[str, Any]) -> str:
    doc_hash = str(meta.get("doc_hash") or "").strip().lower()
    if doc_hash:
        return doc_hash
    paper_id = str(meta.get("paper_id") or "").strip().lower()
    if paper_id.endswith("_paper"):
        return paper_id[:-6]
    return ""


def hydrate_cross_references(
    reference_data: list[dict[str, Any]],
    retriever: Any,
    *,
    max_extra: int = 3,
    max_chars_per_extra: int = 1200,
) -> list[dict[str, Any]]:
    """扫描已检索到的参考分块，对缺失的公式/算法/表格/章节内部引用自动跨章节回补。

    返回追加到 reference_data 末尾的新条目列表（格式与 reference_data 一致）。
    """
    if not reference_data or retriever is None or max_extra <= 0:
        return []
    if not hasattr(retriever, "list_element_records"):
        return []

    existing_texts_by_doc: dict[str, list[str]] = {}
    existing_element_ids: set[str] = set()
    wanted_by_doc: dict[str, list[tuple[str, str]]] = {}

    for item in reference_data:
        text = str(item.get("text") or "")
        meta = dict(item.get("metadata") or {})
        doc_hash = _extract_doc_hash(meta)
        if not doc_hash:
            continue
        existing_texts_by_doc.setdefault(doc_hash, []).append(text)
        el_id = str(meta.get("element_id") or "").strip()
        if el_id:
            existing_element_ids.add(el_id)
        for ref in extract_cross_references(text):
            refs = wanted_by_doc.setdefault(doc_hash, [])
            if ref not in refs:
                refs.append(ref)

    if not wanted_by_doc:
        return []

    hydrated: list[dict[str, Any]] = []
    added_element_ids: set[str] = set(existing_element_ids)

    for doc_hash, refs in wanted_by_doc.items():
        if len(hydrated) >= max_extra:
            break
        existing_joined = "\n".join(existing_texts_by_doc.get(doc_hash, []))

        # 先过滤已经在当前上下文里完整定义过的引用，避免重复注入
        missing_refs: list[tuple[str, str]] = []
        for kind, ident in refs:
            if kind == "equation" and _looks_like_equation_definition(existing_joined, ident) >= 6:
                continue
            if kind == "table" and _looks_like_named_target(existing_joined, "table", ident, "table") >= 6:
                continue
            if kind == "algorithm" and _looks_like_named_target(existing_joined, "algorithm", ident, "text") >= 5:
                continue
            missing_refs.append((kind, ident))

        if not missing_refs:
            continue

        try:
            elements = retriever.list_element_records(doc_hash) or []
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"跨章节引用回补读取元素失败 ({doc_hash}): {exc}")
            continue

        sections: list[dict[str, Any]] | None = None
        for kind, ident in missing_refs:
            if len(hydrated) >= max_extra:
                break

            if kind == "section":
                if sections is None and hasattr(retriever, "list_section_records"):
                    try:
                        sections = retriever.list_section_records(doc_hash) or []
                    except Exception:  # noqa: BLE001
                        sections = []
                for sec in sections or []:
                    sec_meta = dict((sec or {}).get("metadata") or {})
                    sec_num = str(sec_meta.get("section_number") or "").strip()
                    sec_title = str(sec_meta.get("section_title") or "").strip()
                    if sec_num == ident or sec_title.startswith(f"{ident} "):
                        sec_text = strip_formula_placeholders(
                            str((sec or {}).get("document") or sec_meta.get("text_content") or "")
                        ).strip()
                        if not sec_text:
                            continue
                        paper_title = (
                            sec_meta.get("title") or sec_meta.get("paper_title") or "未知文献"
                        )
                        page = sec_meta.get("start_page") or "?"
                        block_text = (
                            f"【自动回补关联章节 Section {ident}】\n"
                            f"来源论文: {paper_title}\n"
                            f"所属章节: {sec_title or f'Section {ident}'}\n"
                            f"位置: 第{page}页\n\n"
                            f"【定义与原文内容】\n{sec_text[:max_chars_per_extra]}"
                        )
                        hydrated.append(
                            {
                                "text": block_text,
                                "metadata": {
                                    "type": "section",
                                    "doc_hash": doc_hash,
                                    "paper_title": paper_title,
                                    "section_title": sec_title or f"Section {ident}",
                                    "page": sec_meta.get("start_page") or 0,
                                    "hydrated_ref": f"Section {ident}",
                                },
                            }
                        )
                        break
                continue

            best_record: dict[str, Any] | None = None
            best_score = 0
            for record in elements:
                meta = dict((record or {}).get("metadata") or {})
                el_id = str(meta.get("element_id") or (record or {}).get("id") or "").strip()
                if el_id and el_id in added_element_ids:
                    continue
                raw_text = str(meta.get("text_content") or (record or {}).get("document") or "")
                el_type = str(meta.get("element_type") or meta.get("source_type") or "text").lower()
                score = (
                    _looks_like_equation_definition(raw_text, ident)
                    if kind == "equation"
                    else _looks_like_named_target(raw_text, kind, ident, el_type)
                )
                if score > best_score:
                    best_score = score
                    best_record = record

            min_threshold = 2 if kind == "equation" else 3
            if best_record is None or best_score < min_threshold:
                continue

            meta = dict((best_record or {}).get("metadata") or {})
            el_id = str(meta.get("element_id") or (best_record or {}).get("id") or "").strip()
            if el_id:
                added_element_ids.add(el_id)
            clean_text = strip_formula_placeholders(
                str(meta.get("text_content") or (best_record or {}).get("document") or "")
            ).strip()
            if not clean_text:
                continue
            paper_title = meta.get("title") or meta.get("paper_title") or "未知文献"
            section_title = meta.get("section_title") or "未知章节"
            page = meta.get("page") or 0
            label_cn = {"equation": f"公式 ({ident})", "table": f"Table {ident}", "algorithm": f"Algorithm {ident}"}[kind]
            block_text = (
                f"【自动回补关联定义 · {label_cn}】\n"
                f"来源论文: {paper_title}\n"
                f"所属章节: {section_title}\n"
                f"位置: 第{page or '?'}页\n\n"
                f"【原文定义】\n{clean_text[:max_chars_per_extra]}"
            )
            citation_meta: dict[str, Any] = {
                "type": "element",
                "element_id": el_id,
                "doc_hash": doc_hash,
                "paper_title": paper_title,
                "section_id": meta.get("section_id") or "",
                "section_title": section_title,
                "page": page,
                "element_type": meta.get("element_type") or "text",
                "hydrated_ref": label_cn,
            }
            bboxes = _parse_bboxes(meta.get("bboxes"))
            if bboxes:
                citation_meta["bboxes"] = bboxes
            hydrated.append({"text": block_text, "metadata": citation_meta})
            logger.debug(
                f"跨章节引用回补命中: {label_cn} <- {paper_title} / {section_title} p.{page}"
            )

    return hydrated
