"""单个会话的结构化记忆。

只保留对下一轮回答真正有用的内容：研究主题、已确认结论和未决问题。
检索范围仍保存在 ``scope`` 中供前端恢复配置，但不注入提示词；引用台账只
用于审计和持久化，不进入模型上下文，避免与当前轮检索来源冲突。
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

SESSION_MEMORY_SCHEMA = "chatsr.session_memory.v1"

MAX_TOPIC_CHARS = 120
MAX_ANSWERED_POINTS = 8
MAX_OPEN_QUESTIONS = 6
MAX_ACTIVE_PAPERS = 3
MAX_POINT_CHARS = 260

# 注入模型时的预算：只带主题、焦点文献、提炼结论和未决问题，不带引用台账/失败原因。
MAX_BLOCK_CHARS = 1400
MAX_BLOCK_ANSWERED_POINTS = 5
MAX_BLOCK_OPEN_QUESTIONS = 4
MAX_BLOCK_POINT_CHARS = 220

_NOT_ENOUGH_MARKERS = (
    "背景知识不足",
    "不足以回答",
    "无法回答",
    "没有找到",
    "未找到相关",
    "没有相关证据",
)

_DEICTIC_PAPER_RE = re.compile(
    r"(这篇论文|这篇文章|这篇文献|该论文|该文|该文献|本文)"
)
_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"(这篇论文|这篇文章|这篇文献|该论文|该文|该文献|本文|它|这个方法|该模型|这个公式|这里|上面|刚才|进一步|具体来说|为什么会)"
)


def _doc_display_name(file_path: Any) -> str:
    base = os.path.basename(str(file_path or "").strip())
    stem, _ext = os.path.splitext(base)
    return stem.strip() or base


def build_scope_reference_hint(
    query: str,
    selected_doc_paths: Any,
    memory: Any = None,
) -> str:
    """为“这篇论文/本文/它/这个方法”这类指代生成检索范围与焦点论文提示。

    1. 检索范围锁定单篇时，明确绑定该篇论文；
    2. 全库检索但上一轮会话记忆明确聚焦在单篇论文且当前问题存在追问指代时，
       自然提示优先承接该聚焦论文，避免每轮追问都卡在“指代不明确”；
    3. 多篇或无焦点时明确说明指代不唯一，阻止模型盲猜排名第一的检索结果。
    """
    query_text = str(query or "")
    has_paper_deixis = bool(_DEICTIC_PAPER_RE.search(query_text))
    has_followup = has_paper_deixis or bool(_FOLLOWUP_ANAPHORA_RE.search(query_text))
    if not has_followup:
        return ""

    names: list[str] = []
    seen = set()
    for path in selected_doc_paths or []:
        name = _doc_display_name(path)
        key = name.casefold()
        if not name or key in seen:
            continue
        seen.add(key)
        names.append(name)

    if len(names) == 1:
        return (
            f"当前检索范围：单篇《{names[0]}》；"
            "问题中的“这篇论文/本文”应指该篇，不要替换成其他文献。"
        )

    active_papers = _normalize_active_papers(
        (memory or {}).get("active_papers") if isinstance(memory, dict) else []
    )
    if len(names) == 0 and len(active_papers) == 1:
        focused_title = active_papers[0]["title"]
        return (
            f"当前会话上一轮聚焦的文献为《{focused_title}》；"
            "若问题中的“这篇论文/本文/它/该方法”是在承接上一轮讨论且未提及新论文，"
            f"应优先针对《{focused_title}》检索与回答。"
        )

    if not has_paper_deixis:
        return ""

    if len(names) > 1:
        return (
            f"当前检索范围：{len(names)} 篇文献，未锁定单篇；"
            "问题中的“这篇论文/本文”没有唯一指代，不要默认指向任意一篇检索结果。"
        )
    return (
        "当前检索范围：全库检索，未锁定单篇；"
        "问题中的“这篇论文/本文”没有唯一指代，不要默认指向任意一篇检索结果。"
    )


def _now_ms() -> int:
    return int(time.time() * 1000)


def _clean_text(value: Any, limit: int = 0) -> str:
    text = " ".join(str(value or "").split())
    if limit and len(text) > limit:
        return text[:limit].rstrip() + "…"
    return text


def _question_key(value: Any) -> str:
    """用于识别重复问题：忽略空白、大小写和尾部标点。"""
    text = " ".join(str(value or "").split()).strip().lower()
    return text.rstrip("？?。.!！,，;；:：…")


def _dedup(values: list[str], limit: int = 0) -> list[str]:
    seen = set()
    result = []
    for value in values:
        key = value.lower()
        if not value or key in seen:
            continue
        seen.add(key)
        result.append(value)
        if limit and len(result) >= limit:
            break
    return result


def _normalize_scope(scope: Any) -> dict[str, Any]:
    if not isinstance(scope, dict):
        return {}
    return {
        "selected_doc_paths": [
            str(item) for item in (scope.get("selected_doc_paths") or []) if str(item).strip()
        ][:50],
        "doc_titles": _dedup(
            [_clean_text(item) for item in (scope.get("doc_titles") or []) if _clean_text(item)],
            20,
        ),
        "tags": _dedup(
            [_clean_text(item) for item in (scope.get("tags") or []) if _clean_text(item)],
            20,
        ),
        "year_from": scope.get("year_from"),
        "year_to": scope.get("year_to"),
        "favorite_only": bool(scope.get("favorite_only")),
    }


def _normalize_answered_points(raw: Any) -> list[dict[str, Any]]:
    points = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        question = _clean_text(item.get("question"), 200)
        summary = _clean_text(item.get("summary"), MAX_POINT_CHARS)
        if not question or not summary or _looks_insufficient(summary):
            continue
        citations = _dedup(
            [
                _clean_text(value, 300)
                for value in (item.get("citations") or [])
                if _clean_text(value, 300)
            ],
            4,
        )
        points.append({"question": question, "summary": summary, "citations": citations})
    return _dedup_answered_points(points)[-MAX_ANSWERED_POINTS:]


def _dedup_answered_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一问题只保留最后一次结论，并把最新结论放到末尾。"""
    by_key: dict[str, dict[str, Any]] = {}
    for point in points:
        key = _question_key(point.get("question"))
        if not key:
            continue
        by_key.pop(key, None)
        by_key[key] = point
    return list(by_key.values())


def _normalize_open_questions(raw: Any) -> list[dict[str, str]]:
    questions = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        question = _clean_text(item.get("question"), 200)
        if not question:
            continue
        questions.append(
            {
                "question": question,
                "reason": _clean_text(item.get("reason"), 120),
            }
        )
    return _dedup_open_questions(questions)[-MAX_OPEN_QUESTIONS:]


def _dedup_open_questions(questions: list[dict[str, str]]) -> list[dict[str, str]]:
    """同一未决问题只保留最后一次失败原因。"""
    by_key: dict[str, dict[str, str]] = {}
    for item in questions:
        key = _question_key(item.get("question"))
        if not key:
            continue
        by_key.pop(key, None)
        by_key[key] = item
    return list(by_key.values())


def _normalize_active_papers(raw: Any) -> list[dict[str, str]]:
    papers: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        title = _clean_text(item.get("title"), 180)
        doc_hash = str(item.get("doc_hash") or "").strip().lower()
        key = doc_hash or title.casefold()
        if not title or not key or key in seen:
            continue
        seen.add(key)
        papers.append({"doc_hash": doc_hash, "title": title})
        if len(papers) >= MAX_ACTIVE_PAPERS:
            break
    return papers


def _distill_answer_summary(body: str, limit: int = MAX_POINT_CHARS) -> str:
    """去除 Markdown 标题与列表前缀，提炼保留核心结论、公式与数值的紧凑摘要。"""
    raw = str(body or "").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in raw.split("\n"):
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("| ---"):
            continue
        # 去掉纯标题行（如 “## 一、核心原理”），保留包含实质内容的句子
        if re.match(r"^#{1,6}\s+", cleaned):
            heading = re.sub(r"^#{1,6}\s+", "", cleaned).strip()
            if len(heading) <= 24 and not any(ch in heading for ch in ("：", ":", "=", "$")):
                continue
            cleaned = heading
        cleaned = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", cleaned)
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
        cleaned = re.sub(r"\[\d{1,3}\]", "", cleaned)
        cleaned = " ".join(cleaned.split())
        if cleaned:
            lines.append(cleaned)
    joined = " ".join(lines).strip()
    if not joined:
        return _clean_text(body, limit)
    if len(joined) <= limit:
        return joined
    # 尽量在句末标点处截断，避免把公式或句子腰斩
    clipped = joined[:limit]
    for sep in ("。", "；", ". ", "; "):
        idx = clipped.rfind(sep)
        if idx >= limit // 2:
            return clipped[: idx + len(sep)].strip()
    return clipped.rstrip() + "…"


def empty_session_memory() -> dict[str, Any]:
    return {
        "schema": SESSION_MEMORY_SCHEMA,
        "topic": "",
        "active_papers": [],
        "scope": {},
        "answered_points": [],
        "open_questions": [],
        "updated_at": 0,
    }


def normalize_session_memory(raw: Any) -> dict[str, Any]:
    memory = empty_session_memory()
    if not isinstance(raw, dict):
        return memory
    memory["topic"] = _clean_text(raw.get("topic"), MAX_TOPIC_CHARS)
    memory["active_papers"] = _normalize_active_papers(raw.get("active_papers"))
    memory["scope"] = _normalize_scope(raw.get("scope"))
    memory["answered_points"] = _normalize_answered_points(raw.get("answered_points"))
    memory["open_questions"] = _normalize_open_questions(raw.get("open_questions"))

    # 已确认的问题不再作为未决问题保留，避免同一问题同时出现在两个区块。
    answered_keys = {_question_key(item.get("question")) for item in memory["answered_points"]}
    memory["open_questions"] = [
        item
        for item in memory["open_questions"]
        if _question_key(item.get("question")) not in answered_keys
    ]
    memory["updated_at"] = int(raw.get("updated_at") or 0)
    return memory


def _answer_body(answer: str) -> str:
    return _clean_text(str(answer or "").split("\n\n回答引用内容：")[0])


def _looks_insufficient(answer: str) -> bool:
    text = str(answer or "")
    return any(marker in text for marker in _NOT_ENOUGH_MARKERS)


def update_session_memory(
    memory: Any,
    question: str,
    answer: str,
    sources: list[dict[str, Any]] | None = None,
    scope: dict[str, Any] | None = None,
    abstained: bool = False,
) -> dict[str, Any]:
    updated = normalize_session_memory(memory)
    question_text = _clean_text(question, 300)
    if question_text and not updated["topic"]:
        updated["topic"] = _clean_text(question_text, MAX_TOPIC_CHARS)

    if isinstance(scope, dict):
        updated["scope"] = _normalize_scope(scope)
        updated["scope"]["doc_titles"] = _dedup(
            [
                os.path.basename(path)
                for path in updated["scope"]["selected_doc_paths"]
                if os.path.basename(path)
            ],
            20,
        )

    body = _answer_body(answer)
    insufficient = abstained or _looks_insufficient(answer)
    question_key = _question_key(question_text)

    if sources and body and not insufficient and question_key:
        turn_papers: list[dict[str, str]] = []
        seen_papers: set[str] = set()
        for source in sources:
            title = _clean_text(source.get("doc_title"), 180)
            doc_hash = str(source.get("doc_hash") or "").strip().lower()
            key = doc_hash or title.casefold()
            if not title or title == "未知文献" or not key or key in seen_papers:
                continue
            seen_papers.add(key)
            turn_papers.append({"doc_hash": doc_hash, "title": title})
        if turn_papers:
            prev_keys = {
                (item.get("doc_hash") or item.get("title", "").casefold())
                for item in updated.get("active_papers") or []
            }
            new_keys = {
                (item.get("doc_hash") or item.get("title", "").casefold()) for item in turn_papers
            }
            # 本轮仅涉及 1 篇论文时精准聚焦到该篇；多篇时保留本轮涉及的论文列表
            updated["active_papers"] = turn_papers[:MAX_ACTIVE_PAPERS]
            # 后续轮次切换到不同单篇论文时同步演进主题，避免主题永远停留在首轮
            if (
                prev_keys
                and len(turn_papers) == 1
                and not (new_keys & prev_keys)
                and not _FOLLOWUP_ANAPHORA_RE.search(question_text)
            ):
                updated["topic"] = _clean_text(question_text, MAX_TOPIC_CHARS)

        citations = [
            f"{source.get('doc_title') or '文献'} - "
            f"{source.get('section_title') or '未命名章节'}"
            + (f"（第 {source['page']} 页）" if source.get("page") else "")
            for source in sources[-4:]
        ]
        updated["answered_points"] = [
            item
            for item in updated["answered_points"]
            if _question_key(item.get("question")) != question_key
        ]
        updated["answered_points"].append(
            {
                "question": _clean_text(question_text, 160),
                "summary": _distill_answer_summary(body, MAX_POINT_CHARS),
                "citations": _dedup(citations, 4),
            }
        )
        updated["answered_points"] = _dedup_answered_points(updated["answered_points"])[
            -MAX_ANSWERED_POINTS:
        ]
        # 问题已有结论后，从“未决”中移除；避免两个区块互相打架。
        updated["open_questions"] = [
            item
            for item in updated["open_questions"]
            if _question_key(item.get("question")) != question_key
        ]
    elif question_key and insufficient:
        answered_keys = {
            _question_key(item.get("question")) for item in updated["answered_points"]
        }
        # 已确认结论不因一次新的拒答而失效；只有真正没有结论的问题才进入未决。
        if question_key not in answered_keys:
            updated["open_questions"] = [
                item
                for item in updated["open_questions"]
                if _question_key(item.get("question")) != question_key
            ]
            updated["open_questions"].append(
                {
                    "question": _clean_text(question_text, 200),
                    "reason": _clean_text(body or answer, 120),
                }
            )
            updated["open_questions"] = _dedup_open_questions(updated["open_questions"])[
                -MAX_OPEN_QUESTIONS:
            ]

    updated["updated_at"] = _now_ms()
    return updated


def build_session_memory_block(
    memory: Any,
    max_chars: int = MAX_BLOCK_CHARS,
    include_citations: bool = False,
) -> str:
    """渲染注入模型的紧凑记忆块。

    默认只带主题、结论正文和未决问题；引用台账和失败原因留在存储中，
    不进入模型上下文，避免重复占 token 或把旧来源当成本轮依据。
    """
    normalized = normalize_session_memory(memory)
    if not (
        normalized["topic"]
        or normalized["answered_points"]
        or normalized["open_questions"]
    ):
        return ""

    lines = ["【会话记忆】"]
    if normalized["topic"]:
        lines.append(f"研究主题：{normalized['topic']}")

    answered_points = normalized["answered_points"][-MAX_BLOCK_ANSWERED_POINTS:]
    if answered_points:
        lines.append("已确认结论（仅用于承接，不作事实依据）：")
        for point in answered_points:
            summary = _clean_text(point.get("summary"), MAX_BLOCK_POINT_CHARS)
            suffix = ""
            if include_citations:
                evidence = "；".join(point.get("citations") or [])
                if evidence:
                    suffix = f"（依据：{evidence}）"
            lines.append(f"- {point['question']} → {summary}{suffix}")

    open_questions = normalized["open_questions"][-MAX_BLOCK_OPEN_QUESTIONS:]
    if open_questions:
        lines.append("未决问题：")
        for item in open_questions:
            lines.append(f"- {item['question']}")

    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[:max_chars].rstrip() + "\n…（会话记忆已截断）"
    return block
