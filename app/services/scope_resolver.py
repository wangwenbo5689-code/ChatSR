"""用户问题 → 文献范围的自动解析。

当用户表达"对比 / 比较"意图但没有手动勾选（或只勾选了 1 篇）文献时，
按标题、文件名与关键词从本地语料库匹配出候选论文，交由前端向用户确认后
再执行检索，避免"AI 死等用户勾选"的交互断层。

纯规则实现：零 LLM 调用、结果确定、毫秒级；匹配不到时返回空列表，
由调用方提示用户手动勾选，不做猜测性填充。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# 英文停用词：标题里高频但无区分度，参与重合度计算会稀释信号
_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "for",
        "and",
        "or",
        "with",
        "in",
        "on",
        "to",
        "from",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "we",
        "our",
        "their",
        "its",
        "it",
        "as",
        "at",
        "via",
        "using",
        "based",
        "toward",
        "towards",
        "new",
        "novel",
        "paper",
        "papers",
        "study",
        "work",
        "approach",
        "method",
        "methods",
        "model",
        "models",
        "analysis",
        "survey",
        "review",
        "learning",
        "deep",
    }
)

_SPLIT_RE = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]+")

# 匹配阈值：低于此置信度不纳入候选，避免把无关文献推给用户
MIN_CONFIDENCE = 0.35


def _normalize(text: str) -> str:
    return _SPLIT_RE.sub(" ", str(text or "").lower()).strip()


def _tokens(text: str) -> list[str]:
    return [token for token in _normalize(text).split() if token]


def _title_tokens(title: str) -> set[str]:
    return {token for token in _tokens(title) if len(token) >= 3 and token not in _STOPWORDS}


_ACRONYM_SKIP = frozenset(
    {"the", "a", "an", "of", "for", "and", "or", "with", "in", "on", "to", "from", "by", "through"}
)


def _acronym(title: str) -> str:
    """从标题生成首字母缩写（DDPM / GNN / SDE），用于匹配用户口中的简称。"""
    words = [token for token in _tokens(title) if token not in _ACRONYM_SKIP]
    if len(words) < 2:
        return ""
    return "".join(word[0] for word in words).upper()


def _cjk_bigrams(text: str) -> set[str]:
    """中文 2-gram 集合，用于"扩散模型综述那篇"这类片段指代匹配。"""
    chars = "".join(re.findall(r"[\u4e00-\u9fff]", str(text or "")))
    return {chars[index : index + 2] for index in range(len(chars) - 1)}


def _score_paper(
    message: str, message_tokens: set[str], paper: dict[str, Any]
) -> tuple[float, list[str]]:
    """单篇文献打分，返回 (0~1 置信度, 命中的匹配依据)。"""
    title = str(paper.get("title") or "")
    file_name = str(paper.get("file_name") or "")
    stem = Path(file_name).stem if file_name else ""
    norm_msg = _normalize(message)
    norm_title = _normalize(title)
    norm_stem = _normalize(stem)

    raw = 0.0
    matched: list[str] = []

    # 1) 完整标题 / 文件名出现在问题里：最强信号
    if len(norm_title) >= 4 and norm_title in norm_msg:
        raw += 100.0
        matched.append(title)
    elif len(norm_stem) >= 4 and norm_stem in norm_msg:
        raw += 80.0
        matched.append(stem)

    # 2) 标题缩写命中（用户说 "DDPM" 而标题是全称）
    acronym = _acronym(title)
    if len(acronym) >= 3 and acronym in message.upper():
        raw += 90.0
        matched.append(acronym)

    # 3) 英文标题关键词重合
    tokens = _title_tokens(title)
    overlap = tokens & message_tokens
    if tokens and overlap:
        raw += 30.0 + min(len(overlap), 3) * 10.0
        matched.extend(sorted(overlap))

    # 4) 中文标题 bigram 重合
    title_bigrams = _cjk_bigrams(title)
    if title_bigrams:
        cjk_overlap = title_bigrams & _cjk_bigrams(message)
        if cjk_overlap:
            ratio = len(cjk_overlap) / len(title_bigrams)
            if len(cjk_overlap) >= 2 or ratio >= 0.5:
                raw += 90.0 * ratio
                matched.append("".join(sorted(cjk_overlap))[:8])

    confidence = min(raw / 100.0, 1.0)
    return confidence, matched


def resolve_mentioned_papers(
    message: str,
    papers: Iterable[dict[str, Any]],
    *,
    exclude_paths: Iterable[str] = (),
    limit: int = 5,
    min_confidence: float = MIN_CONFIDENCE,
) -> list[dict[str, Any]]:
    """从库中匹配用户问题提到的论文。

    ``papers`` 每项需含 ``path`` / ``title``，可选 ``doc_hash`` / ``file_name`` / ``year``。
    已勾选的 ``exclude_paths`` 会被跳过（调用方自行决定是否并入候选）。
    """
    message = str(message or "").strip()
    if not message:
        return []
    message_tokens = set(_tokens(message))
    excluded = {str(path) for path in exclude_paths if path}

    candidates: list[dict[str, Any]] = []
    for paper in papers:
        path = str(paper.get("path") or "")
        if not path or path in excluded:
            continue
        confidence, matched = _score_paper(message, message_tokens, paper)
        if confidence < min_confidence:
            continue
        candidates.append(
            {
                "path": path,
                "doc_hash": str(paper.get("doc_hash") or ""),
                "title": str(paper.get("title") or ""),
                "file_name": str(paper.get("file_name") or ""),
                "year": paper.get("year") or "",
                "confidence": round(confidence, 3),
                "matched_terms": matched[:5],
            }
        )

    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    return candidates[:limit]
