"""LLM-as-Judge：语义级证据充分性判定。

替代 ``evidence_contract.build_evidence_report`` 的正则槽位路径。LLM 根据用户问题
语义，评估已召回的引用片段是否真的足够回答这个问题，并指出缺哪些方面。

设计原则：
- Judge 只看已召回的证据片段，不能自己补外部知识
- 失败时静默返回 None，调用方立即走正则槽位兜底
- temperature=0，JSON 输出，可复现
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

JUDGE_SYSTEM_PROMPT = (
    "你是科研论文证据充分性评审。你会收到用户的问题，以及从论文中检索到的若干证据片段"
    "（带文档名、章节名和原文内容）。你需要判断这些证据是否足以回答用户问题。\n\n"
    "硬性纪律：\n"
    "1. 只能依据提供的证据片段做判断，不能用自己的外部知识补全。\n"
    "2. 如果证据片段虽然命中了关键词，但实际内容跟用户问题不相关，视作无效证据。\n"
    "3. sufficient=true 表示这些证据能完整覆盖用户问题的核心方面；"
    "sufficient=false 表示还有至少一个核心方面没有被证据覆盖。\n"
    "4. missing_aspects 列出用户问题中还没被覆盖的关键方面（简短描述）。\n"
    "5. 如果证据完全不沾边，sufficient=false，missing_aspects 可以写用户问题的核心要点。\n"
    "6. 如果证据覆盖了主要方面但有小细节缺失，sufficient 仍为 true；"
    "只有核心方面缺失时才为 false。\n\n"
    "只输出一个合法 JSON 对象：\n"
    "{\"sufficient\": true, \"missing_aspects\": [], \"confidence\": 0.85}\n"
    "或\n"
    "{\"sufficient\": false, \"missing_aspects\": [\"具体的复杂度公式\", \"训练数据的具体来源\"], \"confidence\": 0.9}\n"
    "不要输出 JSON 以外的任何内容，不要 Markdown 代码块。"
)


@dataclass
class JudgeResult:
    sufficient: bool
    missing_aspects: list[str] = field(default_factory=list)
    confidence: float = 0.0


def _parse_judge(raw: str) -> JudgeResult | None:
    text = str(raw or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end])
            except json.JSONDecodeError:
                return None
        else:
            return None

    sufficient = bool(data.get("sufficient", False))
    missing_raw = data.get("missing_aspects")
    missing_aspects = []
    if isinstance(missing_raw, list):
        missing_aspects = [str(m).strip() for m in missing_raw if str(m).strip()]
    confidence = float(data.get("confidence", 0.0) or 0.0)
    return JudgeResult(
        sufficient=sufficient,
        missing_aspects=missing_aspects,
        confidence=max(0.0, min(1.0, confidence)),
    )


def _format_references(references: list[Any], max_per_ref: int = 1) -> str:
    """把 references 列表格式化成 LLM 可读的证据摘要。

    每条只截取前 max_per_ref 条引文，避免 prompt 过长。
    """
    lines: list[str] = []
    for idx, ref in enumerate(references or [], start=1):
        if isinstance(ref, dict):
            title = str(ref.get("doc_title") or ref.get("title") or "").strip()
            section = str(ref.get("section_title") or ref.get("section") or "").strip()
            quotes = ref.get("quotes") or ref.get("source_quotes") or []
        else:
            title = str(getattr(ref, "doc_title", getattr(ref, "title", "")) or "")
            section = str(getattr(ref, "section_title", getattr(ref, "section", "")) or "")
            quotes = getattr(ref, "quotes", getattr(ref, "source_quotes", [])) or []

        if isinstance(quotes, str):
            quotes = [quotes]

        lines.append(f"--- 证据 {idx} ---")
        if title:
            lines.append(f"文档: {title}")
        if section:
            lines.append(f"章节: {section}")
        if quotes:
            for qi, quote in enumerate(quotes[:max_per_ref], start=1):
                quote_text = str(quote or "").strip().replace("\n", " ")[:500]
                lines.append(f"[{qi}] {quote_text}")
        else:
            lines.append("(无引用文本)")
    return "\n".join(lines)


def judge_evidence_via_llm(
    llm: Any,
    query: str,
    references: list[Any],
    *,
    strategy_id: str = "",
    max_chars: int = 8000,
) -> JudgeResult | None:
    """LLM Judge 语义判定证据充分性。失败返回 None，调用方走正则兜底。

    Args:
        llm: LangChain BaseChatModel 实例；为 None 或调用失败时返回 None
        query: 用户原问题
        references: 已召回的引用列表（dict 或 EvidenceItem）
        strategy_id: 当前用的策略 id（用于 prompt 里的上下文提示）
        max_chars: 证据段总字符上限，超过截断

    Returns:
        JudgeResult 或 None
    """
    if llm is None or not references:
        return None

    evidence_text = _format_references(references)
    if not evidence_text.strip():
        return None
    if len(evidence_text) > max_chars:
        evidence_text = evidence_text[:max_chars] + "\n...(证据截断)"

    human_text = f"用户问题：{query}\n"
    if strategy_id:
        human_text += f"当前检索策略：{strategy_id}\n"
    human_text += "\n已召回证据：\n" + evidence_text

    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                HumanMessage(content=human_text),
            ]
        )
        content = getattr(response, "content", str(response))
    except Exception:
        return None

    return _parse_judge(content)
