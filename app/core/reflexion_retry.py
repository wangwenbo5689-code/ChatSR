"""Reflexion：让 LLM 反思上一轮检索为什么没找到足够证据。

上一轮检索后（LLM Judge 说 sufficient=false，或正则槽位说 missing_slots 非空），
让 LLM 看证据摘要 + 用户原问题 + 上一轮用的策略 + missing_aspects，
决定：下一轮换什么策略、改写后的查询应该加哪些关键词。

输出严格限定在 10 个预定义策略里，不能发明新策略。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.strategy_selector import STRATEGY_DESCRIPTIONS, VALID_STRATEGIES

REFLEXION_SYSTEM_PROMPT = (
    "你是科研论文检索反思器。上一轮检索没能找到足够证据回答用户问题，"
    "你需要反思原因并提出下一轮重试的策略和查询关键词。\n\n"
    "可选策略：\n"
    + "\n".join(f"  - {sid}：{desc}" for sid, desc in STRATEGY_DESCRIPTIONS.items())
    + "\n\n反思规则：\n"
      "1. 只能从上面 10 个策略里选一个作为下一轮策略，不能发明新策略。\n"
      "2. 如果上一轮用的是 fact_lookup 但搜到的全是 introduction 片段，下一轮应该用 method_mechanism 或 experimental_result。\n"
      "3. 如果上一轮用的是 experimental_result 但没找到表格/数值，下一轮可以换 fact_lookup + 更精准的指标名。\n"
      "4. rewrite_query 要补用户原问题里可能遗漏的、在论文中实际出现的关键词（英文为主）。\n"
      "5. 如果没有足够信息决定换什么策略，保持原策略但改写查询（补充关键词）。\n"
      "6. 不要输出 JSON 以外的内容，不要 Markdown 代码块。\n\n"
      "只输出一个合法 JSON：\n"
      "{\"next_strategy\": \"method_mechanism\", \"rewrite_query\": \"...\", \"reason\": \"...\"}"
)


@dataclass
class ReflexionResult:
    next_strategy: str
    rewrite_query: str
    reason: str = ""


def _parse_reflexion(raw: str, current_strategy: str) -> ReflexionResult | None:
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

    next_strategy = str(data.get("next_strategy") or "").strip().lower()
    rewrite_query = str(data.get("rewrite_query") or "").strip()
    reason = str(data.get("reason") or "").strip()

    if next_strategy not in VALID_STRATEGIES:
        next_strategy = current_strategy
    if not rewrite_query or len(rewrite_query) < 4:
        return None

    return ReflexionResult(
        next_strategy=next_strategy,
        rewrite_query=rewrite_query,
        reason=reason,
    )


def reflexion_retry(
    llm: Any,
    query: str,
    *,
    current_strategy: str,
    previous_evidence_summary: str = "",
    missing_aspects: list[str] | None = None,
) -> ReflexionResult | None:
    """LLM 反思 → 下一轮策略 + 改写查询。失败返回 None。

    Args:
        llm: LangChain BaseChatModel；为 None 或调用失败时返回 None
        query: 用户原问题
        current_strategy: 上一轮用的策略
        previous_evidence_summary: 上一轮证据的简要描述（例如搜到了什么章节、什么类型的片段）
        missing_aspects: 缺失的方面列表（来自 LLM Judge 或 evidence_contract）

    Returns:
        ReflexionResult 或 None
    """
    if llm is None:
        return None

    human_parts = [f"用户问题：{query}", f"上一轮策略：{current_strategy}"]
    if previous_evidence_summary:
        human_parts.append(f"上一轮检索情况：{previous_evidence_summary}")
    if missing_aspects:
        human_parts.append("缺失方面：\n- " + "\n- ".join(missing_aspects))

    human_text = "\n\n".join(human_parts) + "\n\n请决定下一轮策略和改写查询。"

    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=REFLEXION_SYSTEM_PROMPT),
                HumanMessage(content=human_text),
            ]
        )
        content = getattr(response, "content", str(response))
    except Exception:
        return None

    return _parse_reflexion(content, current_strategy)
