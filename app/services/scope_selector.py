"""用 LLM 从候选文献中决策用户实际指代哪几篇。

规则匹配（``scope_resolver``）负责粗召回，本模块负责语义决策：
用户说"那两篇讲扩散模型的"时，标题里可能没有"扩散"两个字，规则匹配不到，
但 LLM 能按标题语义判断。

设计原则（与 strategy_selector / evidence_judge 一致）：
- LLM 只能在给定候选编号里选，不能编造文献；
- temperature=0，输出 JSON，保证可复现；
- 失败 / 输出不合法 / 选中不足时返回 None，调用方回退纯规则结果。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

SELECT_SYSTEM_PROMPT = (
    "你是文献库检索助手。根据用户的问题，从给定的候选文献里选出用户实际指代的那几篇。\n\n"
    "硬性规则：\n"
    "1. 只能从候选编号里选，绝对不能编造不存在的编号或文献。\n"
    "2. 用户明确给出标题、简称（如 DDPM）、关键词时，优先选标题/文件名对应的文献。\n"
    "3. 用户用语义描述指代（如“讲扩散模型的那两篇”“做蛋白质预测的工作”）时，"
    "按标题的语义领域判断。\n"
    "4. 最多选 5 篇；如果候选里没有用户所指的文献，picks 返回空数组。\n"
    "5. 不要因为候选只有一篇就硬选，不确定时宁可少选。\n\n"
    "只输出一个合法 JSON 对象，不要 Markdown 代码块，不要输出其他内容：\n"
    '{"picks": [1, 3], "reason": "用户提到扩散模型与蛋白质预测两个方向"}'
)

MAX_PICKS = 5


def _format_candidates(papers: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, paper in enumerate(papers, start=1):
        title = str(paper.get("title") or paper.get("file_name") or "").strip()
        year = str(paper.get("year") or "").strip()
        file_name = str(paper.get("file_name") or "").strip()
        extras = [part for part in (year, file_name) if part]
        suffix = f"（{'，'.join(extras)}）" if extras else ""
        lines.append(f"{index}. {title}{suffix}")
    return "\n".join(lines)


def _parse_picks(raw: str) -> dict[str, Any] | None:
    text = str(raw or "").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start:end])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def llm_select_papers(
    llm: Any,
    question: str,
    papers: list[dict[str, Any]],
    *,
    max_picks: int = MAX_PICKS,
) -> list[dict[str, Any]] | None:
    """让 LLM 从候选文献里选；失败返回 None，由调用方回退规则结果。

    Args:
        llm: LangChain BaseChatModel；为 None 或调用失败时返回 None
        question: 用户原问题
        papers: 候选文献（含 title / file_name / year / path）
        max_picks: 最多选几篇

    Returns:
        选中的文献列表（每项带 confidence / matched_terms）或 None
    """
    if llm is None or not papers:
        return None

    human_text = (
        f"用户问题：{question}\n\n"
        f"候选文献（共 {len(papers)} 篇）：\n{_format_candidates(papers)}\n\n"
        "请输出 JSON。"
    )
    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=SELECT_SYSTEM_PROMPT),
                HumanMessage(content=human_text),
            ]
        )
        content = getattr(response, "content", str(response))
        if isinstance(content, list):
            content = "".join(str(part) for part in content)
    except Exception:
        return None

    payload = _parse_picks(str(content))
    if not payload:
        return None

    picks = payload.get("picks")
    if not isinstance(picks, list):
        return None

    reason = str(payload.get("reason") or "").strip()
    selected: list[dict[str, Any]] = []
    seen: set[int] = set()
    for raw in picks:
        try:
            index = int(raw)
        except (TypeError, ValueError):
            continue
        # 越界编号直接丢弃，防止模型编造候选之外的文献
        if index < 1 or index > len(papers) or index in seen:
            continue
        seen.add(index)
        item = dict(papers[index - 1])
        item["confidence"] = 0.95
        item["matched_terms"] = [reason[:40]] if reason else ["大模型语义匹配"]
        selected.append(item)
        if len(selected) >= max_picks:
            break
    return selected or None
