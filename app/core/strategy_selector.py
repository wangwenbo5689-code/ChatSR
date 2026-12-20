"""LLM 驱动的检索策略选择器。

替代 ``retrieval_strategies.select_strategy_with_scores`` 的纯规则打分路径。
LLM 根据用户问题语义直接从 10 个预定义策略中选最匹配的，置信度不足时让规则兜底。

设计原则：
- LLM 只"在 10 个里挑一个"，不能发明新策略（保持证据纪律的边界）
- temperature=0，输出 JSON，保证可复现
- 失败时静默返回 None，调用方立即走规则链，不阻塞问答
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

# 与 retrieval_strategies.VALID_STRATEGY_IDS 保持一致
VALID_STRATEGIES = (
    "document_overview",
    "general_overview",
    "fact_lookup",
    "method_mechanism",
    "experimental_result",
    "cross_paper_comparison",
    "survey_lineage",
    "gap_analysis",
    "follow_up",
    "attachment",
)

STRATEGY_DESCRIPTIONS = {
    "document_overview": "单篇论文的整篇概述：贡献、方法、结果、局限、结论的综合梳理",
    "general_overview": "跨多篇论文的领域综述或全景扫描，不是单篇精读",
    "fact_lookup": "单个事实/数值/定义的查点，比如'模型参数量是多少'、'数据集叫什么'",
    "method_mechanism": "方法/算法/框架的原理、组成、工作机制、公式推导",
    "experimental_result": "实验设置、数据集、评估指标、结果数字、消融实验",
    "cross_paper_comparison": "两篇及以上论文在同一维度上的并列对比（方法/数据/指标/结果）",
    "survey_lineage": "方法继承链、相关工作演进、某技术的发展脉络",
    "gap_analysis": "论文未解决的问题、局限、未来工作、潜在改进方向",
    "follow_up": "基于上一轮对话/上文的延伸提问，有上下文依赖",
    "attachment": "附录/补充材料/表格/图片/公式细节的查阅",
}

STRATEGY_SYSTEM_PROMPT = (
    "你是科研论文检索策略分类器。根据用户的问题，从下面 10 个预定义策略里选最匹配的一个。\n\n"
    "策略定义：\n"
    + "\n".join(f"  - {sid}：{desc}" for sid, desc in STRATEGY_DESCRIPTIONS.items())
    + "\n\n硬性规则：\n"
      "1. 只能从上面 10 个策略里选一个，不能编造新策略。\n"
      "2. 选 document_overview 需要问题明确指向某一篇论文的整体内容；"
      "general_overview 则是要了解一个领域的整体面貌、涉及多篇论文但不是对比。\n"
      "3. 用户问题里有'对比 A 和 B'、'A 比 B 好多少'、'这两篇论文有什么不同' → cross_paper_comparison。\n"
      "4. 问题涉及数字、表格、准确率、F1、BLEU、参数量、数据集名称 → experimental_result 或 fact_lookup。\n"
      "5. 问题涉及'为什么'、'原理'、'怎么工作的'、'公式'、'架构' → method_mechanism。\n"
      "6. 问题涉及'局限'、'不足'、'未来工作'、'还没解决' → gap_analysis。\n"
      "7. 问题涉及演进脉络、谁先提出、谁继承了谁 → survey_lineage。\n"
      "8. 问题明显是基于上一轮对话追问 → follow_up。\n\n"
      "只输出一个合法 JSON 对象：\n"
      "{\"strategy\": \"method_mechanism\", \"confidence\": 0.92}\n"
      "confidence 是 0 到 1 之间的浮点数，表达你对这个选择的把握程度。"
      "不要输出 JSON 以外的任何内容，不要 Markdown 代码块。"
)

MIN_CONFIDENCE = 0.6


@dataclass
class StrategyChoice:
    strategy_id: str
    confidence: float


def _parse_strategy(raw: str) -> StrategyChoice | None:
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

    sid = str(data.get("strategy") or "").strip().lower()
    confidence = float(data.get("confidence", 0.0) or 0.0)
    if sid not in VALID_STRATEGIES or confidence < MIN_CONFIDENCE:
        return None
    return StrategyChoice(strategy_id=sid, confidence=confidence)


def select_strategy_via_llm(
    llm: Any,
    query: str,
    *,
    intent: str | None = None,
    selected_count: int = 0,
    allowed_doc_count: int | None = None,
    has_history: bool = False,
) -> StrategyChoice | None:
    """用 LLM 选检索策略。失败返回 None，让调用方走规则链兜底。

    Args:
        llm: LangChain BaseChatModel 实例；为 None 或调用失败时返回 None
        query: 用户原问题
        intent: 上游可能已经给出的意图（可为空）
        selected_count: 用户选中的文献数
        allowed_doc_count: 检索范围内的文献总数
        has_history: 是否有上文（影响 follow_up 策略判断）

    Returns:
        StrategyChoice 或 None
    """
    if llm is None:
        return None

    scope_info_parts = []
    if selected_count and selected_count >= 2:
        scope_info_parts.append(f"用户当前选中 {selected_count} 篇论文")
    elif selected_count == 1:
        scope_info_parts.append("用户当前选中 1 篇论文")
    if allowed_doc_count and allowed_doc_count > selected_count:
        scope_info_parts.append(f"检索库中共有 {allowed_doc_count} 篇论文")
    if intent:
        scope_info_parts.append(f"上游已分类意图：{intent}")
    if has_history:
        scope_info_parts.append("有上文对话历史")

    human_text = f"用户问题：{query}\n"
    if scope_info_parts:
        human_text += "\n上下文提示：\n- " + "\n- ".join(scope_info_parts)

    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=STRATEGY_SYSTEM_PROMPT),
                HumanMessage(content=human_text),
            ]
        )
        content = getattr(response, "content", str(response))
    except Exception:
        return None

    return _parse_strategy(content)
