"""CoT 触发判断：快速判断用户问题是否需要多步推理。

用 LLM（temperature=0.0）做一个极轻量的二元分类：这个问题是"简单事实查询"
还是"需要多步推理"。简单查询走原 prompt，复杂查询走 CoT prompt。

失败时默认走原 prompt（更保守，不增加延迟）。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

_COT_CLASSIFY_PROMPT = (
    "判断下面的用户问题是「简单事实查询」还是「需要多步推理」。\n\n"
    "简单事实查询（不需要 CoT）：\n"
    "  - 单个数值/参数/数据集名/定义的查点（\"参数量是多少\"、\"数据集叫什么\"、\"什么是 XX\"）\n"
    "  - 单个事实的是/否判断\n\n"
    "需要多步推理（启用 CoT）：\n"
    "  - \"为什么\"类因果解释\n"
    "  - 方法/模型之间的对比、优劣分析\n"
    "  - 公式/架构/机制的拆解推导\n"
    "  - 多个实验结果的综合分析、结论归纳\n"
    "  - 涉及\"综合来看\"\"整体而言\"\"哪种更好\"\"优缺点\"等的问题\n\n"
    "只输出一个单词：cot 或 simple，不要解释。"
)


def needs_cot_reasoning(llm: Any, query: str) -> bool:
    """判断 query 是否需要 CoT。默认 False（简单查询）。"""
    if llm is None:
        return False
    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=_COT_CLASSIFY_PROMPT),
                HumanMessage(content=str(query or "")),
            ]
        )
        content = getattr(response, "content", str(response)).strip().lower()
    except Exception:
        return False
    return content.startswith("cot")
