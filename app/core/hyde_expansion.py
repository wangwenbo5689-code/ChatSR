"""HyDE + 多路独立 query 改写。

HyDE（假设性文档嵌入）：让 LLM 先生成"理想答案会包含什么关键词/数字/指标"的语义描述，
用这个描述作为一条额外 query，比原问题的查询向量更接近真正相关的内容。

4 路独立改写：同一问题从不同视角改写，覆盖规则改写可能遗漏的关键词。

所有产出的 query 都追加到现有 build_expanded_queries 的结果中，
让下游 pipeline（_run_filtered_pipeline 等）自然并行处理 + RRF 融合。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

HYDE_SYSTEM_PROMPT = (
    "你是科研论文查询增强器。用户问了一个关于论文的问题，"
    "你需要写出一段「理想的参考文献片段」会包含哪些关键词、术语、数字、指标名称、章节标题。\n\n"
    "规则：\n"
    "1. 不要编造具体数值（除非问题里明确提到），但要写出可能出现的指标名、方法名、数据集名。\n"
    "2. 写成一段连贯的检索描述（英文为主，中英混排也可以），用于向量检索。\n"
    "3. 不要回答问题本身，只写参考文献里可能出现的术语和模式。\n"
    "4. 长度控制在 1-2 个自然句，包含尽可能多的检索相关关键词。\n\n"
    "示例：\n"
    "用户问题：DDPM 和 Score-based Diffusion 谁的生成质量更好，用什么指标衡量？\n"
    "你的输出：\n"
    "FID Fréchet Inception Score Inception Score comparison table DDPM Score-based Generative "
    "Diffusion Models experimental results quantitative evaluation image quality benchmark"
)

REWRITE_VIEWS = [
    {
        "name": "method",
        "description": "从方法/算法/机制视角改写，搜 method / approach / algorithm / architecture / formula",
    },
    {
        "name": "result",
        "description": "从实验结果/表格/数值视角改写，搜 accuracy / F1 / BLEU / table / result / evaluation",
    },
    {
        "name": "comparison",
        "description": "从对比/基准视角改写，搜 compared / baseline / outperform / ablation / vs",
    },
    {
        "name": "abstract",
        "description": "从摘要/结论视角改写，搜 abstract / conclusion / contribution / finding / summary",
    },
]

REWRITE_SYSTEM_PROMPT_TEMPLATE = (
    "你是科研论文查询改写器。请把用户问题从「{view_description}」"
    "改写成一条英文检索查询，用于在论文向量索引中召回相关片段。\n\n"
    "规则：\n"
    "1. 只输出一条简洁的英文查询（15 个词以内），不要解释。\n"
    "2. 保留问题里的论文名、模型名、数据集名、缩写、数字、符号。\n"
    "3. 偏向从标题、章节名、表格标题里会出现的词汇风格。\n"
    "4. 如果用户用中文提问，翻译成英文检索词。"
)


def generate_hyde_query(llm: Any, query: str) -> str | None:
    """生成 HyDE 查询。失败返回 None。"""
    if llm is None:
        return None
    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=HYDE_SYSTEM_PROMPT),
                HumanMessage(content=f"用户问题：{query}"),
            ]
        )
        content = getattr(response, "content", str(response))
    except Exception:
        return None
    hyde = str(content or "").strip()
    # HyDE 查询应该比原问题更长、关键词更密集；太短说明 LLM 没发挥好
    if len(hyde.split()) < 5:
        return None
    return hyde


def generate_view_queries(llm: Any, query: str, *, max_views: int = 4) -> list[str]:
    """4 路独立视角改写。失败返回空列表。"""
    if llm is None:
        return []
    results: list[str] = []
    llm_0 = llm.bind(temperature=0.0)
    for view in REWRITE_VIEWS[:max_views]:
        prompt = REWRITE_SYSTEM_PROMPT_TEMPLATE.format(view_description=view["description"])
        try:
            response = llm_0.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=f"用户问题：{query}"),
                ]
            )
            content = getattr(response, "content", str(response))
        except Exception:
            continue
        rewritten = str(content or "").strip()
        if rewritten and len(rewritten) > 5:
            results.append(rewritten)
    return results


def expand_with_hybrid_queries(
    llm: Any,
    original_query: str,
    base_queries: list[str],
    *,
    enable_hyde: bool = True,
    enable_views: bool = True,
) -> list[str]:
    """HyDE + 多路改写 → 追加到 base_queries 后返回去重列表。

    Args:
        llm: LangChain BaseChatModel；None 时完全跳过 HyDE 和改写，直接返回 base_queries
        original_query: 用户原问题
        base_queries: 现有 build_expanded_queries 产出的基础查询列表
        enable_hyde: 是否启用 HyDE
        enable_views: 是否启用 4 路视角改写

    Returns:
        去重后的完整查询列表
    """
    seen: set[str] = set()
    final: list[str] = []
    for q in base_queries or []:
        qn = str(q or "").strip()
        if qn and qn.lower() not in seen:
            seen.add(qn.lower())
            final.append(qn)

    if llm is None:
        return final

    if enable_hyde:
        hyde = generate_hyde_query(llm, original_query)
        if hyde and hyde.lower() not in seen:
            seen.add(hyde.lower())
            final.append(hyde)

    if enable_views:
        view_queries = generate_view_queries(llm, original_query)
        for vq in view_queries:
            if vq.lower() not in seen:
                seen.add(vq.lower())
                final.append(vq)

    return final
