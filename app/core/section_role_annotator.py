"""AI 驱动的章节角色标注器。

索引时（Docling 解析后、向量化前）调用，把每个章节的角色固化到 section metadata 的
``section_role`` 字段中。运行时 DocumentReader.section_role() 先读这个字段，有就直接用，
没有才走规则链兜底。

设计原则：
- 一次批量打包，整篇论文的章节一次 LLM 调用搞定（比逐章节调用省 N-1 倍 token）
- temperature=0，JSON 输出，保证输出可解析、可复现
- 模型不可用时静默返回空 dict，不阻塞索引流程
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

# 章节角色枚举（与 reading_agent.py 保持一致）
VALID_ROLES = (
    "title",
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiment",
    "discussion",
    "limitation",
    "conclusion",
    "noise",
    "other",
)

ROLE_SYSTEM_PROMPT = (
    "你是科研论文章节分类器。你会收到一篇论文的标题以及若干章节的标题、层次路径和前 80-120 字摘要。"
    "你需要把每个章节归入以下 10 个角色之一：\n"
    "  title（论文标题/首页）、abstract（摘要）、introduction（引言/背景/动机）、"
    "  related_work（相关工作/文献综述/背景知识）、method（方法/算法/框架/架构/训练/实现）、"
    "  experiment（实验/评估/结果/消融/基准测试）、discussion（讨论）、"
    "  limitation（局限/不足/未来工作/broader impact）、conclusion（结论/总结）、"
    "  noise（参考文献/致谢/作者贡献/冲突声明/数据可用性/伦理声明/补充材料）。\n\n"
    "硬性纪律：\n"
    "1. 只能从上面 10 个角色里选一个；拿不准的选 other，不要编造新角色。\n"
    "2. 参考文献/致谢/作者贡献/冲突声明/数据可用性/伦理声明/补充材料 → noise。\n"
    "3. 'Experimental Approach' / 'Experiments' / 'Results' / 'Evaluation' / 'Ablation' → experiment。\n"
    "4. 'Method' / 'Approach' / 'Architecture' / 'Algorithm' / 'Training' / 'Implementation' → method。\n"
    "5. 'Introduction' / 'Background' / 'Motivation' → introduction。\n"
    "6. 'Related Work' / 'Background' / 'Literature Review' → related_work。\n"
    "7. 'Limitations' / 'Future Work' / 'Broader Impact' / 'Discussion' 里出现局限/不足 → limitation。\n"
    "8. 如果标题看起来是 noise 但正文是方法/实验（如 'Supplementary Method Details'），按正文内容选 method/experiment，不要选 noise。\n"
    "9. 跨学科论文（生物/化学/物理/社科）的章节标题可能没有英文关键词，看正文摘要里在做什么：描述新方法 → method，报告数据/结果 → experiment。\n\n"
    "只输出一个合法 JSON 对象：\n"
    "{\"roles\": {\"section_id_1\": \"method\", \"section_id_2\": \"experiment\"}}\n"
    "键是输入里的 section_id，值是 10 个角色之一；不要输出 JSON 以外的任何内容，不要 Markdown 代码块。"
)


def _prepare_human(section_metas: list[dict[str, Any]], paper_title: str) -> str:
    """把章节元数据打包成 LLM 可读的输入。"""
    lines = [f"论文标题：{paper_title}"]
    lines.append("")
    lines.append("章节列表：")
    for idx, meta in enumerate(section_metas):
        section_id = str(meta.get("section_id") or f"s{idx}")
        title = str(meta.get("section_title") or "").strip()
        hierarchy = str(meta.get("section_hierarchy") or title).strip()
        pages = f"第 {meta.get('start_page', '?')}-{meta.get('end_page', '?')} 页"
        lines.append(f"[{section_id}] {hierarchy}（{pages}）")
    return "\n".join(lines)


def _parse_roles(raw: str, expected_ids: list[str]) -> dict[str, str]:
    """从模型输出中解析 section_id → role 映射。"""
    text = str(raw or "").strip()
    # 去掉可能的 JSON 代码块包裹
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # 尝试取第一个 { } 对
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start:end])
            except json.JSONDecodeError:
                return {}
        else:
            return {}
    roles_obj = data.get("roles") if isinstance(data, dict) else None
    if not isinstance(roles_obj, dict):
        return {}
    result: dict[str, str] = {}
    valid = set(VALID_ROLES)
    for sid, role in roles_obj.items():
        role_str = str(role or "").strip().lower()
        if role_str in valid and sid in expected_ids:
            result[sid] = role_str
    return result


def annotate_section_roles(
    llm: Any,
    section_metas: list[dict[str, Any]],
    paper_title: str,
) -> list[str | None]:
    """调用 LLM 给每个章节判角色，返回与 section_metas 等长的角色列表。

    模型不可用、API 调用失败或解析失败时返回全 None 列表，让调用方走规则链兜底。
    温度强制设为 0，确保输出可复现。
    """
    if llm is None or not section_metas:
        return [None] * len(section_metas)

    expected_ids = [str(meta.get("section_id") or "") for meta in section_metas]
    human_text = _prepare_human(section_metas, paper_title)
    try:
        # 绑定 temperature=0 保证输出可复现
        from app.core.llm_factory import bind_llm_temperature

        llm_0 = bind_llm_temperature(llm, 0.0)
        response = llm_0.invoke(
            [SystemMessage(content=ROLE_SYSTEM_PROMPT), HumanMessage(content=human_text)]
        )
        content = getattr(response, "content", str(response))
        roles_map = _parse_roles(content, expected_ids)
    except Exception:
        return [None] * len(section_metas)

    return [roles_map.get(sid) for sid in expected_ids]
