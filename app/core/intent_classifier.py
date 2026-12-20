"""LLM 意图分类器：把用户消息归入 4 类科研问答意图。

ChatSR 有 3 个核心执行模式（对比 / 精读 / 常规检索问答 / 直接对话）。
原来靠正则关键词匹配来路由，但像"那几篇讲扩散模型的论文哪个好"这种没命中
"对比/比较"硬词的问法会误路由到常规问答。

本模块用 LLM（temperature=0.0）做一个轻量的四分类，输出结构化 JSON，
上层根据置信度决定是否采纳。不可用 / 输出不合法 / 置信度低时返回 None，
由调用方走规则兜底。

设计纪律：
1. 只做选择，不发明——输出 intent 必须落在白名单里
2. 失败返回 None，不 raise
3. 白名单严格校验，不信任 LLM 能准确遵守约束
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

INTENT_LABELS = frozenset({"comparison", "reading", "kb_qa", "direct"})

_INTENT_CLASSIFY_PROMPT = (
    "你是科研文献问答系统的意图路由决策器。根据用户的问题和上下文信息，"
    "把问题归入以下 4 类之一：\n\n"
    "comparison —— 多文献横向对比：用户想比较 2 篇及以上论文的优劣、差异、"
    "方法异同、结果对比、优缺点分析。典型问法：\"XX 和 YY 哪个好\"、\"这两篇"
    "方法有什么差异\"、\"横向对比一下\"\n\n"
    "reading —— 单篇深度精读：仅当用户明确要求系统精读、逐节拆解、通篇总结"
    "某一篇具体论文时选择。典型问法：\"精读这篇\"、\"帮我逐节梳理 ReAct 的方法与实验\"、"
    "\"全文总结一下这篇论文\"\n\n"
    "kb_qa —— 常规检索与深度推导问答：包括文献定位（\"哪篇文章/哪篇论文讲了 X\"、"
    "\"库里有哪些关于 X 的工作\"）、概念解释、公式推导、跨论文事实或机制问答。"
    "即使只问某篇论文里的一个具体问题或方法原理，只要不是要求通篇逐节精读，也归入 kb_qa。\n\n"
    "direct —— 直接对话：用户没有查文献的意图，只是闲聊或问系统自身的问题，"
    "典型问法：\"你是谁\"、\"介绍一下你的功能\"、\"你好\"\n\n"
    "额外提示：\n"
    "- 用户开启「深度推导模式」仅代表希望更严谨、深入的推理与论证，"
    "绝不代表必须进入单篇精读模板（reading）；请严格按用户真实问题意图在 "
    "kb_qa / comparison / reading 中决策\n"
    "- 问\"哪篇论文/文章讲了 X\"、\"谁提出了 X\" 属于文献定位查询，必须归入 kb_qa，不要选 reading\n"
    "- 如果用户问题涉及\"哪个好\"、\"差异\"、\"对比\"、\"优劣\"、\"vs\"这类"
    "对比语义，即使没显式说\"对比\"二字，也归入 comparison\n"
    "- 如果用户说\"精读\"、\"逐节拆解\"、\"通篇总结\"且指向单篇文献，归入 reading\n"
    "- 用户同时传了多个文献文件但问题是\"这几个文件讲了什么\"，优先归入"
    "comparison（多文件意味着天然对比）\n"
    "- 若用户使用\"它 / 该方法 / 这篇论文\"等单数指代词追问其相比基线（如标准 ResNet）的实验提升，"
    "属于承接上下文的单篇追问，必须归入 kb_qa，不要归入 comparison\n\n"
    "输出一个合法 JSON 对象，不要 Markdown 代码块、不要多余说明：\n"
    "{\"intent\": \"comparison|reading|kb_qa|direct\", "
    "\"confidence\": 0.0-1.0, \"reason\": \"一句话理由\"}"
)

_THRESHOLD = 0.6


def classify_intent(
    llm: Any,
    message: str,
    *,
    has_attachment: bool = False,
    selected_count: int = 0,
    kb_retrieval_enabled: bool = True,
    deep_mode: bool = False,
    compare_mode: bool = False,
) -> dict[str, Any] | None:
    """LLM 意图分类。返回 {"intent": ..., "confidence": ..., "reason": ...} 或 None。

    None 表示 LLM 不可用 / 输出不合法 / 置信度不够 —— 调用方必须走规则兜底。
    """
    if llm is None:
        return None

    hint = _build_hint(
        has_attachment=has_attachment,
        selected_count=selected_count,
        kb_retrieval_enabled=kb_retrieval_enabled,
        deep_mode=deep_mode,
        compare_mode=compare_mode,
    )
    human_text = f"{hint}\n\n用户问题：{message}" if hint else f"用户问题：{message}"

    try:
        llm_0 = llm.bind(temperature=0.0)
        response = llm_0.invoke(
            [
                SystemMessage(content=_INTENT_CLASSIFY_PROMPT),
                HumanMessage(content=human_text),
            ]
        )
        raw = getattr(response, "content", str(response)).strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"LLM 意图分类调用失败，回退规则：{exc}")
        return None

    data = _parse_intent_json(raw)
    if data is None:
        return None

    intent = data.get("intent")
    if intent not in INTENT_LABELS:
        logger.debug(f"LLM 意图分类输出白名单外值: {intent}，丢弃")
        return None

    confidence = float(data.get("confidence") or 0.0)
    if confidence < _THRESHOLD:
        logger.debug(f"LLM 意图分类置信度 {confidence:.2f} < {_THRESHOLD}，回退规则")
        return None

    return {
        "intent": intent,
        "confidence": round(confidence, 2),
        "reason": str(data.get("reason") or "")[:120],
    }


def _build_hint(
    *,
    has_attachment: bool,
    selected_count: int,
    kb_retrieval_enabled: bool,
    deep_mode: bool,
    compare_mode: bool,
) -> str:
    parts: list[str] = []
    if has_attachment:
        parts.append("用户上传了一个附件文件")
    if selected_count > 0:
        parts.append(f"用户勾选了 {selected_count} 篇文献")
    if deep_mode:
        parts.append(
            "用户开启了深度推导模式（期望更深入的分析与推导，请按问题真实意图决定是 kb_qa / comparison / reading，不要盲目选 reading）"
        )
    if compare_mode:
        parts.append("用户开启了多文献对比模式")
    if not kb_retrieval_enabled:
        parts.append("用户关闭了文献库检索")
    return "；".join(parts)


def _parse_intent_json(raw: str) -> dict[str, Any] | None:
    """从 LLM 输出里提取 JSON 对象 —— 宽松解析，不 raise。"""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 兼容 LLM 在 JSON 外面包了 ```json ... ``` 或解释文字
    match = re.search(r"\{[^}]+\}", text, re.DOTALL)
    if match is None:
        return None
    try:
        obj = json.loads(match.group(0))
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        return None
    return None
