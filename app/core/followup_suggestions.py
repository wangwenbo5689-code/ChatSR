"""零延迟深度追问推荐器（Follow-up Suggestions）。

基于当前问题、已命中的文献标题与章节角度，生成 2-3 条直击核心的下一步科研追问，
不额外消耗 LLM 调用延迟，点击即可发起自然的多轮追问（配合 active_papers 焦点记忆无缝承接）。
"""

from __future__ import annotations

import re
from typing import Any

_FORMULA_RE = re.compile(r"(公式|推导|损失|目标|变分|下界|equation|loss|objective|bound)", re.I)
_EXPERIMENT_RE = re.compile(r"(实验|结果|指标|对比|数据|基线|消融|bleu|fid|accuracy|table|benchmark)", re.I)
_LIMITATION_RE = re.compile(r"(局限|不足|缺点|问题|未来|改进|limitation|weakness|future)", re.I)
_METHOD_RE = re.compile(r"(方法|原理|架构|机制|流程|步骤|采样|训练|method|architecture|how)", re.I)


def _short_title(title: str, max_len: int = 34) -> str:
    clean = " ".join(str(title or "").split()).strip()
    if len(clean) <= max_len:
        return clean
    return clean[:max_len].rstrip() + "…"


def build_followup_suggestions(
    question: str,
    answer: str,
    sources: list[dict[str, Any]] | None,
    *,
    abstained: bool = False,
    limit: int = 3,
) -> list[str]:
    """返回最多 `limit` 条贴合当前论文与讨论角度的下一步追问。"""
    if abstained or not sources or not str(answer or "").strip():
        return []

    papers: list[str] = []
    seen_papers: set[str] = set()
    for src in sources:
        title = " ".join(str(src.get("doc_title") or "").split()).strip()
        if not title or title == "未知文献":
            continue
        key = title.casefold()
        if key not in seen_papers:
            seen_papers.add(key)
            papers.append(title)

    if not papers:
        return []

    q = str(question or "")
    asked_formula = bool(_FORMULA_RE.search(q))
    asked_exp = bool(_EXPERIMENT_RE.search(q))
    asked_lim = bool(_LIMITATION_RE.search(q))
    asked_method = bool(_METHOD_RE.search(q))

    primary = _short_title(papers[0])
    candidates: list[str] = []

    if len(papers) >= 2:
        p1 = _short_title(papers[0], 26)
        p2 = _short_title(papers[1], 26)
        candidates.append(f"对比《{p1}》和《{p2}》在核心方法与适用场景上的主要差异？")

    if not asked_formula and ("$" in str(answer or "") or asked_method):
        candidates.append(f"请一步步解释《{primary}》核心方法背后的数学原理与关键损失函数")
    if not asked_exp:
        candidates.append(f"《{primary}》在主要数据集上的实验结果与基线对比表现如何？")
    if not asked_method:
        candidates.append(f"《{primary}》的核心架构与训练/推理流程具体是如何设计的？")
    if not asked_lim:
        candidates.append(f"《{primary}》目前存在哪些局限性或作者提到的未来改进方向？")
    if asked_formula:
        candidates.append(f"《{primary}》中这个目标函数/推导在实际训练和采样时带来了什么影响？")

    q_norm = re.sub(r"\s+", "", q).lower()
    result: list[str] = []
    for item in candidates:
        if re.sub(r"\s+", "", item).lower() == q_norm:
            continue
        if item not in result:
            result.append(item)
        if len(result) >= limit:
            break
    return result
