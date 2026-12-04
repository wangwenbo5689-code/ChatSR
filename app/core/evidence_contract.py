"""证据契约：把“证据够不够”变成槽位化的可检查报告。

这里刻意不使用“LLM 说够了”作为唯一判据：
- 先按策略声明的 required_slots 做确定性检查；
- 再把 missing_slots 映射到下一策略，供编排器决定是否定向重检；
- 无法识别的纯文本引用（例如测试替身）标记为 unverified，不触发额外检索。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.core.retrieval_strategies import RetrievalStrategy, get_strategy

_METHOD_RE = re.compile(
    r"(method|approach|architecture|algorithm|mechanism|propose|module|方法|机制|架构|算法)",
    re.IGNORECASE,
)
_MECHANISM_RE = re.compile(
    r"(because|therefore|thus|so that|in order to|consist of|composed of|"
    r"机制|原理|由于|因此|从而|由.*组成)",
    re.IGNORECASE,
)
_DATASET_RE = re.compile(
    r"(dataset|corpus|benchmark|training data|test set|数据集|语料|基准|训练集|测试集)",
    re.IGNORECASE,
)
_METRIC_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*%|\b(?:bleu|rouge|f1|accuracy|precision|recall|auc|"
    r"top-?1|top-?5|perplexity|wer|cer|map|ndcg)\b|指标|准确率|召回率|误差)",
    re.IGNORECASE,
)
_RESULT_RE = re.compile(
    r"(result|outperform|improve|achieve|compared|baseline|结果|表现|优于|提升|相比)",
    re.IGNORECASE,
)
_FINDING_RE = re.compile(
    r"(conclusion|we find|we show|suggest|indicate|结论|我们发现|表明|说明)",
    re.IGNORECASE,
)
_LINEAGE_RE = re.compile(
    r"(prior|previous|earlier|follow-up|builds on|extend|evolution|lineage|"
    r"related work|introduction|background|先前|之前|早期|后续|继承|发展|演进|相关工作|引言|背景)",
    re.IGNORECASE,
)
_LIMITATION_RE = re.compile(
    r"(limitation|drawback|shortcoming|weakness|不足|局限|缺点|限制)",
    re.IGNORECASE,
)
_FUTURE_RE = re.compile(
    r"(future work|we leave|open problem|next step|未来工作|后续工作|待研究)",
    re.IGNORECASE,
)
_GAP_RE = re.compile(
    r"(gap|unexplored|not studied|remains unclear|lack of|空白|尚未|未被|缺乏)",
    re.IGNORECASE,
)

_GENERIC_SLOTS = {
    "source_quote",
    "evidence",
    "answer_fact",
    "concept",
    "slot_fill",
    "attachment_evidence",
    "overview",
}


@dataclass
class EvidenceItem:
    """一条可引用证据。"""

    text: str
    doc_hash: str = ""
    doc_title: str = ""
    section_title: str = ""
    page: Any = None
    score: float = 0.0
    kind: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_reference(cls, reference: Any) -> EvidenceItem:
        if isinstance(reference, str):
            return cls(text=reference.strip(), kind="unknown")

        if not isinstance(reference, dict):
            return cls(text=str(reference or "").strip(), kind="unknown")

        text = str(
            reference.get("text") or reference.get("content") or reference.get("page_content") or ""
        ).strip()
        metadata = reference.get("metadata") or reference.get("meta") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (TypeError, ValueError):
                metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}

        kind_raw = " ".join(
            str(metadata.get(key) or "") for key in ("element_type", "source_type", "type", "level")
        ).lower()
        if "table" in kind_raw or "表格" in kind_raw:
            kind = "table"
        elif "figure" in kind_raw or "image" in kind_raw:
            kind = "figure"
        elif metadata:
            kind = "text"
        else:
            kind = "unknown"

        score_raw = reference.get("score", metadata.get("_fused_score", metadata.get("score", 0)))
        try:
            score = float(score_raw or 0)
        except (TypeError, ValueError):
            score = 0.0

        return cls(
            text=text,
            doc_hash=str(metadata.get("doc_hash") or metadata.get("paper_id") or "").strip(),
            doc_title=str(metadata.get("paper_title") or metadata.get("title") or "").strip(),
            section_title=str(metadata.get("section_title") or "").strip(),
            page=metadata.get("page") or metadata.get("start_page"),
            score=score,
            kind=kind,
            metadata=dict(metadata),
        )


@dataclass
class EvidenceSlot:
    """一个证据槽位的检查结果。"""

    name: str
    status: str  # supported / missing / unverified
    item_count: int = 0
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "item_count": self.item_count,
            "reason": self.reason,
        }


@dataclass
class EvidenceReport:
    """一次检索的证据充分性报告。"""

    strategy_id: str
    scenario: str
    slots: list[EvidenceSlot]
    sufficiency: float
    usable: bool
    missing_slots: list[str]
    next_strategy: str
    item_count: int
    distinct_documents: int
    unknown_support: bool = False

    def to_dict(self, *, include_items: bool = False, items: list[EvidenceItem] | None = None):
        payload = {
            "strategy_id": self.strategy_id,
            "scenario": self.scenario,
            "sufficiency": round(float(self.sufficiency), 3),
            "usable": bool(self.usable),
            "missing_slots": list(self.missing_slots),
            "next_strategy": self.next_strategy,
            "item_count": self.item_count,
            "distinct_documents": self.distinct_documents,
            "unknown_support": bool(self.unknown_support),
            "slots": [slot.to_dict() for slot in self.slots],
        }
        if include_items:
            payload["items"] = [
                {
                    "doc_hash": item.doc_hash,
                    "doc_title": item.doc_title,
                    "section_title": item.section_title,
                    "page": item.page,
                    "kind": item.kind,
                    "score": item.score,
                    "text": item.text[:240],
                }
                for item in list(items or [])
            ]
        return payload


def _supports_slot(
    slot: str,
    item: EvidenceItem,
    *,
    distinct_documents: int,
    distinct_aspects: int,
    expected_docs: int,
) -> bool:
    text = f"{item.section_title}\n{item.text}"
    if slot == "aspect":
        return distinct_aspects >= 2
    if slot in _GENERIC_SLOTS:
        return bool(item.text)
    if slot == "structure":
        return bool(item.section_title or item.metadata.get("section_id") or len(item.text) >= 120)
    if slot in {"method", "method_steps"}:
        return bool(_METHOD_RE.search(text))
    if slot == "mechanism":
        return bool(_MECHANISM_RE.search(text))
    if slot == "dataset":
        return item.kind == "table" or bool(_DATASET_RE.search(text))
    if slot == "metric":
        return item.kind == "table" or bool(_METRIC_RE.search(text))
    if slot == "result":
        return item.kind == "table" or bool(_METRIC_RE.search(text) and _RESULT_RE.search(text))
    if slot == "finding":
        return bool(_FINDING_RE.search(text))
    if slot == "per_paper":
        return distinct_documents >= 2
    if slot == "coverage":
        return distinct_documents >= max(2, min(expected_docs, 5))
    if slot == "lineage":
        return bool(
            _LINEAGE_RE.search(text)
            or item.metadata.get("year")
            or item.metadata.get("source_type") == "survey_paper"
            or item.metadata.get("survey_role")
            in {"introduction", "related_work", "background", "conclusion", "future_work"}
        )
    if slot == "limitation":
        return item.metadata.get("gap_role") == "limitation" or bool(
            _LIMITATION_RE.search(text)
        )
    if slot == "gap":
        return (
            item.metadata.get("gap_role") in {"limitation", "future_work"}
            or bool(_GAP_RE.search(text))
            or bool(_LIMITATION_RE.search(text) and _FUTURE_RE.search(text))
        )
    if slot == "future_work":
        return item.metadata.get("gap_role") == "future_work" or bool(
            _FUTURE_RE.search(text)
        )
    return bool(item.text)


_RECOMMENDATIONS = {
    "method": "method_mechanism",
    "method_steps": "method_mechanism",
    "mechanism": "method_mechanism",
    "dataset": "experiment_results",
    "metric": "experiment_results",
    "result": "experiment_results",
    "per_paper": "cross_paper_comparison",
    "aspect": "cross_paper_comparison",
    "coverage": "survey_lineage",
    "lineage": "survey_lineage",
    "limitation": "gap_analysis",
    "gap": "gap_analysis",
    "future_work": "gap_analysis",
    "structure": "general_overview",
    "overview": "general_overview",
    "answer_fact": "fact_lookup",
}


def _recommend_next(strategy: RetrievalStrategy, missing_slots: list[str]) -> str:
    for slot in missing_slots:
        candidate = _RECOMMENDATIONS.get(slot)
        if candidate and candidate != strategy.strategy_id:
            return candidate
    if strategy.fallback_strategy and strategy.fallback_strategy != strategy.strategy_id:
        return strategy.fallback_strategy
    return ""


def build_evidence_report(
    references: list[Any] | None,
    strategy: RetrievalStrategy | str,
    *,
    expected_doc_count: int | None = None,
) -> EvidenceReport:
    """把检索结果映射成槽位报告。"""
    resolved = get_strategy(strategy if isinstance(strategy, str) else strategy.strategy_id)
    items = [EvidenceItem.from_reference(reference) for reference in (references or [])]
    distinct_documents = len({item.doc_hash for item in items if item.doc_hash})
    distinct_aspects = len(
        {
            str(item.metadata.get("comparison_aspect") or "").strip()
            for item in items
            if str(item.metadata.get("comparison_aspect") or "").strip()
        }
    )
    expected_docs = int(expected_doc_count or 0)

    unknown_support = bool(items) and all(
        item.kind == "unknown" and not item.doc_hash for item in items
    )
    if unknown_support:
        slots = [
            EvidenceSlot(
                name=slot,
                status="unverified",
                item_count=len(items),
                reason="引用缺少元数据，无法做槽位核验",
            )
            for slot in resolved.required_slots
        ]
        return EvidenceReport(
            strategy_id=resolved.strategy_id,
            scenario=resolved.scenario,
            slots=slots,
            sufficiency=0.5,
            usable=True,
            missing_slots=[],
            next_strategy="",
            item_count=len(items),
            distinct_documents=distinct_documents,
            unknown_support=True,
        )

    slots: list[EvidenceSlot] = []
    for slot in resolved.required_slots:
        matches = [
            item
            for item in items
            if _supports_slot(
                slot,
                item,
                distinct_documents=distinct_documents,
                distinct_aspects=distinct_aspects,
                expected_docs=expected_docs,
            )
        ]
        if matches:
            slots.append(EvidenceSlot(name=slot, status="supported", item_count=len(matches)))
        else:
            slots.append(
                EvidenceSlot(
                    name=slot,
                    status="missing",
                    item_count=0,
                    reason="未检索到满足该槽位的证据",
                )
            )

    missing_slots = [slot.name for slot in slots if slot.status == "missing"]
    total = max(len(slots), 1)
    sufficiency = (total - len(missing_slots)) / total
    usable = (
        bool(items)
        and len(items) >= resolved.min_evidence
        and sufficiency >= resolved.min_sufficiency
    )
    next_strategy = ""
    if resolved.retry_on_gap and missing_slots and not usable:
        next_strategy = _recommend_next(resolved, missing_slots)

    return EvidenceReport(
        strategy_id=resolved.strategy_id,
        scenario=resolved.scenario,
        slots=slots,
        sufficiency=sufficiency,
        usable=usable,
        missing_slots=missing_slots,
        next_strategy=next_strategy,
        item_count=len(items),
        distinct_documents=distinct_documents,
        unknown_support=False,
    )
