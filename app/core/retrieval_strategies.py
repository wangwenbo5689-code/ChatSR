"""可命名、可评测、可组合的检索策略注册表。

设计边界：
- 策略只描述“用哪条检索路径、查询怎么补、需要哪些证据槽位”，具体召回由
  RagRetrievalService 中对应的独立流水线执行；
- method / experiment / survey / gap / comparison / follow-up 各有独立检索路径，
  不再共用同一套 fact/overview 流水线；
- 策略选择是确定性的强/弱关键词加权分数 + 优先级，模型只能从注册表里选，
  不能自由发明策略。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalStrategy:
    """一条检索策略的静态定义。"""

    strategy_id: str
    scenario: str
    description: str
    pipeline: str
    query_mode: str = "default"
    query_hints: tuple[str, ...] = ()
    strong_keywords: tuple[str, ...] = ()
    weak_keywords: tuple[str, ...] = ()
    min_selection_score: int = 3
    selection_priority: int = 0
    requires_multi_document: bool = False
    requires_history: bool = False
    max_queries: int = 3
    max_documents: int = 5
    required_slots: tuple[str, ...] = ()
    min_evidence: int = 1
    min_sufficiency: float = 0.6
    retry_on_gap: bool = False
    fallback_strategy: str = "fact_lookup"

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "scenario": self.scenario,
            "description": self.description,
            "pipeline": self.pipeline,
            "query_mode": self.query_mode,
            "query_hints": list(self.query_hints),
            "strong_keywords": list(self.strong_keywords),
            "weak_keywords": list(self.weak_keywords),
            "min_selection_score": self.min_selection_score,
            "selection_priority": self.selection_priority,
            "requires_multi_document": self.requires_multi_document,
            "requires_history": self.requires_history,
            "max_queries": self.max_queries,
            "max_documents": self.max_documents,
            "required_slots": list(self.required_slots),
            "min_evidence": self.min_evidence,
            "min_sufficiency": self.min_sufficiency,
            "retry_on_gap": self.retry_on_gap,
            "fallback_strategy": self.fallback_strategy,
        }


# ----------------------------------------------------------------------
# 策略注册表：第一版只覆盖当前能执行的路径，新增策略必须先有评测集。
# ----------------------------------------------------------------------
STRATEGY_REGISTRY: dict[str, RetrievalStrategy] = {
    "document_overview": RetrievalStrategy(
        strategy_id="document_overview",
        scenario="document_overview",
        description="锁定单篇文献，按章节骨架还原全文纲要",
        pipeline="document_overview",
        selection_priority=50,
        required_slots=("overview", "structure"),
        min_sufficiency=0.5,
        fallback_strategy="general_overview",
    ),
    "general_overview": RetrievalStrategy(
        strategy_id="general_overview",
        scenario="general_overview",
        description="章节级广召回，适合概念、贡献、结论类问题",
        pipeline="general_overview",
        selection_priority=10,
        required_slots=("concept", "source_quote"),
        min_sufficiency=0.5,
        fallback_strategy="fact_lookup",
    ),
    "fact_lookup": RetrievalStrategy(
        strategy_id="fact_lookup",
        scenario="fact_lookup",
        description="element 级精确召回，适合事实、数值、定义类问题",
        pipeline="fact_qa",
        selection_priority=5,
        required_slots=("answer_fact", "source_quote"),
        min_sufficiency=0.5,
        fallback_strategy="general_overview",
    ),
    "method_mechanism": RetrievalStrategy(
        strategy_id="method_mechanism",
        scenario="method_mechanism",
        description="定向 Method 章节，补父章节与相邻段，适合机制/实现类问题",
        pipeline="method_mechanism",
        query_mode="method",
        query_hints=("method", "approach", "architecture", "implementation", "algorithm"),
        strong_keywords=(
            "方法",
            "机制",
            "原理",
            "架构",
            "如何实现",
            "怎么实现",
            "method",
            "mechanism",
            "architecture",
            "algorithm",
        ),
        weak_keywords=("实现", "结构", "设计", "模块", "approach", "implementation"),
        selection_priority=18,
        required_slots=("method_steps", "source_quote"),
        min_sufficiency=0.6,
        retry_on_gap=True,
        fallback_strategy="fact_lookup",
    ),
    "experiment_results": RetrievalStrategy(
        strategy_id="experiment_results",
        scenario="experiment_results",
        description="表格感知检索，补 caption 与实验章节，适合数据集/指标/结果类问题",
        pipeline="experiment_results",
        query_mode="experiment",
        query_hints=("experiment", "dataset", "benchmark", "metric", "result", "table"),
        strong_keywords=(
            "实验",
            "实验结果",
            "结果",
            "指标",
            "数据集",
            "表格",
            "准确率",
            "误差",
            "benchmark",
            "experiment",
            "metric",
            "dataset",
            "table",
        ),
        weak_keywords=("性能", "评估", "对比实验", "result"),
        min_selection_score=3,
        selection_priority=20,
        required_slots=("dataset", "metric", "result", "source_quote"),
        min_sufficiency=0.6,
        retry_on_gap=True,
        fallback_strategy="fact_lookup",
    ),
    "cross_paper_comparison": RetrievalStrategy(
        strategy_id="cross_paper_comparison",
        scenario="cross_paper_comparison",
        description="按维度拆解，对每篇论文并行检索，适合多文献对比",
        pipeline="per_document_fact",
        query_mode="comparison",
        query_hints=("compare", "comparison", "difference", "baseline"),
        strong_keywords=(
            "对比",
            "比较",
            "差异",
            "区别",
            "优劣",
            "vs",
            "versus",
            "compare",
            "comparison",
            "difference",
        ),
        weak_keywords=("baseline", "哪个更好", "各自"),
        min_selection_score=3,
        selection_priority=30,
        requires_multi_document=True,
        required_slots=("per_paper", "aspect", "source_quote"),
        min_evidence=2,
        min_sufficiency=0.6,
        retry_on_gap=True,
        fallback_strategy="fact_lookup",
    ),
    "survey_lineage": RetrievalStrategy(
        strategy_id="survey_lineage",
        scenario="survey_lineage",
        description="paper 层广覆盖 + 结论/未来工作，适合综述与发展脉络",
        pipeline="survey_lineage",
        query_mode="survey",
        query_hints=("survey", "lineage", "prior work", "evolution"),
        strong_keywords=(
            "综述",
            "研究现状",
            "发展脉络",
            "演进",
            "沿革",
            "survey",
            "review",
            "lineage",
            "evolution",
        ),
        weak_keywords=("发展", "现状", "prior work"),
        selection_priority=24,
        required_slots=("coverage", "lineage", "source_quote"),
        min_evidence=2,
        min_sufficiency=0.6,
        retry_on_gap=True,
        fallback_strategy="general_overview",
    ),
    "gap_analysis": RetrievalStrategy(
        strategy_id="gap_analysis",
        scenario="gap_analysis",
        description="检索局限、未来工作与矛盾结论，适合选题与创新点发现",
        pipeline="gap_analysis",
        query_mode="gap",
        query_hints=("limitation", "future work", "gap", "unexplored"),
        strong_keywords=(
            "研究空白",
            "空白",
            "创新点",
            "创新方向",
            "局限",
            "局限性",
            "未来工作",
            "未来方向",
            "gap",
            "limitation",
            "future work",
            "unexplored",
        ),
        weak_keywords=("不足", "可改进", "挑战", "novel"),
        min_selection_score=1,
        selection_priority=22,
        required_slots=("limitation", "gap", "source_quote"),
        min_evidence=1,
        min_sufficiency=0.6,
        retry_on_gap=True,
        fallback_strategy="fact_lookup",
    ),
    "follow_up": RetrievalStrategy(
        strategy_id="follow_up",
        scenario="follow_up",
        description="记忆优先，只补当前追问缺失的槽位",
        pipeline="follow_up",
        strong_keywords=(
            "它",
            "这个",
            "那个",
            "上面",
            "前面",
            "刚才",
            "继续",
            "还有",
            "then",
            "it",
            "that",
            "this",
        ),
        weak_keywords=("再", "接着", "前面提到"),
        selection_priority=16,
        requires_history=True,
        required_slots=("slot_fill", "source_quote"),
        min_sufficiency=0.5,
        fallback_strategy="fact_lookup",
    ),
    "attachment": RetrievalStrategy(
        strategy_id="attachment",
        scenario="attachment",
        description="只读取本轮附件，不检索知识库",
        pipeline="none",
        selection_priority=60,
        required_slots=("attachment_evidence",),
        min_sufficiency=0.5,
        fallback_strategy="",
    ),
}

VALID_STRATEGY_IDS = frozenset(STRATEGY_REGISTRY)


_SPECIALIZED_STRATEGY_IDS = (
    "cross_paper_comparison",
    "survey_lineage",
    "gap_analysis",
    "experiment_results",
    "method_mechanism",
    "follow_up",
)


def _normalize_query(text: str) -> str:
    return " ".join(str(text or "").lower().split())


def _extract_keyword_hits(
    text: str, keywords: tuple[str, ...]
) -> tuple[int, str]:
    remaining = text
    hits = 0
    for keyword in sorted(
        (str(item).strip().lower() for item in keywords if str(item).strip()),
        key=len,
        reverse=True,
    ):
        if not keyword:
            continue
        if keyword.isascii():
            pattern = re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE)
            if pattern.search(remaining):
                hits += 1
                remaining = pattern.sub(" ", remaining)
            continue
        if keyword in remaining:
            hits += 1
            remaining = remaining.replace(keyword, " ")
    return hits, remaining


def _count_keyword_hits(text: str, keywords: tuple[str, ...]) -> int:
    """按最长关键词优先匹配，避免“实验结果”同时命中“实验”“结果”重复计分。"""
    hits, _remaining = _extract_keyword_hits(text, keywords)
    return hits


def _score_strategy(
    strategy: RetrievalStrategy, text: str
) -> tuple[int, int]:
    strong_hits, remaining = _extract_keyword_hits(text, strategy.strong_keywords)
    weak_hits, _remaining = _extract_keyword_hits(remaining, strategy.weak_keywords)
    return strong_hits * 3 + weak_hits, strong_hits


_EXPLICIT_MULTI_PAPER_RE = re.compile(
    r"(两篇|三篇|多篇|几篇|各篇|这些论文|不同论文|跨论文|跨文献|多文献|论文之间|文献之间|"
    r"\bcompare\s+papers\b|\bacross\s+papers\b|\bbetween\s+papers\b|\bmultiple\s+papers\b|\bthese\s+papers\b)",
    re.IGNORECASE,
)

# 指向“某篇具体综述论文的正文内容/分类体系”的问题，应走语义检索而不是跨库盲枚举摘要。
_SPECIFIC_SURVEY_PAPER_RE = re.compile(
    r"((这篇|该|此|那篇|某)\s*(综述|survey)|"
    r"[a-z0-9\u4e00-\u9fff-]{2,}\s*(综述|survey)\s*(把|将|中|里|提出|划分|分为|总结了|指出|定义|给出|讨论)|"
    r"(综述|survey)\s*(论文|paper|文章)\s*(把|将|中|里|提出|划分|分为|总结|指出|定义)|"
    r"(划分成|划分为|分为哪|哪几个|哪三个|哪两个|哪几种|哪几类))",
    re.IGNORECASE,
)


def _has_explicit_multi_paper_cue(query: str) -> bool:
    return bool(_EXPLICIT_MULTI_PAPER_RE.search(str(query or "")))


def _is_specific_survey_paper_query(query: str) -> bool:
    return bool(_SPECIFIC_SURVEY_PAPER_RE.search(str(query or "")))


def score_strategies(
    query: str,
    *,
    multi_document: bool = False,
    has_history: bool = False,
) -> dict[str, int]:
    """返回所有可用策略的加权得分，便于日志与路由评测。"""
    text = _normalize_query(query)
    specific_survey_target = _is_specific_survey_paper_query(text)
    scores: dict[str, int] = {}
    for strategy_id in _SPECIALIZED_STRATEGY_IDS:
        strategy = STRATEGY_REGISTRY[strategy_id]
        if strategy.requires_multi_document and not multi_document:
            continue
        if strategy.requires_history and not has_history:
            continue
        if strategy_id == "survey_lineage" and specific_survey_target:
            continue
        score, _strong_hits = _score_strategy(strategy, text)
        if score >= strategy.min_selection_score:
            scores[strategy_id] = score
    return scores


def get_strategy(strategy_id: str | None) -> RetrievalStrategy:
    """按 id 取策略；未知 id 回退 fact_lookup，避免调用方拼错导致崩溃。"""
    normalized = str(strategy_id or "").strip()
    return STRATEGY_REGISTRY.get(normalized, STRATEGY_REGISTRY["fact_lookup"])


def _is_multi_document(
    selected_count: int,
    allowed_doc_count: int | None,
    query: str = "",
) -> bool:
    """仅当显式选中 >=2 篇论文，或全库模式下问题明确提及多篇/跨论文对比时才启用跨文献对比。"""
    if selected_count > 1:
        return True
    if selected_count == 1:
        return False
    if allowed_doc_count is not None and allowed_doc_count <= 1:
        return False
    return _has_explicit_multi_paper_cue(query)


def _pick_best_strategy(scores: dict[str, int]) -> RetrievalStrategy | None:
    if not scores:
        return None
    best_id = max(
        scores,
        key=lambda strategy_id: (
            scores[strategy_id],
            STRATEGY_REGISTRY[strategy_id].selection_priority,
        ),
    )
    return STRATEGY_REGISTRY[best_id]


def select_strategy_with_scores(
    query: str,
    intent: str | None = None,
    *,
    selected_count: int = 0,
    allowed_doc_count: int | None = None,
    has_history: bool = False,
    has_attachment: bool = False,
    requested_strategy: str | None = None,
) -> tuple[RetrievalStrategy, dict[str, int]]:
    """选择策略并返回加权得分，便于调试与路由评测。"""
    if has_attachment:
        return STRATEGY_REGISTRY["attachment"], {"attachment": 60}

    requested = str(requested_strategy or "").strip()
    if requested in VALID_STRATEGY_IDS:
        return STRATEGY_REGISTRY[requested], {requested: 100}

    resolved_intent = str(intent or "").strip().lower()
    if resolved_intent == "document_overview":
        return STRATEGY_REGISTRY["document_overview"], {"document_overview": 50}

    multi_doc = _is_multi_document(selected_count, allowed_doc_count, query)
    scores = score_strategies(
        query, multi_document=multi_doc, has_history=has_history
    )
    best = _pick_best_strategy(scores)
    if best is not None:
        return best, scores

    if resolved_intent == "general_overview":
        return STRATEGY_REGISTRY["general_overview"], {"general_overview": 10}
    return STRATEGY_REGISTRY["fact_lookup"], {"fact_lookup": 5}


def select_strategy(
    query: str,
    intent: str | None = None,
    *,
    selected_count: int = 0,
    allowed_doc_count: int | None = None,
    has_history: bool = False,
    has_attachment: bool = False,
    requested_strategy: str | None = None,
) -> RetrievalStrategy:
    """选择一条策略；具体规则由注册表中的强/弱关键词与优先级决定。"""
    strategy, _scores = select_strategy_with_scores(
        query,
        intent,
        selected_count=selected_count,
        allowed_doc_count=allowed_doc_count,
        has_history=has_history,
        has_attachment=has_attachment,
        requested_strategy=requested_strategy,
    )
    return strategy


def list_strategies() -> list[dict]:
    """给调试接口/日志用的策略清单。"""
    return [strategy.to_dict() for strategy in STRATEGY_REGISTRY.values()]


def validate_strategy_registry() -> list[str]:
    """检查注册表内部一致性，返回错误列表；空列表表示通过。"""
    errors: list[str] = []
    valid_pipelines = {
        "document_overview",
        "general_overview",
        "fact_qa",
        "method_mechanism",
        "experiment_results",
        "per_document_fact",
        "survey_lineage",
        "gap_analysis",
        "follow_up",
        "none",
    }
    for key, strategy in STRATEGY_REGISTRY.items():
        if strategy.strategy_id != key:
            errors.append(f"{key}: strategy_id 不一致")
        if strategy.pipeline not in valid_pipelines:
            errors.append(f"{key}: 未知 pipeline={strategy.pipeline}")
        if strategy.fallback_strategy and strategy.fallback_strategy not in STRATEGY_REGISTRY:
            errors.append(f"{key}: fallback={strategy.fallback_strategy} 不存在")
        if not strategy.required_slots:
            errors.append(f"{key}: required_slots 为空")
        if strategy.max_queries < 1 or strategy.max_documents < 1:
            errors.append(f"{key}: max_queries/max_documents 必须 >= 1")
        if strategy.min_selection_score < 0:
            errors.append(f"{key}: min_selection_score 不能为负")
    return errors
