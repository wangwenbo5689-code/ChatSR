"""问答编排图（LangGraph）。

设计边界：
- 本模块只负责“编排”，不实现检索与生成：意图分类、查询扩展、三态流水线选择、
  充分性判定、证据不足时的重试与拒答，全部通过调用 RagRetrievalService 的既有方法完成；
- 生成（流式输出）留在图之外，图只产出 references / 意图 / 拒答状态，
  因此不会破坏现有 SSE 流式链路；
- LangGraph 不可用时返回 None，由调用方回退到原有的过程式流水线。

图结构：
    resolve_intent -> validate_document_scope -> select_strategy -> expand -> retrieve -> grade
      -+-> done(END)
      +-> rewrite(定向换策略/原始查询重试) -> expand
      +-> abstain -> END
"""

from __future__ import annotations

from typing import Any, TypedDict

from loguru import logger

from app.core.evidence_contract import build_evidence_report
from app.core.retrieval_strategies import select_strategy_with_scores

try:  # pragma: no cover - 依赖缺失时走回退路径
    from langgraph.graph import END, StateGraph
except Exception:  # noqa: BLE001
    END = None
    StateGraph = None

MAX_RETRIES = 1
MAX_EVIDENCE_RETRIES = 1
ABSTAIN_NO_EVIDENCE = "no_evidence"
ABSTAIN_INSUFFICIENT_EVIDENCE = "insufficient_evidence"
ABSTAIN_DOCUMENT_SELECTION = "document_selection_required"


class QaState(TypedDict, total=False):
    """图状态：字段显式声明，便于日志回放与测试断言。"""

    query: str
    intent: str
    intent_source: str
    history: list[Any]
    history_summary: str
    selected_doc_paths: list[str]
    selected_count: int
    doc_hash: str
    allowed_doc_hashes: Any | None
    strategy_id: str
    strategy: dict[str, Any]
    strategy_scores: dict[str, int]
    sub_queries: list[str]
    references: list[Any]
    evidence_report: dict[str, Any]
    sufficiency: float
    evidence_sufficient: bool
    missing_slots: list[str]
    next_strategy: str
    retries: int
    abstained: bool
    abstain_reason: str
    trace_ctx: dict[str, Any]


class QaOrchestrator:
    """把问答的检索编排抽象成显式状态图。

    所有节点都复用 RagRetrievalService 的既有实现，图本身不改变检索算法，
    只是把原本埋在 if/elif 里的分支与降级路径显式化。
    """

    def __init__(self, service):
        self.service = service
        self.rag = service.rag
        self.available = StateGraph is not None
        self._graph = self._build() if self.available else None

    # ------------------------------------------------------------------
    # 图构建
    # ------------------------------------------------------------------
    def _build(self):
        graph = StateGraph(QaState)
        graph.add_node("resolve_intent", self._resolve_intent)
        graph.add_node("validate_document_scope", self._validate_document_scope)
        graph.add_node("select_strategy", self._select_strategy)
        graph.add_node("expand", self._expand)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("grade", self._grade)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("abstain", self._mark_abstain)
        graph.set_entry_point("resolve_intent")
        graph.add_edge("resolve_intent", "validate_document_scope")
        graph.add_edge("validate_document_scope", "select_strategy")
        graph.add_edge("select_strategy", "expand")
        graph.add_edge("expand", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"done": END, "retry": "rewrite", "abstain": "abstain"},
        )
        graph.add_edge("rewrite", "expand")
        graph.add_edge("abstain", END)
        return graph.compile()

    # ------------------------------------------------------------------
    # 节点
    # ------------------------------------------------------------------
    def _resolve_intent(self, state: QaState) -> dict[str, Any]:
        """只在上游没有可用意图时兜底分类，正常主路径不重复调用分类器。"""
        query = str(state.get("query") or "")
        provided = str(state.get("intent") or "").strip().lower()
        intent = self.service._resolve_intent_once(query, intent=state.get("intent"))
        intent_source = "provided" if provided in self.service.VALID_INTENTS else "classified"
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_resolve_intent",
            intent=intent,
            intent_source=intent_source,
        )
        return {"intent": intent, "intent_source": intent_source}

    def _validate_document_scope(self, state: QaState) -> dict[str, Any]:
        """文档概述必须锁定单篇；其他意图直接透传。"""
        intent = str(state.get("intent") or "")
        if intent != "document_overview":
            return {}
        doc_hash = self.service._validate_document_scope(
            intent,
            int(state.get("selected_count") or 0),
            state.get("allowed_doc_hashes"),
        )
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_validate_document_scope",
            intent=intent,
            doc_hash=doc_hash,
        )
        return {"doc_hash": doc_hash}

    def _select_strategy(self, state: QaState) -> dict[str, Any]:
        intent = str(state.get("intent") or "")
        allowed = state.get("allowed_doc_hashes")
        try:
            allowed_doc_count = len(allowed) if allowed is not None else None
        except TypeError:
            allowed_doc_count = None
        strategy, strategy_scores = select_strategy_with_scores(
            str(state.get("query") or ""),
            intent,
            selected_count=int(state.get("selected_count") or 0),
            allowed_doc_count=allowed_doc_count,
            has_history=bool(state.get("history")),
            requested_strategy=state.get("next_strategy") or "",
        )
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_select_strategy",
            intent=intent,
            strategy_id=strategy.strategy_id,
            strategy_scores=strategy_scores,
            retries=int(state.get("retries") or 0),
        )
        return {
            "strategy_id": strategy.strategy_id,
            "strategy": strategy.to_dict(),
            "strategy_scores": strategy_scores,
            "next_strategy": "",
            "missing_slots": [],
            "evidence_sufficient": False,
        }

    def _expand(self, state: QaState) -> dict[str, Any]:
        intent = str(state.get("intent") or "")
        if intent == "document_overview":
            return {"sub_queries": [str(state.get("query") or "")]}
        strategy_id = str(state.get("strategy_id") or "")
        planned = list(state.get("sub_queries") or [])
        if planned:
            return {"sub_queries": self.service.enrich_strategy_queries(planned, strategy_id)}
        queries = self.service.build_expanded_queries(
            str(state.get("query") or ""),
            intent,
            history=state.get("history"),
            history_summary=state.get("history_summary"),
            strategy_id=strategy_id,
        )
        return {"sub_queries": list(queries or [])}

    def _retrieve(self, state: QaState) -> dict[str, Any]:
        intent = str(state.get("intent") or "")
        allowed = state.get("allowed_doc_hashes")
        strategy_id = str(state.get("strategy_id") or "fact_lookup")
        references = self.service.run_strategy_pipeline(
            strategy_id=strategy_id,
            query=str(state.get("query") or ""),
            expanded_queries=list(state.get("sub_queries") or []),
            allowed_doc_hashes=allowed,
            selected_count=int(state.get("selected_count") or 0),
            doc_hash=str(state.get("doc_hash") or ""),
            history=state.get("history"),
            history_summary=state.get("history_summary"),
        )
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_retrieve",
            intent=intent,
            strategy_id=strategy_id,
            reference_count=len(references or []),
            retries=int(state.get("retries") or 0),
        )
        return {"references": list(references or [])}

    def _grade(self, state: QaState) -> dict[str, Any]:
        references = state.get("references") or []
        allowed = state.get("allowed_doc_hashes")
        try:
            expected_docs = len(allowed) if allowed is not None else None
        except TypeError:
            expected_docs = None
        report = build_evidence_report(
            references,
            str(state.get("strategy_id") or "fact_lookup"),
            expected_doc_count=expected_docs,
        )
        payload = report.to_dict()
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_grade",
            strategy_id=report.strategy_id,
            sufficiency=payload["sufficiency"],
            usable=payload["usable"],
            missing_slots=payload["missing_slots"],
            next_strategy=payload["next_strategy"],
        )
        return {
            "evidence_report": payload,
            "sufficiency": float(report.sufficiency),
            "evidence_sufficient": bool(report.usable),
            "missing_slots": list(report.missing_slots),
            "next_strategy": report.next_strategy,
            "abstained": not references,
            "abstain_reason": "" if references else ABSTAIN_NO_EVIDENCE,
        }

    def _rewrite(self, state: QaState) -> dict[str, Any]:
        # 有证据但槽位缺失时，换一条策略做定向重检；完全无证据时保持原策略，
        # 用原始提问再检索一次，避免在空库上反复换策略。
        references = state.get("references") or []
        next_strategy = str(state.get("next_strategy") or "").strip()
        updates: dict[str, Any] = {
            "retries": int(state.get("retries") or 0) + 1,
            "abstained": False,
            "abstain_reason": "",
        }
        if references and next_strategy and next_strategy != state.get("strategy_id"):
            updates["strategy_id"] = next_strategy
            updates["sub_queries"] = []
        else:
            updates["sub_queries"] = [str(state.get("query") or "")]
        return updates

    def _mark_abstain(self, state: QaState) -> dict[str, Any]:
        reason = str(state.get("abstain_reason") or ABSTAIN_NO_EVIDENCE)
        if state.get("references") and not state.get("evidence_sufficient"):
            reason = ABSTAIN_INSUFFICIENT_EVIDENCE
        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_abstain",
            intent=state.get("intent"),
            strategy_id=state.get("strategy_id"),
            reason=reason,
        )
        return {"abstained": True, "abstain_reason": reason}

    # ------------------------------------------------------------------
    # 条件边
    # ------------------------------------------------------------------
    @staticmethod
    def _route_after_grade(state: QaState) -> str:
        references = state.get("references") or []
        retries = int(state.get("retries") or 0)
        strategy_id = str(state.get("strategy_id") or "")
        next_strategy = str(state.get("next_strategy") or "")

        if references and state.get("evidence_sufficient"):
            return "done"
        if references and next_strategy and next_strategy != strategy_id:
            if retries < MAX_EVIDENCE_RETRIES:
                return "retry"
            # 定向重检后仍不充分：保留可用证据回答，由生成侧提示证据边界。
            return "done"
        if not references:
            if retries >= MAX_RETRIES:
                return "abstain"
            if str(state.get("intent")) == "document_overview":
                return "abstain"
            if (state.get("sub_queries") or []) == [str(state.get("query") or "")]:
                return "abstain"
            return "retry"
        return "done"

    # ------------------------------------------------------------------
    # 对外入口
    # ------------------------------------------------------------------
    def run(
        self,
        *,
        query: str,
        intent: str | None = None,
        selected_doc_paths: list[str] | None = None,
        selected_count: int = 0,
        allowed_doc_hashes: Any | None = None,
        history=None,
        history_summary=None,
        planned_queries=None,
        trace_ctx: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """执行一次检索编排。

        返回 {"references", "intent", "strategy_id", "strategy_scores", "abstained",
        "abstain_reason", "retries"}；图不可用时返回 None，调用方回退过程式流水线。
        """
        if not self.available or self._graph is None:
            return None
        result = self._graph.invoke(
            QaState(
                query=query,
                intent=(intent or ""),
                intent_source="",
                history=list(history or []),
                history_summary=history_summary or "",
                selected_doc_paths=list(selected_doc_paths or []),
                selected_count=int(selected_count or 0),
                allowed_doc_hashes=allowed_doc_hashes,
                strategy_id="",
                strategy={},
                strategy_scores={},
                sub_queries=list(planned_queries or []),
                references=[],
                evidence_report={},
                sufficiency=0.0,
                evidence_sufficient=False,
                missing_slots=[],
                next_strategy="",
                retries=0,
                abstained=False,
                abstain_reason="",
                trace_ctx=dict(trace_ctx or {}),
            )
        )
        logger.debug(
            f"qa_graph_done intent={result.get('intent')} "
            f"strategy={result.get('strategy_id')} "
            f"scores={result.get('strategy_scores')} "
            f"references={len(result.get('references') or [])} "
            f"sufficiency={result.get('sufficiency')} "
            f"retries={result.get('retries')} abstained={result.get('abstained')}"
        )
        return {
            "references": list(result.get("references") or []),
            "intent": result.get("intent"),
            "strategy_id": result.get("strategy_id") or "",
            "strategy_scores": dict(result.get("strategy_scores") or {}),
            "evidence_report": result.get("evidence_report") or {},
            "sufficiency": float(result.get("sufficiency") or 0.0),
            "evidence_sufficient": bool(result.get("evidence_sufficient")),
            "missing_slots": list(result.get("missing_slots") or []),
            "retries": int(result.get("retries") or 0),
            "abstained": bool(result.get("abstained")),
            "abstain_reason": result.get("abstain_reason") or "",
        }
