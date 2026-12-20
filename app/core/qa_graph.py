"""问答编排状态机（纯 Python 确定性实现）。

设计边界：
- 本模块只负责“编排”，不实现检索与生成：意图分类、查询扩展、策略流水线选择、
  充分性判定、证据不足时的定向重试与拒答，全部通过调用 RagRetrievalService 的既有方法完成；
- 生成（流式输出）留在状态机之外，状态机只产出 references / 意图 / 拒答状态，
  因此不会破坏现有 SSE 流式链路；
- 去除重型图框架依赖，采用显式纯 Python 状态流转，调试栈短一半且零冷启动开销。

状态流转：
    resolve_intent -> validate_document_scope -> select_strategy -> expand -> retrieve -> grade
      -+-> done
      +-> rewrite(定向换策略/原始查询重试) -> expand
      +-> abstain
"""

from __future__ import annotations

from typing import Any, TypedDict

from loguru import logger

from app.core.evidence_contract import build_evidence_report
from app.core.evidence_judge import judge_evidence_via_llm
from app.core.hyde_expansion import expand_with_hybrid_queries
from app.core.reflexion_retry import reflexion_retry
from app.core.retrieval_strategies import select_strategy_with_scores
from app.core.strategy_selector import select_strategy_via_llm

MAX_RETRIES = 1
MAX_EVIDENCE_RETRIES = 1
MAX_TRANSITIONS = 4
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
        self.available = True

    def _run_state_machine(self, initial_state: QaState) -> QaState:
        """纯 Python 确定性状态机执行主循环。"""
        state: QaState = dict(initial_state)
        state.update(self._resolve_intent(state))
        state.update(self._validate_document_scope(state))
        state.update(self._select_strategy(state))

        for _ in range(MAX_TRANSITIONS):
            state.update(self._expand(state))
            state.update(self._retrieve(state))
            state.update(self._grade(state))
            route = self._route_after_grade(state)
            if route == "retry":
                state.update(self._rewrite(state))
                continue
            if route == "abstain":
                state.update(self._mark_abstain(state))
            break
        return state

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

        # 新路径：先试 LLM 选策略，置信度足够就直接用
        llm_choice = None
        try:
            llm_choice = select_strategy_via_llm(
                self.rag.llm,
                str(state.get("query") or ""),
                intent=intent or None,
                selected_count=int(state.get("selected_count") or 0),
                allowed_doc_count=allowed_doc_count,
                has_history=bool(state.get("history")),
            )
        except Exception:
            llm_choice = None

        if llm_choice is not None:
            from app.core.retrieval_strategies import get_strategy

            strategy = get_strategy(llm_choice.strategy_id)
            self.service._log_trace(
                state.get("trace_ctx"),
                "qa_graph_select_strategy_llm",
                intent=intent,
                strategy_id=strategy.strategy_id,
                confidence=llm_choice.confidence,
                retries=int(state.get("retries") or 0),
            )
            return {
                "strategy_id": strategy.strategy_id,
                "strategy": strategy.to_dict(),
                "strategy_scores": {"llm": int(llm_choice.confidence * 100)},
                "next_strategy": "",
                "missing_slots": [],
                "evidence_sufficient": False,
            }

        # 兜底：走原有规则打分链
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
        strategy_id = str(state.get("strategy_id") or "")
        planned = list(state.get("sub_queries") or [])
        if planned:
            base_queries = self.service.enrich_strategy_queries(planned, strategy_id)
        elif intent == "document_overview":
            base_queries = [str(state.get("query") or "")]
        else:
            base_queries = self.service.build_expanded_queries(
                str(state.get("query") or ""),
                intent,
                history=state.get("history"),
                history_summary=state.get("history_summary"),
                strategy_id=strategy_id,
            )

        # 新路径：HyDE + 4 路视角改写，追加到 base_queries
        try:
            final_queries = expand_with_hybrid_queries(
                self.rag.llm,
                str(state.get("query") or ""),
                base_queries,
            )
        except Exception:
            final_queries = base_queries

        self.service._log_trace(
            state.get("trace_ctx"),
            "qa_graph_expand",
            base_count=len(base_queries),
            final_count=len(final_queries),
            intent=intent,
            strategy_id=strategy_id,
        )
        return {"sub_queries": list(final_queries or [])}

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

        # 新路径：先试 LLM Judge 语义判定
        judge_result = None
        if references:
            try:
                judge_result = judge_evidence_via_llm(
                    self.rag.llm,
                    str(state.get("query") or ""),
                    references,
                    strategy_id=str(state.get("strategy_id") or ""),
                )
            except Exception:
                judge_result = None

        if judge_result is not None:
            # LLM Judge 输出 → 保持 evidence_report 的结构兼容下游
            missing_slots = judge_result.missing_aspects
            from app.core.retrieval_strategies import get_strategy

            fallback = get_strategy(str(state.get("strategy_id") or "fact_lookup"))
            next_strategy = (
                fallback.fallback_strategy
                if not judge_result.sufficient and missing_slots
                else ""
            )
            self.service._log_trace(
                state.get("trace_ctx"),
                "qa_graph_grade_llm",
                strategy_id=str(state.get("strategy_id") or ""),
                sufficient=judge_result.sufficient,
                confidence=judge_result.confidence,
                missing_aspects=missing_slots,
                next_strategy=next_strategy,
            )
            return {
                "evidence_report": {
                    "strategy_id": str(state.get("strategy_id") or "fact_lookup"),
                    "sufficiency": 1.0 if judge_result.sufficient else judge_result.confidence,
                    "usable": judge_result.sufficient,
                    "missing_slots": missing_slots,
                    "next_strategy": next_strategy,
                    "expected_doc_count": expected_docs,
                    "method_evidence": [],
                    "result_evidence": [],
                },
                "sufficiency": 1.0 if judge_result.sufficient else judge_result.confidence,
                "evidence_sufficient": judge_result.sufficient,
                "missing_slots": list(missing_slots),
                "next_strategy": next_strategy,
                "abstained": not references,
                "abstain_reason": "" if references else ABSTAIN_NO_EVIDENCE,
            }

        # 兜底：走原有正则槽位链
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
        # 新路径：先试 Reflexion 反思重试
        references = state.get("references") or []
        missing_slots = list(state.get("missing_slots") or [])
        current_strategy = str(state.get("strategy_id") or "")
        retries = int(state.get("retries") or 0)

        reflexion = None
        try:
            evidence_summary_parts: list[str] = []
            if references:
                top_ref = references[0]
                if isinstance(top_ref, dict):
                    evidence_summary_parts.append(
                        f"搜到 {len(references)} 条证据，第一条来自 "
                        f"{top_ref.get('section_title', '未知章节')}"
                    )
            if missing_slots:
                evidence_summary_parts.append("缺失：" + ", ".join(missing_slots[:5]))

            reflexion = reflexion_retry(
                self.rag.llm,
                str(state.get("query") or ""),
                current_strategy=current_strategy,
                previous_evidence_summary="; ".join(evidence_summary_parts),
                missing_aspects=missing_slots,
            )
        except Exception:
            reflexion = None

        if reflexion is not None:
            self.service._log_trace(
                state.get("trace_ctx"),
                "qa_graph_rewrite_reflexion",
                reason=reflexion.reason[:120],
                next_strategy=reflexion.next_strategy,
                rewrite_query=reflexion.rewrite_query[:120],
            )
            # 反思产出：next_strategy + 改写查询 + HyDE 扩展
            try:
                final_queries = expand_with_hybrid_queries(
                    self.rag.llm,
                    str(state.get("query") or ""),
                    [reflexion.rewrite_query],
                )
            except Exception:
                final_queries = [reflexion.rewrite_query]
            return {
                "retries": retries + 1,
                "abstained": False,
                "abstain_reason": "",
                "strategy_id": reflexion.next_strategy,
                "sub_queries": final_queries,
                "next_strategy": "",
                "missing_slots": [],
            }

        # 兜底：原有定向换策略 / 原始查询重试
        next_strategy = str(state.get("next_strategy") or "").strip()
        updates: dict[str, Any] = {
            "retries": retries + 1,
            "abstained": False,
            "abstain_reason": "",
        }
        if references and next_strategy and next_strategy != current_strategy:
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
        if not self.available:
            return None
        result = self._run_state_machine(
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
