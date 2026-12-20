import json
import os
import queue
import threading
import uuid
from typing import Any

from fastapi import BackgroundTasks
from loguru import logger

from app.core.followup_suggestions import build_followup_suggestions
from app.core.llm_factory import is_fatal_llm_error
from app.core.mode_registry import default_mode_registry
from app.core.session_memory import (
    build_scope_reference_hint,
    build_session_memory_block,
    normalize_session_memory,
    update_session_memory,
)
from app.core.skill_registry import append_skill_prompt, default_skill_registry
from app.services.chat_attachment_service import ChatAttachmentError
from app.services.comparison_chat import (
    build_comparison_followups,
    build_comparison_sources,
)
from app.services.reading_chat import (
    build_reading_answer,
    build_reading_trajectory,
    chunk_markdown,
)


def _filter_reference_images(
    reference_images: list[dict[str, Any]],
    reference_sources: list[dict[str, Any]],
    *,
    abstained: bool,
) -> list[dict[str, Any]]:
    if abstained:
        return []
    if not reference_images or not reference_sources:
        return list(reference_images)
    allowed_hashes = {
        str(s.get("doc_hash") or "").strip().lower()
        for s in reference_sources
        if isinstance(s, dict) and s.get("doc_hash")
    }
    allowed_titles = {
        str(s.get("doc_title") or "").strip().lower()
        for s in reference_sources
        if isinstance(s, dict) and s.get("doc_title")
    }
    if not allowed_hashes and not allowed_titles:
        return list(reference_images)
    filtered: list[dict[str, Any]] = []
    for img in reference_images:
        if not isinstance(img, dict):
            continue
        url = str(img.get("url") or "").lower()
        title = str(img.get("doc_title") or "").strip().lower()
        if (title and title in allowed_titles) or any(h and h in url for h in allowed_hashes):
            filtered.append(img)
    return filtered


class ChatService:
    def __init__(self, session_store):
        self.session_store = session_store

    @staticmethod
    def _sse(payload: dict) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    @staticmethod
    def _log(level: str, message: str, **fields):
        logger.bind(**fields).log(level.upper(), message)

    @staticmethod
    def _background_compress(
        model, sessions, session_lock, history_to_compress, current_summary, sid, store
    ):
        try:
            updated_h, updated_s = model.compress_history_if_needed(
                history_to_compress, current_summary
            )
            if updated_h != history_to_compress or updated_s != current_summary:
                with session_lock:
                    store.apply_compression_result(
                        sessions=sessions,
                        session_id=sid,
                        history_to_compress=history_to_compress,
                        updated_history=updated_h,
                        updated_summary=updated_s,
                    )
        except Exception as exc:
            logger.error(f"Background compression failed: {exc}")

    @classmethod
    def _start_frame(
        cls,
        *,
        query_id: str,
        intent: str,
        retrieval_mode: str | None = None,
        mode_id: str | None = None,
        deep_mode: bool = False,
        routing_decision: dict[str, Any] | None = None,
        skill_id: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {"type": "start", "query_id": query_id, "intent": intent}
        if retrieval_mode:
            payload["retrieval_mode"] = retrieval_mode
        if mode_id:
            payload["mode_id"] = mode_id
        if skill_id:
            payload["skill_id"] = skill_id
        return cls._sse(payload)

    def _is_fatal_llm_failure(self, exc: Exception) -> bool:
        return (
            self._is_auth_error(exc)
            or is_fatal_llm_error(exc)
            or "LLM_FATAL:" in str(exc)
        )

    def _emit_classified_error(
        self,
        exc: Exception,
        *,
        session_id: str,
        query_id: str,
        intent: str,
        mode_id: str | None,
        emit_start: bool = True,
    ):
        error_msg, error_code = self._classify_error(exc)
        yield from self._emit_error(
            session_id=session_id,
            query_id=query_id,
            intent=intent,
            mode_id=mode_id,
            error_code=error_code,
            error_msg=error_msg,
            emit_start=emit_start,
        )

    def _emit_error(
        self,
        *,
        session_id: str,
        query_id: str,
        intent: str,
        mode_id: str | None,
        error_code: str,
        error_msg: str,
        emit_start: bool = True,
    ):
        if emit_start:
            yield self._start_frame(query_id=query_id, intent=intent, mode_id=mode_id)
        self._log(
            "error",
            "chat_stream_error",
            session_id=session_id,
            query_id=query_id,
            intent=intent,
            error_code=error_code,
            error_message=error_msg,
        )
        yield self._sse(
            {
                "type": "error",
                "message": error_msg,
                "error_code": error_code,
                "query_id": query_id,
                "intent": intent,
            }
        )

    def _commit_turn(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        message: str,
        answer: str,
        latest_summary: str,
        memory_snapshot: dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        scope: dict | None = None,
        abstained: bool = False,
        comparison: dict[str, Any] | None = None,
        trajectory: list[dict[str, Any]] | None = None,
        mode_id: str | None = None,
        deep_mode: bool = False,
        routing_decision: dict[str, Any] | None = None,
        skill_id: str | None = None,
        refresh_live_memory: bool = False,
        schedule_compress: bool = True,
        session_rlock: Any = None,
    ) -> None:
        if session_rlock is not None:
            session_rlock.acquire()
        try:
            with session_lock:
                base_memory = memory_snapshot
                if refresh_live_memory:
                    live_session = self.session_store.ensure_session(sessions, session_id)
                    base_memory = normalize_session_memory(
                        (live_session.get("meta") or {}).get("memory")
                    )
                updated_memory = update_session_memory(
                    base_memory,
                    question=message,
                    answer=answer,
                    sources=sources or [],
                    scope=scope,
                    abstained=abstained,
                )
                final_history = self.session_store.store_chat_turn(
                    sessions,
                    session_id,
                    message,
                    answer,
                    sources=sources or [],
                    images=images or [],
                    memory=updated_memory,
                    comparison=comparison,
                    trajectory=trajectory,
                    mode_id=mode_id,
                    skill_id=skill_id,
                )
        finally:
            if session_rlock is not None:
                session_rlock.release()
        if schedule_compress:
            background_tasks.add_task(
                self._background_compress,
                model,
                sessions,
                session_lock,
                final_history,
                latest_summary,
                session_id,
                self.session_store,
            )

    def stream_events(
        self,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        message: str,
        session_id: str,
        max_length: int,
        context_len: int,
        temperature: float,
        selected_doc_paths: list | None = None,
        scope_doc_hashes: set | None = None,
        scope: dict | None = None,
        attachment: dict | None = None,
        attachment_service=None,
        kb_retrieval_enabled: bool = True,
        reading_target=None,
        comparison_target=None,
        research_target=None,
        mode_id: str | None = None,
        deep_mode: bool = False,
        routing_decision: dict[str, Any] | None = None,
        skill_id: str | None = None,
        kb_source: str = "literature",
        personal_kb_service=None,
        user_id: str = "",
        session_rlock: Any = None,
    ):
        query_id = str(uuid.uuid4())
        with session_lock:
            session = (
                self.session_store.ensure_session(sessions, session_id, user_id=user_id)
                if user_id
                else self.session_store.ensure_session(sessions, session_id)
            )
            history_snapshot = [
                list(pair) if isinstance(pair, (list, tuple)) else pair
                for pair in session.get("history", [])
            ]
            summary_snapshot = session.get("summary", "")
            memory_snapshot = normalize_session_memory((session.get("meta") or {}).get("memory"))
        memory_block = build_session_memory_block(memory_snapshot)
        scope_hint = build_scope_reference_hint(
            f"{message}\n{memory_snapshot.get('topic') or ''}",
            selected_doc_paths,
            memory=memory_snapshot,
        )
        if scope_hint:
            memory_block = "\n\n".join(part for part in [memory_block, scope_hint] if part)

        intent = "unknown"
        kb_enabled = bool(kb_retrieval_enabled)
        skill_spec = default_skill_registry.get(skill_id)
        skill_prompt = skill_spec.prompt if skill_spec else None
        active_skill_id = skill_spec.skill_id if skill_spec else None
        normalized_source = str(kb_source or "literature").strip().lower()
        if normalized_source not in {"literature", "personal", "both"}:
            normalized_source = "literature"
        effective_mode_id = mode_id or (
            "attachment"
            if attachment
            else "comparison"
            if comparison_target and kb_enabled
            else "reading"
            if reading_target and kb_enabled
            else "kb_qa"
            if kb_enabled
            else "direct"
        )
        retrieval_mode = "kb" if kb_enabled else "direct"

        if effective_mode_id == "comparison" and comparison_target and kb_enabled and not attachment:
            comp_state = {"ok": False}
            yield from self._stream_comparison(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                query_id=query_id,
                message=message,
                summary_snapshot=summary_snapshot,
                memory_snapshot=memory_snapshot,
                scope=scope,
                comparison_target=comparison_target,
                effective_mode_id=effective_mode_id,
                active_skill_id=active_skill_id,
                routing_decision=routing_decision,
                state=comp_state,
            )
            if comp_state["ok"]:
                return
            effective_mode_id = "kb_qa" if kb_enabled else "direct"
            intent = "unknown"
            retrieval_mode = "kb" if kb_enabled else "direct"

        if effective_mode_id == "reading" and reading_target and kb_enabled and not attachment:
            reading_state = {"ok": False}
            yield from self._stream_reading(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                query_id=query_id,
                message=message,
                summary_snapshot=summary_snapshot,
                memory_snapshot=memory_snapshot,
                reading_target=reading_target,
                effective_mode_id=effective_mode_id,
                active_skill_id=active_skill_id,
                routing_decision=routing_decision,
                state=reading_state,
            )
            if reading_state["ok"]:
                return
            effective_mode_id = "kb_qa" if kb_enabled else "direct"
            intent = "unknown"
            retrieval_mode = "kb" if kb_enabled else "direct"

        if effective_mode_id == "research" and research_target and kb_enabled and not attachment:
            research_state = {"ok": False}
            yield from self._stream_research(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                query_id=query_id,
                message=message,
                summary_snapshot=summary_snapshot,
                memory_snapshot=memory_snapshot,
                memory_block=memory_block,
                scope=scope,
                research_target=research_target,
                effective_mode_id=effective_mode_id,
                skill_prompt=skill_prompt,
                active_skill_id=active_skill_id,
                session_rlock=session_rlock,
                state=research_state,
            )
            if research_state["ok"]:
                return
            effective_mode_id = "kb_qa" if kb_enabled else "direct"
            intent = "unknown"
            retrieval_mode = "kb" if kb_enabled else "direct"

        if normalized_source == "personal" and personal_kb_service is not None and kb_enabled and not attachment:
            yield from self._stream_personal_kb(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                query_id=query_id,
                message=message,
                max_length=max_length,
                context_len=context_len,
                temperature=temperature,
                history_snapshot=history_snapshot,
                summary_snapshot=summary_snapshot,
                memory_snapshot=memory_snapshot,
                memory_block=memory_block,
                skill_prompt=skill_prompt,
                active_skill_id=active_skill_id,
                personal_kb_service=personal_kb_service,
                user_id=user_id,
            )
            return

        personal_hits: list[dict[str, Any]] = []
        if (
            normalized_source == "both"
            and personal_kb_service is not None
            and kb_enabled
            and not attachment
        ):
            try:
                personal_hits = list(
                    (
                        personal_kb_service.search(model, message, top_k=3, user_id=user_id)
                        if user_id
                        else personal_kb_service.search(model, message, top_k=3)
                    )
                    or []
                )
            except Exception:
                personal_hits = []
            if personal_hits:
                extra_lines = [
                    f"- [{h.get('doc_title', '个人资料')} | {h.get('heading_path', '正文')}] {str(h.get('text') or '')[:320]}"
                    for h in personal_hits
                ]
                personal_note = "【个人知识库补充参考（用户自己的文稿与笔记）】\n" + "\n".join(extra_lines)
                memory_block = "\n\n".join(p for p in [memory_block, personal_note] if p)

        yield from self._stream_rag_or_direct(
            model=model,
            sessions=sessions,
            session_lock=session_lock,
            background_tasks=background_tasks,
            session_id=session_id,
            query_id=query_id,
            message=message,
            max_length=max_length,
            context_len=context_len,
            temperature=temperature,
            history_snapshot=history_snapshot,
            summary_snapshot=summary_snapshot,
            memory_snapshot=memory_snapshot,
            memory_block=memory_block,
            selected_doc_paths=selected_doc_paths,
            scope_doc_hashes=scope_doc_hashes,
            scope=scope,
            attachment=attachment,
            attachment_service=attachment_service,
            kb_enabled=kb_enabled,
            kb_retrieval_enabled=kb_retrieval_enabled,
            effective_mode_id=effective_mode_id,
            retrieval_mode=retrieval_mode,
            intent=intent,
            deep_mode=deep_mode,
            routing_decision=routing_decision,
            skill_prompt=skill_prompt,
            active_skill_id=active_skill_id,
            personal_hits=personal_hits,
            user_id=user_id,
            session_rlock=session_rlock,
        )

    @staticmethod
    def _build_dual_kb_sources(
        sources: list[dict[str, Any]],
        personal_hits: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """将双库检索命中的个人知识库片段统一编码并追加到 sources 列表中。"""
        merged = list(sources)
        if not personal_hits:
            return merged
        next_idx = max((int(s.get("index") or 0) for s in merged if isinstance(s, dict)), default=0)
        for hit in personal_hits:
            next_idx += 1
            doc_title = str(hit.get("doc_title") or "个人笔记")
            heading = str(hit.get("heading_path") or "正文")
            body = str(hit.get("text") or "").strip()
            merged.append(
                {
                    "index": next_idx,
                    "source": "personal_kb",
                    "doc_title": doc_title,
                    "section_title": f"{hit.get('category') or '个人资料'} · {heading}",
                    "page": None,
                    "element_type": "text",
                    "text": body,
                }
            )
        return merged

    def _stream_comparison(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        query_id: str,
        message: str,
        summary_snapshot: str,
        memory_snapshot: dict[str, Any],
        scope: dict | None,
        comparison_target: Any,
        effective_mode_id: str,
        active_skill_id: str | None,
        routing_decision: dict[str, Any] | None = None,
        state: dict[str, bool],
    ):
        """流式执行多文献横向对比；成功时将 state['ok'] 置为 True。"""
        yield self._sse({"type": "progress", "content": "正在抽取多篇文献的六维证据矩阵…"})
        comparison_matrix: dict[str, Any] | None = None
        streamed_any_delta = False
        assistant_full = ""
        comparison_ok = False
        try:
            for event in comparison_target():
                if not isinstance(event, dict):
                    continue
                ev_type = event.get("type")
                if ev_type == "matrix" and isinstance(event.get("data"), dict):
                    comparison_matrix = dict(event["data"])
                    self._log(
                        "info",
                        "chat_comparison_started",
                        session_id=session_id,
                        query_id=query_id,
                        doc_count=len(comparison_matrix.get("documents") or []),
                        evidence=comparison_matrix.get("evidence_count"),
                        cached=bool(comparison_matrix.get("cached")),
                    )
                    yield self._start_frame(
                        query_id=query_id,
                        intent="comparison",
                        retrieval_mode="comparison",
                        mode_id=effective_mode_id,
                        skill_id=active_skill_id,
                    )
                    yield self._sse({"type": "comparison", "data": comparison_matrix})
                elif ev_type == "agentic_result" and isinstance(event.get("data"), dict):
                    # AgenticComparisonAgent 的完整分析结果
                    agentic_data = event["data"]
                    analysis_md = str(agentic_data.get("analysis_markdown") or "").strip()
                    if analysis_md:
                        for piece in chunk_markdown(analysis_md):
                            assistant_full += piece
                            yield self._sse({"type": "delta", "content": piece})
                    streamed_any_delta = True
                    # 把 agentic_result 挂到 comparison_matrix 上供前端渲染补充视图
                    if comparison_matrix is not None:
                        comparison_matrix["synthesis_mode"] = "agentic"
                        comparison_matrix["synthesis_markdown"] = assistant_full or analysis_md
                        comparison_matrix["agentic_result"] = agentic_data
                elif ev_type == "delta":
                    piece = str(event.get("content") or "")
                    if piece:
                        streamed_any_delta = True
                        assistant_full += piece
                        yield self._sse({"type": "delta", "content": piece})
                elif ev_type == "done":
                    final_md = str(event.get("synthesis_markdown") or "")
                    final_mode = str(event.get("synthesis_mode") or "extractive")
                    if not streamed_any_delta and final_md:
                        for piece in chunk_markdown(final_md):
                            assistant_full += piece
                            yield self._sse({"type": "delta", "content": piece})
                    if comparison_matrix is not None:
                        comparison_matrix["synthesis_mode"] = final_mode
                        comparison_matrix["synthesis_markdown"] = assistant_full or final_md
                        if event.get("cached") is not None:
                            comparison_matrix["cached"] = bool(event.get("cached"))
                    comparison_ok = comparison_matrix is not None
        except Exception as exc:  # noqa: BLE001
            if self._is_fatal_llm_failure(exc):
                yield from self._emit_classified_error(
                    exc,
                    session_id=session_id,
                    query_id=query_id,
                    intent="comparison",
                    mode_id=effective_mode_id,
                    emit_start=True,
                )
                state["ok"] = True
                return
            logger.warning(f"对话多文献对比失败，回退常规检索：{exc}")
            comparison_ok = False

        if not (comparison_ok and comparison_matrix is not None):
            return

        reference_sources = build_comparison_sources(comparison_matrix)
        followups = build_comparison_followups(comparison_matrix)
        comp_trajectory = [
            {
                "kind": "outline",
                "label": "抽取多篇文献六维矩阵",
                "detail": f"覆盖 {len(comparison_matrix.get('documents') or [])} 篇文献 · {comparison_matrix.get('evidence_count') or 0} 条证据",
                "status": "ok",
            },
            {
                "kind": "verify",
                "label": "横向综合归纳",
                "detail": (
                    "综合模式："
                    + (
                        "模型综合归纳"
                        if comparison_matrix.get("synthesis_mode") == "llm"
                        else "原文证据汇总"
                    )
                ),
                "status": "ok",
            },
        ]
        routing_step = self._build_routing_step(routing_decision)
        if routing_step:
            comp_trajectory.insert(0, routing_step)
        self._commit_turn(
            model=model,
            sessions=sessions,
            session_lock=session_lock,
            background_tasks=background_tasks,
            session_id=session_id,
            message=message,
            answer=assistant_full,
            latest_summary=summary_snapshot,
            memory_snapshot=memory_snapshot,
            sources=reference_sources,
            scope=scope,
            comparison=comparison_matrix,
            trajectory=comp_trajectory,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
        )
        done_payload: dict[str, Any] = {
            "type": "done",
            "query_id": query_id,
            "intent": "comparison",
            "retrieval_mode": "comparison",
            "mode_id": effective_mode_id,
            **({"skill_id": active_skill_id} if active_skill_id else {}),
            "comparison": comparison_matrix,
            "trajectory": comp_trajectory,
        }
        if reference_sources:
            done_payload["sources"] = reference_sources
        if followups:
            done_payload["followups"] = followups
        yield self._sse(done_payload)
        state["ok"] = True

    def _stream_research(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        query_id: str,
        message: str,
        summary_snapshot: str,
        memory_snapshot: dict[str, Any],
        memory_block: str,
        scope: dict | None,
        research_target: Any,
        effective_mode_id: str,
        skill_prompt: str | None,
        active_skill_id: str | None,
        session_rlock: Any = None,
        state: dict[str, bool],
    ):
        """流式执行统一自主研究 Agent；若未输出正文字节即失败，回退常规检索。"""
        assistant_full = ""
        started = False
        done_event: dict[str, Any] | None = None
        try:
            for event in research_target(
                message,
                _memory_block=memory_block,
                _skill_prompt=skill_prompt,
            ):
                if not isinstance(event, dict):
                    continue
                ev_type = event.get("type")
                if ev_type == "progress":
                    yield self._sse({"type": "progress", "content": str(event.get("content") or "")})
                elif ev_type == "ui_action":
                    yield self._sse(
                        {
                            "type": "ui_action",
                            "action": str(event.get("action") or ""),
                            "payload": event.get("payload") or {},
                        }
                    )
                elif ev_type == "delta":
                    piece = str(event.get("content") or "")
                    if not piece:
                        continue
                    if not started:
                        started = True
                        yield self._start_frame(
                            query_id=query_id,
                            intent="research",
                            retrieval_mode="kb",
                            mode_id=effective_mode_id,
                            skill_id=active_skill_id,
                        )
                    assistant_full += piece
                    yield self._sse({"type": "delta", "content": piece})
                elif ev_type == "done":
                    done_event = event
        except Exception as exc:
            if self._is_fatal_llm_failure(exc):
                yield from self._emit_classified_error(
                    exc,
                    session_id=session_id,
                    query_id=query_id,
                    intent="research",
                    mode_id=effective_mode_id,
                    emit_start=not started,
                )
                state["ok"] = True
                return
            logger.warning(f"统一自主研究 Agent 异常：{exc}")
            if not started:
                return
            yield from self._emit_error(
                session_id=session_id,
                query_id=query_id,
                intent="research",
                mode_id=effective_mode_id,
                error_code="RESEARCH_ERROR",
                error_msg=f"研究过程异常中断：{exc}",
                emit_start=False,
            )
            state["ok"] = True
            return

        if not started and done_event is None:
            return
        if not started:
            yield self._start_frame(
                query_id=query_id,
                intent="research",
                retrieval_mode="kb",
                mode_id=effective_mode_id,
                skill_id=active_skill_id,
            )

        final_answer = str((done_event or {}).get("answer") or assistant_full)
        sources = list((done_event or {}).get("sources") or [])
        images = list((done_event or {}).get("images") or [])
        trajectory = list((done_event or {}).get("trajectory") or [])

        self._commit_turn(
            model=model,
            sessions=sessions,
            session_lock=session_lock,
            background_tasks=background_tasks,
            session_id=session_id,
            message=message,
            answer=final_answer,
            latest_summary=summary_snapshot,
            memory_snapshot=memory_snapshot,
            sources=sources,
            images=images,
            scope=scope,
            trajectory=trajectory,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
            refresh_live_memory=True,
            session_rlock=session_rlock,
        )
        done_payload: dict[str, Any] = {
            "type": "done",
            "query_id": query_id,
            "intent": "research",
            "retrieval_mode": "kb",
            "mode_id": effective_mode_id,
        }
        if active_skill_id:
            done_payload["skill_id"] = active_skill_id
        if trajectory:
            done_payload["trajectory"] = trajectory
        if images:
            done_payload["images"] = images
        if sources:
            done_payload["sources"] = sources
        followups = build_followup_suggestions(
            message,
            final_answer,
            sources,
            abstained=False,
        )
        if followups:
            done_payload["followups"] = followups
        yield self._sse(done_payload)
        state["ok"] = True

    def _stream_reading(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        query_id: str,
        message: str,
        summary_snapshot: str,
        memory_snapshot: dict[str, Any],
        reading_target: Any,
        effective_mode_id: str,
        active_skill_id: str | None,
        routing_decision: dict[str, Any] | None = None,
        state: dict[str, bool],
    ):
        """流式执行单篇自主精读；成功时将 state['ok'] 置为 True。"""
        events: queue.Queue = queue.Queue()
        reading_result = None
        reading_error: Exception | None = None

        def _reading_worker() -> None:
            try:
                events.put(("result", reading_target(message, on_progress=_progress)))
            except Exception as exc:  # 精读失败退回常规问答，不让用户空手而归
                logger.warning(f"单篇精读失败，回退常规问答：{exc}")
                events.put(("error", exc))

        def _progress(text: str) -> None:
            events.put(("progress", text))

        threading.Thread(target=_reading_worker, daemon=True, name="reading-agent").start()
        while True:
            try:
                kind, payload = events.get(timeout=15.0)
            except queue.Empty:
                yield ": keepalive\n\n"
                continue
            if kind == "progress":
                yield self._sse({"type": "progress", "content": str(payload)})
                continue
            if kind == "result":
                reading_result = payload
            elif kind == "error" and isinstance(payload, Exception):
                reading_error = payload
            break

        if reading_error is not None and self._is_fatal_llm_failure(reading_error):
            yield from self._emit_classified_error(
                reading_error,
                session_id=session_id,
                query_id=query_id,
                intent="reading",
                mode_id=effective_mode_id,
                emit_start=True,
            )
            state["ok"] = True
            return

        if not reading_result:
            return

        intent = "reading"
        retrieval_mode = "reading"
        self._log(
            "info",
            "chat_reading_started",
            session_id=session_id,
            query_id=query_id,
            doc_hash=reading_result.get("doc_hash"),
            sections_read=len(reading_result.get("sections_read") or []),
            evidence=reading_result.get("evidence_count"),
        )
        yield self._start_frame(
            query_id=query_id,
            intent=intent,
            retrieval_mode=retrieval_mode,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
        )
        markdown, reading_sources, reading_images = build_reading_answer(reading_result)
        assistant_full = ""
        for piece in chunk_markdown(markdown):
            assistant_full += piece
            yield self._sse({"type": "delta", "content": piece})
        reading_trajectory = build_reading_trajectory(reading_result)
        routing_step = self._build_routing_step(routing_decision)
        if routing_step:
            reading_trajectory.insert(0, routing_step)
        self._commit_turn(
            model=model,
            sessions=sessions,
            session_lock=session_lock,
            background_tasks=background_tasks,
            session_id=session_id,
            message=message,
            answer=assistant_full,
            latest_summary=summary_snapshot,
            memory_snapshot=memory_snapshot,
            sources=reading_sources,
            images=reading_images,
            trajectory=reading_trajectory,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
        )
        done_payload: dict[str, Any] = {
            "type": "done",
            "query_id": query_id,
            "intent": intent,
            "retrieval_mode": retrieval_mode,
            "mode_id": effective_mode_id,
            **({"skill_id": active_skill_id} if active_skill_id else {}),
            "reading": {
                "doc_hash": reading_result.get("doc_hash"),
                "evidence_count": reading_result.get("evidence_count"),
                "sections_read": len(reading_result.get("sections_read") or []),
                "steps": (reading_result.get("budget") or {}).get("steps"),
                "coverage_ratio": reading_result.get("coverage_ratio"),
            },
        }
        if reading_trajectory:
            done_payload["trajectory"] = reading_trajectory
        if reading_images:
            done_payload["images"] = reading_images
        if reading_sources:
            done_payload["sources"] = reading_sources
        followups = build_followup_suggestions(
            message,
            assistant_full,
            reading_sources,
            abstained=False,
        )
        if followups:
            done_payload["followups"] = followups
        yield self._sse(done_payload)
        state["ok"] = True

    def _stream_personal_kb(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        query_id: str,
        message: str,
        max_length: int,
        context_len: int,
        temperature: float,
        history_snapshot: list,
        summary_snapshot: str,
        memory_snapshot: dict[str, Any],
        memory_block: str,
        skill_prompt: str | None,
        active_skill_id: str | None,
        personal_kb_service: Any,
        user_id: str = "",
    ):
        """流式执行个人知识库独立问答。"""
        from app.core.rag_prompts import RAG_SYSTEM_INSTRUCTIONS, RAG_USER_CONTEXT_TEMPLATE

        effective_mode_id = "personal_kb"
        intent = "personal_kb"
        retrieval_mode = "personal_kb"
        yield self._start_frame(
            query_id=query_id,
            intent=intent,
            retrieval_mode=retrieval_mode,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
        )
        hits = (
            personal_kb_service.search(model, message, top_k=6, user_id=user_id)
            if user_id
            else personal_kb_service.search(model, message, top_k=6)
        )
        if not hits:
            no_hit_msg = "未在个人知识库中找到与该问题直接相关的文稿或笔记片段。请先在「个人知识库」中补充相关资料，或切换为双库联合检索。"
            yield self._sse({"type": "delta", "content": no_hit_msg})
            pkb_traj = [
                {
                    "kind": "outline",
                    "label": "个人知识库混合检索",
                    "detail": "向量 + FTS5 均未命中相关片段",
                    "status": "warn",
                }
            ]
            self._commit_turn(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                message=message,
                answer=no_hit_msg,
                latest_summary=summary_snapshot,
                memory_snapshot=memory_snapshot,
                abstained=True,
                trajectory=pkb_traj,
                mode_id=effective_mode_id,
                skill_id=active_skill_id,
                schedule_compress=False,
            )
            done_payload: dict[str, Any] = {
                "type": "done",
                "query_id": query_id,
                "intent": intent,
                "retrieval_mode": retrieval_mode,
                "mode_id": effective_mode_id,
                "abstained": True,
                "abstain_reason": "personal_kb_no_evidence",
                "trajectory": pkb_traj,
            }
            if active_skill_id:
                done_payload["skill_id"] = active_skill_id
            yield self._sse(done_payload)
            return

        context_blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            doc_title = str(hit.get("doc_title") or "个人笔记")
            heading = str(hit.get("heading_path") or "正文")
            body = str(hit.get("text") or "").strip()
            context_blocks.append(f"[{idx}] 【个人资料：{doc_title} | {heading}】\n{body}")
        pkb_sources = self._build_dual_kb_sources([], hits)

        user_prompt = RAG_USER_CONTEXT_TEMPLATE.format(
            context_str="\n\n".join(context_blocks),
            history_summary=summary_snapshot.strip() or "无",
            query_str=message,
            memory_block=memory_block.strip() or "无",
        )
        sys_prompt = append_skill_prompt(RAG_SYSTEM_INSTRUCTIONS, skill_prompt)
        gen_svc = getattr(model, "generation_service", None) or getattr(model, "_generation_service", None)
        stream_fn = getattr(gen_svc, "stream_generate_answer", None)
        if not callable(stream_fn):
            yield from self._emit_error(
                session_id=session_id,
                query_id=query_id,
                intent=intent,
                mode_id=effective_mode_id,
                error_code="MODEL_UNAVAILABLE",
                error_msg="生成模型尚未就绪，暂时无法回答个人知识库问题。请在「模型 API 设置」中确认模型可用后重试。",
                emit_start=False,
            )
            return

        assistant_full = ""
        for chunk in stream_fn(
            max_new_tokens=max_length,
            temperature=temperature,
            context_len=context_len,
            history=history_snapshot + [[user_prompt, ""]],
            history_summary="",
            system_prompt=sys_prompt,
        ):
            assistant_full += chunk
            yield self._sse({"type": "delta", "content": chunk})
        pkb_traj = [
            {
                "kind": "outline",
                "label": "个人知识库混合检索",
                "detail": f"Chroma 向量 + FTS5 词法融合，命中 {len(pkb_sources)} 条文稿片段",
                "status": "ok",
            }
        ]
        self._commit_turn(
            model=model,
            sessions=sessions,
            session_lock=session_lock,
            background_tasks=background_tasks,
            session_id=session_id,
            message=message,
            answer=assistant_full,
            latest_summary=summary_snapshot,
            memory_snapshot=memory_snapshot,
            sources=pkb_sources,
            trajectory=pkb_traj,
            mode_id=effective_mode_id,
            skill_id=active_skill_id,
        )
        done_payload = {
            "type": "done",
            "query_id": query_id,
            "intent": intent,
            "retrieval_mode": retrieval_mode,
            "mode_id": effective_mode_id,
            "sources": pkb_sources,
            "trajectory": pkb_traj,
        }
        if active_skill_id:
            done_payload["skill_id"] = active_skill_id
        yield self._sse(done_payload)

    def _stream_rag_or_direct(
        self,
        *,
        model: Any,
        sessions: dict,
        session_lock: Any,
        background_tasks: BackgroundTasks,
        session_id: str,
        query_id: str,
        message: str,
        max_length: int,
        context_len: int,
        temperature: float,
        history_snapshot: list,
        summary_snapshot: str,
        memory_snapshot: dict[str, Any],
        memory_block: str,
        selected_doc_paths: list | None,
        scope_doc_hashes: set | None,
        scope: dict | None,
        attachment: dict | None,
        attachment_service: Any,
        kb_enabled: bool,
        kb_retrieval_enabled: bool,
        effective_mode_id: str,
        retrieval_mode: str,
        intent: str,
        deep_mode: bool = False,
        routing_decision: dict[str, Any] | None = None,
        skill_prompt: str | None,
        active_skill_id: str | None,
        personal_hits: list[dict[str, Any]],
        user_id: str = "",
        session_rlock: Any = None,
    ):
        """流式执行附件问答、常规学术检索（含双库联合）或直接回答。"""
        assistant_full = ""
        latest_summary = summary_snapshot
        planned_queries = None
        abstained = False
        abstain_reason = ""
        reference_images: list[Any] = []
        reference_sources: list[dict[str, Any]] = []
        attachment_context = None
        direct_answer = False
        if deep_mode and kb_enabled and not direct_answer and not attachment:
            deep_instruction = (
                "【深度推导要求】请先直接、明确地回答用户的核心问题（例如哪篇论文提出了什么、"
                "或关键结论是什么），再基于检索到的原文证据展开条理清晰的逐步推理、机制拆解或"
                "公式推导；不要套用固定的四段式模板。"
            )
            skill_prompt = "\n\n".join(
                part for part in [skill_prompt, deep_instruction] if part
            )

        if effective_mode_id == "attachment" and attachment:
            intent = "attachment"
            planned_queries = None
            retrieval_mode = "attachment"
            try:
                history_text = "\n".join(
                    str(pair[0])
                    for pair in history_snapshot[-2:]
                    if isinstance(pair, (list, tuple)) and pair
                )
                if attachment_service is None:
                    raise ChatAttachmentError("附件服务不可用")
                attachment_context = attachment_service.build_context(
                    attachment["id"],
                    message,
                    context_len=context_len,
                    history_text=history_text,
                    owner_id=user_id,
                )
            except ChatAttachmentError as exc:
                yield from self._emit_error(
                    session_id=session_id,
                    query_id=query_id,
                    intent=intent,
                    mode_id=effective_mode_id,
                    error_code="ATTACHMENT_ERROR",
                    error_msg=str(exc),
                )
                return
        elif kb_enabled:
            expander = getattr(model, "query_expander", None)
            plan_and_gate = getattr(expander, "plan_and_gate", None)
            use_combined = callable(plan_and_gate)
            if not use_combined:
                gate = getattr(expander, "should_use_kb", None)
                if callable(gate):
                    try:
                        kb_enabled = bool(
                            gate(
                                message,
                                memory_block=memory_block,
                                history=history_snapshot,
                                history_summary=summary_snapshot,
                            )
                        )
                    except Exception as exc:
                        logger.warning(f"kb retrieval gate failed, keep retrieval: {exc}")
                        kb_enabled = True
            if not kb_enabled:
                intent = "direct"
                planned_queries = None
                direct_answer = True
                retrieval_mode = "direct"
                effective_mode_id = "direct"
            else:
                try:
                    if use_combined:
                        plan = plan_and_gate(
                            message,
                            enabled=bool(getattr(model, "query_expansion", True)),
                            history=history_snapshot,
                            history_summary=summary_snapshot,
                            memory_block=memory_block,
                            has_explicit_scope=bool(selected_doc_paths or scope_doc_hashes),
                        )
                        kb_enabled = bool(plan.get("use_kb", True))
                    else:
                        plan = expander.plan_query(
                            message,
                            enabled=bool(getattr(model, "query_expansion", True)),
                            history=history_snapshot,
                            history_summary=summary_snapshot,
                            memory_block=memory_block,
                        )
                    if not kb_enabled:
                        intent = "direct"
                        planned_queries = None
                        direct_answer = True
                        retrieval_mode = "direct"
                        effective_mode_id = "direct"
                    else:
                        intent = str(plan.get("intent") or "unknown")
                        if (
                            active_skill_id in {"related-work-writer", "research-idea-gap"}
                            and intent == "fact_qa"
                        ):
                            intent = "general_overview"
                        planned_queries = list(plan.get("queries") or [])
                except Exception as exc:
                    if self._is_fatal_llm_failure(exc):
                        yield from self._emit_classified_error(
                            exc,
                            session_id=session_id,
                            query_id=query_id,
                            intent=intent,
                            mode_id=effective_mode_id,
                        )
                        return
                    logger.warning(f"query plan failed, fallback to intent classification: {exc}")
                    try:
                        intent = model.query_expander.classify_intent(message)
                    except Exception as classify_exc:
                        if self._is_fatal_llm_failure(classify_exc):
                            yield from self._emit_classified_error(
                                classify_exc,
                                session_id=session_id,
                                query_id=query_id,
                                intent=intent,
                                mode_id=effective_mode_id,
                            )
                            return
                        logger.warning(
                            f"intent classification failed, continue with unknown: {classify_exc}"
                        )
        else:
            intent = "direct"
            planned_queries = None
            direct_answer = True
            retrieval_mode = "direct"
            effective_mode_id = "direct"

        if direct_answer:
            selected_doc_paths = []
            scope_doc_hashes = None

        self._log(
            "info",
            "chat_stream_started",
            session_id=session_id,
            query_id=query_id,
            intent=intent,
            retrieval_mode=retrieval_mode,
            kb_requested=bool(kb_retrieval_enabled),
        )

        try:
            yield self._start_frame(
                query_id=query_id,
                intent=intent,
                retrieval_mode=retrieval_mode,
                mode_id=effective_mode_id,
                skill_id=active_skill_id,
            )
            retrieval_trail: dict[str, Any] | None = None
            predict_kwargs: dict[str, Any] = {
                "max_length": max_length,
                "context_len": context_len,
                "temperature": temperature,
                "history": history_snapshot,
                "history_summary": summary_snapshot,
                "selected_doc_paths": selected_doc_paths,
                "intent": intent if intent != "unknown" else None,
                "sub_queries": planned_queries,
                "trace_ctx": {"session_id": session_id, "query_id": query_id},
                "scope_doc_hashes": scope_doc_hashes,
                "memory_block": memory_block,
                "attachment_context": attachment_context,
                "direct_answer": direct_answer,
            }
            if skill_prompt:
                predict_kwargs["skill_prompt"] = skill_prompt
            for chunk in model.predict_stream(message, **predict_kwargs):
                if isinstance(chunk, dict) and "history" in chunk:
                    latest_summary = chunk["history_summary"]
                    abstained = bool(chunk.get("abstained"))
                    abstain_reason = str(chunk.get("abstain_reason") or "")
                    if isinstance(chunk.get("retrieval_trail"), dict):
                        retrieval_trail = dict(chunk["retrieval_trail"])
                    chunk_images = chunk.get("images")
                    if isinstance(chunk_images, list):
                        reference_images = chunk_images
                    chunk_sources = chunk.get("sources")
                    if isinstance(chunk_sources, list):
                        reference_sources = chunk_sources
                    break
                assistant_full += chunk
                yield self._sse({"type": "delta", "content": chunk})

            reference_images = _filter_reference_images(
                reference_images,
                reference_sources,
                abstained=abstained,
            )

            if personal_hits and not direct_answer and not attachment:
                reference_sources = self._build_dual_kb_sources(reference_sources, personal_hits)

            mode_spec = default_mode_registry.get(effective_mode_id)
            rag_trajectory: list[dict[str, Any]] = []
            if mode_spec is None or mode_spec.supports_trajectory:
                rag_trajectory = self._build_kb_trajectory(
                    intent=intent,
                    planned_queries=planned_queries,
                    reference_sources=reference_sources,
                    abstained=abstained,
                    abstain_reason=abstain_reason,
                    retrieval_trail=retrieval_trail,
                )
                routing_step = self._build_routing_step(routing_decision)
                if routing_step:
                    rag_trajectory.insert(0, routing_step)
                if personal_hits and not direct_answer and not attachment:
                    rag_trajectory.append(
                        {
                            "kind": "outline",
                            "label": "个人知识库补充检索",
                            "detail": f"融合 {len(personal_hits)} 条个人文稿/笔记片段",
                            "status": "ok",
                        }
                    )

            self._commit_turn(
                model=model,
                sessions=sessions,
                session_lock=session_lock,
                background_tasks=background_tasks,
                session_id=session_id,
                message=message,
                answer=assistant_full,
                latest_summary=latest_summary,
                memory_snapshot=memory_snapshot,
                sources=reference_sources,
                images=reference_images,
                scope=scope if retrieval_mode == "kb" else None,
                abstained=abstained,
                trajectory=rag_trajectory,
                mode_id=effective_mode_id,
                skill_id=active_skill_id,
                refresh_live_memory=True,
                session_rlock=session_rlock,
            )
            self._log(
                "info",
                "chat_stream_done",
                session_id=session_id,
                query_id=query_id,
                intent=intent,
                answer_length=len(assistant_full),
                abstained=abstained,
            )
            done_payload: dict[str, Any] = {
                "type": "done",
                "query_id": query_id,
                "intent": intent,
                "retrieval_mode": retrieval_mode,
                "mode_id": effective_mode_id,
            }
            if active_skill_id:
                done_payload["skill_id"] = active_skill_id
            if rag_trajectory:
                done_payload["trajectory"] = rag_trajectory
            if attachment:
                done_payload["attachment_mode"] = True
                done_payload["attachment"] = {
                    "filename": attachment.get("filename"),
                    "type_label": attachment.get("type_label"),
                }
            if reference_images:
                done_payload["images"] = reference_images
            if reference_sources:
                done_payload["sources"] = reference_sources
            followups = build_followup_suggestions(
                message,
                assistant_full,
                reference_sources,
                abstained=abstained,
            )
            if followups:
                done_payload["followups"] = followups
            if abstained:
                done_payload["abstained"] = True
                done_payload["abstain_reason"] = abstain_reason
            yield self._sse(done_payload)
        except Exception as exc:
            logger.exception(exc)
            error_msg, error_code = self._classify_error(exc)
            yield from self._emit_error(
                session_id=session_id,
                query_id=query_id,
                intent=intent,
                mode_id=effective_mode_id,
                error_code=error_code,
                error_msg=error_msg,
                emit_start=False,
            )

    # 认证类错误的特征子串（常见于 OpenAI 兼容 API 的 401 返回）。
    _AUTH_ERROR_MARKERS = (
        "authentication_error",
        "invalid api key",
        "incorrect api key",
        "unauthorized",
        "error code: 401",
    )

    @classmethod
    def _is_auth_error(cls, exc: Exception) -> bool:
        detail = str(getattr(exc, "detail", "") or "") or str(exc)
        lowered = detail.lower()
        return any(marker in lowered for marker in cls._AUTH_ERROR_MARKERS)

    @staticmethod
    def _classify_error(exc: Exception) -> tuple[str, str]:
        # 优先识别认证类错误：给出可直接操作的提示（检查 api_key），而非笼统的 500。
        detail = str(getattr(exc, "detail", "") or "") or str(exc)
        lowered = detail.lower()
        if any(marker in lowered for marker in ChatService._AUTH_ERROR_MARKERS):
            return (
                "LLM 认证失败：API key 无效或缺失，请检查 config.ini 的 [llm].api_key 或环境变量 DEEPSEEK_API_KEY",
                "LLM_AUTH_FAILED",
            )

        try:
            from app.core.rag_query_expander import IntentClassificationError

            if isinstance(exc, IntentClassificationError):
                msg = str(exc)
                sub_detail = getattr(exc, "detail", None)
                if (
                    os.getenv("CHATSR_DEV_MODE", "0") == "1"
                    and isinstance(sub_detail, str)
                    and sub_detail
                ):
                    msg = f"{msg}: {sub_detail}"
                return msg, "INTENT_CLASSIFICATION_ERROR"
        except Exception:
            pass

        if os.getenv("CHATSR_DEV_MODE", "0") == "1":
            return f"处理请求时发生错误: {exc}", "INTERNAL_ERROR"
        return "处理请求时发生错误", "INTERNAL_ERROR"

    _INTENT_LABELS = {
        "fact_qa": "事实精查",
        "general_overview": "主题概述",
        "document_overview": "整篇总结",
        "unknown": "通用检索",
    }
    _STRATEGY_LABELS = {
        "document_overview": "整篇概述",
        "general_overview": "主题概述",
        "fact_lookup": "精准事实定位",
        "method_mechanism": "方法与机制",
        "experiment_results": "实验结果",
        "cross_paper_comparison": "跨文献对比",
        "survey_lineage": "综述脉络",
        "gap_analysis": "研究空白",
        "follow_up": "上下文追问",
        "attachment": "附件摘录",
        "hybrid_fallback": "混合检索回退",
    }
    _SLOT_LABELS = {
        "answer_fact": "核心事实",
        "aspect": "对比维度",
        "attachment_evidence": "附件证据",
        "concept": "核心概念",
        "coverage": "覆盖面",
        "dataset": "数据集",
        "gap": "研究空白",
        "limitation": "局限性",
        "lineage": "演进脉络",
        "method_steps": "方法步骤",
        "metric": "评价指标",
        "overview": "总体概述",
        "per_paper": "单篇覆盖",
        "result": "实验结果",
        "slot_fill": "关键证据",
        "source_quote": "原文引证",
        "structure": "结构组成",
    }

    _MODE_ROUTE_LABELS = {
        "kb_qa": "知识库检索",
        "reading": "单篇深度精读",
        "comparison": "多文献对比",
        "direct": "直接对话",
    }

    @classmethod
    def _build_routing_step(
        cls,
        routing_decision: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not isinstance(routing_decision, dict) or not routing_decision.get("intent"):
            return None
        intent_id = str(routing_decision.get("intent") or "")
        intent_label = cls._MODE_ROUTE_LABELS.get(intent_id, intent_id)
        reason = str(routing_decision.get("reason") or "").strip()
        confidence = routing_decision.get("confidence")
        conf_text = f"（置信度 {confidence}）" if confidence is not None else ""
        detail = f"{reason}{conf_text}".strip() or f"采纳模型路由决策{conf_text}"
        return {
            "kind": "intent",
            "label": f"LLM 路由决策：{intent_label}",
            "detail": detail,
            "status": "ok",
        }

    @classmethod
    def _build_kb_trajectory(
        cls,
        *,
        intent: str,
        planned_queries: list[str] | None,
        reference_sources: list[dict[str, Any]],
        abstained: bool,
        abstain_reason: str,
        retrieval_trail: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """把真实编排状态机记录转为前端可折叠轨迹步骤。"""
        trail = retrieval_trail or {}
        resolved_intent = str(trail.get("intent") or intent or "unknown")
        intent_cn = cls._INTENT_LABELS.get(resolved_intent, resolved_intent)
        strategy_id = str(trail.get("strategy_id") or "")
        strategy_cn = cls._STRATEGY_LABELS.get(strategy_id, strategy_id)
        queries = trail.get("sub_queries") or planned_queries or []

        steps: list[dict[str, Any]] = []
        route_parts = [f"策略：{strategy_cn}"] if strategy_cn else []
        if queries:
            route_parts.append("子查询：" + " / ".join(str(q) for q in queries[:3]))
        steps.append(
            {
                "kind": "outline",
                "label": f"意图路由：{intent_cn}",
                "detail": " · ".join(route_parts) or "混合检索（稠密 + FTS5 + 重排）",
                "status": "ok",
            }
        )

        retries = int(trail.get("retries") or 0)
        if retries > 0:
            missing = trail.get("missing_slots") or []
            slot_names = list(
                dict.fromkeys(cls._SLOT_LABELS.get(str(s), "关键证据点") for s in missing[:3])
            )
            missing_text = f"，补全维度：{' / '.join(slot_names)}" if slot_names else ""
            steps.append(
                {
                    "kind": "gate",
                    "label": f"证据不足触发二次检索（重试 {retries} 次）",
                    "detail": f"充分度 {trail.get('sufficiency', 0.0)}{missing_text}",
                    "status": "warn",
                }
            )

        ref_count = len(reference_sources)
        if abstained:
            steps.append(
                {
                    "kind": "verify",
                    "label": "证据召回与引用核验",
                    "detail": f"未找到足够证据（{abstain_reason or 'no_evidence'}），已拒答",
                    "status": "warn",
                }
            )
        else:
            suf_note = (
                f" · 充分度 {trail.get('sufficiency')}"
                if trail and "sufficiency" in trail and trail.get("strategy_id") != "hybrid_fallback"
                else ""
            )
            steps.append(
                {
                    "kind": "verify",
                    "label": "证据召回与引用核验",
                    "detail": f"命中 {ref_count} 条可溯源片段{suf_note}",
                    "status": "ok",
                }
            )
        return steps
