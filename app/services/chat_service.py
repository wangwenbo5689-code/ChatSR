import json
import os
import queue
import threading
import uuid
from typing import Any

from fastapi import BackgroundTasks
from loguru import logger

from app.core.followup_suggestions import build_followup_suggestions
from app.core.session_memory import (
    build_scope_reference_hint,
    build_session_memory_block,
    normalize_session_memory,
    update_session_memory,
)
from app.services.chat_attachment_service import ChatAttachmentError
from app.services.comparison_chat import (
    build_comparison_followups,
    build_comparison_sources,
)
from app.services.reading_chat import build_reading_answer, chunk_markdown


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
    ):
        query_id = str(uuid.uuid4())
        with session_lock:
            session = self.session_store.ensure_session(sessions, session_id)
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

        assistant_full = ""
        latest_summary = summary_snapshot
        intent = "unknown"
        planned_queries = None
        abstained = False
        abstain_reason = ""
        reference_images = []
        reference_sources = []
        attachment_context = None
        kb_enabled = bool(kb_retrieval_enabled)
        direct_answer = False
        retrieval_mode = "kb" if kb_enabled else "direct"

        # 多文献横向对比：直接流式输出六维证据矩阵与综合结论，并落入会话历史与记忆。
        if comparison_target and kb_enabled and not attachment:
            yield self._sse({"type": "progress", "content": "正在抽取多篇文献的六维证据矩阵…"})
            comparison_matrix: dict[str, Any] | None = None
            streamed_any_delta = False
            comparison_ok = False
            try:
                for event in comparison_target():
                    if not isinstance(event, dict):
                        continue
                    ev_type = event.get("type")
                    if ev_type == "matrix" and isinstance(event.get("data"), dict):
                        comparison_matrix = dict(event["data"])
                        intent = "comparison"
                        retrieval_mode = "comparison"
                        self._log(
                            "info",
                            "chat_comparison_started",
                            session_id=session_id,
                            query_id=query_id,
                            doc_count=len(comparison_matrix.get("documents") or []),
                            evidence=comparison_matrix.get("evidence_count"),
                            cached=bool(comparison_matrix.get("cached")),
                        )
                        yield self._sse(
                            {
                                "type": "start",
                                "query_id": query_id,
                                "intent": intent,
                                "retrieval_mode": retrieval_mode,
                            }
                        )
                        yield self._sse({"type": "comparison", "data": comparison_matrix})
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
                logger.warning(f"对话多文献对比失败，回退常规检索：{exc}")
                comparison_ok = False

            if comparison_ok and comparison_matrix is not None:
                reference_sources = build_comparison_sources(comparison_matrix)
                followups = build_comparison_followups(comparison_matrix)
                with session_lock:
                    updated_memory = update_session_memory(
                        memory_snapshot,
                        question=message,
                        answer=assistant_full,
                        sources=reference_sources,
                        scope=scope,
                        abstained=False,
                    )
                    final_history = self.session_store.store_chat_turn(
                        sessions,
                        session_id,
                        message,
                        assistant_full,
                        sources=reference_sources,
                        images=[],
                        memory=updated_memory,
                        comparison=comparison_matrix,
                    )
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
                done_payload: dict[str, Any] = {
                    "type": "done",
                    "query_id": query_id,
                    "intent": "comparison",
                    "retrieval_mode": "comparison",
                    "comparison": comparison_matrix,
                }
                if reference_sources:
                    done_payload["sources"] = reference_sources
                if followups:
                    done_payload["followups"] = followups
                yield self._sse(done_payload)
                return

        # 单篇精读：模型自主读章节，结果按问答页格式直接落进气泡。
        reading_result = None
        if reading_target and kb_enabled and not attachment:
            # 精读要跑几十秒：放到工作线程里执行，期间把“正在读哪一节”作为 progress 帧推给前端，
            # 既给用户看进度，也让 SSE 连接在等待期间有心跳。
            events: queue.Queue = queue.Queue()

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
                break
        if reading_result:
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
            yield self._sse(
                {
                    "type": "start",
                    "query_id": query_id,
                    "intent": intent,
                    "retrieval_mode": retrieval_mode,
                }
            )
            markdown, reading_sources, reading_images = build_reading_answer(reading_result)
            for piece in chunk_markdown(markdown):
                assistant_full += piece
                yield self._sse({"type": "delta", "content": piece})
            reference_sources = reading_sources
            reference_images = reading_images
            with session_lock:
                updated_memory = update_session_memory(
                    memory_snapshot,
                    question=message,
                    answer=assistant_full,
                    sources=reference_sources,
                    scope=None,
                    abstained=False,
                )
                final_history = self.session_store.store_chat_turn(
                    sessions,
                    session_id,
                    message,
                    assistant_full,
                    sources=reference_sources,
                    images=reference_images,
                    memory=updated_memory,
                )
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
            done_payload = {
                "type": "done",
                "query_id": query_id,
                "intent": intent,
                "retrieval_mode": retrieval_mode,
                "reading": {
                    "doc_hash": reading_result.get("doc_hash"),
                    "evidence_count": reading_result.get("evidence_count"),
                    "sections_read": len(reading_result.get("sections_read") or []),
                    "steps": (reading_result.get("budget") or {}).get("steps"),
                    "coverage_ratio": reading_result.get("coverage_ratio"),
                },
            }
            if reference_images:
                done_payload["images"] = reference_images
            if reference_sources:
                done_payload["sources"] = reference_sources
            followups = build_followup_suggestions(
                message,
                assistant_full,
                reference_sources,
                abstained=False,
            )
            if followups:
                done_payload["followups"] = followups
            yield self._sse(done_payload)
            return

        if attachment:
            # 附件模式与知识库检索互斥：跳过查询规划，只解析附件上下文。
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
                )
            except ChatAttachmentError as exc:
                error_msg = str(exc)
                yield self._sse({"type": "start", "query_id": query_id, "intent": intent})
                self._log(
                    "error",
                    "chat_stream_error",
                    session_id=session_id,
                    query_id=query_id,
                    intent=intent,
                    error_code="ATTACHMENT_ERROR",
                    error_message=error_msg,
                )
                yield self._sse(
                    {
                        "type": "error",
                        "message": error_msg,
                        "error_code": "ATTACHMENT_ERROR",
                        "query_id": query_id,
                        "intent": intent,
                    }
                )
                return
        elif kb_enabled:
            # 开关开启时，先根据会话记忆判断本轮是否真的需要检索；
            # 判断失败或信息不足时默认检索，避免漏掉文献证据。
            gate = getattr(getattr(model, "query_expander", None), "should_use_kb", None)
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
            else:
                try:
                    plan = model.query_expander.plan_query(
                        message,
                        enabled=bool(getattr(model, "query_expansion", True)),
                        history=history_snapshot,
                        history_summary=summary_snapshot,
                        memory_block=memory_block,
                    )
                    intent = str(plan.get("intent") or "unknown")
                    planned_queries = list(plan.get("queries") or [])
                except Exception as exc:
                    # 认证类错误（API key 无效/缺失等）无法通过后续重试恢复，
                    # 立即透传可操作的错误提示，避免继续跑完检索后才失败（此前被归为笼统的“内部错误”）。
                    if self._is_auth_error(exc):
                        error_msg, error_code = self._classify_error(exc)
                        yield self._sse({"type": "start", "query_id": query_id, "intent": intent})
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
                        return
                    # 规划失败时回退到旧分类；检索侧仍会自行生成查询。
                    logger.warning(f"query plan failed, fallback to intent classification: {exc}")
                    try:
                        intent = model.query_expander.classify_intent(message)
                    except Exception as classify_exc:
                        if self._is_auth_error(classify_exc):
                            error_msg, error_code = self._classify_error(classify_exc)
                            yield self._sse(
                                {"type": "start", "query_id": query_id, "intent": intent}
                            )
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
                            return
                        logger.warning(
                            f"intent classification failed, continue with unknown: {classify_exc}"
                        )
        else:
            # 关闭知识库检索：不做查询规划，也不读取任何文档/标签范围。
            intent = "direct"
            planned_queries = None
            direct_answer = True
            retrieval_mode = "direct"

        if direct_answer:
            # 双保险：即使调用方残留了文档路径或范围哈希，也不传给检索链路。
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
            yield self._sse(
                {
                    "type": "start",
                    "query_id": query_id,
                    "intent": intent,
                    "retrieval_mode": retrieval_mode,
                }
            )
            for chunk in model.predict_stream(
                message,
                max_length=max_length,
                context_len=context_len,
                temperature=temperature,
                history=history_snapshot,
                history_summary=summary_snapshot,
                selected_doc_paths=selected_doc_paths,
                intent=intent if intent != "unknown" else None,
                sub_queries=planned_queries,
                trace_ctx={"session_id": session_id, "query_id": query_id},
                scope_doc_hashes=scope_doc_hashes,
                memory_block=memory_block,
                attachment_context=attachment_context,
                direct_answer=direct_answer,
            ):
                if isinstance(chunk, dict) and "history" in chunk:
                    latest_summary = chunk["history_summary"]
                    abstained = bool(chunk.get("abstained"))
                    abstain_reason = str(chunk.get("abstain_reason") or "")
                    chunk_images = chunk.get("images")
                    if isinstance(chunk_images, list):
                        reference_images = chunk_images
                    chunk_sources = chunk.get("sources")
                    if isinstance(chunk_sources, list):
                        reference_sources = chunk_sources
                    break
                assistant_full += chunk
                yield self._sse({"type": "delta", "content": chunk})

            with session_lock:
                # 重新读取锁内最新 memory，避免覆盖流式期间并发保存的检索范围（PATCH /scope）。
                live_session = self.session_store.ensure_session(sessions, session_id)
                latest_memory = normalize_session_memory(
                    (live_session.get("meta") or {}).get("memory")
                )
                updated_memory = update_session_memory(
                    latest_memory,
                    question=message,
                    answer=assistant_full,
                    sources=reference_sources,
                    scope=scope if retrieval_mode == "kb" else None,
                    abstained=abstained,
                )
                final_history = self.session_store.store_chat_turn(
                    sessions,
                    session_id,
                    message,
                    assistant_full,
                    sources=reference_sources,
                    images=reference_images,
                    memory=updated_memory,
                )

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
            self._log(
                "info",
                "chat_stream_done",
                session_id=session_id,
                query_id=query_id,
                intent=intent,
                answer_length=len(assistant_full),
                abstained=abstained,
            )
            done_payload = {
                "type": "done",
                "query_id": query_id,
                "intent": intent,
                "retrieval_mode": retrieval_mode,
            }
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
