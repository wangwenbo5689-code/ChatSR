from collections.abc import Callable

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from loguru import logger

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.api.route_utils import (
    ChatStreamForm,
    clamp_generation_params,
    parse_scope_tags,
    parse_selected_doc_paths,
    require_non_empty_text,
    require_valid_identifier,
)
from app.core.mode_registry import ModeContext, default_mode_registry
from app.core.skill_registry import default_skill_registry
from app.services.auth_service import AuthUser
from app.services.chat_attachment_service import ChatAttachmentError
from app.services.comparison_agent import ASPECTS, ComparisonAgent
from app.services.comparison_chat import detect_comparison_intent
from app.services.reading_agent import ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_cache import comparison_result_cache, reading_result_cache
from app.services.reading_chat import detect_reading_intent

router = APIRouter()


def _build_chat_stream_form(
    message: str = Form(...),
    session_id: str = Form(...),
    max_length: int | None = Form(None),
    context_len: int | None = Form(None),
    temperature: float | None = Form(None),
    selected_doc_paths_json: str = Form("[]"),
    scope_tags_json: str = Form("[]"),
    scope_year_from: int | None = Form(None),
    scope_year_to: int | None = Form(None),
    scope_favorite_only: bool = Form(False),
    attachment_id: str | None = Form(None),
    kb_retrieval_enabled: bool = Form(True),
    deep_mode: bool = Form(False),
    compare_mode: bool = Form(False),
    comparison_aspects_json: str = Form("[]"),
    skill_id: str | None = Form(None),
    kb_source: str = Form("literature"),
) -> ChatStreamForm:
    return ChatStreamForm(
        message=message,
        session_id=session_id,
        max_length=max_length,
        context_len=context_len,
        temperature=temperature,
        selected_doc_paths_json=selected_doc_paths_json,
        scope_tags_json=scope_tags_json,
        scope_year_from=scope_year_from,
        scope_year_to=scope_year_to,
        scope_favorite_only=scope_favorite_only,
        attachment_id=attachment_id,
        kb_retrieval_enabled=kb_retrieval_enabled,
        deep_mode=deep_mode,
        compare_mode=compare_mode,
        comparison_aspects_json=comparison_aspects_json,
        skill_id=skill_id,
        kb_source=kb_source,
    )


def _raise_attachment_error(exc: ChatAttachmentError):
    raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("/api/chat/attachments")
def upload_chat_attachment(
    request: Request,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
):
    """上传对话附件并解析为纯文本上下文，不写入知识库。"""
    context = get_app_context(request)
    service = context.chat_attachment_service
    try:
        data = file.file.read(service.max_file_size_bytes + 1)
        return service.create_from_bytes(
            file.filename or "attachment",
            data,
            owner_id=user.user_id,
        )
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    finally:
        file.file.close()


@router.delete("/api/chat/attachments/{attachment_id}")
def delete_chat_attachment(
    request: Request,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    try:
        deleted = context.chat_attachment_service.delete(
            attachment_id, owner_id=user.user_id
        )
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    return {"ok": True, "deleted": bool(deleted)}


@router.post("/api/chat/stream")
def chat_stream(
    request: Request,
    background_tasks: BackgroundTasks,
    form: ChatStreamForm = Depends(_build_chat_stream_form),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    limits = context.config.generation_limits

    message = require_non_empty_text(form.message, "message不能为空")
    session_id = require_valid_identifier(
        form.session_id,
        context.session_store.validate_session_id,
        "无效的会话ID",
    )
    with context.session_lock:
        if session_id in context.sessions and not context.session_store.is_owned_by(
            context.sessions[session_id], user.user_id
        ):
            raise HTTPException(status_code=404, detail="session not found")
    skill_spec = default_skill_registry.get(form.skill_id)
    effective_temp = (
        skill_spec.temperature_hint
        if form.temperature is None and skill_spec and skill_spec.temperature_hint is not None
        else form.temperature
    )
    max_length, context_len, temperature = clamp_generation_params(
        max_length=form.max_length,
        context_len=form.context_len,
        temperature=effective_temp,
        limits=limits,
    )
    active_skill_prompt = skill_spec.prompt if skill_spec else None
    selected_doc_paths = parse_selected_doc_paths(
        form.selected_doc_paths_json, context.corpus_service
    )
    scope_tags = parse_scope_tags(form.scope_tags_json)
    attachment_id = (form.attachment_id or "").strip() or None
    kb_retrieval_enabled = bool(form.kb_retrieval_enabled)
    attachment = None
    scope_doc_hashes = None
    if attachment_id:
        try:
            attachment = context.chat_attachment_service.get_public_info(
                attachment_id, owner_id=user.user_id
            )
        except ChatAttachmentError as exc:
            _raise_attachment_error(exc)
        # 附件模式与知识库检索互斥：即使前端残留了文档选择 / 标签 / 年份，也不参与检索。
        selected_doc_paths = []
        scope_tags = []
    elif not kb_retrieval_enabled:
        # 关闭知识库检索时完全忽略文档/标签/年份范围，避免任何检索入口被触发。
        selected_doc_paths = []
        scope_tags = []
        scope_doc_hashes = None
    elif scope_tags or form.scope_year_from or form.scope_year_to or form.scope_favorite_only:
        scope_doc_hashes = context.kb_service.resolve_scope_hashes(
            context.model,
            tags=scope_tags,
            year_from=form.scope_year_from,
            year_to=form.scope_year_to,
            favorite_only=form.scope_favorite_only,
        )

    kb_source = str(form.kb_source or "literature").strip().lower()
    if kb_source not in {"literature", "personal", "both"}:
        kb_source = "literature"

    deep_mode = bool(form.deep_mode) and kb_source != "personal"
    compare_mode = bool(form.compare_mode) and kb_source != "personal"
    resolved_mode = default_mode_registry.resolve(
        ModeContext(
            message=message,
            has_attachment=bool(attachment),
            kb_retrieval_enabled=kb_retrieval_enabled,
            selected_count=len(selected_doc_paths),
            deep_mode=deep_mode,
            compare_mode=compare_mode,
            compare_intent=detect_comparison_intent(message),
            reading_intent=detect_reading_intent(message),
        )
    )
    comparison_target = None
    if resolved_mode.mode_id == "comparison" and context.model is not None:
        llm = getattr(context.model, "llm", None)
        retriever = getattr(context.model, "hierarchical_retriever", None)
        doc_hashes: list[str] = []
        for path in selected_doc_paths:
            h = context.kb_service.doc_hash_for_path(path) or ""
            if h and h not in doc_hashes:
                doc_hashes.append(h)
        raw_aspects = parse_scope_tags(form.comparison_aspects_json)
        valid_aspects = [a.lower() for a in raw_aspects if a.lower() in ASPECTS] or None
        if len(doc_hashes) >= 2 and retriever is not None:

            def _comparison_target(
                _message: str = message,
                _hashes: list[str] = doc_hashes,
                _aspects: list[str] | None = valid_aspects,
                _llm=llm,
                _retriever=retriever,
                _use_cache: bool = not compare_mode,
            ):
                if _use_cache:
                    cached = comparison_result_cache.get(
                        _hashes, _aspects, _message, 2400, skill_id=form.skill_id or ""
                    )
                    if cached is not None:
                        yield {"type": "matrix", "data": cached}
                        yield {
                            "type": "done",
                            "synthesis_mode": cached.get("synthesis_mode") or "extractive",
                            "synthesis_markdown": cached.get("synthesis_markdown") or "",
                            "cached": True,
                        }
                        return
                agent = ComparisonAgent(_retriever, llm=_llm)
                matrix_snapshot = None
                for event in agent.stream_run(
                    _hashes,
                    aspects=_aspects,
                    question=_message,
                    max_chars_per_section=2400,
                    skill_prompt=active_skill_prompt,
                ):
                    if isinstance(event, dict) and event.get("type") == "matrix":
                        matrix_snapshot = dict(event.get("data") or {})
                    elif (
                        isinstance(event, dict)
                        and event.get("type") == "done"
                        and matrix_snapshot is not None
                    ):
                        final_snap = dict(matrix_snapshot)
                        final_snap["synthesis_mode"] = event.get("synthesis_mode") or "extractive"
                        final_snap["synthesis_markdown"] = event.get("synthesis_markdown") or ""
                        comparison_result_cache.put(
                            _hashes, _aspects, _message, 2400, final_snap, skill_id=form.skill_id or ""
                        )
                    yield event

            comparison_target = _comparison_target

    reading_target = None
    if resolved_mode.mode_id == "reading" and comparison_target is None and context.model is not None:
        llm = getattr(context.model, "llm", None)
        retriever = getattr(context.model, "hierarchical_retriever", None)
        doc_hash = ""
        if len(selected_doc_paths) == 1:
            doc_hash = context.kb_service.doc_hash_for_path(selected_doc_paths[0]) or ""
        elif deep_mode and retriever is not None:
            # 深度推导模式下未手动锁单篇时：优先按问题匹配论文标题，其次承接会话焦点论文
            msg_lower = message.lower()
            for rec in getattr(retriever, "list_paper_records", lambda: [])() or []:
                meta = dict((rec or {}).get("metadata") or {})
                title = str(meta.get("title") or meta.get("paper_title") or "").strip()
                fname = str(meta.get("file_name") or "").strip()
                cand_hash = str(meta.get("doc_hash") or "").strip().lower()
                if not cand_hash:
                    continue
                short_tokens = [
                    tok for tok in (title.lower(), fname.lower().removesuffix(".pdf")) if len(tok) >= 4
                ]
                if any(tok in msg_lower for tok in short_tokens):
                    doc_hash = cand_hash
                    break
                # 常见简称兜底（如 ddpm / bert / resnet / gpt-3 / react / self-rag / transformer）
                alias_map = {
                    "ddpm": "denoising diffusion probabilistic",
                    "transformer": "attention is all you need",
                    "resnet": "deep residual learning",
                    "gpt-3": "language models are few-shot",
                    "cot": "chain-of-thought",
                    "self-rag": "self-rag",
                    "react": "react",
                    "bert": "bert",
                }
                for alias, needle in alias_map.items():
                    if alias in msg_lower and needle in title.lower():
                        doc_hash = cand_hash
                        break
                if doc_hash:
                    break
            if not doc_hash:
                with context.session_lock:
                    sess = context.sessions.get(session_id) or {}
                    active = ((sess.get("meta") or {}).get("memory") or {}).get("active_papers") or []
                    if len(active) == 1 and active[0].get("doc_hash"):
                        doc_hash = str(active[0]["doc_hash"]).strip().lower()

        if doc_hash and llm is not None and retriever is not None:

            def _reading_target(
                _message: str,
                _doc=doc_hash,
                _llm=llm,
                _retriever=retriever,
                on_progress: Callable[[str], None] | None = None,
            ):
                """自主精读；未完成时回退经典流水线并把原因带回给用户看。"""
                cached = reading_result_cache.get(
                    _doc, _message, "auto", skill_id=form.skill_id or ""
                )
                if cached is not None:
                    if on_progress:
                        on_progress("复用刚才这篇文献的精读结果")
                    return cached

                def _report(text: str) -> None:
                    if on_progress:
                        on_progress(text)

                try:
                    result = AgenticReadingAgent(_retriever, _llm, on_progress=_report).run(
                        _doc,
                        question=_message,
                        mode="auto",
                        skill_prompt=active_skill_prompt,
                    )
                    reading_result_cache.put(
                        _doc, _message, "auto", result, skill_id=form.skill_id or ""
                    )
                except (ValueError, KeyError) as exc:
                    raw_err = str(exc)
                    if raw_err.startswith("LLM_FATAL: "):
                        clean_reason = raw_err[len("LLM_FATAL: ") :].strip()
                        logger.warning(f"自主精读模型不可用，切换原文摘录模式：{clean_reason}")
                        _report("模型 API 不可用，已切换为原文摘录模式")
                        result = ReadingAgent(_retriever, llm=None).run(_doc, focus=_message)
                        result["fallback_reason"] = clean_reason
                        result["llm_error"] = clean_reason
                    else:
                        logger.warning(f"自主精读未完成，回退经典精读流水线：{exc}")
                        _report("自主精读未完成，切换到快速精读")
                        result = ReadingAgent(_retriever, llm=_llm).run(
                            _doc, focus=_message, skill_prompt=active_skill_prompt
                        )
                        result["fallback_reason"] = raw_err[:200]
                return result

            reading_target = _reading_target

    scope_info = {
        "selected_doc_paths": selected_doc_paths,
        "tags": scope_tags,
        "year_from": form.scope_year_from,
        "year_to": form.scope_year_to,
        "favorite_only": bool(form.scope_favorite_only),
    }
    if attachment:
        scope_info["attachment"] = {
            "filename": attachment["filename"],
            "type_label": attachment["type_label"],
            "char_count": attachment["char_count"],
        }

    effective_mode_id = resolved_mode.mode_id
    if kb_source == "personal" and not attachment and kb_retrieval_enabled:
        effective_mode_id = "personal_kb"
    elif (effective_mode_id == "comparison" and comparison_target is None) or (
        effective_mode_id == "reading" and reading_target is None
    ):
        effective_mode_id = "kb_qa"

    return StreamingResponse(
        context.chat_service.stream_events(
            model=context.model,
            sessions=context.sessions,
            session_lock=context.session_lock,
            background_tasks=background_tasks,
            message=message,
            session_id=session_id,
            max_length=max_length,
            context_len=context_len,
            temperature=temperature,
            selected_doc_paths=selected_doc_paths,
            scope_doc_hashes=scope_doc_hashes,
            scope=scope_info if (not attachment and kb_retrieval_enabled) else None,
            attachment=attachment,
            attachment_service=context.chat_attachment_service,
            kb_retrieval_enabled=kb_retrieval_enabled,
            reading_target=reading_target,
            comparison_target=comparison_target,
            mode_id=effective_mode_id,
            skill_id=form.skill_id,
            kb_source=kb_source,
            personal_kb_service=context.personal_kb_service,
            user_id=user.user_id,
            session_rlock=context.session_locks.lock_for(session_id),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
