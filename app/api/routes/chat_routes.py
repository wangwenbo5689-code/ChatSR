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
from app.api.route_utils import (
    ChatStreamForm,
    clamp_generation_params,
    parse_scope_tags,
    parse_selected_doc_paths,
    require_non_empty_text,
    require_valid_identifier,
)
from app.services.chat_attachment_service import ChatAttachmentError
from app.services.reading_agent import ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_cache import reading_result_cache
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
    )


def _raise_attachment_error(exc: ChatAttachmentError):
    raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("/api/chat/attachments")
def upload_chat_attachment(
    request: Request,
    file: UploadFile = File(...),
):
    """上传对话附件并解析为纯文本上下文，不写入知识库。"""
    context = get_app_context(request)
    service = context.chat_attachment_service
    try:
        data = file.file.read(service.max_file_size_bytes + 1)
        return service.create_from_bytes(file.filename or "attachment", data)
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    finally:
        file.file.close()


@router.delete("/api/chat/attachments/{attachment_id}")
def delete_chat_attachment(request: Request, attachment_id: str):
    context = get_app_context(request)
    try:
        deleted = context.chat_attachment_service.delete(attachment_id)
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    return {"ok": True, "deleted": bool(deleted)}


@router.post("/api/chat/stream")
def chat_stream(
    request: Request,
    background_tasks: BackgroundTasks,
    form: ChatStreamForm = Depends(_build_chat_stream_form),
):
    context = get_app_context(request)
    limits = context.config.generation_limits

    message = require_non_empty_text(form.message, "message不能为空")
    session_id = require_valid_identifier(
        form.session_id,
        context.session_store.validate_session_id,
        "无效的会话ID",
    )
    max_length, context_len, temperature = clamp_generation_params(
        max_length=form.max_length,
        context_len=form.context_len,
        temperature=form.temperature,
        limits=limits,
    )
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
            attachment = context.chat_attachment_service.get_public_info(attachment_id)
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

    reading_target = None
    if (
        not attachment
        and kb_retrieval_enabled
        and len(selected_doc_paths) == 1
        and detect_reading_intent(message)
        and context.model is not None
    ):
        doc_hash = context.kb_service.doc_hash_for_path(selected_doc_paths[0])
        llm = getattr(context.model, "llm", None)
        retriever = getattr(context.model, "hierarchical_retriever", None)
        if doc_hash and llm is not None and retriever is not None:

            def _reading_target(
                _message: str,
                _doc=doc_hash,
                _llm=llm,
                _retriever=retriever,
                on_progress: Callable[[str], None] | None = None,
            ):
                """自主精读；未完成时回退经典流水线并把原因带回给用户看。"""
                cached = reading_result_cache.get(_doc, _message, "auto")
                if cached is not None:
                    if on_progress:
                        on_progress("复用刚才这篇文献的精读结果")
                    return cached

                def _report(text: str) -> None:
                    if on_progress:
                        on_progress(text)

                try:
                    result = AgenticReadingAgent(_retriever, _llm, on_progress=_report).run(
                        _doc, question=_message, mode="auto"
                    )
                except (ValueError, KeyError) as exc:
                    logger.warning(f"自主精读未完成，回退经典精读流水线：{exc}")
                    _report("自主精读未完成，切换到快速精读")
                    result = ReadingAgent(_retriever, llm=_llm).run(_doc, focus=_message)
                    result["fallback_reason"] = str(exc)[:200]
                reading_result_cache.put(_doc, _message, "auto", result)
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
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
