import uuid

from fastapi import APIRouter, Form, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.route_utils import (
    parse_scope_tags,
    parse_selected_doc_paths,
    require_text_max_length,
    require_valid_identifier,
    run_action,
)
from app.core.session_memory import normalize_session_memory, update_session_memory

router = APIRouter()


class BatchDeleteSessionsRequest(BaseModel):
    session_ids: list[str] = Field(default_factory=list)


def _run_session_action(action, error_detail: str):
    return run_action(
        action,
        error_detail,
        key_error_detail="session not found",
    )


def _validate_session_id(context, session_id: str) -> str:
    return require_valid_identifier(
        session_id,
        context.session_store.validate_session_id,
        "无效的会话ID",
    )


@router.get("/api/sessions")
def get_sessions(request: Request):
    context = get_app_context(request)
    with context.session_lock:
        items = context.session_store.list_sessions(context.sessions)
    return {"sessions": items}


@router.get("/api/sessions/{session_id}")
def get_session_messages(request: Request, session_id: str):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        return _run_session_action(
            lambda: context.session_store.get_session_payload(context.sessions, session_id),
            "获取会话消息失败",
        )


@router.post("/api/sessions")
def create_session(request: Request):
    context = get_app_context(request)
    session_id = str(uuid.uuid4())
    with context.session_lock:
        context.session_store.create_session(context.sessions, session_id)
    return {"id": session_id}


@router.post("/api/sessions/batch-delete")
def batch_delete_sessions(request: Request, payload: BatchDeleteSessionsRequest):
    context = get_app_context(request)
    session_ids = list(dict.fromkeys(payload.session_ids))
    if not session_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个会话")
    for session_id in session_ids:
        _validate_session_id(context, session_id)
    with context.session_lock:
        deleted = context.session_store.delete_sessions(context.sessions, session_ids)
    return {
        "ok": True,
        "deleted_count": len(deleted),
        "deleted_ids": deleted,
    }


@router.patch("/api/sessions/{session_id}")
def rename_session(request: Request, session_id: str, title: str = Form(...)):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    title = require_text_max_length(
        title,
        100,
        "title不能为空",
        too_long_detail="标题长度不能超过100个字符",
    )
    with context.session_lock:
        _run_session_action(
            lambda: context.session_store.rename_session(context.sessions, session_id, title),
            "重命名会话失败",
        )
    return {"ok": True}


@router.patch("/api/sessions/{session_id}/scope")
def update_session_scope(
    request: Request,
    session_id: str,
    selected_doc_paths_json: str = Form("[]"),
    scope_tags_json: str = Form("[]"),
    scope_year_from: int | None = Form(None),
    scope_year_to: int | None = Form(None),
    scope_favorite_only: bool = Form(False),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    selected_doc_paths = parse_selected_doc_paths(selected_doc_paths_json, context.corpus_service)
    scope_tags = parse_scope_tags(scope_tags_json)
    scope = {
        "selected_doc_paths": selected_doc_paths,
        "tags": scope_tags,
        "year_from": scope_year_from,
        "year_to": scope_year_to,
        "favorite_only": bool(scope_favorite_only),
    }
    with context.session_lock:
        session = context.session_store.ensure_session(context.sessions, session_id)
        memory = update_session_memory(
            normalize_session_memory((session.get("meta") or {}).get("memory")),
            question="",
            answer="",
            scope=scope,
        )
        saved = context.session_store.store_session_memory(context.sessions, session_id, memory)
    return {"ok": True, "memory": saved}


@router.delete("/api/sessions/{session_id}/turns/{turn_index}")
def delete_session_turn(request: Request, session_id: str, turn_index: int):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        payload = _run_session_action(
            lambda: context.session_store.delete_turn(context.sessions, session_id, turn_index),
            "删除对话失败",
        )
    if payload is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "session": payload}


@router.delete("/api/sessions/{session_id}")
def delete_session(request: Request, session_id: str):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        existed = context.session_store.delete_session(context.sessions, session_id)
    return {"ok": True, "deleted": existed}


@router.delete("/api/sessions")
def clear_sessions(request: Request):
    context = get_app_context(request)
    with context.session_lock:
        context.session_store.clear_sessions(context.sessions)
    return {"ok": True}
