import uuid

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.api.route_utils import (
    parse_scope_tags,
    parse_selected_doc_paths,
    require_text_max_length,
    require_valid_identifier,
    run_action,
)
from app.core.session_memory import normalize_session_memory, update_session_memory
from app.services.auth_service import AuthUser

router = APIRouter()


class BatchDeleteSessionsRequest(BaseModel):
    session_ids: list[str] = Field(default_factory=list)


class ArchiveSessionRequest(BaseModel):
    archived: bool = True


class BatchArchiveSessionsRequest(BaseModel):
    session_ids: list[str] = Field(default_factory=list)
    archived: bool = True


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


def _require_owned_session(context, session_id: str, user_id: str) -> dict:
    if session_id not in context.sessions:
        raise HTTPException(status_code=404, detail="session not found")
    session = context.sessions[session_id]
    if not context.session_store.is_owned_by(session, user_id):
        raise HTTPException(status_code=404, detail="session not found")
    return session


@router.get("/api/sessions")
def get_sessions(
    request: Request,
    archived: str = "false",
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    with context.session_lock:
        try:
            items = context.session_store.list_session_summaries(
                user_id=user.user_id,
                archived=archived,
            )
        except TypeError:
            items = context.session_store.list_session_summaries(user_id=user.user_id)
        count_fn = getattr(context.session_store, "count_archived_sessions", None)
        archived_count = count_fn(user_id=user.user_id) if callable(count_fn) else 0
    return {"sessions": items, "archived_count": archived_count}


@router.get("/api/sessions/{session_id}")
def get_session_messages(
    request: Request,
    session_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        _require_owned_session(context, session_id, user.user_id)
        return _run_session_action(
            lambda: context.session_store.get_session_payload(context.sessions, session_id),
            "获取会话消息失败",
        )


@router.post("/api/sessions")
def create_session(request: Request, user: AuthUser = Depends(get_current_user)):
    context = get_app_context(request)
    session_id = str(uuid.uuid4())
    with context.session_lock:
        context.session_store.create_session(context.sessions, session_id, user_id=user.user_id)
    return {"id": session_id}


@router.post("/api/sessions/batch-delete")
def batch_delete_sessions(
    request: Request,
    payload: BatchDeleteSessionsRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_ids = list(dict.fromkeys(payload.session_ids))
    if not session_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个会话")
    for session_id in session_ids:
        _validate_session_id(context, session_id)
    with context.session_lock:
        owned_ids = [
            sid
            for sid in session_ids
            if sid in context.sessions
            and context.session_store.is_owned_by(context.sessions[sid], user.user_id)
        ]
        deleted = context.session_store.delete_sessions(context.sessions, owned_ids)
    return {
        "ok": True,
        "deleted_count": len(deleted),
        "deleted_ids": deleted,
    }


@router.patch("/api/sessions/{session_id}/archive")
def archive_session(
    request: Request,
    session_id: str,
    payload: ArchiveSessionRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        _require_owned_session(context, session_id, user.user_id)
        _run_session_action(
            lambda: context.session_store.set_session_archived(
                context.sessions,
                session_id,
                bool(payload.archived),
            ),
            "更新会话归档状态失败",
        )
    return {"ok": True, "id": session_id, "archived": bool(payload.archived)}


@router.post("/api/sessions/batch-archive")
def batch_archive_sessions(
    request: Request,
    payload: BatchArchiveSessionsRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_ids = list(dict.fromkeys(payload.session_ids))
    if not session_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个会话")
    for session_id in session_ids:
        _validate_session_id(context, session_id)
    with context.session_lock:
        owned_ids = [
            sid
            for sid in session_ids
            if sid in context.sessions
            and context.session_store.is_owned_by(context.sessions[sid], user.user_id)
        ]
        updated = context.session_store.set_sessions_archived(
            context.sessions,
            owned_ids,
            bool(payload.archived),
        )
    return {
        "ok": True,
        "archived": bool(payload.archived),
        "updated_count": len(updated),
        "updated_ids": updated,
    }


@router.patch("/api/sessions/{session_id}")
def rename_session(
    request: Request,
    session_id: str,
    title: str = Form(...),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    title = require_text_max_length(
        title,
        100,
        "title不能为空",
        too_long_detail="标题长度不能超过100个字符",
    )
    with context.session_lock:
        _require_owned_session(context, session_id, user.user_id)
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
    user: AuthUser = Depends(get_current_user),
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
        if session_id in context.sessions and not context.session_store.is_owned_by(
            context.sessions[session_id], user.user_id
        ):
            raise HTTPException(status_code=404, detail="session not found")
        session = context.session_store.ensure_session(
            context.sessions, session_id, user_id=user.user_id
        )
        memory = update_session_memory(
            normalize_session_memory((session.get("meta") or {}).get("memory")),
            question="",
            answer="",
            scope=scope,
        )
        saved = context.session_store.store_session_memory(context.sessions, session_id, memory)
    return {"ok": True, "memory": saved}


@router.delete("/api/sessions/{session_id}/turns/{turn_index}")
def delete_session_turn(
    request: Request,
    session_id: str,
    turn_index: int,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        _require_owned_session(context, session_id, user.user_id)
        payload = _run_session_action(
            lambda: context.session_store.delete_turn(context.sessions, session_id, turn_index),
            "删除对话失败",
        )
    if payload is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return {"ok": True, "session": payload}


@router.delete("/api/sessions/{session_id}")
def delete_session(
    request: Request,
    session_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    session_id = _validate_session_id(context, session_id)
    with context.session_lock:
        if session_id in context.sessions and not context.session_store.is_owned_by(
            context.sessions[session_id], user.user_id
        ):
            raise HTTPException(status_code=404, detail="session not found")
        existed = context.session_store.delete_session(context.sessions, session_id)
    return {"ok": True, "deleted": existed}


@router.delete("/api/sessions")
def clear_sessions(request: Request, user: AuthUser = Depends(get_current_user)):
    context = get_app_context(request)
    with context.session_lock:
        context.session_store.clear_sessions(context.sessions, user_id=user.user_id)
    return {"ok": True}
