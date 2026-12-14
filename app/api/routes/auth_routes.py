"""课题组多用户认证与成员管理路由。"""

from __future__ import annotations

import threading
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from loguru import logger
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import (
    SESSION_COOKIE_NAME,
    extract_token,
    get_current_user,
    require_admin,
    resolve_optional_user,
)
from app.services.auth_service import AuthError, AuthUser

router = APIRouter(prefix="/api/auth", tags=["auth"])

_COOKIE_MAX_AGE = 14 * 24 * 60 * 60

# 登录失败节流：同一来源 IP + 用户名在窗口期内失败过多则短暂锁定，
# 避免弱密码被离线字典无限次尝试（PBKDF2 只能拖慢单次校验）。
_LOGIN_WINDOW_SECONDS = 300
_LOGIN_MAX_FAILURES = 5
_login_failures: dict[tuple[str, str], list[float]] = {}
_login_failures_lock = threading.Lock()


def _login_key(request: Request, username: str) -> tuple[str, str]:
    client_host = request.client.host if request.client else ""
    return client_host, str(username or "").strip().lower()


def _recent_failures_locked(key: tuple[str, str], now: float) -> list[float]:
    stamps = [stamp for stamp in _login_failures.get(key, []) if now - stamp < _LOGIN_WINDOW_SECONDS]
    if stamps:
        _login_failures[key] = stamps
    else:
        _login_failures.pop(key, None)
    return stamps


def _ensure_login_allowed(key: tuple[str, str]) -> None:
    now = time.monotonic()
    with _login_failures_lock:
        stamps = _recent_failures_locked(key, now)
    if len(stamps) >= _LOGIN_MAX_FAILURES:
        retry_after = int(_LOGIN_WINDOW_SECONDS - (now - stamps[0])) + 1
        raise HTTPException(
            status_code=429,
            detail=f"登录失败次数过多，请 {retry_after} 秒后重试",
            headers={"Retry-After": str(retry_after)},
        )


def _record_login_failure(key: tuple[str, str]) -> None:
    now = time.monotonic()
    with _login_failures_lock:
        stamps = _recent_failures_locked(key, now)
        stamps.append(now)
        _login_failures[key] = stamps


def _clear_login_failures(key: tuple[str, str]) -> None:
    with _login_failures_lock:
        _login_failures.pop(key, None)


def _reset_login_limits() -> None:
    """清空登录失败计数（测试与管理员解锁用）。"""
    with _login_failures_lock:
        _login_failures.clear()


class SetupAdminRequest(BaseModel):
    username: str
    password: str
    display_name: str = ""


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterMemberRequest(BaseModel):
    username: str
    password: str
    invite_code: str
    display_name: str = ""


class ChangePasswordRequest(BaseModel):
    old_password: str
    new_password: str


class AdminCreateUserRequest(BaseModel):
    username: str
    password: str
    display_name: str = ""
    role: str = "member"


class AdminUpdateUserRequest(BaseModel):
    display_name: str | None = None
    role: str | None = None
    is_active: bool | None = None
    password: str | None = None


class AuthSettingsRequest(BaseModel):
    invite_code: str = Field(..., min_length=4, max_length=32)


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=_COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        path="/",
    )


def _claim_legacy_data(context, user_id: str) -> None:
    with context.session_lock:
        context.session_store.claim_unowned_sessions(context.sessions, user_id)
    context.personal_kb_service.claim_unowned_documents(context.model, user_id)
    attachment_service = getattr(context, "chat_attachment_service", None)
    if attachment_service is not None:
        try:
            attachment_service.claim_unowned_attachments(user_id)
        except Exception as exc:  # noqa: BLE001 - 认领失败不应阻断初始化
            logger.warning(f"failed to claim legacy attachments for user {user_id}: {exc}")


def _cleanup_user_data(context, user_id: str) -> None:
    """账号删除后清理其会话、个人库文档与对话附件，避免留下孤儿数据。"""
    with context.session_lock:
        removed = context.session_store.delete_user_sessions(user_id)
        if removed:
            # 缓存里可能还留着该用户会话，整体失效最省事且不会丢已落盘数据。
            context.sessions.clear()
    try:
        context.personal_kb_service.delete_user_documents(context.model, user_id)
    except Exception as exc:  # noqa: BLE001 - 清理失败不应让账号删除回滚
        logger.warning(f"failed to clean personal documents of user {user_id}: {exc}")
    attachment_service = getattr(context, "chat_attachment_service", None)
    if attachment_service is not None:
        try:
            attachment_service.delete_user_attachments(user_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"failed to clean chat attachments of user {user_id}: {exc}")


@router.get("/status")
def auth_status(request: Request):
    context = get_app_context(request)
    if not context.config.auth_enabled:
        return {
            "auth_enabled": False,
            "needs_setup": False,
            "user": None,
        }
    user = resolve_optional_user(request)
    return {
        "auth_enabled": True,
        "needs_setup": context.auth_service.needs_setup(),
        "user": user.to_public_dict() if user is not None else None,
        **({"invite_code": context.auth_service.get_invite_code()} if user and user.role == "admin" else {}),
    }


@router.post("/setup")
def setup_admin(request: Request, response: Response, payload: SetupAdminRequest):
    context = get_app_context(request)
    if not context.config.auth_enabled:
        raise HTTPException(status_code=400, detail="当前未开启多用户认证模式")
    try:
        user = context.auth_service.setup_admin(
            username=payload.username,
            password=payload.password,
            display_name=payload.display_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    _claim_legacy_data(context, user.user_id)
    token = context.auth_service.create_token(user.user_id)
    _set_session_cookie(response, token)
    return {
        "ok": True,
        "user": user.to_public_dict(),
        "invite_code": context.auth_service.get_invite_code(),
    }


@router.post("/login")
def login(request: Request, response: Response, payload: LoginRequest):
    context = get_app_context(request)
    if not context.config.auth_enabled:
        raise HTTPException(status_code=400, detail="当前未开启多用户认证模式")
    login_key = _login_key(request, payload.username)
    _ensure_login_allowed(login_key)
    try:
        user = context.auth_service.authenticate(payload.username, payload.password)
    except AuthError as exc:
        if exc.status_code == 401:
            _record_login_failure(login_key)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    _clear_login_failures(login_key)
    token = context.auth_service.create_token(user.user_id)
    _set_session_cookie(response, token)
    return {
        "ok": True,
        "user": user.to_public_dict(),
        **({"invite_code": context.auth_service.get_invite_code()} if user.role == "admin" else {}),
    }


@router.post("/register")
def register_member(request: Request, response: Response, payload: RegisterMemberRequest):
    context = get_app_context(request)
    if not context.config.auth_enabled:
        raise HTTPException(status_code=400, detail="当前未开启多用户认证模式")
    try:
        user = context.auth_service.register_member(
            username=payload.username,
            password=payload.password,
            invite_code=payload.invite_code,
            display_name=payload.display_name,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    token = context.auth_service.create_token(user.user_id)
    _set_session_cookie(response, token)
    return {"ok": True, "user": user.to_public_dict()}


@router.post("/logout")
def logout(request: Request, response: Response):
    context = get_app_context(request)
    if context.config.auth_enabled:
        token = extract_token(request)
        if token:
            context.auth_service.revoke_token(token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@router.post("/change-password")
def change_password(
    request: Request,
    response: Response,
    payload: ChangePasswordRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    if not context.config.auth_enabled:
        raise HTTPException(status_code=400, detail="当前未开启多用户认证模式")
    try:
        context.auth_service.change_password(
            user.user_id,
            payload.old_password,
            payload.new_password,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    # 旧会话已全部撤销；为当前浏览器换发新 token，保持本次登录态，其余设备需重新登录。
    token = context.auth_service.create_token(user.user_id)
    _set_session_cookie(response, token)
    return {"ok": True}


@router.get("/users")
def list_users(request: Request, _admin: AuthUser = Depends(require_admin)):
    context = get_app_context(request)
    return {
        "users": context.auth_service.list_users(),
        "invite_code": context.auth_service.get_invite_code(),
    }


@router.post("/users")
def admin_create_user(
    request: Request,
    payload: AdminCreateUserRequest,
    _admin: AuthUser = Depends(require_admin),
):
    context = get_app_context(request)
    try:
        created = context.auth_service.create_user(
            username=payload.username,
            password=payload.password,
            display_name=payload.display_name,
            role=payload.role,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {"ok": True, "user": created.to_public_dict()}


@router.patch("/users/{user_id}")
def admin_update_user(
    request: Request,
    user_id: str,
    payload: AdminUpdateUserRequest,
    admin: AuthUser = Depends(require_admin),
):
    context = get_app_context(request)
    try:
        updated = context.auth_service.update_user(
            user_id,
            display_name=payload.display_name,
            role=payload.role,
            is_active=payload.is_active,
            password=payload.password,
            acting_user_id=admin.user_id,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {"ok": True, "user": updated.to_public_dict()}


@router.delete("/users/{user_id}")
def admin_delete_user(
    request: Request,
    user_id: str,
    admin: AuthUser = Depends(require_admin),
):
    context = get_app_context(request)
    try:
        context.auth_service.delete_user(user_id, acting_user_id=admin.user_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    _cleanup_user_data(context, user_id)
    return {"ok": True}


@router.patch("/settings")
def update_auth_settings(
    request: Request,
    payload: AuthSettingsRequest,
    _admin: AuthUser = Depends(require_admin),
):
    context = get_app_context(request)
    try:
        code = context.auth_service.set_invite_code(payload.invite_code)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return {"ok": True, "invite_code": code}
