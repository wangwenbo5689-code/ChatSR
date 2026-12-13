"""FastAPI 认证与角色权限依赖项。"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from app.services.auth_service import AuthUser

SESSION_COOKIE_NAME = "chatsr_session"
LOCAL_ADMIN_USER = AuthUser(
    user_id="",
    username="local",
    display_name="本地用户",
    role="admin",
    is_active=True,
)


def extract_token(request: Request) -> str:
    cookie_token = (request.cookies.get(SESSION_COOKIE_NAME) or "").strip()
    if cookie_token:
        return cookie_token
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return ""


def resolve_optional_user(request: Request) -> AuthUser | None:
    state = getattr(request.app, "state", None)
    context = getattr(state, "context", None)
    if context is None or not getattr(getattr(context, "config", None), "auth_enabled", False):
        return LOCAL_ADMIN_USER
    token = extract_token(request)
    if not token:
        return None
    return context.auth_service.resolve_token(token)


def get_current_user(request: Request) -> AuthUser:
    state = getattr(request.app, "state", None)
    context = getattr(state, "context", None)
    if context is None or not getattr(getattr(context, "config", None), "auth_enabled", False):
        return LOCAL_ADMIN_USER
    token = extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="请先登录")
    user = context.auth_service.resolve_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="登录已过期，请重新登录")
    return user


def require_admin(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="仅课题组管理员可执行此操作")
    return user
