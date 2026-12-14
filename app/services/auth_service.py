"""课题组多用户认证与权限管理服务（SQLite + PBKDF2-HMAC-SHA256 + Cookie 会话令牌）。"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.db_utils import open_sqlite


def now_ms() -> int:
    return int(time.time() * 1000)

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{2,32}$")
_PBKDF2_ITERATIONS = 120_000
_TOKEN_TTL_MS = 14 * 24 * 60 * 60 * 1000
_VALID_ROLES = {"admin", "member"}


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    username: str
    display_name: str
    role: str
    is_active: bool = True

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "username": self.username,
            "display_name": self.display_name,
            "role": self.role,
            "is_active": self.is_active,
        }


class AuthError(ValueError):
    def __init__(self, detail: str, status_code: int = 400):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _hash_password(password: str, salt: str | None = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_hex.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt_hex}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iter_str, salt_hex, expected_hex = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        actual_hex = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt_hex.encode("utf-8"),
            iterations,
        ).hex()
        return hmac.compare_digest(actual_hex, expected_hex)
    except Exception:
        return False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class AuthService:
    """管理课题组账号、邀请码与登录令牌。"""

    def __init__(self, db_path: str | Path, default_invite_code: str = "LAB-CHATSR"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._default_invite_code = (default_invite_code or "LAB-CHATSR").strip() or "LAB-CHATSR"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return open_sqlite(self.db_path)

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                        display_name TEXT NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'member',
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS auth_tokens (
                        token_hash TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        created_at INTEGER NOT NULL,
                        expires_at INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_auth_tokens_user ON auth_tokens(user_id)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS auth_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR IGNORE INTO auth_meta (key, value) VALUES ('invite_code', ?)",
                    (self._default_invite_code,),
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _validate_username(username: str) -> str:
        clean = str(username or "").strip()
        if not _USERNAME_RE.match(clean):
            raise AuthError("用户名需为 2-32 位字母、数字、下划线、点或短横线")
        return clean

    @staticmethod
    def _validate_password(password: str) -> str:
        raw = str(password or "")
        if len(raw) < 6 or len(raw) > 128:
            raise AuthError("密码长度需在 6 到 128 个字符之间")
        return raw

    @staticmethod
    def _validate_display_name(display_name: str, fallback: str) -> str:
        clean = str(display_name or "").strip() or fallback
        if len(clean) > 40:
            raise AuthError("姓名/昵称长度不能超过 40 个字符")
        return clean

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> AuthUser:
        return AuthUser(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            display_name=str(row["display_name"]),
            role=str(row["role"]),
            is_active=bool(row["is_active"]),
        )

    def needs_setup(self) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
                return int(row["cnt"] if row else 0) == 0
            finally:
                conn.close()

    def get_invite_code(self) -> str:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT value FROM auth_meta WHERE key = 'invite_code'"
                ).fetchone()
                return str(row["value"]) if row else self._default_invite_code
            finally:
                conn.close()

    def set_invite_code(self, invite_code: str) -> str:
        clean = str(invite_code or "").strip()
        if len(clean) < 4 or len(clean) > 32:
            raise AuthError("邀请码长度需在 4 到 32 个字符之间")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO auth_meta (key, value) VALUES ('invite_code', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (clean,),
                )
                conn.commit()
            finally:
                conn.close()
        return clean

    def setup_admin(self, username: str, password: str, display_name: str = "") -> AuthUser:
        clean_user = self._validate_username(username)
        clean_pwd = self._validate_password(password)
        clean_name = self._validate_display_name(display_name, clean_user)
        now = now_ms()
        user_id = uuid.uuid4().hex[:16]
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
                if int(row["cnt"] if row else 0) > 0:
                    raise AuthError("管理员已初始化，请直接登录", status_code=409)
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, display_name, password_hash, role,
                        is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'admin', 1, ?, ?)
                    """,
                    (user_id, clean_user, clean_name, _hash_password(clean_pwd), now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return AuthUser(
            user_id=user_id,
            username=clean_user,
            display_name=clean_name,
            role="admin",
            is_active=True,
        )

    def register_member(
        self,
        username: str,
        password: str,
        invite_code: str,
        display_name: str = "",
    ) -> AuthUser:
        if self.needs_setup():
            raise AuthError("请先由管理员完成课题组初始化", status_code=400)
        expected_code = self.get_invite_code()
        if not hmac.compare_digest(str(invite_code or "").strip(), expected_code):
            raise AuthError("邀请码不正确", status_code=403)
        return self.create_user(
            username=username,
            password=password,
            display_name=display_name,
            role="member",
        )

    def create_user(
        self,
        *,
        username: str,
        password: str,
        display_name: str = "",
        role: str = "member",
    ) -> AuthUser:
        clean_user = self._validate_username(username)
        clean_pwd = self._validate_password(password)
        clean_name = self._validate_display_name(display_name, clean_user)
        clean_role = str(role or "member").strip().lower()
        if clean_role not in _VALID_ROLES:
            raise AuthError("角色仅支持 admin 或 member")
        now = now_ms()
        user_id = uuid.uuid4().hex[:16]
        with self._lock:
            conn = self._connect()
            try:
                existing = conn.execute(
                    "SELECT 1 FROM users WHERE username = ?",
                    (clean_user,),
                ).fetchone()
                if existing is not None:
                    raise AuthError("该用户名已存在", status_code=409)
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, display_name, password_hash, role,
                        is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (user_id, clean_user, clean_name, _hash_password(clean_pwd), clean_role, now, now),
                )
                conn.commit()
            finally:
                conn.close()
        return AuthUser(
            user_id=user_id,
            username=clean_user,
            display_name=clean_name,
            role=clean_role,
            is_active=True,
        )

    def authenticate(self, username: str, password: str) -> AuthUser:
        clean_user = str(username or "").strip()
        raw_pwd = str(password or "")
        if not clean_user or not raw_pwd:
            raise AuthError("请输入用户名和密码", status_code=400)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM users WHERE username = ?",
                    (clean_user,),
                ).fetchone()
            finally:
                conn.close()
        if row is None or not _verify_password(raw_pwd, str(row["password_hash"])):
            raise AuthError("用户名或密码错误", status_code=401)
        if not bool(row["is_active"]):
            raise AuthError("该账号已被禁用，请联系课题组管理员", status_code=403)
        return self._row_to_user(row)

    def create_token(self, user_id: str) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        now = now_ms()
        expires_at = now + _TOKEN_TTL_MS
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM auth_tokens WHERE expires_at < ?", (now,))
                conn.execute(
                    "INSERT INTO auth_tokens (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                    (token_hash, user_id, now, expires_at),
                )
                conn.commit()
            finally:
                conn.close()
        return raw_token

    def resolve_token(self, raw_token: str) -> AuthUser | None:
        if not raw_token:
            return None
        token_hash = _hash_token(raw_token)
        now = now_ms()
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT u.*
                    FROM auth_tokens t
                    JOIN users u ON u.user_id = t.user_id
                    WHERE t.token_hash = ? AND t.expires_at >= ?
                    """,
                    (token_hash, now),
                ).fetchone()
            finally:
                conn.close()
        if row is None or not bool(row["is_active"]):
            return None
        return self._row_to_user(row)

    def revoke_token(self, raw_token: str) -> None:
        if not raw_token:
            return
        token_hash = _hash_token(raw_token)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM auth_tokens WHERE token_hash = ?", (token_hash,))
                conn.commit()
            finally:
                conn.close()

    def revoke_user_tokens(self, user_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM auth_tokens WHERE user_id = ?", (user_id,))
                conn.commit()
            finally:
                conn.close()

    def change_password(self, user_id: str, old_password: str, new_password: str) -> None:
        clean_new = self._validate_password(new_password)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT password_hash FROM users WHERE user_id = ?",
                    (user_id,),
                ).fetchone()
                if row is None or not _verify_password(str(old_password or ""), str(row["password_hash"])):
                    raise AuthError("原密码不正确", status_code=401)
                conn.execute(
                    "UPDATE users SET password_hash = ?, updated_at = ? WHERE user_id = ?",
                    (_hash_password(clean_new), now_ms(), user_id),
                )
                conn.commit()
            finally:
                conn.close()
        # 密码更换后撤销该用户既有会话：旧设备 / 旧标签页的 token 需重新登录换取。
        self.revoke_user_tokens(user_id)

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT user_id, username, display_name, role, is_active, created_at, updated_at "
                    "FROM users ORDER BY CASE WHEN role = 'admin' THEN 0 ELSE 1 END, created_at ASC"
                ).fetchall()
            finally:
                conn.close()
        return [
            {
                "user_id": str(r["user_id"]),
                "username": str(r["username"]),
                "display_name": str(r["display_name"]),
                "role": str(r["role"]),
                "is_active": bool(r["is_active"]),
                "created_at": int(r["created_at"]),
                "updated_at": int(r["updated_at"]),
            }
            for r in rows
        ]

    def update_user(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        role: str | None = None,
        is_active: bool | None = None,
        password: str | None = None,
        acting_user_id: str | None = None,
    ) -> AuthUser:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
                if row is None:
                    raise AuthError("用户不存在", status_code=404)
                current = self._row_to_user(row)
                new_name = (
                    self._validate_display_name(display_name, current.username)
                    if display_name is not None
                    else current.display_name
                )
                new_role = current.role
                if role is not None:
                    candidate_role = str(role).strip().lower()
                    if candidate_role not in _VALID_ROLES:
                        raise AuthError("角色仅支持 admin 或 member")
                    if acting_user_id and user_id == acting_user_id and candidate_role != "admin":
                        raise AuthError("不能取消当前登录管理员自己的管理员权限")
                    new_role = candidate_role
                new_active = current.is_active if is_active is None else bool(is_active)
                if acting_user_id and user_id == acting_user_id and not new_active:
                    raise AuthError("不能禁用当前登录的管理员账号")
                if current.role == "admin" and (new_role != "admin" or not new_active):
                    other_admins = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = 1 AND user_id != ?",
                        (user_id,),
                    ).fetchone()
                    if int(other_admins["cnt"] if other_admins else 0) == 0:
                        raise AuthError("至少需要保留一个启用的管理员账号")

                sets = ["display_name = ?", "role = ?", "is_active = ?", "updated_at = ?"]
                params: list[Any] = [new_name, new_role, 1 if new_active else 0, now_ms()]
                if password is not None and str(password).strip():
                    sets.append("password_hash = ?")
                    params.append(_hash_password(self._validate_password(password)))
                params.append(user_id)
                conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE user_id = ?", params)
                if not new_active:
                    conn.execute("DELETE FROM auth_tokens WHERE user_id = ?", (user_id,))
                conn.commit()
            finally:
                conn.close()
        return AuthUser(
            user_id=user_id,
            username=current.username,
            display_name=new_name,
            role=new_role,
            is_active=new_active,
        )

    def delete_user(self, user_id: str, *, acting_user_id: str | None = None) -> None:
        if acting_user_id and user_id == acting_user_id:
            raise AuthError("不能删除当前登录的账号")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT role FROM users WHERE user_id = ?", (user_id,)).fetchone()
                if row is None:
                    raise AuthError("用户不存在", status_code=404)
                if str(row["role"]) == "admin":
                    other_admins = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = 1 AND user_id != ?",
                        (user_id,),
                    ).fetchone()
                    if int(other_admins["cnt"] if other_admins else 0) == 0:
                        raise AuthError("至少需要保留一个启用的管理员账号")
                conn.execute("DELETE FROM auth_tokens WHERE user_id = ?", (user_id,))
                conn.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
                conn.commit()
            finally:
                conn.close()
