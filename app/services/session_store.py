import os
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, MutableMapping

from loguru import logger

from app.core.db_utils import open_sqlite
from app.core.session_memory import normalize_session_memory


def now_ms() -> int:
    return int(time.time() * 1000)


def now() -> int:
    return int(time.time())


TITLE_LIMIT = 40


def derive_session_title(message: str, limit: int = TITLE_LIMIT) -> str:
    """由首条提问生成会话标题：压缩空白、按长度截断，且不切断英文单词。"""
    text = " ".join(str(message or "").split())
    if not text:
        return "新对话"
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nxt = text[limit : limit + 1]
    if cut[-1:].isascii() and cut[-1:].isalnum() and nxt.isascii() and nxt.isalnum():
        space = cut.rfind(" ")
        if space > 0:
            cut = cut[:space]
    return cut.rstrip(" ，。,.、;；:：?？!！") + "…"


class SessionStore:
    def __init__(self, path: str, expiry_days: int = 30):
        self.path = path
        self.expiry_days = expiry_days
        self._db_lock = threading.Lock()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return open_sqlite(self.path, foreign_keys=True)

    def _init_db(self):
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL DEFAULT '新对话',
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL,
                        history TEXT NOT NULL DEFAULT '[]',
                        summary TEXT NOT NULL DEFAULT '',
                        meta TEXT NOT NULL DEFAULT '{}',
                        archived INTEGER NOT NULL DEFAULT 0
                    )
                """)
                columns = {
                    row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
                }
                if "meta" not in columns:
                    conn.execute("ALTER TABLE sessions ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
                if "user_id" not in columns:
                    conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT NOT NULL DEFAULT ''")
                if "archived" not in columns:
                    conn.execute(
                        "ALTER TABLE sessions ADD COLUMN archived INTEGER NOT NULL DEFAULT 0"
                    )
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_sessions_updated
                    ON sessions(updated_at DESC)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_sessions_user_updated
                    ON sessions(user_id, updated_at DESC)
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_sessions_user_archived_updated
                    ON sessions(user_id, archived, updated_at DESC)
                """)
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _to_seconds(timestamp: int, current_time_sec: int) -> int:
        return timestamp // 1000 if timestamp > current_time_sec * 1000 else timestamp

    @staticmethod
    def _history_to_messages(history, turn_meta=None) -> list[dict]:
        messages = []
        turns = turn_meta if isinstance(turn_meta, list) else []
        for index, (question, answer) in enumerate(SessionStore._normalize_history(history)):
            messages.append({"role": "user", "content": question or ""})
            assistant = {"role": "assistant", "content": answer or ""}
            meta = turns[index] if index < len(turns) else None
            if isinstance(meta, dict):
                if isinstance(meta.get("sources"), list) and meta["sources"]:
                    assistant["sources"] = meta["sources"]
                if isinstance(meta.get("images"), list) and meta["images"]:
                    assistant["images"] = meta["images"]
                if isinstance(meta.get("comparison"), dict) and meta["comparison"]:
                    assistant["comparison"] = meta["comparison"]
                if isinstance(meta.get("trajectory"), list) and meta["trajectory"]:
                    assistant["trajectory"] = meta["trajectory"]
                if isinstance(meta.get("mode_id"), str) and meta["mode_id"]:
                    assistant["mode_id"] = meta["mode_id"]
                if isinstance(meta.get("skill_id"), str) and meta["skill_id"]:
                    assistant["skill_id"] = meta["skill_id"]
            messages.append(assistant)
        return messages

    @staticmethod
    def _normalize_history(history) -> list[list[str]]:
        if not isinstance(history, list):
            return []
        normalized_history = []
        for pair in history:
            if isinstance(pair, list) and len(pair) == 2:
                normalized_history.append(
                    [
                        "" if pair[0] is None else str(pair[0]),
                        "" if pair[1] is None else str(pair[1]),
                    ]
                )
        return normalized_history

    @staticmethod
    def _migrate_title(title: str, history: list) -> str:
        """旧版本按 message[:24] 生成标题，读取时按新规则改写一次。"""
        if title == "新对话" or len(title) != 24 or not history:
            return title
        first = ""
        if isinstance(history[0], (list, tuple)) and history[0]:
            first = str(history[0][0] or "")
        if len(first) <= 24:
            return title
        if " ".join(first.split()).startswith(title):
            return derive_session_title(first)
        return title

    def is_session_expired(self, session_data: dict) -> bool:
        created_at = session_data.get("created_at", 0)
        if created_at == 0:
            return False
        current_time_sec = now()
        created_at_sec = self._to_seconds(created_at, current_time_sec)
        expiry_seconds = self.expiry_days * 24 * 60 * 60
        return current_time_sec - created_at_sec > expiry_seconds

    def _row_to_session(self, row: sqlite3.Row) -> dict | None:
        try:
            history = self._normalize_history(json_loads_safe(row["history"]))
        except Exception:
            history = []
        raw_meta = json_loads_safe(row["meta"])
        parsed_meta = raw_meta if isinstance(raw_meta, dict) else {}
        session_data = {
            "user_id": str(row["user_id"] or "") if "user_id" in row.keys() else "",
            "title": self._migrate_title(row["title"] or "新对话", history),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "history": history,
            "summary": row["summary"] or "",
            "meta": parsed_meta,
            "archived": bool(row["archived"]) if "archived" in row.keys() else False,
        }
        if self.is_session_expired(session_data):
            return None
        return session_data

    def get_session_row(self, session_id: str) -> dict | None:
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    row = conn.execute(
                        "SELECT * FROM sessions WHERE id = ?",
                        (session_id,),
                    ).fetchone()
                finally:
                    conn.close()
        except Exception as exc:
            logger.warning(f"failed to load session {session_id}: {exc}")
            return None
        if row is None:
            return None
        return self._row_to_session(row)

    def list_session_ids(self) -> list[str]:
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT id FROM sessions ORDER BY updated_at DESC"
                    ).fetchall()
                finally:
                    conn.close()
            return [str(row["id"]) for row in rows]
        except Exception as exc:
            logger.warning(f"failed to list session ids: {exc}")
            return []

    @staticmethod
    def _normalize_archived_filter(archived: str | None) -> str:
        val = str(archived or "false").strip().lower()
        return val if val in {"false", "true", "all"} else "false"

    def list_session_summaries(
        self,
        user_id: str | None = None,
        archived: str = "false",
    ) -> list[dict]:
        """直接从 SQLite 按归属读取会话概要。

        不遍历内存缓存，避免全表取 id 后逐条回读的 N+1 查询，也不会把其他用户
        的会话灌入共享 LRU。
        """
        archived_filter = self._normalize_archived_filter(archived)
        clauses: list[str] = []
        params: list[object] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if archived_filter == "false":
            clauses.append("archived = 0")
        elif archived_filter == "true":
            clauses.append("archived = 1")
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        sql = (
            "SELECT id, title, created_at, updated_at, history, summary, meta, user_id, archived "
            f"FROM sessions {where_sql}ORDER BY updated_at DESC"
        )
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        items: list[dict] = []
        for row in rows:
            data = self._row_to_session(row)
            if data is None:
                continue
            items.append(
                {
                    "id": str(row["id"]),
                    "title": data.get("title", "新对话"),
                    "updated_at": data.get("updated_at", 0),
                    "message_count": len(data.get("history", [])) * 2,
                    "archived": bool(data.get("archived", False)),
                }
            )
        return items

    def count_archived_sessions(self, user_id: str | None = None) -> int:
        """统计当前用户未过期的已归档会话数量。"""
        with self._db_lock:
            conn = self._connect()
            try:
                if user_id:
                    rows = conn.execute(
                        "SELECT created_at FROM sessions WHERE archived = 1 AND user_id = ?",
                        (user_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT created_at FROM sessions WHERE archived = 1"
                    ).fetchall()
            finally:
                conn.close()
        return sum(
            1 for row in rows if not self.is_session_expired({"created_at": row["created_at"]})
        )

    def get_session(self, session_id: str) -> dict | None:
        row = self.get_session_row(session_id)
        if row is None:
            return None
        payload = self.get_session_payload({session_id: row}, session_id)
        payload["created_at"] = row.get("created_at")
        payload["updated_at"] = row.get("updated_at")
        return payload

    def create_cache(self, max_entries: int = 128) -> "SessionCache":
        return SessionCache(self, max_entries=max_entries)

    def load(self) -> dict[str, dict]:
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT id, user_id, title, created_at, updated_at, history, summary, meta, archived FROM sessions"
                    ).fetchall()
                finally:
                    conn.close()
        except Exception as exc:
            logger.warning(f"failed to load sessions from SQLite: {exc}")
            return {}

        sessions = {}
        for row in rows:
            session_data = self._row_to_session(row)
            if session_data is None:
                continue
            sessions[row["id"]] = session_data

        return sessions

    @staticmethod
    def _session_row(session_id: str, data: dict) -> tuple:
        return (
            session_id,
            str(data.get("user_id") or ""),
            data.get("title", "新对话"),
            data.get("created_at", now_ms()),
            data.get("updated_at", now_ms()),
            json_dumps_safe(data.get("history", [])),
            data.get("summary", ""),
            json_dumps_safe(data.get("meta", {})),
            1 if data.get("archived") else 0,
        )

    def save_session(self, session_id: str, session_data: dict) -> None:
        """只写入单个会话，避免每轮问答全表 DELETE + 重插。"""
        if self.is_session_expired(session_data):
            return
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    conn.execute(
                        "INSERT INTO sessions (id, user_id, title, created_at, updated_at, history, summary, meta, archived) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET "
                        "user_id=excluded.user_id, title=excluded.title, updated_at=excluded.updated_at, "
                        "history=excluded.history, summary=excluded.summary, meta=excluded.meta, "
                        "archived=excluded.archived",
                        self._session_row(session_id, session_data),
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            logger.error(f"failed to save session {session_id}: {exc}")

    def save(self, sessions: dict[str, dict]) -> None:
        valid_sessions = {
            sid: data for sid, data in sessions.items() if not self.is_session_expired(data)
        }
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    conn.execute("DELETE FROM sessions")
                    rows = [
                        self._session_row(sid, data) for sid, data in valid_sessions.items()
                    ]
                    conn.executemany(
                        "INSERT INTO sessions (id, user_id, title, created_at, updated_at, history, summary, meta, archived) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            logger.error(f"failed to save sessions: {exc}")

    def ensure_session(self, sessions: dict[str, dict], session_id: str, user_id: str = "") -> dict:
        current_ms = now_ms()
        if session_id not in sessions:
            sessions[session_id] = {
                "user_id": str(user_id or ""),
                "title": "新对话",
                "updated_at": current_ms,
                "created_at": current_ms,
                "history": [],
                "summary": "",
                "meta": {},
                "archived": False,
            }
        else:
            sessions[session_id]["updated_at"] = current_ms
            sessions[session_id].setdefault("user_id", str(user_id or ""))
            sessions[session_id].setdefault("created_at", current_ms)
            sessions[session_id].setdefault("summary", "")
            sessions[session_id].setdefault("meta", {})
            sessions[session_id].setdefault("archived", False)
        return sessions[session_id]

    @staticmethod
    def validate_session_id(session_id: str) -> bool:
        try:
            uuid.UUID(session_id)
            return True
        except ValueError:
            return False

    @staticmethod
    def is_owned_by(session_data: dict | None, user_id: str) -> bool:
        if not user_id:
            return True
        if not isinstance(session_data, dict):
            return False
        return str(session_data.get("user_id") or "") == user_id

    def list_sessions(
        self,
        sessions: dict[str, dict],
        user_id: str | None = None,
        archived: str = "false",
    ) -> list[dict]:
        archived_filter = self._normalize_archived_filter(archived)
        items = []
        for sid, info in sessions.items():
            if user_id and str(info.get("user_id") or "") != user_id:
                continue
            is_archived = bool(info.get("archived", False))
            if archived_filter == "false" and is_archived:
                continue
            if archived_filter == "true" and not is_archived:
                continue
            items.append(
                {
                    "id": sid,
                    "title": info.get("title", "新对话"),
                    "updated_at": info.get("updated_at", 0),
                    "message_count": len(info.get("history", [])) * 2,
                    "archived": is_archived,
                }
            )
        items.sort(key=lambda item: item["updated_at"], reverse=True)
        return items

    def set_session_archived(
        self, sessions: dict[str, dict], session_id: str, archived: bool
    ) -> bool:
        if session_id not in sessions:
            return False
        sessions[session_id]["archived"] = bool(archived)
        self.save_session(session_id, sessions[session_id])
        return True

    def set_sessions_archived(
        self, sessions: dict[str, dict], session_ids: list[str], archived: bool
    ) -> list[str]:
        updated: list[str] = []
        for session_id in session_ids:
            if self.set_session_archived(sessions, session_id, archived):
                updated.append(session_id)
        return updated

    def get_session_payload(self, sessions: dict[str, dict], session_id: str) -> dict:
        if session_id not in sessions:
            raise KeyError(session_id)
        session = sessions[session_id]
        if not isinstance(session, dict):
            session = {
                "title": "新对话",
                "summary": "",
                "history": self._normalize_history(session),
            }
            sessions[session_id] = session
        return {
            "id": session_id,
            "title": session.get("title", "新对话"),
            "summary": session.get("summary", ""),
            "archived": bool(session.get("archived", False)),
            "messages": self._history_to_messages(
                session.get("history", []),
                (session.get("meta") or {}).get("turns"),
            ),
            "memory": normalize_session_memory((session.get("meta") or {}).get("memory")),
        }

    def create_session(self, sessions: dict[str, dict], session_id: str, user_id: str = "") -> dict:
        session = self.ensure_session(sessions, session_id, user_id=user_id)
        self.save_session(session_id, session)
        return session

    def rename_session(self, sessions: dict[str, dict], session_id: str, title: str) -> None:
        if session_id not in sessions:
            raise KeyError(session_id)
        sessions[session_id]["title"] = title[:100]
        sessions[session_id]["updated_at"] = now_ms()
        self.save_session(session_id, sessions[session_id])

    def delete_session_rows(self, session_ids: list[str]) -> None:
        """按 ID 定向删除 SQLite 记录，避免删除单个会话时重写整表。"""
        ids = [str(sid) for sid in session_ids if sid]
        if not ids:
            return
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    placeholders = ",".join("?" for _ in ids)
                    conn.execute(f"DELETE FROM sessions WHERE id IN ({placeholders})", ids)
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            logger.error(f"failed to delete sessions {ids}: {exc}")

    def clear_session_rows(self, user_id: str | None = None) -> None:
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    if user_id:
                        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
                    else:
                        conn.execute("DELETE FROM sessions")
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            logger.error(f"failed to clear sessions: {exc}")

    def delete_session(self, sessions: dict[str, dict], session_id: str) -> bool:
        removed = sessions.pop(session_id, None)
        if removed is not None:
            self.delete_session_rows([session_id])
            return True
        return False

    def delete_sessions(self, sessions: dict[str, dict], session_ids: list[str]) -> list[str]:
        deleted = [
            session_id for session_id in session_ids if sessions.pop(session_id, None) is not None
        ]
        if deleted:
            self.delete_session_rows(deleted)
        return deleted

    def clear_sessions(self, sessions: dict[str, dict], user_id: str | None = None) -> None:
        if user_id:
            target_ids = [
                sid for sid, info in list(sessions.items()) if str(info.get("user_id") or "") == user_id
            ]
            for sid in target_ids:
                sessions.pop(sid, None)
            self.clear_session_rows(user_id=user_id)
            return
        sessions.clear()
        self.clear_session_rows()

    def delete_user_sessions(self, user_id: str) -> int:
        """删除某用户的全部会话行（账号删除时级联清理）。"""
        owner = str(user_id or "").strip()
        if not owner:
            return 0
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    cur = conn.execute("DELETE FROM sessions WHERE user_id = ?", (owner,))
                    conn.commit()
                    return int(cur.rowcount or 0)
                finally:
                    conn.close()
        except Exception as exc:
            logger.warning(f"failed to delete sessions for user {owner}: {exc}")
            return 0

    def claim_unowned_sessions(self, sessions: dict[str, dict], user_id: str) -> int:
        """首次初始化课题组管理员时，将此前单机模式下的历史会话归属给首位管理员。"""
        if not user_id:
            return 0
        updated = 0
        try:
            with self._db_lock:
                conn = self._connect()
                try:
                    cur = conn.execute(
                        "UPDATE sessions SET user_id = ? WHERE user_id = '' OR user_id IS NULL",
                        (user_id,),
                    )
                    updated = int(cur.rowcount or 0)
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:
            logger.warning(f"failed to claim unowned sessions: {exc}")
        for sid in list(sessions.keys()):
            info = sessions.get(sid)
            if isinstance(info, dict) and not str(info.get("user_id") or ""):
                info["user_id"] = user_id
        return updated

    def store_chat_turn(
        self,
        sessions: dict[str, dict],
        session_id: str,
        message: str,
        answer: str,
        sources=None,
        images=None,
        memory=None,
        comparison=None,
        trajectory=None,
        mode_id: str | None = None,
        skill_id: str | None = None,
    ) -> list[list[str]]:
        session = self.ensure_session(sessions, session_id)
        final_history = session.get("history", []) + [[message, answer]]
        session["history"] = final_history
        # 每个回合的引用原文/图片/对比矩阵随会话落盘，重新打开会话时仍可展开交互
        meta = session.get("meta")
        if not isinstance(meta, dict):
            meta = {}
            session["meta"] = meta
        turns = meta.setdefault("turns", [])
        if not isinstance(turns, list):
            turns = []
            meta["turns"] = turns
        while len(turns) < len(final_history) - 1:
            turns.append({})
        turn_entry: dict = {
            "sources": sources if isinstance(sources, list) else [],
            "images": images if isinstance(images, list) else [],
        }
        if isinstance(comparison, dict) and comparison:
            turn_entry["comparison"] = comparison
        if isinstance(trajectory, list) and trajectory:
            turn_entry["trajectory"] = trajectory
        if isinstance(mode_id, str) and mode_id.strip():
            turn_entry["mode_id"] = mode_id.strip()
        if isinstance(skill_id, str) and skill_id.strip():
            turn_entry["skill_id"] = skill_id.strip()
        turns.append(turn_entry)
        if isinstance(memory, dict):
            meta["memory"] = normalize_session_memory(memory)
        if session["title"] == "新对话":
            session["title"] = derive_session_title(message)
        session["archived"] = False
        session["updated_at"] = now_ms()
        self.save_session(session_id, session)
        return final_history

    def store_session_memory(self, sessions: dict[str, dict], session_id: str, memory) -> dict:
        session = self.ensure_session(sessions, session_id)
        meta = session.get("meta")
        if not isinstance(meta, dict):
            meta = {}
            session["meta"] = meta
        normalized = normalize_session_memory(memory)
        meta["memory"] = normalized
        session["updated_at"] = now_ms()
        self.save_session(session_id, session)
        return normalized

    @staticmethod
    def _question_key(value) -> str:
        return " ".join(str(value or "").split()).rstrip("…")[:80]

    @classmethod
    def _question_matches(cls, value, deleted_key: str) -> bool:
        key = cls._question_key(value)
        return bool(
            key and deleted_key and (key.startswith(deleted_key) or deleted_key.startswith(key))
        )

    def delete_turn(
        self,
        sessions: dict[str, dict],
        session_id: str,
        turn_index: int,
    ) -> dict | None:
        """删除一整轮问答，并清理该轮在会话记忆中的对应条目。"""
        if session_id not in sessions:
            raise KeyError(session_id)
        session = sessions[session_id]
        history = self._normalize_history(session.get("history"))
        if turn_index < 0 or turn_index >= len(history):
            return None

        deleted_question = history[turn_index][0]
        deleted_key = self._question_key(deleted_question)
        history.pop(turn_index)
        session["history"] = history

        meta = session.get("meta")
        if not isinstance(meta, dict):
            meta = {}
            session["meta"] = meta
        turns = meta.get("turns")
        if isinstance(turns, list) and turn_index < len(turns):
            turns.pop(turn_index)
            meta["turns"] = turns

        memory = normalize_session_memory(meta.get("memory"))
        if deleted_key:
            memory["answered_points"] = [
                item
                for item in memory["answered_points"]
                if not self._question_matches(item.get("question"), deleted_key)
            ]
            memory["open_questions"] = [
                item
                for item in memory["open_questions"]
                if not self._question_matches(item.get("question"), deleted_key)
            ]
            if self._question_matches(memory["topic"], deleted_key):
                next_question = history[0][0] if history else ""
                memory["topic"] = " ".join(str(next_question).split())[:120]
        memory["updated_at"] = now_ms()
        meta["memory"] = memory

        session["updated_at"] = now_ms()
        self.save_session(session_id, session)
        return self.get_session_payload(sessions, session_id)

    def apply_compression_result(
        self,
        sessions: dict[str, dict],
        session_id: str,
        history_to_compress,
        updated_history,
        updated_summary: str,
    ) -> bool:
        if session_id not in sessions:
            return False
        current_session_history = sessions[session_id].get("history", [])
        if current_session_history != history_to_compress:
            return False
        sessions[session_id]["history"] = updated_history
        sessions[session_id]["summary"] = updated_summary
        # 历史被压缩后，按原问答对重新对齐每个回合的引用元数据，避免错挂到别的回答
        meta = sessions[session_id].get("meta")
        if isinstance(meta, dict):
            old_turns = meta.get("turns")
            if isinstance(old_turns, list):
                used = set()
                aligned = []
                for pair in updated_history or []:
                    match_index = None
                    for idx, old_pair in enumerate(current_session_history):
                        if idx in used or old_pair != pair:
                            continue
                        match_index = idx
                        break
                    if match_index is None:
                        aligned.append({})
                    else:
                        used.add(match_index)
                        aligned.append(
                            old_turns[match_index] if match_index < len(old_turns) else {}
                        )
                meta["turns"] = aligned
        sessions[session_id]["updated_at"] = now_ms()
        self.save_session(session_id, sessions[session_id])
        return True


def json_dumps_safe(obj) -> str:
    try:
        import json

        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return "[]"


def json_loads_safe(text) -> object:
    try:
        import json

        return json.loads(text)
    except Exception:
        return []


class SessionLockRegistry:
    """按会话 ID 分桶的可重入锁注册表，串行化同一会话的并发读写。"""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, threading.RLock] = {}

    def lock_for(self, session_id: str) -> threading.RLock:
        with self._guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[session_id] = lock
            return lock


class SessionCache(MutableMapping[str, dict]):
    """以 SQLite SessionStore 为唯一事实来源的有界 LRU 会话缓存。"""

    def __init__(self, store: SessionStore, max_entries: int = 128):
        self._store = store
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, dict] = OrderedDict()

    def _put_locked(self, key: str, value: dict) -> None:
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    def __getitem__(self, key: str) -> dict:
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        loaded = self._store.get_session_row(key)
        if loaded is None:
            raise KeyError(key)
        with self._lock:
            existing = self._cache.get(key)
            if existing is not None:
                self._cache.move_to_end(key)
                return existing
            self._put_locked(key, loaded)
            return loaded

    def __setitem__(self, key: str, value: dict) -> None:
        with self._lock:
            self._put_locked(key, value)

    def __delitem__(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)
        if self._store.get_session_row(key) is None:
            raise KeyError(key)
        self._store.delete_session_rows([key])

    def _all_ids(self) -> list[str]:
        db_ids = self._store.list_session_ids()
        seen = set(db_ids)
        with self._lock:
            extra = [k for k in self._cache if k not in seen]
        return db_ids + extra

    def __iter__(self) -> Iterator[str]:
        return iter(self._all_ids())

    def __len__(self) -> int:
        return len(self._all_ids())

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
