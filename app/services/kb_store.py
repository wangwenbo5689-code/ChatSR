"""科研文献知识库 SQLite 元数据存储（取代 library.json）。

提供 ACID 事务持久化，并在首次启动时自动从既有 library.json 迁移全部用户标注与哈希缓存，
确保零数据丢失。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from loguru import logger


class KbMetadataStore:
    """基于 SQLite 的知识库元信息与文件哈希缓存持久化层。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        legacy_json_path: str | Path | None = None,
        hash_cache_limit: int = 500,
    ):
        self.db_path = Path(db_path)
        self.legacy_json_path = Path(legacy_json_path) if legacy_json_path else None
        self.hash_cache_limit = max(50, int(hash_cache_limit))
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._migrate_legacy_json_if_needed()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    doc_hash TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_hash_cache (
                    stat_key TEXT PRIMARY KEY,
                    doc_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _migrate_legacy_json_if_needed(self) -> None:
        """若 SQLite 尚未迁移且旧 library.json 存在，则一次性原子导入。"""
        legacy = self.legacy_json_path
        if legacy is None or not legacy.is_file():
            return
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM kb_meta WHERE key = 'migrated_from_json'"
            ).fetchone()
            if row is not None:
                return
            doc_count = int(conn.execute("SELECT COUNT(*) FROM kb_documents").fetchone()[0])
            if doc_count > 0:
                conn.execute(
                    "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('migrated_from_json', '1')"
                )
                conn.commit()
                return

            try:
                payload = json.loads(legacy.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                backup = legacy.with_name(f"{legacy.name}.broken.{int(time.time())}")
                logger.warning(f"旧知识库登记表损坏，已备份到 {backup}: {exc}")
                try:
                    legacy.replace(backup)
                except OSError:
                    pass
                return

            if not isinstance(payload, dict):
                return
            now_ms = int(time.time() * 1000)
            documents = payload.get("documents") or {}
            hash_cache = payload.get("hash_cache") or {}
            migrated_docs = 0
            if isinstance(documents, dict):
                for doc_id, entry in documents.items():
                    if not isinstance(entry, dict):
                        continue
                    updated = int(entry.get("updated_at") or now_ms)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO kb_documents (doc_hash, payload_json, updated_at)
                        VALUES (?, ?, ?)
                        """,
                        (str(doc_id), json.dumps(entry, ensure_ascii=False), updated),
                    )
                    migrated_docs += 1
            if isinstance(hash_cache, dict):
                for stat_key, doc_hash in hash_cache.items():
                    if isinstance(doc_hash, (str, int)) and str(doc_hash):
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO kb_hash_cache (stat_key, doc_hash, updated_at)
                            VALUES (?, ?, ?)
                            """,
                            (str(stat_key), str(doc_hash), now_ms),
                        )
            conn.execute(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('migrated_from_json', '1')"
            )
            conn.execute(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('updated_at', ?)",
                (str(int(payload.get("updated_at") or now_ms)),),
            )
            conn.commit()
            logger.info(f"已从旧登记表 {legacy.name} 自动迁移 {migrated_docs} 条文献元数据到 SQLite")

    def load_all(self) -> dict[str, Any]:
        """读取全部元数据与哈希缓存（与原内存登记表结构 100% 兼容）。"""
        with self._lock, self._connect() as conn:
            docs: dict[str, dict[str, Any]] = {}
            for row in conn.execute("SELECT doc_hash, payload_json FROM kb_documents"):
                try:
                    parsed = json.loads(row["payload_json"])
                    if isinstance(parsed, dict):
                        docs[str(row["doc_hash"])] = parsed
                except json.JSONDecodeError:
                    continue
            cache: dict[str, str] = {
                str(row["stat_key"]): str(row["doc_hash"])
                for row in conn.execute(
                    "SELECT stat_key, doc_hash FROM kb_hash_cache ORDER BY updated_at ASC"
                )
            }
            updated_row = conn.execute(
                "SELECT value FROM kb_meta WHERE key = 'updated_at'"
            ).fetchone()
            try:
                updated_at = int(updated_row["value"]) if updated_row else 0
            except (TypeError, ValueError):
                updated_at = 0
        return {
            "version": 2,
            "updated_at": updated_at,
            "documents": docs,
            "hash_cache": cache,
        }

    def save_snapshot(self, documents: dict[str, dict[str, Any]], hash_cache: dict[str, str]) -> int:
        """在一个 ACID 事务内同步保存全部文档元数据与哈希缓存。"""
        now_ms = int(time.time() * 1000)
        kept_cache = (
            dict(list(hash_cache.items())[-self.hash_cache_limit :])
            if len(hash_cache) > self.hash_cache_limit
            else dict(hash_cache)
        )
        with self._lock, self._connect() as conn:
            existing_docs = {
                str(row["doc_hash"]) for row in conn.execute("SELECT doc_hash FROM kb_documents")
            }
            incoming_docs = set(documents.keys())
            removed_docs = existing_docs - incoming_docs
            if removed_docs:
                conn.executemany(
                    "DELETE FROM kb_documents WHERE doc_hash = ?",
                    [(doc_id,) for doc_id in removed_docs],
                )
            for doc_id, entry in documents.items():
                if not isinstance(entry, dict):
                    continue
                updated = int(entry.get("updated_at") or now_ms)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO kb_documents (doc_hash, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    (str(doc_id), json.dumps(entry, ensure_ascii=False), updated),
                )

            conn.execute("DELETE FROM kb_hash_cache")
            if kept_cache:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO kb_hash_cache (stat_key, doc_hash, updated_at)
                    VALUES (?, ?, ?)
                    """,
                    [(str(k), str(v), now_ms) for k, v in kept_cache.items()],
                )
            conn.execute(
                "INSERT OR REPLACE INTO kb_meta (key, value) VALUES ('updated_at', ?)",
                (str(now_ms),),
            )
            conn.commit()
        return now_ms
