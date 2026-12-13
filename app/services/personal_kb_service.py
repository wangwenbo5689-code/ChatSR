"""独立个人知识库管理与混合检索服务。

与学术文献库完全隔离：
- 独立存储：`data/personal_kb/personal_kb.db`（SQLite 元数据 + FTS5 全文索引）与 `data/personal_kb/files/`；
- 独立向量集合：Chroma `personal_kb_chunks`（复用全局 embedding_fn 与 PersistentClient，不污染学术库三层索引）；
- 混合检索：Chroma 稠密向量召回 + SQLite FTS5 BM25 词法召回 → RRF 融合 → 可选重排模型精排；
- 降级兜底：当模型未就绪或禁用向量时，仍可完整使用 FTS5 词法检索与文稿管理。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from loguru import logger

from app.core.db_utils import normalize_tags, open_sqlite
from app.core.fts_index import default_tokenize
from app.services.personal_kb_chunker import (
    SUPPORTED_PERSONAL_EXTS,
    chunk_personal_document,
    extract_text_from_bytes,
)

PERSONAL_COLLECTION_NAME = "personal_kb_chunks"


def _now_ms() -> int:
    return int(time.time() * 1000)


class PersonalKbService:
    """个人知识库（笔记 / 技术文稿 / 个人资料）独立存储与检索引擎。"""

    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.files_dir = self.base_dir / "files"
        self.db_path = self.base_dir / "personal_kb.db"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return open_sqlite(self.db_path)

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS personal_documents (
                        doc_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL DEFAULT '',
                        title TEXT NOT NULL,
                        category TEXT NOT NULL DEFAULT '通用笔记',
                        tags TEXT NOT NULL DEFAULT '[]',
                        source_type TEXT NOT NULL DEFAULT 'note',
                        file_name TEXT NOT NULL DEFAULT '',
                        file_path TEXT NOT NULL DEFAULT '',
                        content TEXT NOT NULL DEFAULT '',
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        char_count INTEGER NOT NULL DEFAULT 0,
                        created_at INTEGER NOT NULL,
                        updated_at INTEGER NOT NULL
                    )
                    """
                )
                doc_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(personal_documents)").fetchall()
                }
                if "user_id" not in doc_cols:
                    conn.execute(
                        "ALTER TABLE personal_documents ADD COLUMN user_id TEXT NOT NULL DEFAULT ''"
                    )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_personal_docs_user ON personal_documents(user_id, updated_at DESC)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS personal_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        heading_path TEXT NOT NULL DEFAULT '正文',
                        text TEXT NOT NULL,
                        indexed_text TEXT NOT NULL,
                        char_count INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_personal_chunks_doc
                    ON personal_chunks(doc_id, chunk_index)
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS personal_chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        doc_id UNINDEXED,
                        title_tokens,
                        content_tokens,
                        tokenize='unicode61'
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _normalize_tags(tags: list[str] | str | None) -> list[str]:
        return normalize_tags(tags)

    @staticmethod
    def _get_chroma_collection(model: Any):
        """复用全局 PersistentClient 与 embedding_fn，但写入独立的 personal_kb_chunks 集合。"""
        if model is None:
            return None
        hr = getattr(model, "hierarchical_retriever", None)
        hybrid = getattr(hr, "retriever", None) if hr is not None else None
        client = getattr(hybrid, "client", None)
        emb_fn = getattr(hybrid, "embedding_fn", None)
        if client is None or emb_fn is None:
            return None
        try:
            return client.get_or_create_collection(
                name=PERSONAL_COLLECTION_NAME,
                embedding_function=emb_fn,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"获取个人知识库 Chroma 集合失败，降级仅用 FTS5：{exc}")
            return None

    def _sync_vectors(
        self,
        model: Any,
        *,
        doc_id: str,
        user_id: str = "",
        title: str,
        category: str,
        chunks: list[dict[str, Any]],
    ) -> None:
        collection = self._get_chroma_collection(model)
        if collection is None:
            return
        try:
            existing = collection.get(where={"doc_id": doc_id})
            old_ids = list(existing.get("ids") or []) if isinstance(existing, dict) else []
            if old_ids:
                collection.delete(ids=old_ids)
            if not chunks:
                return
            collection.add(
                ids=[f"{doc_id}::c{c['chunk_index']}" for c in chunks],
                documents=[c["indexed_text"] for c in chunks],
                metadatas=[
                    {
                        "doc_id": doc_id,
                        "user_id": str(user_id or ""),
                        "doc_title": title,
                        "category": category,
                        "heading_path": c["heading_path"],
                        "chunk_index": int(c["chunk_index"]),
                    }
                    for c in chunks
                ],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"个人知识库向量写入失败（已保留 FTS5 索引）doc={doc_id}: {exc}")

    def _delete_vectors(self, model: Any, doc_id: str) -> None:
        collection = self._get_chroma_collection(model)
        if collection is None:
            return
        try:
            existing = collection.get(where={"doc_id": doc_id})
            old_ids = list(existing.get("ids") or []) if isinstance(existing, dict) else []
            if old_ids:
                collection.delete(ids=old_ids)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"个人知识库向量删除失败 doc={doc_id}: {exc}")

    def _upsert_document(
        self,
        model: Any,
        *,
        doc_id: str,
        user_id: str = "",
        title: str,
        content: str,
        category: str,
        tags: list[str],
        source_type: str,
        file_name: str = "",
        file_path: str = "",
        created_at: int | None = None,
    ) -> dict[str, Any]:
        chunks = chunk_personal_document(content, title=title, category=category)
        now = _now_ms()
        created = created_at or now
        clean_uid = str(user_id or "")
        title_tokens = " ".join(default_tokenize(f"{title} {category} {' '.join(tags)}"))

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO personal_documents (
                        doc_id, user_id, title, category, tags, source_type, file_name, file_path,
                        content, chunk_count, char_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        user_id=excluded.user_id,
                        title=excluded.title,
                        category=excluded.category,
                        tags=excluded.tags,
                        source_type=excluded.source_type,
                        file_name=excluded.file_name,
                        file_path=excluded.file_path,
                        content=excluded.content,
                        chunk_count=excluded.chunk_count,
                        char_count=excluded.char_count,
                        updated_at=excluded.updated_at
                    """,
                    (
                        doc_id,
                        clean_uid,
                        title,
                        category,
                        json.dumps(tags, ensure_ascii=False),
                        source_type,
                        file_name,
                        file_path,
                        content,
                        len(chunks),
                        len(content),
                        created,
                        now,
                    ),
                )
                conn.execute("DELETE FROM personal_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM personal_chunks_fts WHERE doc_id = ?", (doc_id,))
                for chunk in chunks:
                    chunk_id = f"{doc_id}::c{chunk['chunk_index']}"
                    conn.execute(
                        """
                        INSERT INTO personal_chunks (
                            chunk_id, doc_id, chunk_index, heading_path, text, indexed_text, char_count
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            doc_id,
                            chunk["chunk_index"],
                            chunk["heading_path"],
                            chunk["text"],
                            chunk["indexed_text"],
                            chunk["char_count"],
                        ),
                    )
                    content_tokens = " ".join(default_tokenize(chunk["indexed_text"]))
                    conn.execute(
                        """
                        INSERT INTO personal_chunks_fts (
                            chunk_id, doc_id, title_tokens, content_tokens
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (chunk_id, doc_id, title_tokens, content_tokens),
                    )
                conn.commit()
            finally:
                conn.close()

        self._sync_vectors(
            model,
            doc_id=doc_id,
            user_id=clean_uid,
            title=title,
            category=category,
            chunks=chunks,
        )
        return self.get_document(doc_id, user_id=clean_uid)

    def create_note(
        self,
        model: Any,
        *,
        title: str,
        content: str,
        category: str = "通用笔记",
        tags: list[str] | str | None = None,
        user_id: str = "",
    ) -> dict[str, Any]:
        clean_title = str(title or "").strip()
        if not clean_title:
            raise ValueError("笔记标题不能为空")
        clean_content = str(content or "").strip()
        if not clean_content:
            raise ValueError("笔记内容不能为空")
        doc_id = uuid.uuid4().hex[:16]
        return self._upsert_document(
            model,
            doc_id=doc_id,
            user_id=user_id,
            title=clean_title[:120],
            content=clean_content,
            category=str(category or "通用笔记").strip()[:32] or "通用笔记",
            tags=self._normalize_tags(tags),
            source_type="note",
        )

    def upload_file(
        self,
        model: Any,
        *,
        filename: str,
        raw_bytes: bytes,
        category: str = "个人资料",
        tags: list[str] | str | None = None,
        user_id: str = "",
    ) -> dict[str, Any]:
        clean_name = Path(filename or "document.txt").name
        ext = Path(clean_name).suffix.lower()
        if ext not in SUPPORTED_PERSONAL_EXTS:
            raise ValueError(f"不支持的个人资料格式（{ext}），支持：{', '.join(SUPPORTED_PERSONAL_EXTS)}")
        if not raw_bytes:
            raise ValueError("上传文件内容为空")
        text = extract_text_from_bytes(clean_name, raw_bytes)
        if not text.strip():
            raise ValueError("未能从文件中提取到有效文本")

        doc_id = uuid.uuid4().hex[:16]
        stored_name = f"{doc_id}_{clean_name}"
        stored_path = self.files_dir / stored_name
        stored_path.write_bytes(raw_bytes)
        title = Path(clean_name).stem or clean_name
        return self._upsert_document(
            model,
            doc_id=doc_id,
            user_id=user_id,
            title=title[:120],
            content=text,
            category=str(category or "个人资料").strip()[:32] or "个人资料",
            tags=self._normalize_tags(tags),
            source_type="file",
            file_name=clean_name,
            file_path=str(stored_path),
        )

    def update_document(
        self,
        model: Any,
        doc_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        category: str | None = None,
        tags: list[str] | str | None = None,
        user_id: str = "",
    ) -> dict[str, Any]:
        current = self.get_document(doc_id, user_id=user_id)
        next_title = str(title).strip()[:120] if title is not None and str(title).strip() else current["title"]
        next_content = str(content).strip() if content is not None and str(content).strip() else current["content"]
        next_category = (
            str(category).strip()[:32]
            if category is not None and str(category).strip()
            else current["category"]
        )
        next_tags = self._normalize_tags(tags) if tags is not None else current["tags"]
        return self._upsert_document(
            model,
            doc_id=doc_id,
            user_id=current.get("user_id", user_id),
            title=next_title,
            content=next_content,
            category=next_category,
            tags=next_tags,
            source_type=current["source_type"],
            file_name=current.get("file_name", ""),
            file_path=current.get("file_path", ""),
            created_at=current["created_at"],
        )

    def reindex_document(self, model: Any, doc_id: str, *, user_id: str = "") -> dict[str, Any]:
        current = self.get_document(doc_id, user_id=user_id)
        return self._upsert_document(
            model,
            doc_id=doc_id,
            user_id=current.get("user_id", user_id),
            title=current["title"],
            content=current["content"],
            category=current["category"],
            tags=current["tags"],
            source_type=current["source_type"],
            file_name=current.get("file_name", ""),
            file_path=current.get("file_path", ""),
            created_at=current["created_at"],
        )

    def delete_document(self, model: Any, doc_id: str, *, user_id: str = "") -> bool:
        with self._lock:
            conn = self._connect()
            try:
                if user_id:
                    row = conn.execute(
                        "SELECT file_path FROM personal_documents WHERE doc_id = ? AND user_id = ?",
                        (doc_id, user_id),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT file_path FROM personal_documents WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchone()
                if row is None:
                    return False
                file_path = str(row["file_path"] or "").strip()
                conn.execute("DELETE FROM personal_documents WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM personal_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM personal_chunks_fts WHERE doc_id = ?", (doc_id,))
                conn.commit()
            finally:
                conn.close()
        if file_path:
            try:
                Path(file_path).unlink(missing_ok=True)
            except OSError:
                pass
        self._delete_vectors(model, doc_id)
        return True

    def delete_user_documents(self, model: Any, user_id: str) -> int:
        """删除某用户的全部个人库文档（含文件与向量），用于账号删除级联清理。"""
        owner = str(user_id or "").strip()
        if not owner:
            return 0
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT doc_id FROM personal_documents WHERE user_id = ?", (owner,)
                ).fetchall()
            finally:
                conn.close()
        removed = 0
        for row in rows:
            try:
                if self.delete_document(model, str(row["doc_id"]), user_id=owner):
                    removed += 1
            except Exception as exc:  # noqa: BLE001 - 单篇失败不阻断整体清理
                logger.warning(f"failed to delete personal doc {row['doc_id']}: {exc}")
        return removed

    def get_document(self, doc_id: str, *, user_id: str = "") -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                if user_id:
                    row = conn.execute(
                        "SELECT * FROM personal_documents WHERE doc_id = ? AND user_id = ?",
                        (doc_id, user_id),
                    ).fetchone()
                else:
                    row = conn.execute(
                        "SELECT * FROM personal_documents WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchone()
                if row is None:
                    raise KeyError(f"未找到个人资料：{doc_id}")
                chunk_rows = conn.execute(
                    "SELECT chunk_id, chunk_index, heading_path, text, char_count "
                    "FROM personal_chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                    (doc_id,),
                ).fetchall()
            finally:
                conn.close()
        return {
            "doc_id": row["doc_id"],
            "user_id": str(row["user_id"] or "") if "user_id" in row.keys() else "",
            "title": row["title"],
            "category": row["category"],
            "tags": json.loads(row["tags"] or "[]"),
            "source_type": row["source_type"],
            "file_name": row["file_name"],
            "file_path": row["file_path"],
            "content": row["content"],
            "chunk_count": row["chunk_count"],
            "char_count": row["char_count"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "chunks": [dict(c) for c in chunk_rows],
        }

    def list_documents(
        self,
        *,
        keyword: str = "",
        category: str = "",
        tag: str = "",
        page: int = 1,
        page_size: int = 50,
        user_id: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                if user_id:
                    rows = conn.execute(
                        "SELECT doc_id, title, category, tags, source_type, file_name, "
                        "chunk_count, char_count, created_at, updated_at, substr(content, 1, 180) AS preview "
                        "FROM personal_documents WHERE user_id = ? ORDER BY updated_at DESC",
                        (user_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT doc_id, title, category, tags, source_type, file_name, "
                        "chunk_count, char_count, created_at, updated_at, substr(content, 1, 180) AS preview "
                        "FROM personal_documents ORDER BY updated_at DESC"
                    ).fetchall()
            finally:
                conn.close()

        kw = str(keyword or "").strip().lower()
        cat = str(category or "").strip()
        tag_filter = str(tag or "").strip().lower()
        filtered: list[dict[str, Any]] = []
        for row in rows:
            item_tags = json.loads(row["tags"] or "[]")
            if cat and row["category"] != cat:
                continue
            if tag_filter and tag_filter not in {t.lower() for t in item_tags}:
                continue
            if kw and kw not in f"{row['title']} {row['file_name']} {row['preview']} {' '.join(item_tags)}".lower():
                continue
            filtered.append(
                {
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "category": row["category"],
                    "tags": item_tags,
                    "source_type": row["source_type"],
                    "file_name": row["file_name"],
                    "chunk_count": row["chunk_count"],
                    "char_count": row["char_count"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "preview": row["preview"] or "",
                }
            )
        total = len(filtered)
        safe_page = max(1, int(page or 1))
        safe_size = max(1, min(int(page_size or 50), 200))
        start = (safe_page - 1) * safe_size
        return {
            "total": total,
            "page": safe_page,
            "page_size": safe_size,
            "items": filtered[start : start + safe_size],
        }

    def overview(self, model: Any = None, *, user_id: str = "") -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                if user_id:
                    doc_count = conn.execute(
                        "SELECT COUNT(*) FROM personal_documents WHERE user_id = ?",
                        (user_id,),
                    ).fetchone()[0]
                    chunk_count = conn.execute(
                        "SELECT COUNT(*) FROM personal_chunks c "
                        "JOIN personal_documents d ON d.doc_id = c.doc_id WHERE d.user_id = ?",
                        (user_id,),
                    ).fetchone()[0]
                    cat_rows = conn.execute(
                        "SELECT category, COUNT(*) AS cnt FROM personal_documents "
                        "WHERE user_id = ? GROUP BY category ORDER BY cnt DESC",
                        (user_id,),
                    ).fetchall()
                else:
                    doc_count = conn.execute("SELECT COUNT(*) FROM personal_documents").fetchone()[0]
                    chunk_count = conn.execute("SELECT COUNT(*) FROM personal_chunks").fetchone()[0]
                    cat_rows = conn.execute(
                        "SELECT category, COUNT(*) AS cnt FROM personal_documents GROUP BY category ORDER BY cnt DESC"
                    ).fetchall()
            finally:
                conn.close()
        vector_count = int(chunk_count) if user_id else 0
        if not user_id:
            collection = self._get_chroma_collection(model)
            if collection is not None:
                try:
                    vector_count = int(collection.count())
                except Exception:
                    vector_count = 0
        return {
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "vector_chunks": vector_count,
            "categories": [{"name": r["category"], "count": int(r["cnt"])} for r in cat_rows],
            "supported_exts": list(SUPPORTED_PERSONAL_EXTS),
        }

    def claim_unowned_documents(self, model: Any, user_id: str) -> int:
        """首次初始化课题组管理员时，将此前单机模式下的个人知识库资料归属给首位管理员。"""
        if not user_id:
            return 0
        doc_ids: list[str] = []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT doc_id FROM personal_documents WHERE user_id = '' OR user_id IS NULL"
                ).fetchall()
                doc_ids = [str(r["doc_id"]) for r in rows]
                if doc_ids:
                    conn.execute(
                        "UPDATE personal_documents SET user_id = ? WHERE user_id = '' OR user_id IS NULL",
                        (user_id,),
                    )
                    conn.commit()
            finally:
                conn.close()
        for did in doc_ids:
            try:
                self.reindex_document(model, did, user_id=user_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"认领个人知识库文档向量同步失败 doc={did}: {exc}")
        return len(doc_ids)

    def search(
        self,
        model: Any,
        query: str,
        *,
        top_k: int = 6,
        category: str = "",
        doc_ids: list[str] | None = None,
        user_id: str = "",
    ) -> list[dict[str, Any]]:
        """混合检索个人知识库：Chroma 稠密向量 + SQLite FTS5 BM25 → RRF 融合 → 可选重排。"""
        clean_query = str(query or "").strip()
        if not clean_query:
            return []
        limit = max(1, min(int(top_k or 6), 20))
        pool_size = max(limit * 3, 18)
        allowed_ids = sorted({str(d).strip() for d in (doc_ids or []) if str(d).strip()})
        if user_id:
            with self._lock:
                conn = self._connect()
                try:
                    user_rows = conn.execute(
                        "SELECT doc_id FROM personal_documents WHERE user_id = ?",
                        (user_id,),
                    ).fetchall()
                finally:
                    conn.close()
            user_doc_ids = [str(r["doc_id"]) for r in user_rows]
            if not user_doc_ids:
                return []
            if allowed_ids:
                user_set = set(user_doc_ids)
                allowed_ids = [d for d in allowed_ids if d in user_set]
                if not allowed_ids:
                    return []
            else:
                allowed_ids = user_doc_ids
        allowed_set = set(allowed_ids)

        # 1) SQLite FTS5 词法召回
        fts_ranks: dict[str, int] = {}
        tokens = [tok for tok in default_tokenize(clean_query) if tok]
        if tokens:
            fts_query = " OR ".join(f'"{tok.replace(chr(34), "")}"' for tok in tokens[:12])
            # doc_id 过滤必须下推到召回阶段：放到融合后再筛，会让别家文档的片段
            # 占满候选池，指定单篇检索时可能直接返回空。
            doc_clause = ""
            doc_params: tuple[str, ...] = ()
            if allowed_ids:
                doc_clause = f" AND doc_id IN ({','.join('?' for _ in allowed_ids)})"
                doc_params = tuple(allowed_ids)
            with self._lock:
                conn = self._connect()
                try:
                    rows = conn.execute(
                        "SELECT chunk_id, bm25(personal_chunks_fts) AS rank_score "
                        "FROM personal_chunks_fts WHERE personal_chunks_fts MATCH ?"
                        f"{doc_clause} ORDER BY rank_score LIMIT ?",
                        (fts_query, *doc_params, pool_size),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                finally:
                    conn.close()
            for rank_idx, r in enumerate(rows, start=1):
                fts_ranks[str(r["chunk_id"])] = rank_idx

        # 2) Chroma 稠密向量召回
        dense_ranks: dict[str, int] = {}
        collection = self._get_chroma_collection(model)
        if collection is not None:
            try:
                total_vec = int(collection.count())
                if total_vec > 0:
                    where_filters: list[dict[str, Any]] = []
                    if user_id:
                        where_filters.append({"user_id": user_id})
                    if category:
                        where_filters.append({"category": category})
                    if allowed_ids:
                        where_filters.append({"doc_id": {"$in": allowed_ids}})
                    where_filter: dict[str, Any] | None = None
                    if len(where_filters) == 1:
                        where_filter = where_filters[0]
                    elif where_filters:
                        where_filter = {"$and": where_filters}
                    res = collection.query(
                        query_texts=[clean_query],
                        n_results=min(pool_size, total_vec),
                        where=where_filter,
                    )
                    vec_ids = (res.get("ids") or [[]])[0]
                    for rank_idx, cid in enumerate(vec_ids, start=1):
                        dense_ranks[str(cid)] = rank_idx
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"个人知识库向量检索失败，使用 FTS5 结果：{exc}")

        candidate_ids = list(dict.fromkeys([*dense_ranks.keys(), *fts_ranks.keys()]))
        if not candidate_ids:
            return []

        # 3) RRF 融合打分
        rrf_scores: dict[str, float] = {}
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_ranks:
                score += 1.0 / (60.0 + dense_ranks[cid])
            if cid in fts_ranks:
                score += 1.0 / (60.0 + fts_ranks[cid])
            rrf_scores[cid] = score
        candidate_ids.sort(key=lambda cid: rrf_scores[cid], reverse=True)
        top_candidates = candidate_ids[:pool_size]

        # 4) 回表补齐正文与元数据并应用过滤
        placeholders = ",".join("?" for _ in top_candidates)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT c.chunk_id, c.doc_id, c.chunk_index, c.heading_path, c.text,
                           d.title AS doc_title, d.category AS category, d.source_type AS source_type
                    FROM personal_chunks c
                    JOIN personal_documents d ON c.doc_id = d.doc_id
                    WHERE c.chunk_id IN ({placeholders})
                    """,
                    top_candidates,
                ).fetchall()
            finally:
                conn.close()
        by_id = {str(r["chunk_id"]): dict(r) for r in rows}

        results: list[dict[str, Any]] = []
        for cid in top_candidates:
            item = by_id.get(cid)
            if item is None:
                continue
            if category and item["category"] != category:
                continue
            if allowed_set and item["doc_id"] not in allowed_set:
                continue
            item["score"] = round(rrf_scores[cid], 4)
            results.append(item)

        # 5) 若加载了 Reranker，对前 12 条进行精排
        reranker = getattr(
            getattr(getattr(model, "hierarchical_retriever", None), "retriever", None),
            "reranker",
            None,
        )
        rerank_fn = getattr(reranker, "rerank", None)
        if callable(rerank_fn) and len(results) > 1:
            try:
                pairs = [(clean_query, r["text"]) for r in results[:12]]
                scores = rerank_fn(pairs)
                if isinstance(scores, list) and len(scores) == len(pairs):
                    for item, r_score in zip(results[:12], scores, strict=False):
                        item["score"] = round(float(r_score), 4)
                    results[:12] = sorted(results[:12], key=lambda x: x["score"], reverse=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"个人知识库重排失败，保留 RRF 排序：{exc}")

        return results[:limit]
