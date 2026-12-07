"""基于 SQLite FTS5 的增量全文检索索引（取代全量内存 rank-bm25 + pickle 缓存）。

特性：
- 毫秒级增量增删（upsert_documents / delete_by_doc_hash），不再因单篇变动全量重算；
- 结合 jieba 中文分词与英文/符号正则预分词，统一送入 FTS5 unicode61 倒排索引；
- 使用 SQLite 原生 bm25() 排序，支持 doc_hash 范围下推过滤；
- WAL 模式 + 内部锁，线程安全（适配多子查询并发检索）。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

_EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MAX_FTS_QUERY_TOKENS = 32

_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "more", "most", "no",
    "not", "of", "on", "or", "our", "out", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
})

_ZH_STOPWORDS = frozenset({
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
    "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会",
    "着", "没有", "看", "好", "自己", "这", "那", "吗", "呢", "吧",
    "啊", "与", "及", "或", "而", "被", "把", "对", "对于", "关于",
    "如何", "什么", "哪些", "怎样", "请问", "一下", "本文", "这篇",
    "论文", "文章", "文献", "研究", "进行", "通过", "使用", "采用",
})


def default_tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """中英混合学术分词：中文用 jieba，英文/公式标识符按词元切分并保留完整形式，可选过滤停用词。"""
    raw = str(text or "").strip()
    if not raw:
        return []
    tokens: list[str] = []
    if _CJK_RE.search(raw):
        try:
            import jieba

            for piece in jieba.cut(raw):
                cleaned = piece.strip().lower()
                if cleaned and (len(cleaned) > 1 or _CJK_RE.match(cleaned) or cleaned.isalnum()):
                    tokens.append(cleaned)
        except Exception:
            tokens.extend(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+", raw.lower()))
    # 补充英文/数字/连字符词元（如 gpt-3、d_k、bleu、28.4），提高学术专名召回
    for match in _EN_TOKEN_RE.findall(raw.lower()):
        if match:
            tokens.append(match)
            if any(sep in match for sep in ("-", "_", ".")):
                for part in re.split(r"[-_.]", match):
                    if len(part) >= 2:
                        tokens.append(part)
    if not drop_stopwords or not tokens:
        return tokens
    filtered = [tok for tok in tokens if tok not in _EN_STOPWORDS and tok not in _ZH_STOPWORDS]
    return filtered or tokens


def _content_signature(text: str) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8", errors="ignore")).hexdigest()


def _sanitize_fts_token(token: str) -> str:
    cleaned = str(token or "").strip().replace('"', "")
    cleaned = re.sub(r"[\x00-\x1f\s]+", "", cleaned)
    return cleaned


class SqliteFtsIndex:
    """SQLite FTS5 增量全文检索索引。"""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
    ):
        self.db_path: str = ":memory:" if not db_path else str(db_path)
        self._tokenizer = tokenizer or default_tokenize
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS fts_docs (
                    doc_id TEXT PRIMARY KEY,
                    doc_hash TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    content_sig TEXT NOT NULL
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_fts_docs_hash ON fts_docs(doc_hash)")
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS fts_search USING fts5(
                    doc_id UNINDEXED,
                    doc_hash UNINDEXED,
                    tokens,
                    tokenize='unicode61 remove_diacritics 2'
                )
                """
            )
            self._conn.commit()

    def _tokenize_for_index(self, text: str) -> str:
        tokens = self._tokenizer(text)
        sanitized = [_sanitize_fts_token(tok) for tok in tokens]
        return " ".join(tok for tok in sanitized if tok)

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM fts_docs").fetchone()
            return int(row[0]) if row else 0

    def sync_from_collection(
        self,
        doc_ids: list[str],
        doc_texts: list[str],
        doc_metadatas: list[dict[str, Any]],
    ) -> dict[str, int]:
        """按文档签名做增量同步：只插入/更新变化条目、只删除已移除条目。"""
        with self._lock:
            existing: dict[str, str] = {
                str(row["doc_id"]): str(row["content_sig"])
                for row in self._conn.execute("SELECT doc_id, content_sig FROM fts_docs")
            }
            incoming_ids: set[str] = set()
            to_upsert: list[tuple[str, str, str, str, str]] = []

            for idx, doc_id in enumerate(doc_ids):
                sid = str(doc_id)
                text = str(doc_texts[idx]) if idx < len(doc_texts) else ""
                meta = (
                    dict(doc_metadatas[idx])
                    if idx < len(doc_metadatas) and isinstance(doc_metadatas[idx], dict)
                    else {}
                )
                incoming_ids.add(sid)
                sig = _content_signature(text)
                if existing.get(sid) == sig:
                    continue
                doc_hash = str(meta.get("doc_hash") or "").strip().lower()
                to_upsert.append(
                    (
                        sid,
                        doc_hash,
                        text,
                        json.dumps(meta, ensure_ascii=False, default=str),
                        sig,
                    )
                )

            to_delete = [doc_id for doc_id in existing if doc_id not in incoming_ids]
            if not to_upsert and not to_delete:
                return {"added_or_updated": 0, "deleted": 0, "total": len(incoming_ids)}

            cur = self._conn.cursor()
            if to_delete:
                cur.executemany("DELETE FROM fts_docs WHERE doc_id = ?", [(d,) for d in to_delete])
                cur.executemany(
                    "DELETE FROM fts_search WHERE doc_id = ?", [(d,) for d in to_delete]
                )
            if to_upsert:
                upsert_ids = [(item[0],) for item in to_upsert]
                cur.executemany("DELETE FROM fts_search WHERE doc_id = ?", upsert_ids)
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO fts_docs
                        (doc_id, doc_hash, content, metadata_json, content_sig)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    to_upsert,
                )
                fts_rows = [
                    (sid, doc_hash, self._tokenize_for_index(text))
                    for sid, doc_hash, text, _meta_json, _sig in to_upsert
                ]
                cur.executemany(
                    "INSERT INTO fts_search (doc_id, doc_hash, tokens) VALUES (?, ?, ?)",
                    fts_rows,
                )
            self._conn.commit()
            return {
                "added_or_updated": len(to_upsert),
                "deleted": len(to_delete),
                "total": len(incoming_ids),
            }

    def upsert_documents(
        self,
        doc_ids: list[str],
        doc_texts: list[str],
        doc_metadatas: list[dict[str, Any]],
    ) -> int:
        """毫秒级增量写入/更新一批文档块。"""
        if not doc_ids:
            return 0
        with self._lock:
            rows_docs: list[tuple[str, str, str, str, str]] = []
            rows_fts: list[tuple[str, str, str]] = []
            ids_to_clear: list[tuple[str]] = []
            for idx, doc_id in enumerate(doc_ids):
                sid = str(doc_id)
                text = str(doc_texts[idx]) if idx < len(doc_texts) else ""
                meta = (
                    dict(doc_metadatas[idx])
                    if idx < len(doc_metadatas) and isinstance(doc_metadatas[idx], dict)
                    else {}
                )
                doc_hash = str(meta.get("doc_hash") or "").strip().lower()
                ids_to_clear.append((sid,))
                rows_docs.append(
                    (
                        sid,
                        doc_hash,
                        text,
                        json.dumps(meta, ensure_ascii=False, default=str),
                        _content_signature(text),
                    )
                )
                rows_fts.append((sid, doc_hash, self._tokenize_for_index(text)))
            cur = self._conn.cursor()
            cur.executemany("DELETE FROM fts_search WHERE doc_id = ?", ids_to_clear)
            cur.executemany(
                """
                INSERT OR REPLACE INTO fts_docs
                    (doc_id, doc_hash, content, metadata_json, content_sig)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows_docs,
            )
            cur.executemany(
                "INSERT INTO fts_search (doc_id, doc_hash, tokens) VALUES (?, ?, ?)",
                rows_fts,
            )
            self._conn.commit()
            return len(rows_docs)

    def delete_by_doc_hash(self, doc_hash: str) -> int:
        """按论文 doc_hash 增量删除全文索引记录。"""
        normalized = str(doc_hash or "").strip().lower()
        if not normalized:
            return 0
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM fts_search WHERE doc_hash = ?", (normalized,))
            cur.execute("DELETE FROM fts_docs WHERE doc_hash = ?", (normalized,))
            deleted = cur.rowcount
            self._conn.commit()
            return max(int(deleted or 0), 0)

    def _build_match_expression(self, query: str) -> str:
        raw_tokens = self._tokenizer(query)
        seen: set[str] = set()
        terms: list[str] = []
        for token in raw_tokens:
            cleaned = _sanitize_fts_token(token).lower()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            terms.append(f'"{cleaned}"')
            if len(terms) >= _MAX_FTS_QUERY_TOKENS:
                break
        return " OR ".join(terms)

    def search(
        self,
        query: str,
        topn: int = 20,
        allowed_doc_hashes: set[str] | None = None,
    ) -> list[tuple[str, str, float, dict[str, Any]]]:
        """执行 FTS5 BM25 检索，返回 [(doc_id, content, score, metadata), ...]。"""
        match_expr = self._build_match_expression(query)
        if not match_expr or topn <= 0:
            return []

        params: list[Any] = [match_expr]
        where_extra = ""
        if allowed_doc_hashes is not None:
            normalized_hashes = sorted(
                {
                    str(h).strip().lower()
                    for h in allowed_doc_hashes
                    if isinstance(h, str) and str(h).strip()
                }
            )
            if not normalized_hashes:
                return []
            placeholders = ",".join("?" for _ in normalized_hashes)
            where_extra = f" AND fts_search.doc_hash IN ({placeholders})"
            params.extend(normalized_hashes)

        params.append(int(topn))
        sql = f"""
            SELECT
                d.doc_id,
                d.content,
                d.metadata_json,
                bm25(fts_search) AS rank_score
            FROM fts_search
            JOIN fts_docs AS d ON d.doc_id = fts_search.doc_id
            WHERE fts_search MATCH ?{where_extra}
            ORDER BY rank_score ASC
            LIMIT ?
        """
        try:
            with self._lock:
                rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning(f"SQLite FTS5 查询失败: {exc}")
            return []

        results: list[tuple[str, str, float, dict[str, Any]]] = []
        for row in rows:
            raw_rank = float(row["rank_score"] or 0.0)
            # FTS5 bm25() 越小（越负）表示相关性越高；转换为正值分数供后续 RRF 排序。
            score = max(-raw_rank, 1e-6)
            try:
                meta = json.loads(row["metadata_json"] or "{}")
                if not isinstance(meta, dict):
                    meta = {}
            except json.JSONDecodeError:
                meta = {}
            results.append((str(row["doc_id"]), str(row["content"]), score, meta))
        return results

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
