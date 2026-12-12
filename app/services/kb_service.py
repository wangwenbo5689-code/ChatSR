"""科研文献知识库管理服务。

职责边界：
- 语料文件（data/local_corpus）与向量索引（paper/section/element 三级 collection）
  仍由既有摄取链路维护，本服务只读取与清理，不重复实现解析与向量化；
- 本服务在检索链路之上补齐“文献库”视角的管理能力：
  元数据标注（标题/作者/年份/期刊/标签/备注/收藏）、检索与筛选、
  统计概览、单篇删除、重建索引、批量补齐索引、清单导出。

元数据独立持久化在 SQLite 登记表（data/kb/library.db，首次启动自动迁移旧 library.json），
不回写 Chroma metadata：元数据变更不会触发重新向量化，且具备 ACID 事务一致性。
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from loguru import logger

from app.core.db_utils import normalize_tags
from app.core.rag_defaults import DEFAULT_RERANK_MODEL_NAME, EMBEDDING_MODEL_NAME
from app.services.kb_constants import (  # noqa: F401 - 转发导出，旧导入路径保持可用
    LLM_TAG_SYSTEM_PROMPT as LLM_TAG_SYSTEM_PROMPT,
)
from app.services.kb_constants import (
    MAX_AUTHORS_LENGTH as MAX_AUTHORS_LENGTH,
)
from app.services.kb_constants import (
    MAX_NOTE_LENGTH as MAX_NOTE_LENGTH,
)
from app.services.kb_constants import (
    MAX_TITLE_LENGTH as MAX_TITLE_LENGTH,
)
from app.services.kb_constants import (
    MAX_VENUE_LENGTH as MAX_VENUE_LENGTH,
)
from app.services.kb_constants import (
    MAX_YEAR as MAX_YEAR,
)
from app.services.kb_constants import (
    MIN_YEAR as MIN_YEAR,
)
from app.services.kb_constants import (
    STATUS_FILE_MISSING as STATUS_FILE_MISSING,
)
from app.services.kb_constants import (
    STATUS_INDEXED as STATUS_INDEXED,
)
from app.services.kb_constants import (
    STATUS_PENDING as STATUS_PENDING,
)
from app.services.kb_constants import (
    VALID_SORTS as VALID_SORTS,
)
from app.services.kb_constants import (
    VALID_STATUS as VALID_STATUS,
)
from app.services.kb_enrichment import KbEnrichmentMixin
from app.services.kb_health import KbIndexHealthMixin
from app.services.kb_listing import KbListingMixin
from app.services.kb_maintenance import KbMaintenanceMixin
from app.services.kb_store import KbMetadataStore

REGISTRY_VERSION = 1


HASH_CACHE_LIMIT = 500


MAX_TAGS = 12


MAX_TAG_LENGTH = 24


class KbService(KbListingMixin, KbMaintenanceMixin, KbIndexHealthMixin, KbEnrichmentMixin):
    """科研文献知识库管理服务。"""

    def __init__(
        self,
        corpus_service,
        registry_path,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        rerank_model_name: str = DEFAULT_RERANK_MODEL_NAME,
    ):
        self.corpus_service = corpus_service
        self.corpus_dir = Path(corpus_service.local_corpus_dir)
        self.registry_path = Path(registry_path)
        if self.registry_path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            self.db_path = self.registry_path
            legacy_json = self.registry_path.with_suffix(".json")
        else:
            self.db_path = self.registry_path.with_suffix(".db")
            legacy_json = self.registry_path
        self.export_dir = self.db_path.parent / "exports"
        self.embedding_model_name = embedding_model_name
        self.rerank_model_name = rerank_model_name

        self._lock = threading.Lock()
        self._store = KbMetadataStore(
            self.db_path,
            legacy_json_path=legacy_json,
            hash_cache_limit=HASH_CACHE_LIMIT,
        )
        self._registry = self._load_registry()
        self._size_cache: dict[str, tuple[float, int]] = {}
        self._title_cache: dict[str, tuple[float, int, str]] = {}
        self._metadata_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}

    @staticmethod
    def _empty_registry() -> dict[str, Any]:
        return {
            "version": REGISTRY_VERSION,
            "updated_at": 0,
            "documents": {},
            "hash_cache": {},
        }

    def _load_registry(self) -> dict[str, Any]:
        try:
            return self._store.load_all()
        except Exception as exc:
            logger.warning(f"知识库 SQLite 登记表读取失败，使用空登记表: {exc}")
            return self._empty_registry()

    def _save_registry_locked(self) -> None:
        """写回登记表（调用方需持有 self._lock，SQLite 事务持久化）。"""
        try:
            self._prune_hash_cache_locked()
            updated_at = self._store.save_snapshot(
                self._registry.get("documents") or {},
                self._registry.get("hash_cache") or {},
            )
            self._registry["updated_at"] = updated_at
        except Exception as exc:
            logger.warning(f"知识库 SQLite 登记表写入失败: {exc}")

    def _prune_hash_cache_locked(self) -> None:
        cache = self._registry.get("hash_cache") or {}
        if len(cache) <= HASH_CACHE_LIMIT:
            return
        kept = list(cache.items())[-HASH_CACHE_LIMIT:]
        self._registry["hash_cache"] = dict(kept)

    @staticmethod
    def _require_retriever(model):
        if model is None:
            raise HTTPException(status_code=503, detail="模型尚未加载完成，请稍后重试")
        retriever = getattr(model, "hierarchical_retriever", None)
        if retriever is None:
            raise HTTPException(status_code=503, detail="向量索引尚未就绪，请稍后重试")
        return retriever

    @staticmethod
    def _doc_hash_from_meta(meta: dict[str, Any]) -> str:
        value = str(meta.get("doc_hash") or "").strip().lower()
        if value:
            return value
        paper_id = str(meta.get("paper_id") or "").strip().lower()
        if paper_id.endswith("_paper"):
            return paper_id[: -len("_paper")]
        return paper_id

    @staticmethod
    def _record_file_name(meta: dict[str, Any]) -> str:
        file_name = str(meta.get("file_name") or "").strip()
        if file_name:
            return os.path.basename(file_name)
        for key in ("doc_file", "pdf_path"):
            value = str(meta.get(key) or "").strip()
            if value:
                return os.path.basename(value)
        title = str(meta.get("title") or "").strip()
        if title and Path(title).suffix.lower() in {".pdf", ".docx"}:
            return os.path.basename(title)
        return ""

    def _paper_records(self, retriever) -> dict[str, dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {}
        for record in retriever.list_paper_records():
            meta = dict(record.get("metadata") or {})
            doc_hash = self._doc_hash_from_meta(meta)
            if not doc_hash:
                continue
            records[doc_hash] = meta
        return records

    def _local_file_map(self) -> dict[str, Path]:
        return {
            Path(path).name.lower(): Path(path)
            for path in self.corpus_service.list_local_corpus_files()
        }

    @staticmethod
    def _stat_key(path: Path) -> str:
        try:
            stat_info = path.stat()
        except OSError:
            return ""
        return f"{path.name.lower()}|{int(stat_info.st_size)}|{int(stat_info.st_mtime)}"

    def doc_hash_for_path(self, path) -> str:
        """本地语料路径 → 文档 doc_hash（用于问答侧识别单篇精读对象）。"""
        try:
            return self._doc_hash_for_file(Path(path))
        except Exception as exc:  # noqa: BLE001 - 解析失败按无目标处理
            logger.warning(f"解析文档哈希失败 {path}: {exc}")
            return ""

    def _doc_hash_for_file(self, path: Path) -> str:
        key = self._stat_key(path)
        if not key:
            return ""
        with self._lock:
            cached = (self._registry.get("hash_cache") or {}).get(key)
        if cached:
            return cached
        try:
            doc_hash = self.corpus_service.md5_file(str(path))
        except Exception as exc:  # noqa: BLE001 - 单个文件哈希失败不应中断列表
            logger.warning(f"知识库文件哈希计算失败 {path}: {exc}")
            return ""
        with self._lock:
            self._registry.setdefault("hash_cache", {})[key] = doc_hash
        return doc_hash

    def _entry_locked(self, doc_id: str) -> dict[str, Any]:
        return dict((self._registry.get("documents") or {}).get(doc_id) or {})

    def _save_entry_locked(self, doc_id: str, entry: dict[str, Any]) -> None:
        now_ms = int(time.time() * 1000)
        entry = dict(entry)
        entry["doc_hash"] = doc_id
        entry.setdefault("created_at", now_ms)
        entry["updated_at"] = now_ms
        entry["tags"] = self._normalize_tags(entry.get("tags") or [])
        self._registry.setdefault("documents", {})[doc_id] = entry

    @staticmethod
    def _normalize_tags(tags: Iterable[Any]) -> list[str]:
        return normalize_tags(tags, max_tags=MAX_TAGS, max_length=MAX_TAG_LENGTH, split_whitespace=True)

    def invalidate_storage_cache(self) -> None:
        """语料目录变化后主动失效目录大小缓存。"""
        self._size_cache.clear()

    def export_bibtex(self, model, doc_hashes: list[str] | None = None) -> tuple[str, int]:
        """导出知识库文献的标准 BibTeX 条目，供 LaTeX 写作或外部 Agent 引用。"""
        listing = self.list_documents(model, page=1, page_size=500)
        items = listing.get("items") or []
        wanted = {str(h).strip().lower() for h in (doc_hashes or []) if str(h).strip()}
        entries: list[str] = []
        used_keys: set[str] = set()
        for doc in items:
            doc_hash = str(doc.get("doc_hash") or "").strip().lower()
            if wanted and doc_hash not in wanted:
                continue
            title = str(doc.get("title") or doc.get("file_name") or "Untitled").strip()
            authors = str(doc.get("authors") or "").strip()
            year = str(doc.get("year") or "n.d.").strip()
            venue = str(doc.get("venue") or "").strip()

            first_author = re.split(r"[,;]| and ", authors)[0].strip() if authors else "paper"
            surname = re.sub(r"[^A-Za-z0-9]", "", first_author.split()[-1] if first_author.split() else "paper").lower() or "paper"
            title_word = next((w.lower() for w in re.findall(r"[A-Za-z]{3,}", title)), "work")
            base_key = f"{surname}{year if year.isdigit() else ''}{title_word}"
            cite_key = base_key
            suffix = 2
            while cite_key in used_keys:
                cite_key = f"{base_key}_{suffix}"
                suffix += 1
            used_keys.add(cite_key)

            entry_type = "inproceedings" if any(k in venue.lower() for k in ("conf", "proc", "neurips", "icml", "iclr", "cvpr", "acl", "emnlp", "aaai", "sigir", "kdd")) else "article"
            fields = [f"  title = {{{title}}}"]
            if authors:
                fields.append(f"  author = {{{authors}}}")
            if year.isdigit():
                fields.append(f"  year = {{{year}}}")
            if venue:
                venue_field = "booktitle" if entry_type == "inproceedings" else "journal"
                fields.append(f"  {venue_field} = {{{venue}}}")
            if doc_hash:
                fields.append(f"  note = {{chatsr_doc_hash:{doc_hash}}}")
            entries.append(f"@{entry_type}{{{cite_key},\n" + ",\n".join(fields) + "\n}")
        return "\n\n".join(entries), len(entries)
