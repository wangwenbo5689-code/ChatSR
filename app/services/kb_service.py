"""科研文献知识库管理服务。

职责边界：
- 语料文件（data/local_corpus）与向量索引（paper/section/element 三级 collection）
  仍由既有摄取链路维护，本服务只读取与清理，不重复实现解析与向量化；
- 本服务在检索链路之上补齐“文献库”视角的管理能力：
  元数据标注（标题/作者/年份/期刊/标签/备注/收藏）、检索与筛选、
  统计概览、单篇删除、重建索引、批量补齐索引、清单导出。

元数据独立持久化在 data/kb/library.json 登记表中，不回写 Chroma metadata：
元数据变更不会触发重新向量化，索引与标注互不干扰。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import threading
import time
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.document_metadata import extract_document_metadata
from app.core.document_title import extract_document_title
from app.core.rag_defaults import DEFAULT_RERANK_MODEL_NAME, EMBEDDING_MODEL_NAME

REGISTRY_VERSION = 1
HASH_CACHE_LIMIT = 500

STATUS_INDEXED = "indexed"
STATUS_PENDING = "pending"
STATUS_FILE_MISSING = "file_missing"
VALID_STATUS = (STATUS_INDEXED, STATUS_PENDING, STATUS_FILE_MISSING)
VALID_SORTS = ("updated_desc", "updated_asc", "title", "year_desc", "chunks_desc")

MAX_TITLE_LENGTH = 200
MAX_AUTHORS_LENGTH = 300
MAX_VENUE_LENGTH = 200
MAX_NOTE_LENGTH = 2000
MAX_TAGS = 12
MAX_TAG_LENGTH = 24
MIN_YEAR = 1800
MAX_YEAR = 2100

LLM_TAG_SYSTEM_PROMPT = """你是科研文献主题标注助手。请根据每篇论文的标题、摘要、作者、年份和期刊/会议，为其生成 3-5 个中文主题标签。

要求：
1. 标签要具体，能反映论文的研究主题、方法、任务或应用领域；专有模型、方法、数据集等通用英文名称保留原文，例如 Transformer、RAG、Diffusion、ImageNet。
2. 不要使用“论文、研究、方法、实验、文献”等过于宽泛的词，也不要编造原文没有出现的主题。
3. 每篇论文 3-5 个标签，每个标签尽量控制在 10 个汉字以内。
4. 只输出 JSON 数组，不要 Markdown、不要解释文字。格式严格为：
[{"doc_id":"文档ID","tags":["标签1","标签2","标签3"]}]
"""


class KbService:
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
        self.export_dir = self.registry_path.parent / "exports"
        self.embedding_model_name = embedding_model_name
        self.rerank_model_name = rerank_model_name

        self._lock = threading.Lock()
        self._registry = self._load_registry()
        self._size_cache: dict[str, tuple[float, int]] = {}
        self._title_cache: dict[str, tuple[float, int, str]] = {}
        self._metadata_cache: dict[str, tuple[float, int, dict[str, Any]]] = {}

    # ------------------------------------------------------------------
    # 登记表读写
    # ------------------------------------------------------------------
    @staticmethod
    def _empty_registry() -> dict[str, Any]:
        return {
            "version": REGISTRY_VERSION,
            "updated_at": 0,
            "documents": {},
            "hash_cache": {},
        }

    def _load_registry(self) -> dict[str, Any]:
        if not self.registry_path.is_file():
            return self._empty_registry()
        try:
            with open(self.registry_path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            backup = self.registry_path.with_name(
                f"{self.registry_path.name}.broken.{int(time.time())}"
            )
            logger.warning(f"知识库登记表损坏，已备份到 {backup}: {exc}")
            try:
                self.registry_path.replace(backup)
            except OSError:
                pass
            return self._empty_registry()

        registry = self._empty_registry()
        if isinstance(payload, dict):
            documents = payload.get("documents")
            hash_cache = payload.get("hash_cache")
            if isinstance(documents, dict):
                registry["documents"] = {
                    str(key): dict(value)
                    for key, value in documents.items()
                    if isinstance(value, dict)
                }
            if isinstance(hash_cache, dict):
                registry["hash_cache"] = {
                    str(key): str(value)
                    for key, value in hash_cache.items()
                    if isinstance(value, (str, int)) and str(value)
                }
            try:
                registry["updated_at"] = int(payload.get("updated_at") or 0)
            except (TypeError, ValueError):
                registry["updated_at"] = 0
        return registry

    def _save_registry_locked(self) -> None:
        """写回登记表（调用方需持有 self._lock）。"""
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            self._prune_hash_cache_locked()
            self._registry["updated_at"] = int(time.time() * 1000)
            temp_path = self.registry_path.with_name(f"{self.registry_path.name}.tmp")
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(self._registry, handle, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.registry_path)
        except OSError as exc:
            logger.warning(f"知识库登记表写入失败: {exc}")

    def _prune_hash_cache_locked(self) -> None:
        cache = self._registry.get("hash_cache") or {}
        if len(cache) <= HASH_CACHE_LIMIT:
            return
        kept = list(cache.items())[-HASH_CACHE_LIMIT:]
        self._registry["hash_cache"] = dict(kept)

    # ------------------------------------------------------------------
    # 基础工具
    # ------------------------------------------------------------------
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
        normalized: list[str] = []
        seen = set()
        for raw in tags or []:
            if isinstance(raw, str):
                candidates = re.split(r"[,，;；\s]+", raw)
            else:
                candidates = [str(raw)]
            for candidate in candidates:
                tag = candidate.strip()
                if not tag:
                    continue
                tag = tag[:MAX_TAG_LENGTH]
                key = tag.lower()
                if key in seen:
                    continue
                seen.add(key)
                normalized.append(tag)
                if len(normalized) >= MAX_TAGS:
                    return normalized
        return normalized

    # ------------------------------------------------------------------
    # 概览与标签
    # ------------------------------------------------------------------
    def invalidate_storage_cache(self) -> None:
        """语料目录变化后主动失效目录大小缓存。"""
        self._size_cache.clear()

    def overview(self, model) -> dict[str, Any]:
        retriever = self._require_retriever(model)
        counts = retriever.get_index_counts()
        papers = self._paper_records(retriever)
        local_files = self._local_file_map()
        indexed_names = {
            self._record_file_name(meta).lower()
            for meta in papers.values()
            if self._record_file_name(meta)
        }
        pending = sum(1 for name in local_files if name not in indexed_names)
        missing = sum(
            1
            for meta in papers.values()
            if self._record_file_name(meta)
            and self._record_file_name(meta).lower() not in local_files
        )
        with self._lock:
            tags = self._tag_counts_locked()
        return {
            "ok": True,
            "papers": int(counts.get("paper", 0)),
            "sections": int(counts.get("section", 0)),
            "elements": int(counts.get("element", 0)),
            "indexed_documents": len(papers),
            "pending_documents": pending,
            "missing_documents": missing,
            "local_files": len(local_files),
            "storage": {
                "chroma_dir": str(getattr(model, "chroma_persist_directory", "") or ""),
                "chroma_size_bytes": self._dir_size(getattr(model, "chroma_persist_directory", "")),
                "corpus_dir": str(self.corpus_dir),
                "corpus_size_bytes": self._dir_size(self.corpus_dir),
            },
            "models": {
                "embedding": os.path.basename(str(self.embedding_model_name)),
                "rerank": os.path.basename(str(self.rerank_model_name)),
            },
            "tags": tags,
            "tag_count": len(tags),
            "updated_at": int(time.time() * 1000),
        }

    def _dir_size(self, path_value) -> int:
        path_text = str(path_value or "").strip()
        if not path_text:
            return 0
        cache_key = os.path.normcase(os.path.abspath(path_text))
        cached = self._size_cache.get(cache_key)
        if cached and (time.time() - cached[0]) < 30:
            return cached[1]
        total = 0
        for root, _dirs, files in os.walk(path_text):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
        self._size_cache[cache_key] = (time.time(), total)
        return total

    def _tag_counts_locked(self) -> list[dict[str, Any]]:
        counter: dict[str, int] = {}
        display: dict[str, str] = {}
        for entry in (self._registry.get("documents") or {}).values():
            for tag in entry.get("tags") or []:
                key = str(tag).strip().lower()
                if not key:
                    continue
                counter[key] = counter.get(key, 0) + 1
                display.setdefault(key, str(tag).strip())
        tags = [{"tag": display[key], "count": count} for key, count in counter.items()]
        tags.sort(key=lambda item: (-item["count"], item["tag"].lower()))
        return tags

    def list_tags(self) -> dict[str, Any]:
        with self._lock:
            tags = self._tag_counts_locked()
        return {"ok": True, "count": len(tags), "tags": tags}

    # ------------------------------------------------------------------
    # 文献列表 / 详情
    # ------------------------------------------------------------------
    def _collect_items(self, model) -> list[dict[str, Any]]:
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        local_files = self._local_file_map()
        with self._lock:
            registry_docs = {
                key: dict(value) for key, value in (self._registry.get("documents") or {}).items()
            }

        items: list[dict[str, Any]] = []
        indexed_hashes = set()
        auto_titles: dict[str, str] = {}
        for doc_hash, meta in papers.items():
            file_name = self._record_file_name(meta)
            path = local_files.get(file_name.lower()) if file_name else None
            item = self._build_item(
                doc_hash,
                meta,
                registry_docs.get(doc_hash, {}),
                path,
                indexed=True,
            )
            items.append(item)
            if item.get("_title_source") == "document":
                auto_titles.setdefault(doc_hash, item["title"])
            indexed_hashes.add(doc_hash)

        # 磁盘上存在但尚未进入索引的文献也要可见，用于驱动“补齐索引”
        changed = False
        for path in local_files.values():
            doc_hash = self._doc_hash_for_file(path)
            if not doc_hash or doc_hash in indexed_hashes:
                continue
            item = self._build_item(
                doc_hash,
                {},
                registry_docs.get(doc_hash, {}),
                path,
                indexed=False,
            )
            items.append(item)
            if item.get("_title_source") == "document":
                auto_titles.setdefault(doc_hash, item["title"])
            indexed_hashes.add(doc_hash)
            changed = True
        if changed or auto_titles:
            with self._lock:
                docs = self._registry.setdefault("documents", {})
                for doc_hash, title in auto_titles.items():
                    entry = docs.setdefault(doc_hash, {})
                    if not str(entry.get("title") or "").strip():
                        entry["title"] = title
                        entry["title_source"] = "document"
                self._save_registry_locked()
        return items

    def _title_from_source(self, path: Path | None) -> str:
        """从源文件首屏提取真实标题，并按路径+修改时间缓存。"""
        if path is None:
            return ""
        try:
            stat_info = path.stat()
        except OSError:
            return ""
        cache_key = os.path.normcase(os.path.abspath(str(path)))
        cached = self._title_cache.get(cache_key)
        if cached and cached[0] == stat_info.st_mtime and cached[1] == stat_info.st_size:
            return cached[2]
        title = extract_document_title(path)
        self._title_cache[cache_key] = (stat_info.st_mtime, stat_info.st_size, title)
        return title

    def _source_metadata(self, path: Path | None) -> dict[str, Any]:
        """从源文件首屏提取作者/年份/会议，并按路径+修改时间缓存。"""
        if path is None:
            return {}
        try:
            stat_info = path.stat()
        except OSError:
            return {}
        cache_key = os.path.normcase(os.path.abspath(str(path)))
        cached = self._metadata_cache.get(cache_key)
        if cached and cached[0] == stat_info.st_mtime and cached[1] == stat_info.st_size:
            return dict(cached[2])
        metadata = extract_document_metadata(path)
        self._metadata_cache[cache_key] = (
            stat_info.st_mtime,
            stat_info.st_size,
            dict(metadata),
        )
        return metadata

    def _build_item(
        self,
        doc_hash: str,
        meta: dict[str, Any],
        entry: dict[str, Any],
        path: Path | None,
        *,
        indexed: bool,
    ) -> dict[str, Any]:
        meta = meta or {}
        file_name = self._record_file_name(meta) or (path.name if path is not None else "")
        meta_title = self._meta_title(meta)
        title = str(entry.get("title") or "").strip()
        title_source = str(entry.get("title_source") or "").strip()
        if title:
            if not title_source:
                title_source = "manual"
            if title_source == "filename" and meta_title:
                title = meta_title
                title_source = "index"
        else:
            if meta_title:
                title = meta_title
                title_source = "index"
            else:
                title = self._title_from_source(path)
                if title:
                    title_source = "document"
                else:
                    title = Path(file_name).stem if file_name else doc_hash
                    title_source = "filename"

        stat_info = None
        if path is not None:
            try:
                stat_info = path.stat()
            except OSError:
                stat_info = None

        if not indexed:
            status = STATUS_PENDING
        elif path is None:
            status = STATUS_FILE_MISSING
        else:
            status = STATUS_INDEXED

        updated_at = None
        if stat_info is not None:
            updated_at = int(stat_info.st_mtime * 1000)
        elif entry.get("updated_at"):
            updated_at = int(entry["updated_at"])

        return {
            "doc_id": doc_hash,
            "title": title,
            "_title_source": title_source,
            "file_name": file_name,
            "status": status,
            "indexed": indexed,
            "file_exists": path is not None,
            "authors": str(entry.get("authors") or "").strip()
            or self._meta_text(meta, "authors"),
            "year": entry.get("year") if entry.get("year") not in (None, "") else meta.get("year"),
            "venue": str(entry.get("venue") or "").strip()
            or self._meta_text(meta, "venue", "journal", "conference"),
            "tags": list(entry.get("tags") or []),
            "note": str(entry.get("note") or ""),
            "favorite": bool(entry.get("favorite")),
            "section_count": int(meta.get("section_count") or entry.get("section_count") or 0),
            "chunk_count": int(meta.get("chunk_count") or entry.get("chunk_count") or 0),
            "page_count": self._as_optional_int(meta.get("page_count"))
            or self._as_optional_int(entry.get("page_count")),
            "size_bytes": int(stat_info.st_size) if stat_info is not None else None,
            "updated_at": updated_at,
            "metadata_updated_at": entry.get("updated_at"),
            "abstract": str(meta.get("abstract") or entry.get("abstract") or ""),
            "has_abstract": bool(meta.get("abstract") or entry.get("has_abstract")),
        }

    @staticmethod
    def _public_item(item: dict[str, Any], *, with_abstract: bool = False) -> dict[str, Any]:
        payload = {
            key: value
            for key, value in item.items()
            if key != "abstract" and not key.startswith("_")
        }
        payload["has_abstract"] = bool(item.get("has_abstract") or item.get("abstract"))
        if with_abstract:
            payload["abstract"] = item.get("abstract", "")
        return payload

    @staticmethod
    def _match_filters(
        item: dict[str, Any],
        *,
        keyword: str,
        tag: str,
        status: str,
        favorite: bool,
    ) -> bool:
        if favorite and not item.get("favorite"):
            return False
        if status and item.get("status") != status:
            return False
        if tag:
            tag_key = tag.strip().lower()
            if tag_key not in [str(value).lower() for value in item.get("tags") or []]:
                return False
        keyword_key = (keyword or "").strip().lower()
        if keyword_key:
            haystack = " ".join(
                [
                    str(item.get("title") or ""),
                    str(item.get("file_name") or ""),
                    str(item.get("authors") or ""),
                    str(item.get("venue") or ""),
                    str(item.get("note") or ""),
                    " ".join(str(value) for value in item.get("tags") or []),
                    str(item.get("abstract") or ""),
                ]
            ).lower()
            if keyword_key not in haystack:
                return False
        return True

    @staticmethod
    def _sort_items(items: list[dict[str, Any]], sort: str) -> list[dict[str, Any]]:
        sort_key = (sort or "updated_desc").strip().lower()
        if sort_key not in VALID_SORTS:
            sort_key = "updated_desc"
        if sort_key == "title":
            return sorted(items, key=lambda item: (item.get("title") or "").lower())
        if sort_key == "updated_asc":
            return sorted(
                items, key=lambda item: (item.get("updated_at") or 0, item.get("title") or "")
            )
        if sort_key == "year_desc":
            return sorted(
                items,
                key=lambda item: (-int(item.get("year") or 0), (item.get("title") or "").lower()),
            )
        if sort_key == "chunks_desc":
            return sorted(
                items,
                key=lambda item: (
                    -int(item.get("chunk_count") or 0),
                    (item.get("title") or "").lower(),
                ),
            )
        return sorted(
            items,
            key=lambda item: (-(item.get("updated_at") or 0), (item.get("title") or "").lower()),
        )

    @staticmethod
    def _normalize_paging(page: int, page_size: int) -> tuple[int, int]:
        try:
            resolved_page = max(int(page), 1)
        except (TypeError, ValueError):
            resolved_page = 1
        try:
            resolved_size = int(page_size)
        except (TypeError, ValueError):
            resolved_size = 20
        resolved_size = max(1, min(resolved_size, 100))
        return resolved_page, resolved_size

    def list_documents(
        self,
        model,
        *,
        keyword: str = "",
        tag: str = "",
        status: str = "",
        sort: str = "updated_desc",
        page: int = 1,
        page_size: int = 20,
        favorite: bool = False,
    ) -> dict[str, Any]:
        resolved_status = (status or "").strip().lower()
        if resolved_status and resolved_status not in VALID_STATUS:
            raise HTTPException(
                status_code=400,
                detail=f"status 仅支持 {', '.join(VALID_STATUS)}",
            )
        items = self._collect_items(model)
        filtered = [
            item
            for item in items
            if self._match_filters(
                item,
                keyword=keyword,
                tag=tag,
                status=resolved_status,
                favorite=favorite,
            )
        ]
        sorted_items = self._sort_items(filtered, sort)
        resolved_page, resolved_size = self._normalize_paging(page, page_size)
        start = (resolved_page - 1) * resolved_size
        return {
            "ok": True,
            "total": len(sorted_items),
            "page": resolved_page,
            "page_size": resolved_size,
            "items": [
                self._public_item(item) for item in sorted_items[start : start + resolved_size]
            ],
        }

    def resolve_scope_hashes(
        self,
        model,
        *,
        tags: Iterable[Any] | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        favorite_only: bool = False,
    ) -> set[str] | None:
        """把“标签 / 年份 / 收藏”标注解析为 doc_hash 集合，供检索链路做范围过滤。

        返回 None 表示未指定任何筛选条件（检索范围不受标注限制）；
        返回空集合表示条件有效但没有任何已索引文献命中，调用方应据此判定“范围内无可用文献”。
        """
        normalized_tags = [tag.lower() for tag in self._normalize_tags(tags or [])]

        def _as_year(value):
            if value in (None, "", 0, "0"):
                return None
            try:
                year = int(value)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="年份筛选参数必须为整数") from exc
            if not (MIN_YEAR <= year <= MAX_YEAR):
                raise HTTPException(
                    status_code=400,
                    detail=f"年份筛选参数需在 {MIN_YEAR}-{MAX_YEAR} 之间",
                )
            return year

        resolved_from = _as_year(year_from)
        resolved_to = _as_year(year_to)
        if resolved_from is not None and resolved_to is not None and resolved_from > resolved_to:
            raise HTTPException(status_code=400, detail="year_from 不能大于 year_to")
        if (
            not normalized_tags
            and resolved_from is None
            and resolved_to is None
            and not favorite_only
        ):
            return None

        items = self._collect_items(model)
        matched: set[str] = set()
        for item in items:
            if not item.get("indexed"):
                continue
            if normalized_tags:
                item_tags = [str(value).lower() for value in item.get("tags") or []]
                if not set(item_tags) & set(normalized_tags):
                    continue
            year = item.get("year")
            try:
                year_value = int(year) if year not in (None, "") else None
            except (TypeError, ValueError):
                year_value = None
            if resolved_from is not None and (year_value is None or year_value < resolved_from):
                continue
            if resolved_to is not None and (year_value is None or year_value > resolved_to):
                continue
            if favorite_only and not item.get("favorite"):
                continue
            matched.add(str(item.get("doc_id") or "").strip())
        matched.discard("")
        return matched

    def get_document(self, model, doc_id: str) -> dict[str, Any]:
        resolved_id = self._normalize_doc_id(doc_id)
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        meta = papers.get(resolved_id)
        local_files = self._local_file_map()

        with self._lock:
            entry = self._entry_locked(resolved_id)

        if meta is None and not entry:
            raise HTTPException(status_code=404, detail="文献不存在")

        file_name = self._record_file_name(meta or {})
        path = local_files.get(file_name.lower()) if file_name else None
        if path is None and meta is None:
            # 未索引文献只有哈希，需要回扫本地语料确认源文件是否仍在
            path = self._find_file_by_hash(local_files, resolved_id)

        item = self._build_item(
            resolved_id,
            meta or {},
            entry,
            path,
            indexed=meta is not None,
        )
        sections = self._section_items(retriever, resolved_id) if meta is not None else []
        payload = self._public_item(item, with_abstract=True)
        payload["file_path"] = str(path) if path is not None else None
        payload["sections"] = sections
        return {"ok": True, "document": payload}

    @staticmethod
    def _normalize_doc_id(doc_id: str) -> str:
        resolved_id = str(doc_id or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{32}", resolved_id):
            raise HTTPException(status_code=400, detail="doc_id 必须是 32 位十六进制文档哈希")
        return resolved_id

    def _section_items(self, retriever, doc_id: str) -> list[dict[str, Any]]:
        sections: list[dict[str, Any]] = []
        for record in retriever.list_section_records(doc_id):
            meta = dict(record.get("metadata") or {})
            sections.append(
                {
                    "section_id": str(meta.get("section_id") or record.get("id") or ""),
                    "section_title": str(meta.get("section_title") or ""),
                    "section_hierarchy": str(meta.get("section_hierarchy") or ""),
                    "section_number": str(meta.get("section_number") or ""),
                    "start_page": meta.get("start_page"),
                    "end_page": meta.get("end_page"),
                    "chunk_count": int(meta.get("chunk_count") or 0),
                    "is_noise_section": bool(meta.get("is_noise_section")),
                }
            )
        sections.sort(key=lambda item: self._as_sort_int(item.get("section_number")))
        return sections

    def _find_file_by_hash(self, local_files: dict[str, Path], doc_hash: str) -> Path | None:
        if not doc_hash:
            return None
        for path in local_files.values():
            if self._doc_hash_for_file(path) == doc_hash:
                return path
        return None

    @staticmethod
    def _as_sort_int(value: Any) -> int:
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return 10**6

    # ------------------------------------------------------------------
    # 元数据维护
    # ------------------------------------------------------------------
    def _validate_patch(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise HTTPException(status_code=400, detail="请求体必须是 JSON 对象")
        normalized: dict[str, Any] = {}

        if "title" in patch:
            title = str(patch.get("title") or "").strip()
            if len(title) > MAX_TITLE_LENGTH:
                raise HTTPException(
                    status_code=400, detail=f"标题不能超过 {MAX_TITLE_LENGTH} 个字符"
                )
            normalized["title"] = title

        if "authors" in patch:
            authors = str(patch.get("authors") or "").strip()
            if len(authors) > MAX_AUTHORS_LENGTH:
                raise HTTPException(
                    status_code=400, detail=f"作者不能超过 {MAX_AUTHORS_LENGTH} 个字符"
                )
            normalized["authors"] = authors

        if "venue" in patch:
            venue = str(patch.get("venue") or "").strip()
            if len(venue) > MAX_VENUE_LENGTH:
                raise HTTPException(
                    status_code=400, detail=f"期刊/会议不能超过 {MAX_VENUE_LENGTH} 个字符"
                )
            normalized["venue"] = venue

        if "year" in patch:
            raw_year = patch.get("year")
            if raw_year in (None, "", 0, "0"):
                normalized["year"] = None
            else:
                try:
                    year = int(raw_year)
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="年份必须是整数") from None
                if not (MIN_YEAR <= year <= MAX_YEAR):
                    raise HTTPException(
                        status_code=400,
                        detail=f"年份需在 {MIN_YEAR}-{MAX_YEAR} 之间",
                    )
                normalized["year"] = year

        if "tags" in patch:
            normalized["tags"] = self._normalize_tags(patch.get("tags") or [])

        if "note" in patch:
            note = str(patch.get("note") or "").strip()
            if len(note) > MAX_NOTE_LENGTH:
                raise HTTPException(
                    status_code=400, detail=f"备注不能超过 {MAX_NOTE_LENGTH} 个字符"
                )
            normalized["note"] = note

        if "favorite" in patch:
            normalized["favorite"] = bool(patch.get("favorite"))

        if not normalized:
            raise HTTPException(status_code=400, detail="没有可更新的元数据字段")
        return normalized

    def update_document(self, model, doc_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        resolved_id = self._normalize_doc_id(doc_id)
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        with self._lock:
            known = resolved_id in papers or resolved_id in (self._registry.get("documents") or {})
        if not known:
            raise HTTPException(status_code=404, detail="文献不存在")

        normalized = self._validate_patch(patch)
        with self._lock:
            entry = self._entry_locked(resolved_id)
            entry.update(normalized)
            if "title" in normalized:
                if normalized["title"]:
                    entry["title_source"] = "manual"
                else:
                    entry.pop("title_source", None)
            if any(key in normalized for key in ("authors", "year", "venue")):
                entry["metadata_source"] = "manual"
            if "tags" in normalized:
                entry["tags_source"] = "manual"
                entry.pop("tags_metadata_hash", None)
                entry.pop("tags_generated_at", None)
            self._save_entry_locked(resolved_id, entry)
            self._save_registry_locked()
            saved = dict(self._registry["documents"][resolved_id])
        return {"ok": True, "doc_id": resolved_id, "metadata": saved}

    # ------------------------------------------------------------------
    # 索引维护：删除 / 重建 / 补齐
    # ------------------------------------------------------------------
    @staticmethod
    def _sync_runtime_indexes(model) -> None:
        index_service = getattr(model, "_index_service", None)
        if index_service is not None:
            index_service.sync_runtime_indexes()
            return
        model.chunk_metadata = model.hierarchical_retriever.build_element_metadata_index()

    @staticmethod
    def _detach_corpus_file(model, file_name: str) -> None:
        if not file_name:
            return
        files = getattr(model, "corpus_files", None)
        if not files:
            return
        if isinstance(files, str):
            files = [files]
        kept = [path for path in files if os.path.basename(str(path)).lower() != file_name.lower()]
        model.corpus_files = kept

    def _resolve_corpus_path(self, path: Path) -> Path:
        resolved = Path(path).resolve()
        corpus_root = self.corpus_dir.resolve()
        if corpus_root != resolved and corpus_root not in resolved.parents:
            raise HTTPException(status_code=400, detail="只允许操作本地语料库目录内的文件")
        return resolved

    def delete_document(
        self,
        model,
        rag_lock,
        doc_id: str,
        *,
        delete_file: bool = False,
    ) -> dict[str, Any]:
        self._size_cache.clear()
        resolved_id = self._normalize_doc_id(doc_id)
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        meta = papers.get(resolved_id, {})
        local_files = self._local_file_map()
        file_name = self._record_file_name(meta)
        path = local_files.get(file_name.lower()) if file_name else None

        with self._lock:
            known = resolved_id in papers or resolved_id in (self._registry.get("documents") or {})
        if not known:
            raise HTTPException(status_code=404, detail="文献不存在")

        deleted_vectors: dict[str, int] = {}
        from app.services.reading_cache import reading_result_cache  # 局部导入避免循环依赖

        reading_result_cache.invalidate(resolved_id)
        with rag_lock:
            deleted_vectors = retriever.delete_document_vectors(resolved_id)
            self._sync_runtime_indexes(model)

        file_deleted = False
        if delete_file and path is not None:
            resolved_path = self._resolve_corpus_path(path)
            try:
                resolved_path.unlink()
                file_deleted = True
            except OSError as exc:
                logger.warning(f"删除文献源文件失败 {resolved_path}: {exc}")
                raise HTTPException(status_code=500, detail="删除源文件失败") from exc

        self._detach_corpus_file(model, file_name)

        removed_metadata = False
        with self._lock:
            if resolved_id in (self._registry.get("documents") or {}):
                self._registry["documents"].pop(resolved_id, None)
                removed_metadata = True
            if file_name:
                cache = self._registry.get("hash_cache") or {}
                for key in [key for key in cache if key.startswith(f"{file_name.lower()}|")]:
                    cache.pop(key, None)
            self._save_registry_locked()

        return {
            "ok": True,
            "doc_id": resolved_id,
            "deleted_vectors": deleted_vectors,
            "deleted_file": file_deleted,
            "removed_metadata": removed_metadata,
        }

    @staticmethod
    def _docling_models_ready() -> bool:
        try:
            from app.core.docling_extractor import docling_artifacts_ready

            return docling_artifacts_ready()
        except Exception:  # noqa: BLE001 - 探测失败按未就绪处理
            return False

    def reindex_document(self, model, rag_lock, doc_id: str) -> dict[str, Any]:
        """重建单篇文献索引。

        先完成解析/分块（不触碰现有索引），再在锁内删除旧向量并写入新索引；
        若解析失败（例如 Docling 模型离线不可用），退化为用已入库分块重新向量化，
        避免出现“重建失败但索引被清空”的数据丢失。
        """
        self._size_cache.clear()
        resolved_id = self._normalize_doc_id(doc_id)
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        meta: dict[str, Any] = papers.get(resolved_id, {})
        file_name = self._record_file_name(meta) if meta else ""

        path = self._local_file_map().get(file_name.lower()) if file_name else None
        if path is None:
            # 索引被清空的文献在论文层已不存在，这里按 doc_id 反查语料文件，允许从源文件重建。
            local_files = self._local_file_map()
            for name, candidate in local_files.items():
                if (self._doc_hash_for_file(candidate) or "") == resolved_id:
                    path = candidate
                    file_name = name
                    break
        if path is None:
            raise HTTPException(status_code=404, detail="未找到该文献的索引记录或源文件，无法重建")

        new_doc_hash = self._doc_hash_for_file(path) or resolved_id
        rag = getattr(model, "rag", model)
        document_service = getattr(rag, "_document_service", None)

        # 1) 先分块，失败不影响既有索引
        chunk_items: list[dict[str, Any]] = []
        rebuild_mode = "parse"
        parse_error: str | None = None
        allow_parse = resolved_id not in papers or self._docling_models_ready()
        if document_service is not None and allow_parse:
            try:
                chunk_items = document_service.build_doc_chunks(
                    doc_file=str(path),
                    doc_hash=new_doc_hash,
                )
            except Exception as exc:  # noqa: BLE001 - 解析失败需降级而不是中断
                parse_error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"重建索引时解析失败，尝试复用已入库分块: {path} -> {parse_error}")
        elif resolved_id in papers:
            parse_error = "Docling 模型未缓存，改用已入库分块重新向量化"

        if not chunk_items:
            chunk_items = retriever.export_document_chunks(resolved_id)
            if chunk_items:
                rebuild_mode = "reembed"
                new_doc_hash = resolved_id
            else:
                detail = "源文件解析失败，且没有可复用的已入库分块，索引未改动"
                if parse_error:
                    detail = f"{detail}（{parse_error}）"
                raise HTTPException(status_code=500, detail=detail)

        # 2) 锁内替换索引
        before = retriever.get_index_counts()
        with rag_lock:
            retriever.delete_document_vectors(resolved_id)
            retriever.index_document(
                doc_hash=new_doc_hash,
                doc_file=str(path),
                chunk_items=chunk_items,
            )
            index_service = getattr(rag, "_index_service", None)
            if index_service is not None:
                index_service.merge_corpus_files([str(path)])
            self._sync_runtime_indexes(model)
        after = retriever.get_index_counts()
        # 章节正文与表格拆分变化后，旧的精读结果不再可信。
        from app.services.reading_cache import reading_result_cache  # 局部导入避免循环依赖

        reading_result_cache.invalidate(resolved_id)
        reading_result_cache.invalidate(new_doc_hash)

        migrated = bool(new_doc_hash) and new_doc_hash != resolved_id
        if migrated:
            with self._lock:
                entry = self._entry_locked(resolved_id)
                if entry:
                    self._registry["documents"].pop(resolved_id, None)
                    self._save_entry_locked(new_doc_hash, entry)
                self._save_registry_locked()

        return {
            "ok": True,
            "doc_id": new_doc_hash or resolved_id,
            "previous_doc_id": resolved_id,
            "metadata_migrated": migrated,
            "mode": rebuild_mode,
            "parse_error": parse_error,
            "before": before,
            "after": after,
        }

    def index_pending(self, model, rag_lock) -> dict[str, Any]:
        self._size_cache.clear()
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        indexed_names = {
            self._record_file_name(meta).lower()
            for meta in papers.values()
            if self._record_file_name(meta)
        }
        pending_paths = [
            path for name, path in self._local_file_map().items() if name not in indexed_names
        ]
        if not pending_paths:
            return {"ok": True, "indexed": 0, "message": "没有待索引的文献"}

        before = retriever.get_index_counts()
        with rag_lock:
            model.add_corpus([str(path) for path in pending_paths], persist_files=True)
            self._sync_runtime_indexes(model)
        after = retriever.get_index_counts()

        new_papers = self._paper_records(retriever)
        new_hashes = set(new_papers) - set(papers)
        with self._lock:
            for doc_hash in new_hashes:
                if doc_hash in (self._registry.get("documents") or {}):
                    continue
                self._save_entry_locked(doc_hash, {"tags": [], "note": "", "favorite": False})
            self._save_registry_locked()

        return {
            "ok": True,
            "indexed": len(new_hashes),
            "requested": len(pending_paths),
            "before": before,
            "after": after,
            "doc_ids": sorted(new_hashes),
        }

    # ------------------------------------------------------------------
    # 索引一致性扫描 / 全库修复
    # ------------------------------------------------------------------
    @staticmethod
    def _meta_text(meta: dict[str, Any], *keys: str) -> str:
        for key in keys:
            value = meta.get(key)
            if isinstance(value, (list, tuple)):
                text = ", ".join(str(item).strip() for item in value if str(item).strip())
            else:
                text = str(value or "").strip()
            if text:
                return text
        return ""

    def _meta_title(self, meta: dict[str, Any]) -> str:
        return self._meta_text(meta, "paper_title", "title")

    @staticmethod
    def _as_optional_int(value: Any) -> int | None:
        if value in (None, "", 0, "0"):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _vector_counts(self, retriever, papers: dict[str, dict[str, Any]]) -> dict[str, dict[str, int]]:
        """读取章节/元素层实际条数；旧检索器没有批量接口时按单篇回退。"""
        getter = getattr(retriever, "get_document_vector_counts", None)
        if callable(getter):
            raw = getter() or {}
            return {
                "section": dict(raw.get("section") or {}),
                "element": dict(raw.get("element") or {}),
            }
        counts: dict[str, dict[str, int]] = {"section": {}, "element": {}}
        for doc_hash in papers:
            counts["section"][doc_hash] = len(retriever.list_section_records(doc_hash))
            lister = getattr(retriever, "list_element_records", None)
            if callable(lister):
                counts["element"][doc_hash] = len(lister(doc_hash))
        return counts

    def _scan_index_health(self, model) -> dict[str, Any]:
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        local_files = self._local_file_map()
        with self._lock:
            registry_docs = {
                key: dict(value) for key, value in (self._registry.get("documents") or {}).items()
            }

        local_hash_paths: dict[str, list[Path]] = {}
        for path in local_files.values():
            doc_hash = self._doc_hash_for_file(path)
            if doc_hash:
                local_hash_paths.setdefault(doc_hash, []).append(path)

        indexed_names = {
            self._record_file_name(meta).lower()
            for meta in papers.values()
            if self._record_file_name(meta)
        }
        pending_paths: list[Path] = []
        renamed_copies: list[dict[str, Any]] = []
        for name, path in local_files.items():
            parent_hash = next(
                (doc_hash for doc_hash, paths in local_hash_paths.items() if path in paths),
                "",
            )
            if name in indexed_names:
                continue
            if parent_hash and parent_hash in papers:
                renamed_copies.append(
                    {
                        "file_name": path.name,
                        "doc_id": parent_hash,
                        "reason": "同一文档哈希已索引，但本地文件名与索引文件名不一致",
                    }
                )
                continue
            pending_paths.append(path)

        counts = self._vector_counts(retriever, papers)
        broken: list[dict[str, Any]] = []
        hash_changed: list[dict[str, Any]] = []
        missing_source: list[dict[str, Any]] = []
        broken_docs: list[str] = []
        hash_changed_docs: list[str] = []

        for doc_hash, meta in papers.items():
            file_name = self._record_file_name(meta)
            path = local_files.get(file_name.lower()) if file_name else None
            title = self._meta_title(meta) or Path(file_name).stem or doc_hash

            if path is None:
                if file_name:
                    missing_source.append(
                        {
                            "doc_id": doc_hash,
                            "title": title,
                            "file_name": file_name,
                            "reason": "论文层有索引记录，但源文件不在本地语料目录",
                        }
                    )
            else:
                current_hash = self._doc_hash_for_file(path)
                if current_hash and current_hash != doc_hash:
                    hash_changed.append(
                        {
                            "doc_id": doc_hash,
                            "title": title,
                            "file_name": file_name,
                            "current_hash": current_hash,
                            "reason": "同名源文件内容已变化，索引仍指向旧文档哈希",
                        }
                    )
                    hash_changed_docs.append(doc_hash)

            expected_sections = int(meta.get("section_count") or 0)
            expected_elements = int(meta.get("chunk_count") or 0)
            actual_sections = int(counts["section"].get(doc_hash, 0))
            actual_elements = int(counts["element"].get(doc_hash, 0))
            reasons: list[str] = []
            if expected_sections and actual_sections == 0:
                reasons.append("章节层为空")
            elif expected_sections and actual_sections < expected_sections:
                reasons.append(f"章节层缺失 {expected_sections - actual_sections}/{expected_sections}")
            if expected_elements and actual_elements == 0:
                reasons.append("元素层为空")
            elif expected_elements and actual_elements < expected_elements:
                reasons.append(
                    f"元素层缺失 {expected_elements - actual_elements}/{expected_elements}"
                )
            if reasons:
                broken.append(
                    {
                        "doc_id": doc_hash,
                        "title": title,
                        "file_name": file_name,
                        "expected_sections": expected_sections,
                        "actual_sections": actual_sections,
                        "expected_elements": expected_elements,
                        "actual_elements": actual_elements,
                        "reason": "；".join(reasons),
                    }
                )
                broken_docs.append(doc_hash)

        vector_hashes = set(counts["section"]) | set(counts["element"])
        orphan_hashes = sorted(vector_hashes - set(papers))
        orphan_vectors = []
        for doc_hash in orphan_hashes:
            orphan_vectors.append(
                {
                    "doc_id": doc_hash,
                    "section_vectors": int(counts["section"].get(doc_hash, 0)),
                    "element_vectors": int(counts["element"].get(doc_hash, 0)),
                    "reason": "章节/元素层存在向量，但论文层没有对应记录",
                }
            )

        orphan_registry = [
            {
                "doc_id": doc_hash,
                "title": str(entry.get("title") or ""),
                "reason": "登记表有条目，但既没有索引记录，也没有可对应的本地文件",
            }
            for doc_hash, entry in registry_docs.items()
            if doc_hash not in papers and doc_hash not in local_hash_paths
        ]

        duplicate_files = []
        for doc_hash, paths in local_hash_paths.items():
            if len(paths) > 1:
                duplicate_files.append(
                    {
                        "doc_id": doc_hash,
                        "file_names": sorted(path.name for path in paths),
                        "reason": "多个本地文件的文档哈希相同",
                    }
                )

        return {
            "papers": len(papers),
            "local_files": len(local_files),
            "pending": [
                {
                    "file_name": path.name,
                    "doc_id": self._doc_hash_for_file(path),
                    "reason": "本地文件尚未建立索引",
                }
                for path in pending_paths
            ],
            "broken": broken,
            "hash_changed": hash_changed,
            "missing_source": missing_source,
            "orphan_vectors": orphan_vectors,
            "orphan_registry": orphan_registry,
            "renamed_copies": renamed_copies,
            "duplicate_files": duplicate_files,
            "_pending_paths": pending_paths,
            "_broken_docs": broken_docs,
            "_hash_changed_docs": hash_changed_docs,
            "_orphan_hashes": orphan_hashes,
        }

    @staticmethod
    def _public_index_health(health: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in health.items() if not key.startswith("_")}

    def index_report(self, model) -> dict[str, Any]:
        """只扫描不修复，返回全库索引一致性报告。"""
        health = self._scan_index_health(model)
        return {
            "ok": True,
            "checked": {
                "papers": health["papers"],
                "local_files": health["local_files"],
            },
            "counts": {
                "pending": len(health["pending"]),
                "broken": len(health["broken"]),
                "hash_changed": len(health["hash_changed"]),
                "missing_source": len(health["missing_source"]),
                "orphan_vectors": len(health["orphan_vectors"]),
                "orphan_registry": len(health["orphan_registry"]),
                "renamed_copies": len(health["renamed_copies"]),
                "duplicate_files": len(health["duplicate_files"]),
            },
            "report": self._public_index_health(health),
            "updated_at": int(time.time() * 1000),
        }

    def repair_index(self, model, rag_lock, *, dry_run: bool = False) -> dict[str, Any]:
        """全库修复缺失索引。

        处理顺序：
        1. 补齐本地存在但尚未索引的文件；
        2. 重建章节/元素层缺失或与论文层计数不一致的文档；
        3. 重建同名源文件哈希已变化的文档，并迁移登记表；
        4. 清理论文层已不存在、但章节/元素层残留的孤立向量。

        源文件缺失的文献无法凭空重建，只进入报告，不做破坏性操作。
        """
        self._size_cache.clear()
        health = self._scan_index_health(model)
        before = self._require_retriever(model).get_index_counts()
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "before": before,
                "after": before,
                "report": self._public_index_health(health),
                "actions": [],
            }

        actions: list[dict[str, Any]] = []
        indexed_pending = 0
        pending_paths = health["_pending_paths"]
        if pending_paths:
            try:
                model.add_corpus([str(path) for path in pending_paths], persist_files=True)
                self._sync_runtime_indexes(model)
                indexed_pending = len(pending_paths)
                actions.append(
                    {
                        "action": "index_pending",
                        "status": "ok",
                        "count": indexed_pending,
                        "detail": "已提交 "
                        + "、".join(path.name for path in pending_paths[:5])
                        + ("…" if len(pending_paths) > 5 else ""),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 单个阶段失败不应中断全库修复
                logger.warning(f"修复索引时补齐待索引文件失败: {exc}")
                actions.append(
                    {
                        "action": "index_pending",
                        "status": "failed",
                        "count": len(pending_paths),
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )

        repair_docs: list[str] = []
        for doc_hash in health["_broken_docs"]:
            if doc_hash not in repair_docs:
                repair_docs.append(doc_hash)
        for doc_hash in health["_hash_changed_docs"]:
            if doc_hash not in repair_docs:
                repair_docs.append(doc_hash)

        reindexed = 0
        for doc_hash in repair_docs:
            try:
                result = self.reindex_document(model, rag_lock, doc_hash)
                reindexed += 1
                actions.append(
                    {
                        "action": "reindex",
                        "status": "ok",
                        "doc_id": result.get("doc_id"),
                        "previous_doc_id": doc_hash,
                        "mode": result.get("mode"),
                        "detail": result.get("parse_error") or "",
                    }
                )
            except HTTPException as exc:
                actions.append(
                    {
                        "action": "reindex",
                        "status": "failed",
                        "doc_id": doc_hash,
                        "detail": str(exc.detail),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 逐篇记录失败原因
                logger.warning(f"修复索引时重建失败 {doc_hash}: {exc}")
                actions.append(
                    {
                        "action": "reindex",
                        "status": "failed",
                        "doc_id": doc_hash,
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )

        retriever = self._require_retriever(model)
        current_papers = self._paper_records(retriever)
        current_counts = self._vector_counts(retriever, current_papers)
        current_orphans = sorted(
            (set(current_counts["section"]) | set(current_counts["element"])) - set(current_papers)
        )
        removed_orphans = 0
        if current_orphans:
            try:
                with rag_lock:
                    for doc_hash in current_orphans:
                        retriever.delete_document_vectors(doc_hash)
                    self._sync_runtime_indexes(model)
                removed_orphans = len(current_orphans)
                actions.append(
                    {
                        "action": "delete_orphan_vectors",
                        "status": "ok",
                        "count": removed_orphans,
                        "doc_ids": current_orphans,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - 记录失败但保留其他修复结果
                logger.warning(f"修复索引时清理孤立向量失败: {exc}")
                actions.append(
                    {
                        "action": "delete_orphan_vectors",
                        "status": "failed",
                        "count": len(current_orphans),
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )

        after = retriever.get_index_counts()
        final_health = self._scan_index_health(model)
        return {
            "ok": True,
            "dry_run": False,
            "before": before,
            "after": after,
            "indexed_pending": indexed_pending,
            "reindexed": reindexed,
            "removed_orphan_vector_docs": removed_orphans,
            "report": self._public_index_health(final_health),
            "actions": actions,
            "updated_at": int(time.time() * 1000),
        }

    # ------------------------------------------------------------------
    # 去重 / 元数据回填
    # ------------------------------------------------------------------
    @staticmethod
    def _title_fingerprint(title: str) -> str:
        text = unicodedata.normalize("NFKC", str(title or "")).casefold()
        text = re.sub(r"(?i)\barxiv\s*:?\s*\d{4}\.\d{4,5}(v\d+)?\b", " ", text)
        text = re.sub(r"\b(?:preprint|working paper|draft)\b", " ", text)
        text = re.sub(r"[\W_]+", " ", text)
        return " ".join(text.split())

    @staticmethod
    def _entry_completeness(entry: dict[str, Any], item: dict[str, Any]) -> int:
        score = 0
        for key in ("authors", "year", "venue", "note"):
            if item.get(key) not in (None, "", []):
                score += 1
        score += min(len(item.get("tags") or []), 3)
        if item.get("has_abstract"):
            score += 1
        if item.get("page_count"):
            score += 1
        return score

    @staticmethod
    def _resolve_tag_llm(model):
        """从运行时对象上解析可用于标签生成的 LLM。"""
        rag = getattr(model, "rag", None)
        llm = getattr(rag, "llm", None) if rag is not None else None
        if llm is None:
            llm = getattr(model, "llm", None)
        return llm

    @staticmethod
    def _message_content(response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or ""))
                else:
                    parts.append(str(item))
            return "".join(parts)
        return str(content or "")

    @staticmethod
    def _tag_metadata_signature(entry: dict[str, Any]) -> str:
        payload = {
            key: entry.get(key) or ""
            for key in ("title", "authors", "year", "venue", "abstract")
        }
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    def _should_generate_tags(self, entry: dict[str, Any]) -> bool:
        """人工标签不覆盖；自动标签在元数据变化或缺失时重新生成。"""
        source = str(entry.get("tags_source") or "").strip().lower()
        if source == "manual":
            return False
        tags = entry.get("tags") or []
        if not tags:
            return True
        if source != "llm":
            return False
        return str(entry.get("tags_metadata_hash") or "") != self._tag_metadata_signature(entry)

    @staticmethod
    def _parse_tags_response(raw_text: str, allowed_ids: set[str]) -> dict[str, list[str]]:
        text = str(raw_text or "").strip()
        if not text:
            return {}
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        data: Any = None
        for opener, closer in (("[", "]"), ("{", "}")):
            start = text.find(opener)
            end = text.rfind(closer)
            if start >= 0 and end > start:
                try:
                    data = json.loads(text[start : end + 1])
                    break
                except json.JSONDecodeError:
                    continue
        if data is None:
            return {}

        items: list[Any]
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = []
            for key in ("items", "documents", "results", "data"):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
            if not items:
                items = [
                    {"doc_id": doc_id, "tags": tags}
                    for doc_id, tags in data.items()
                    if doc_id in allowed_ids
                ]
        else:
            return {}

        generic_tags = {
            "论文",
            "文献",
            "研究",
            "方法",
            "实验",
            "paper",
            "papers",
            "research",
            "method",
            "methods",
        }
        parsed: dict[str, list[str]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id") or item.get("id") or "").strip()
            if doc_id not in allowed_ids:
                continue
            tags = item.get("tags") or item.get("标签") or []
            if isinstance(tags, str):
                tags = [tags]
            normalized = [
                tag
                for tag in KbService._normalize_tags(tags)
                if tag.strip().lower() not in generic_tags
            ][:5]
            if normalized:
                parsed[doc_id] = normalized
        return parsed

    def _generate_tags_with_llm(
        self, model, candidates: list[tuple[str, dict[str, Any]]]
    ) -> tuple[dict[str, list[str]], str | None]:
        """一次批量生成候选文献的主题标签；失败时返回空结果和错误信息。"""
        if not candidates:
            return {}, None
        llm = self._resolve_tag_llm(model)
        if llm is None:
            return {}, "未找到可用的生成模型，标签未生成"

        payload = []
        for doc_hash, entry in candidates:
            payload.append(
                {
                    "doc_id": doc_hash,
                    "title": str(entry.get("title") or "").strip(),
                    "authors": str(entry.get("authors") or "").strip(),
                    "year": entry.get("year"),
                    "venue": str(entry.get("venue") or "").strip(),
                    "abstract": str(entry.get("abstract") or "").strip()[:900],
                }
            )

        messages = [
            SystemMessage(content=LLM_TAG_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ]
        try:
            response = llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - 单个模型调用失败不应中断元数据维护
            logger.warning(f"LLM 标签生成失败: {type(exc).__name__}: {exc}")
            return {}, f"{type(exc).__name__}: {exc}"

        tags_by_id = self._parse_tags_response(
            self._message_content(response),
            {doc_hash for doc_hash, _ in candidates},
        )
        if not tags_by_id:
            logger.warning("LLM 标签生成返回内容无法解析")
        return tags_by_id, None

    def _apply_generated_tags(self, entry: dict[str, Any], tags: list[str]) -> bool:
        normalized = self._normalize_tags(tags)[:5]
        if not normalized:
            return False
        changed = False
        if self._normalize_tags(entry.get("tags") or []) != normalized:
            entry["tags"] = normalized
            changed = True
        signature = self._tag_metadata_signature(entry)
        if entry.get("tags_source") != "llm":
            entry["tags_source"] = "llm"
            changed = True
        if entry.get("tags_metadata_hash") != signature:
            entry["tags_metadata_hash"] = signature
            changed = True
        if changed:
            entry["tags_generated_at"] = int(time.time() * 1000)
        return changed

    def _enrich_entry(
        self,
        entry: dict[str, Any],
        meta: dict[str, Any],
        source_metadata: dict[str, Any] | None = None,
    ) -> bool:
        """用论文层索引和 PDF 首屏回填登记表缺失字段，返回是否有改动。"""
        changed = False
        now_ms = int(time.time() * 1000)
        source_metadata = source_metadata or {}
        meta_title = self._meta_title(meta)

        title = str(entry.get("title") or "").strip()
        title_source = str(entry.get("title_source") or "").strip()
        if meta_title and (not title or title_source == "filename"):
            entry["title"] = meta_title
            entry["title_source"] = "index"
            changed = True

        author_value = self._meta_text(meta, "authors") or str(
            source_metadata.get("authors") or ""
        ).strip()
        current_authors = str(entry.get("authors") or "").strip()
        auto_source = str(entry.get("metadata_source") or "").strip() == "pdf_first_page"
        if author_value and (not current_authors or (auto_source and current_authors != author_value)):
            entry["authors"] = author_value
            changed = True

        venue_value = self._meta_text(meta, "venue", "journal", "conference") or str(
            source_metadata.get("venue") or ""
        ).strip()
        current_venue = str(entry.get("venue") or "").strip()
        if venue_value and (not current_venue or (auto_source and current_venue != venue_value)):
            entry["venue"] = venue_value
            changed = True

        if entry.get("year") in (None, "", 0) or auto_source:
            year = self._as_optional_int(meta.get("year"))
            if year is None:
                year = self._as_optional_int(source_metadata.get("year"))
            if year is not None and entry.get("year") != year:
                entry["year"] = year
                changed = True

        if source_metadata.get("metadata_source") and (
            not entry.get("metadata_source") or auto_source
        ):
            entry["metadata_source"] = source_metadata["metadata_source"]
            changed = changed or not auto_source

        for field in ("page_count", "section_count", "chunk_count"):
            if entry.get(field) in (None, "", 0):
                value = self._as_optional_int(meta.get(field))
                if value is not None:
                    entry[field] = value
                    changed = True

        if not str(entry.get("file_name") or "").strip():
            file_name = self._record_file_name(meta)
            if file_name:
                entry["file_name"] = file_name
                changed = True

        abstract = str(meta.get("abstract") or "").strip()
        if abstract and not str(entry.get("abstract") or "").strip():
            entry["abstract"] = abstract
            changed = True
        if abstract and not entry.get("has_abstract"):
            entry["has_abstract"] = True
            changed = True

        if changed:
            entry["metadata_enriched_at"] = now_ms
        return changed

    @staticmethod
    def _merge_entry_fields(
        canonical: dict[str, Any], duplicate: dict[str, Any], duplicate_id: str
    ) -> int:
        """把重复条目的缺失字段、标签、收藏与备注合并到主条目。"""
        filled = 0
        for field in ("authors", "year", "venue", "note", "abstract"):
            if canonical.get(field) in (None, "", [], 0) and duplicate.get(field) not in (
                None,
                "",
                [],
                0,
            ):
                canonical[field] = duplicate[field]
                filled += 1
        if not canonical.get("has_abstract") and duplicate.get("has_abstract"):
            canonical["has_abstract"] = True
            filled += 1

        existing_tags = list(canonical.get("tags") or [])
        tag_keys = {str(tag).strip().lower() for tag in existing_tags}
        tags_added = False
        for tag in duplicate.get("tags") or []:
            tag = str(tag).strip()
            if tag and tag.lower() not in tag_keys:
                existing_tags.append(tag)
                tag_keys.add(tag.lower())
                tags_added = True
                filled += 1
        canonical["tags"] = existing_tags
        if tags_added:
            canonical["tags_source"] = "manual"
            canonical.pop("tags_metadata_hash", None)
            canonical.pop("tags_generated_at", None)

        if duplicate.get("favorite") and not canonical.get("favorite"):
            canonical["favorite"] = True
            filled += 1
        canonical.setdefault("created_at", duplicate.get("created_at") or int(time.time() * 1000))
        if duplicate.get("created_at"):
            canonical["created_at"] = min(
                int(canonical.get("created_at") or duplicate["created_at"]),
                int(duplicate["created_at"]),
            )
        if duplicate.get("updated_at"):
            canonical["updated_at"] = max(
                int(canonical.get("updated_at") or 0), int(duplicate["updated_at"])
            )
        merged_from = list(canonical.get("merged_from") or [])
        if duplicate_id not in merged_from:
            merged_from.append(duplicate_id)
        canonical["merged_from"] = merged_from
        canonical["merged_at"] = int(time.time() * 1000)
        return filled

    def dedupe_and_enrich(self, model, rag_lock, *, delete_duplicates: bool = True) -> dict[str, Any]:
        """按规范化标题去重，回填元数据，并用 LLM 生成主题标签。

        安全边界：
        - 只有“同一文件名、主条目的文档哈希与当前源文件一致”的重复索引才物理删除；
        - 标题相同但文件名不同、无法证明是同一文件的条目只合并元数据，保留索引并报告冲突；
        - 始终不删除源文件；
        - 只覆盖缺失的自动标签或元数据已变化的自生成标签，人工标签不会被覆盖。
        """
        self._size_cache.clear()
        retriever = self._require_retriever(model)
        papers = self._paper_records(retriever)
        local_files = self._local_file_map()
        local_hash_by_name = {
            name: self._doc_hash_for_file(path) for name, path in local_files.items()
        }
        items = self._collect_items(model)
        public_items = [self._public_item(item, with_abstract=True) for item in items]

        with self._lock:
            registry_docs = {
                key: dict(value) for key, value in (self._registry.get("documents") or {}).items()
            }
            enriched_ids: set[str] = set()
            filled_fields: dict[str, int] = {}
            tag_candidates: list[tuple[str, dict[str, Any]]] = []
            for _doc_hash, meta in papers.items():
                entry = registry_docs.setdefault(_doc_hash, {})
                file_name = self._record_file_name(meta)
                path = local_files.get(file_name.lower()) if file_name else None
                source_metadata = self._source_metadata(path)
                before_keys = {
                    key: entry.get(key)
                    for key in (
                        "title",
                        "authors",
                        "year",
                        "venue",
                        "page_count",
                        "abstract",
                        "has_abstract",
                    )
                }
                changed = self._enrich_entry(entry, meta, source_metadata)
                if changed:
                    enriched_ids.add(_doc_hash)
                    for key, old_value in before_keys.items():
                        if entry.get(key) != old_value:
                            filled_fields[key] = filled_fields.get(key, 0) + 1
                if self._should_generate_tags(entry):
                    tag_candidates.append((_doc_hash, entry))

        # 模型调用放在锁外，避免网络请求阻塞登记表读取；标签只基于已回填的元数据生成。
        tags_by_id, tag_error = self._generate_tags_with_llm(model, tag_candidates)
        tags_generated = 0
        with self._lock:
            for _doc_hash, entry in tag_candidates:
                before_tags = self._normalize_tags(entry.get("tags") or [])
                tags = tags_by_id.get(_doc_hash) or []
                if not tags:
                    continue
                if self._apply_generated_tags(entry, tags):
                    enriched_ids.add(_doc_hash)
                if self._normalize_tags(entry.get("tags") or []) != before_tags:
                    tags_generated += 1
                    filled_fields["tags"] = filled_fields.get("tags", 0) + 1
            for _doc_hash in enriched_ids:
                entry = registry_docs.get(_doc_hash)
                if entry is not None:
                    self._save_entry_locked(_doc_hash, entry)
            self._save_registry_locked()
            enriched_documents = len(enriched_ids)

        groups: dict[str, list[dict[str, Any]]] = {}
        for item in public_items:
            key = self._title_fingerprint(item.get("title") or "")
            if len(key) < 3:
                continue
            groups.setdefault(key, []).append(item)

        duplicate_groups = [group for group in groups.values() if len(group) > 1]
        metadata_merged = 0
        duplicates_removed = 0
        conflicts: list[dict[str, Any]] = []
        group_reports: list[dict[str, Any]] = []
        for group in duplicate_groups:
            canonical_item = max(
                group,
                key=lambda item: (
                    bool(
                        local_hash_by_name.get(str(item.get("file_name") or "").lower())
                        == item.get("doc_id")
                    ),
                    bool(item.get("indexed") and item.get("file_exists")),
                    bool(item.get("indexed")),
                    self._entry_completeness({}, item),
                    int(item.get("page_count") or 0),
                    int(item.get("section_count") or 0),
                    int(item.get("updated_at") or 0),
                    str(item.get("doc_id") or ""),
                ),
            )
            canonical_id = str(canonical_item.get("doc_id") or "")
            canonical_file_name = str(canonical_item.get("file_name") or "").lower()
            group_report: dict[str, Any] = {
                "title": canonical_item.get("title"),
                "canonical_doc_id": canonical_id,
                "members": [item.get("doc_id") for item in group],
                "removed": [],
                "kept": [],
            }
            with self._lock:
                canonical_entry = self._entry_locked(canonical_id)
                for item in group:
                    duplicate_id = str(item.get("doc_id") or "")
                    if duplicate_id == canonical_id:
                        continue
                    duplicate_entry = self._entry_locked(duplicate_id)
                    metadata_merged += self._merge_entry_fields(
                        canonical_entry, duplicate_entry, duplicate_id
                    )

                    safe_to_delete = bool(
                        delete_duplicates
                        and item.get("indexed")
                        and canonical_item.get("indexed")
                        and str(item.get("file_name") or "").lower() == canonical_file_name
                        and local_hash_by_name.get(canonical_file_name) == canonical_id
                    )
                    if safe_to_delete:
                        try:
                            with rag_lock:
                                retriever.delete_document_vectors(duplicate_id)
                                self._sync_runtime_indexes(model)
                            self._registry.setdefault("documents", {}).pop(duplicate_id, None)
                            duplicates_removed += 1
                            group_report["removed"].append(duplicate_id)
                        except Exception as exc:  # noqa: BLE001 - 单个重复条目删除失败需保留报告
                            logger.warning(f"去重时删除重复索引失败 {duplicate_id}: {exc}")
                            conflicts.append(
                                {
                                    "doc_id": duplicate_id,
                                    "title": item.get("title"),
                                    "reason": f"删除重复索引失败：{type(exc).__name__}: {exc}",
                                }
                            )
                            group_report["kept"].append(duplicate_id)
                    else:
                        group_report["kept"].append(duplicate_id)
                        if item.get("indexed"):
                            conflicts.append(
                                {
                                    "doc_id": duplicate_id,
                                    "title": item.get("title"),
                                    "reason": "标题相同但文件名或源文件无法证明为同一文档，仅合并元数据、保留索引",
                                }
                            )
                self._save_entry_locked(canonical_id, canonical_entry)
                self._save_registry_locked()
            if group_report["removed"] or len(group_report["members"]) > 1:
                group_reports.append(group_report)

        after_items = self._collect_items(model)
        return {
            "ok": True,
            "enriched_documents": enriched_documents,
            "filled_fields": filled_fields,
            "tags_generated": tags_generated,
            "tag_generation": {
                "requested": len(tag_candidates),
                "generated": tags_generated,
                "error": tag_error,
            },
            "duplicate_groups": len(duplicate_groups),
            "duplicates_removed": duplicates_removed,
            "metadata_merged": metadata_merged,
            "conflicts": conflicts,
            "groups": group_reports,
            "before_total": len(public_items),
            "after_total": len(after_items),
            "updated_at": int(time.time() * 1000),
        }

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    EXPORT_COLUMNS = (
        ("doc_id", "文档哈希"),
        ("title", "标题"),
        ("file_name", "文件名"),
        ("authors", "作者"),
        ("year", "年份"),
        ("venue", "期刊/会议"),
        ("tags", "标签"),
        ("note", "备注"),
        ("favorite", "收藏"),
        ("status", "状态"),
        ("section_count", "章节数"),
        ("chunk_count", "片段数"),
        ("page_count", "页数"),
        ("size_bytes", "字节大小"),
    )

    def export_payload(self, model, fmt: str = "csv") -> tuple[str, str, str]:
        resolved_format = (fmt or "csv").strip().lower()
        if resolved_format not in ("csv", "json"):
            raise HTTPException(status_code=400, detail="format 仅支持 csv 或 json")

        items = self._sort_items(self._collect_items(model), "title")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if resolved_format == "json":
            payload = {
                "exported_at": int(time.time() * 1000),
                "count": len(items),
                "documents": [self._public_item(item, with_abstract=True) for item in items],
            }
            content = json.dumps(payload, ensure_ascii=False, indent=2)
            return content, "application/json", f"chatsr_kb_{stamp}.json"

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([label for _key, label in self.EXPORT_COLUMNS])
        for item in items:
            writer.writerow(
                [self._export_cell(item.get(key)) for key, _label in self.EXPORT_COLUMNS]
            )
        content = "\ufeff" + buffer.getvalue()
        return content, "text/csv; charset=utf-8", f"chatsr_kb_{stamp}.csv"

    @staticmethod
    def _export_cell(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "是" if value else "否"
        if isinstance(value, (list, tuple)):
            return " | ".join(str(item) for item in value)
        return str(value)

    def export_file(self, model, fmt: str = "csv") -> dict[str, Any]:
        content, _media_type, filename = self.export_payload(model, fmt)
        target_dir = self.export_dir
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(f"创建导出目录失败 {target_dir}: {exc}")
            raise HTTPException(status_code=500, detail="导出目录不可写") from exc
        target_path = target_dir / filename
        try:
            with open(target_path, "w", encoding="utf-8", newline="") as handle:
                handle.write(content)
        except OSError as exc:
            logger.warning(f"写导出文件失败 {target_path}: {exc}")
            raise HTTPException(status_code=500, detail="导出文件写入失败") from exc
        return {"ok": True, "path": str(target_path), "format": fmt}
