"""文献库查询面：总览、列表筛选排序分页、范围解析与单篇详情。

方法从 KbService 拆出，依赖 KbService.__init__ 建立的注册表、锁与缓存属性。"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.core.document_metadata import extract_document_metadata
from app.core.document_title import extract_document_title
from app.services.kb_constants import (
    MAX_YEAR,
    MIN_YEAR,
    STATUS_FILE_MISSING,
    STATUS_INDEXED,
    STATUS_PENDING,
    VALID_SORTS,
    VALID_STATUS,
)


class KbListingMixin:
    """文献库查询面：总览、列表筛选排序分页、范围解析与单篇详情。"""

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
            "authors": str(entry.get("authors") or "").strip() or self._meta_text(meta, "authors"),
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
