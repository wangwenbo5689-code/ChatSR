"""文献库维护面：元数据更新、删除、重建索引、补索引与导出。

方法从 KbService 拆出，依赖 KbService.__init__ 建立的注册表、锁与缓存属性。"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from loguru import logger

from app.services.kb_constants import (
    MAX_AUTHORS_LENGTH,
    MAX_NOTE_LENGTH,
    MAX_TITLE_LENGTH,
    MAX_VENUE_LENGTH,
    MAX_YEAR,
    MIN_YEAR,
)


class KbMaintenanceMixin:
    """文献库维护面：元数据更新、删除、重建索引、补索引与导出。"""

    # 导出列顺序：(注册表字段, 表头文案)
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

    @staticmethod
    def _sync_runtime_indexes(model) -> None:
        index_service = getattr(model, "index_service", None) or getattr(
            model, "_index_service", None
        )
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
        if path is None:
            for candidate in local_files.values():
                if self._doc_hash_for_file(candidate) == resolved_id:
                    path = candidate
                    file_name = candidate.name
                    break

        with self._lock:
            known = (
                resolved_id in papers
                or resolved_id in (self._registry.get("documents") or {})
                or path is not None
            )
        if not known:
            raise HTTPException(status_code=404, detail="文献不存在")

        deleted_vectors: dict[str, int] = {}
        from app.services.reading_cache import (  # 局部导入避免循环依赖
            comparison_result_cache,
            reading_memory_cache,
            reading_result_cache,
        )

        reading_result_cache.invalidate(resolved_id)
        reading_memory_cache.invalidate(resolved_id)
        comparison_result_cache.invalidate(resolved_id)
        if resolved_id in papers:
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
            "file_name": file_name,
            "deleted_vectors": deleted_vectors,
            "deleted_file": file_deleted,
            "removed_metadata": removed_metadata,
        }

    def batch_delete_documents(
        self,
        model,
        rag_lock,
        doc_ids: list[str],
        *,
        delete_file: bool = False,
    ) -> dict[str, Any]:
        """批量删除文献索引及可选的本地源文件。"""
        unique_ids = list(dict.fromkeys(str(item or "").strip() for item in doc_ids if str(item or "").strip()))
        deleted_ids: list[str] = []
        deleted_file_count = 0
        failed: list[dict[str, str]] = []
        for doc_id in unique_ids:
            try:
                res = self.delete_document(model, rag_lock, doc_id, delete_file=delete_file)
                deleted_ids.append(res["doc_id"])
                if res.get("deleted_file"):
                    deleted_file_count += 1
            except HTTPException as exc:
                failed.append({"doc_id": doc_id, "detail": str(exc.detail or "删除失败")})
        return {
            "ok": True,
            "deleted_count": len(deleted_ids),
            "deleted_file_count": deleted_file_count,
            "deleted_ids": deleted_ids,
            "failed": failed,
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
        llm = getattr(rag, "llm", None)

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
                llm=llm,
            )
            index_service = getattr(rag, "index_service", None) or getattr(
                rag, "_index_service", None
            )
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
            text = " | ".join(str(item) for item in value)
        else:
            text = str(value)
        # 防止导出 CSV 在 Excel/Sheets 中触发公式注入
        if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
            return "'" + text
        return text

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
