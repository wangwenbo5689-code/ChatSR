"""索引体检面：统计向量数量、扫描坏索引/孤儿向量、体检报告与一键修复。

方法从 KbService 拆出，依赖 KbService.__init__ 建立的注册表、锁与缓存属性。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from loguru import logger


class KbIndexHealthMixin:
    """索引体检面：统计向量数量、扫描坏索引/孤儿向量、体检报告与一键修复。"""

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

    def _vector_counts(
        self, retriever, papers: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, int]]:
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
                reasons.append(
                    f"章节层缺失 {expected_sections - actual_sections}/{expected_sections}"
                )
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
                with rag_lock:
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
