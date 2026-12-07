"""元数据补全面：LLM 主题标签、标题/年份回填、去重合并。

方法从 KbService 拆出，依赖 KbService.__init__ 建立的注册表、锁与缓存属性。"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.services.kb_constants import (
    LLM_TAG_SYSTEM_PROMPT,
)


class KbEnrichmentMixin:
    """元数据补全面：LLM 主题标签、标题/年份回填、去重合并。"""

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
            key: entry.get(key) or "" for key in ("title", "authors", "year", "venue", "abstract")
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

    def _parse_tags_response(self, raw_text: str, allowed_ids: set[str]) -> dict[str, list[str]]:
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
                tag for tag in self._normalize_tags(tags) if tag.strip().lower() not in generic_tags
            ][:5]
            if normalized:
                parsed[doc_id] = normalized
        return parsed

    def _generate_tags_with_llm(
        self, model, candidates: list[tuple[str, dict[str, Any]]]
    ) -> tuple[dict[str, list[str]], str | None]:
        """按批次生成候选文献的主题标签，避免大文献库单次提示词溢出。"""
        if not candidates:
            return {}, None
        llm = self._resolve_tag_llm(model)
        if llm is None:
            return {}, "未找到可用的生成模型，标签未生成"

        batch_size = 12
        merged_tags: dict[str, list[str]] = {}
        errors: list[str] = []
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            payload = [
                {
                    "doc_id": doc_hash,
                    "title": str(entry.get("title") or "").strip(),
                    "authors": str(entry.get("authors") or "").strip(),
                    "year": entry.get("year"),
                    "venue": str(entry.get("venue") or "").strip(),
                    "abstract": str(entry.get("abstract") or "").strip()[:900],
                }
                for doc_hash, entry in batch
            ]
            messages = [
                SystemMessage(content=LLM_TAG_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
            try:
                response = llm.invoke(messages)
            except Exception as exc:  # noqa: BLE001 - 单批失败不应中断元数据维护
                logger.warning(f"LLM 标签生成失败: {type(exc).__name__}: {exc}")
                errors.append(f"{type(exc).__name__}: {exc}")
                continue
            parsed = self._parse_tags_response(
                self._message_content(response),
                {doc_hash for doc_hash, _ in batch},
            )
            if not parsed:
                logger.warning("LLM 标签生成返回内容无法解析")
            merged_tags.update(parsed)

        return merged_tags, ("; ".join(errors[:2]) if errors and not merged_tags else None)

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

        author_value = (
            self._meta_text(meta, "authors") or str(source_metadata.get("authors") or "").strip()
        )
        current_authors = str(entry.get("authors") or "").strip()
        auto_source = str(entry.get("metadata_source") or "").strip() == "pdf_first_page"
        if author_value and (
            not current_authors or (auto_source and current_authors != author_value)
        ):
            entry["authors"] = author_value
            changed = True

        venue_value = (
            self._meta_text(meta, "venue", "journal", "conference")
            or str(source_metadata.get("venue") or "").strip()
        )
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

    def dedupe_and_enrich(
        self, model, rag_lock, *, delete_duplicates: bool = True
    ) -> dict[str, Any]:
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
            # 重新合并到实时登记表条目，防止覆盖锁外等待 LLM 期间并发提交的人工编辑。
            for _doc_hash in list(enriched_ids):
                snapshot = registry_docs.get(_doc_hash)
                if snapshot is None:
                    continue
                live_entry = self._entry_locked(_doc_hash)
                for field in (
                    "title",
                    "authors",
                    "year",
                    "venue",
                    "page_count",
                    "abstract",
                    "has_abstract",
                ):
                    if snapshot.get(field) and not live_entry.get(field):
                        live_entry[field] = snapshot[field]
                self._save_entry_locked(_doc_hash, live_entry)

            for _doc_hash, _candidate in tag_candidates:
                tags = tags_by_id.get(_doc_hash) or []
                if not tags:
                    continue
                live_entry = self._entry_locked(_doc_hash)
                if not self._should_generate_tags(live_entry):
                    continue
                before_tags = self._normalize_tags(live_entry.get("tags") or [])
                if self._apply_generated_tags(live_entry, tags):
                    enriched_ids.add(_doc_hash)
                    self._save_entry_locked(_doc_hash, live_entry)
                if self._normalize_tags(live_entry.get("tags") or []) != before_tags:
                    tags_generated += 1
                    filled_fields["tags"] = filled_fields.get("tags", 0) + 1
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
