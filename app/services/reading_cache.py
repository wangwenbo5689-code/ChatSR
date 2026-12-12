"""精读结果缓存、对比结果缓存与阅读记忆。

共用 `_TTLLRUCache` 线程安全 TTL+LRU 基类，避免三套缓存重复维护锁、过期清理与容量淘汰。
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any


def normalize_question(question: Any) -> str:
    """去掉空白、标点与大小写差异，让“重新发一遍”命中同一条缓存。"""
    text = "".join(str(question or "").split()).lower()
    return "".join(char for char in text if char.isalnum() or "\u4e00" <= char <= "\u9fff")


class _TTLLRUCache:
    """线程安全的通用 TTL + LRU 缓存基类（内部存储深拷贝隔离）。"""

    def __init__(self, *, ttl_seconds: int = 1800, max_entries: int = 64):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[Any, tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _prune(self, now: float) -> None:
        expired = [key for key, (deadline, _) in self._store.items() if deadline <= now]
        for key in expired:
            self._store.pop(key, None)

    def _get_raw(self, key: Any) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(entry[1])

    def _put_raw(self, key: Any, value: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            self._store[key] = (now + self.ttl, copy.deepcopy(value))
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def _clear_matching(self, predicate: Callable[[Any], bool] | None = None) -> int:
        with self._lock:
            if predicate is None:
                count = len(self._store)
                self._store.clear()
                return count
            keys = [key for key in self._store if predicate(key)]
            for key in keys:
                self._store.pop(key, None)
            return len(keys)


class ReadingResultCache(_TTLLRUCache):
    def __init__(self, *, ttl_seconds: int = 1800, max_entries: int = 64):
        super().__init__(ttl_seconds=ttl_seconds, max_entries=max_entries)

    @staticmethod
    def _key(doc_hash: Any, question: Any, mode: Any, skill_id: Any = "") -> tuple[str, str, str, str]:
        return (
            str(doc_hash or "").strip().lower(),
            normalize_question(question),
            str(mode or "auto").strip().lower(),
            str(skill_id or "").strip().lower(),
        )

    def get(
        self, doc_hash: Any, question: Any, mode: Any = "auto", skill_id: Any = ""
    ) -> dict[str, Any] | None:
        result = self._get_raw(self._key(doc_hash, question, mode, skill_id))
        if result is None:
            return None
        result["cached"] = True
        return result

    def put(
        self,
        doc_hash: Any,
        question: Any,
        mode: Any,
        result: dict[str, Any],
        skill_id: Any = "",
    ) -> None:
        if not isinstance(result, dict) or not result.get("evidence_count"):
            return
        stored = dict(result)
        stored.pop("cached", None)
        self._put_raw(self._key(doc_hash, question, mode, skill_id), stored)

    def invalidate(self, doc_hash: str | None = None) -> int:
        """文献重建/删除索引后失效其缓存；不传 doc_hash 时清空全部。"""
        if doc_hash is None:
            count = self._clear_matching(None)
        else:
            wanted = str(doc_hash).strip().lower()
            count = self._clear_matching(lambda key: key[0] == wanted)
        reading_memory_cache.invalidate(doc_hash)
        comparison_result_cache.invalidate(doc_hash)
        return count


# 会话里可以跨问题复用的部分：都是“从原文抽出来的事实”，不含问题相关的决策状态。
MEMORY_FIELDS = (
    "evidence_bank",
    "section_digest",
    "table_bank",
    "tables_read",
    "table_sections",
    "refs_seen",
)


class ReadingMemoryCache(_TTLLRUCache):
    """按文献保存此前精读时抽到的原句摘录、章节速览与表格摘录，供同一篇的追问复用。"""

    def __init__(self, *, ttl_seconds: int = 1800, max_docs: int = 16):
        super().__init__(ttl_seconds=ttl_seconds, max_entries=max_docs)
        self.max_docs = max_docs

    @staticmethod
    def _key(doc_hash: Any) -> str:
        return str(doc_hash or "").strip().lower()

    def get(self, doc_hash: Any) -> dict[str, Any] | None:
        return self._get_raw(self._key(doc_hash))

    @staticmethod
    def _merge_memory(old: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
        """合并同一文献的两次阅读摘录，保留旧节的同时纳入新读章节，避免定向追问丢弃新证据。"""
        merged = copy.deepcopy(old)
        old_bank = merged.setdefault("evidence_bank", {})
        for sec_id, quotes in (incoming.get("evidence_bank") or {}).items():
            existing = list(old_bank.get(sec_id) or [])
            for quote in quotes or []:
                if quote not in existing:
                    existing.append(quote)
            old_bank[sec_id] = existing[:10]

        merged.setdefault("section_digest", {}).update(incoming.get("section_digest") or {})
        merged.setdefault("table_bank", {}).update(incoming.get("table_bank") or {})
        merged["tables_read"] = set(merged.get("tables_read") or set()) | set(
            incoming.get("tables_read") or set()
        )
        merged["table_sections"] = set(merged.get("table_sections") or set()) | set(
            incoming.get("table_sections") or set()
        )
        old_refs = merged.setdefault("refs_seen", {"eq": set(), "table": set()})
        for kind, refs in (incoming.get("refs_seen") or {}).items():
            old_refs[kind] = set(old_refs.get(kind) or set()) | set(refs or set())
        return merged

    def put(self, doc_hash: Any, session: Any) -> None:
        """会话结束时合并新抽到的摘录到文献记忆里，避免后续追问覆盖或丢弃新读章节。"""
        memory = {field: copy.deepcopy(getattr(session, field, None)) for field in MEMORY_FIELDS}
        if not (memory.get("evidence_bank") or {}):
            return
        key = self._key(doc_hash)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            old = self._store.get(key)
            if old is not None and old[0] > now:
                memory = self._merge_memory(old[1], memory)
            self._store[key] = (now + self.ttl, memory)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate(self, doc_hash: str | None = None) -> int:
        if doc_hash is None:
            return self._clear_matching(None)
        wanted = self._key(doc_hash)
        return self._clear_matching(lambda key: key == wanted)


class ComparisonResultCache(_TTLLRUCache):
    """多文献对比结果缓存：相同文献组合、维度与问题重复对比时毫秒级复用，任一文献变更时自动失效。"""

    def __init__(self, *, ttl_seconds: int = 1800, max_entries: int = 48):
        super().__init__(ttl_seconds=ttl_seconds, max_entries=max_entries)

    @staticmethod
    def _key(
        doc_ids: list[str],
        aspects: list[str] | None,
        question: str,
        max_chars_per_section: int,
        skill_id: Any = "",
    ) -> tuple[tuple[str, ...], tuple[str, ...], str, int, str]:
        norm_docs = tuple(
            dict.fromkeys(str(item or "").strip().lower() for item in (doc_ids or []) if str(item or "").strip())
        )
        norm_aspects = tuple(
            dict.fromkeys(str(item or "").strip().lower() for item in (aspects or []) if str(item or "").strip())
        )
        return (
            norm_docs,
            norm_aspects,
            normalize_question(question),
            int(max_chars_per_section or 2400),
            str(skill_id or "").strip().lower(),
        )

    def get(
        self,
        doc_ids: list[str],
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
        skill_id: Any = "",
    ) -> dict[str, Any] | None:
        result = self._get_raw(self._key(doc_ids, aspects, question, max_chars_per_section, skill_id))
        if result is None:
            return None
        result["cached"] = True
        return result

    def put(
        self,
        doc_ids: list[str],
        aspects: list[str] | None,
        question: str,
        max_chars_per_section: int,
        result: dict[str, Any],
        skill_id: Any = "",
    ) -> None:
        if not isinstance(result, dict) or not result.get("evidence_count"):
            return
        stored = dict(result)
        stored.pop("cached", None)
        self._put_raw(self._key(doc_ids, aspects, question, max_chars_per_section, skill_id), stored)

    def invalidate(self, doc_hash: str | None = None) -> int:
        if doc_hash is None:
            return self._clear_matching(None)
        wanted = str(doc_hash).strip().lower()
        return self._clear_matching(lambda key: wanted in key[0])


reading_result_cache = ReadingResultCache()
reading_memory_cache = ReadingMemoryCache()
comparison_result_cache = ComparisonResultCache()
