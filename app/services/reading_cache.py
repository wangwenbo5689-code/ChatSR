"""精读结果缓存与阅读记忆。

结果缓存：同一篇文献、同一个问题在短时间内重复精读时直接复用。

工具循环精读一次要十几秒到一分钟，而用户常常只是刷新页面、重发同一条消息，
或在另一条回答后回头再点同一篇。缓存按「文献 + 归一化后的问题 + 读取模式」
作键，带 TTL 与条数上限；文献重建索引时整体失效。

阅读记忆：同一篇文献换一个问题再问时，把此前抽到的原句摘录与章节速览带进新会话。
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any


def normalize_question(question: Any) -> str:
    """去掉空白、标点与大小写差异，让“重新发一遍”命中同一条缓存。"""
    text = "".join(str(question or "").split()).lower()
    return "".join(char for char in text if char.isalnum() or "\u4e00" <= char <= "\u9fff")


class ReadingResultCache:
    def __init__(self, *, ttl_seconds: int = 1800, max_entries: int = 64):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str, str], tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(doc_hash: Any, question: Any, mode: Any) -> tuple[str, str, str]:
        return (
            str(doc_hash or "").strip().lower(),
            normalize_question(question),
            str(mode or "auto").strip().lower(),
        )

    def get(self, doc_hash: Any, question: Any, mode: Any = "auto") -> dict[str, Any] | None:
        key = self._key(doc_hash, question, mode)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            result = copy.deepcopy(entry[1])
        # 命中缓存时原轨迹仍是本次之外的；标记一下便于前端/日志区分。
        result["cached"] = True
        return result

    def put(self, doc_hash: Any, question: Any, mode: Any, result: dict[str, Any]) -> None:
        if not isinstance(result, dict) or not result.get("evidence_count"):
            return
        key = self._key(doc_hash, question, mode)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            stored = copy.deepcopy(result)
            stored.pop("cached", None)
            self._store[key] = (now + self.ttl, stored)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate(self, doc_hash: str | None = None) -> int:
        """文献重建/删除索引后失效其缓存；不传 doc_hash 时清空全部。"""
        with self._lock:
            if doc_hash is None:
                count = len(self._store)
                self._store.clear()
            else:
                wanted = str(doc_hash).strip().lower()
                keys = [key for key in self._store if key[0] == wanted]
                for key in keys:
                    self._store.pop(key, None)
                count = len(keys)
        # 文献变了，此前抽取的摘录与对比缓存也不再可信。
        reading_memory_cache.invalidate(doc_hash)
        comparison_result_cache.invalidate(doc_hash)
        return count

    def _prune(self, now: float) -> None:
        expired = [key for key, (deadline, _) in self._store.items() if deadline <= now]
        for key in expired:
            self._store.pop(key, None)


# 会话里可以跨问题复用的部分：都是“从原文抽出来的事实”，不含问题相关的决策状态。
MEMORY_FIELDS = (
    "evidence_bank",
    "section_digest",
    "table_bank",
    "tables_read",
    "table_sections",
    "refs_seen",
)


class ReadingMemoryCache:
    """按文献保存此前精读时抽到的原句摘录、章节速览与表格摘录，供同一篇的追问复用。

    精读的成本主要在“把正文读一遍”；同一篇文献换一个问题再问时，
    这些摘录与问题无关，可以直接带进新会话，让模型从第一轮起就能引用。
    """

    def __init__(self, *, ttl_seconds: int = 1800, max_docs: int = 16):
        self.ttl = ttl_seconds
        self.max_docs = max_docs
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(doc_hash: Any) -> str:
        return str(doc_hash or "").strip().lower()

    @staticmethod
    def _copy(value: Any) -> Any:
        return copy.deepcopy(value)

    def get(self, doc_hash: Any) -> dict[str, Any] | None:
        key = self._key(doc_hash)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None or entry[0] <= now:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return self._copy(entry[1])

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
        memory = {field: self._copy(getattr(session, field, None)) for field in MEMORY_FIELDS}
        bank = memory.get("evidence_bank") or {}
        if not bank:
            return
        key = self._key(doc_hash)
        now = time.monotonic()
        with self._lock:
            old = self._store.get(key)
            if old is not None and old[0] > now:
                memory = self._merge_memory(old[1], memory)
            self._store[key] = (now + self.ttl, memory)
            self._store.move_to_end(key)
            while len(self._store) > self.max_docs:
                self._store.popitem(last=False)

    def invalidate(self, doc_hash: str | None = None) -> int:
        with self._lock:
            if doc_hash is None:
                count = len(self._store)
                self._store.clear()
                return count
            key = self._key(doc_hash)
            removed = self._store.pop(key, None) is not None
            return int(removed)


class ComparisonResultCache:
    """多文献对比结果缓存：相同文献组合、维度与问题重复对比时毫秒级复用，任一文献变更时自动失效。"""

    def __init__(self, *, ttl_seconds: int = 1800, max_entries: int = 48):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[tuple[str, ...], tuple[str, ...], str, int], tuple[float, dict[str, Any]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(
        doc_ids: list[str],
        aspects: list[str] | None,
        question: str,
        max_chars_per_section: int,
    ) -> tuple[tuple[str, ...], tuple[str, ...], str, int]:
        norm_docs = tuple(
            dict.fromkeys(str(item or "").strip().lower() for item in (doc_ids or []) if str(item or "").strip())
        )
        norm_aspects = tuple(
            dict.fromkeys(str(item or "").strip().lower() for item in (aspects or []) if str(item or "").strip())
        )
        return (norm_docs, norm_aspects, normalize_question(question), int(max_chars_per_section or 2400))

    def get(
        self,
        doc_ids: list[str],
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
    ) -> dict[str, Any] | None:
        key = self._key(doc_ids, aspects, question, max_chars_per_section)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            result = copy.deepcopy(entry[1])
        result["cached"] = True
        return result

    def put(
        self,
        doc_ids: list[str],
        aspects: list[str] | None,
        question: str,
        max_chars_per_section: int,
        result: dict[str, Any],
    ) -> None:
        if not isinstance(result, dict) or not result.get("evidence_count"):
            return
        key = self._key(doc_ids, aspects, question, max_chars_per_section)
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            stored = copy.deepcopy(result)
            stored.pop("cached", None)
            self._store[key] = (now + self.ttl, stored)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def invalidate(self, doc_hash: str | None = None) -> int:
        with self._lock:
            if doc_hash is None:
                count = len(self._store)
                self._store.clear()
                return count
            wanted = str(doc_hash).strip().lower()
            keys = [key for key in self._store if wanted in key[0]]
            for key in keys:
                self._store.pop(key, None)
            return len(keys)

    def _prune(self, now: float) -> None:
        expired = [key for key, (deadline, _) in self._store.items() if deadline <= now]
        for key in expired:
            self._store.pop(key, None)


reading_result_cache = ReadingResultCache()
reading_memory_cache = ReadingMemoryCache()
comparison_result_cache = ComparisonResultCache()
