"""公共 SQLite 连接与标签清洗工具（文献库、个人知识库、会话库共用）。"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from functools import wraps
from pathlib import Path
from typing import Any


def open_sqlite(
    db_path: str | Path,
    *,
    timeout: float = 30.0,
    foreign_keys: bool = False,
) -> sqlite3.Connection:
    """统一开启 WAL 模式、5 秒忙等待与 Row 映射的 SQLite 连接。"""
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    if foreign_keys:
        conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def normalize_tags(
    tags: Iterable[Any] | str | None,
    *,
    max_tags: int = 12,
    max_length: int = 24,
    split_whitespace: bool = False,
) -> list[str]:
    """清洗并去重标签列表（保留顺序、大小写不敏感去重）。"""
    if tags is None:
        return []
    pattern = r"[,，;；\s]+" if split_whitespace else r"[,，;；]+"
    if isinstance(tags, str):
        candidates = re.split(pattern, tags)
    else:
        candidates = []
        for raw in tags:
            if isinstance(raw, str):
                candidates.extend(re.split(pattern, raw))
            else:
                candidates.append(str(raw or ""))
    normalized: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        tag = candidate.strip()
        if not tag:
            continue
        tag = tag[:max_length]
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(tag)
        if len(normalized) >= max_tags:
            break
    return normalized


# -------- SQLite "database is locked" 重试 --------

def retry_on_locked(
    max_attempts: int = 3,
    initial_delay: float = 0.5,
    backoff_factor: float = 2.0,
) -> Callable[[Callable], Callable]:
    """装饰器：捕获 SQLite OperationalError("database is locked") 并指数退避重试。

    WAL 模式 + busy_timeout=5000ms 已经覆盖了大多数并发写场景，
    本装饰器作为最后一道防线：极端并发下 SQLite 仍可能返回
    "database is locked"，此时等待 0.5s → 1s → 2s 后重试。

    用法：
        @retry_on_locked()
        def write_operation(...):
            ...
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = initial_delay
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if "locked" not in msg:
                        raise
                    last_exc = exc
                    if attempt >= max_attempts:
                        break
                    time.sleep(delay)
                    delay *= backoff_factor
            # 所有重试耗尽，抛出最后一次异常
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator


# -------- Chroma 写入串行化 --------
# ChromaDB 底层用 SQLite + 自己的锁，多线程并发写理论上安全，
# 但实际场景中（特别是 Chroma v0.5+）曾出现过批量写入时的
# "database is locked" 和集合元数据损坏问题。
# 这里提供一个进程内的写入信号量，把 Chroma 写操作串行化，
# 确保一次只有一个线程在做 upsert/delete/collection 操作。

_chroma_write_lock = threading.Lock()


class ChromaWriteGuard:
    """进程内 Chroma 写入串行化上下文管理器。

    用法：
        with ChromaWriteGuard():
            collection.upsert(...)

    或者作为装饰器：
        @ChromaWriteGuard.decorator
        def batch_upsert(...):
            ...
    """

    def __enter__(self) -> ChromaWriteGuard:
        _chroma_write_lock.acquire()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        _chroma_write_lock.release()

    @staticmethod
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with ChromaWriteGuard():
                return func(*args, **kwargs)

        return wrapper
