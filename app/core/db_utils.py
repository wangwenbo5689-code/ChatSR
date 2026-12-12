"""公共 SQLite 连接与标签清洗工具（文献库、个人知识库、会话库共用）。"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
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
