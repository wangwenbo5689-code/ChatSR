"""ChatSR 轻量级 MCP (Model Context Protocol) JSON-RPC 2.0 服务端。

设计原则：
- 零额外第三方依赖，直接复用 AppContext 中的 KbService、RagRetrievalService、
  DocumentReader、AgenticReadingAgent、ComparisonAgent 与 SkillRegistry；
- 通过 FastAPI `/mcp` 端点单进程挂载，彻底避免多进程打开同一 Chroma 目录的文件锁冲突；
- 配套 `scripts/chatsr_mcp_stdio.py` 可作为 stdio 桥接脚本供 Claude Code / Cursor / Codex 使用。
- 每个工具配独立超时（见 TOOL_TIMEOUTS），Agent 类工具 300s、纯 DB 类 60s，超时返回 isError=True。
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Any

from loguru import logger

from app.core.skill_registry import default_skill_registry
from app.services.comparison_agent import ComparisonAgent
from app.services.reading_agent import DocumentReader
from app.services.reading_agent_agentic import AgenticReadingAgent

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "chatsr-mcp", "version": "1.0.0"}

# -------- 每个工具的独立超时（秒） --------
# - 轻量工具（列清单、读章节、读表格、BibTeX 导出）：60s 足够
# - 中型工具（混合检索、个人库检索/写入）：120s 足够
# - Agent 类工具（精读、多文献对比）：300s 足够
#
# 注意：线程池超时后工具线程不会被强制终止（Python 做不到），
# 但外部 Agent 会收到 isError=True 超时响应，不会无限等待。
_DEFAULT_TIMEOUT = 120
TOOL_TIMEOUTS: dict[str, float] = {
    # 轻量：只读元数据或已分块片段
    "list_papers": 60,
    "get_paper_outline": 60,
    "read_paper_section": 60,
    "read_paper_table": 60,
    "export_bibtex": 60,
    "list_personal_docs": 60,
    # 中型：向量检索 + LLM 可能参与的路由
    "search_papers": 120,
    "search_personal_kb": 120,
    "create_personal_note": 120,
    # 重型 Agent：多步取证 + LLM 多轮生成
    "deep_read_paper": 300,
    "compare_papers": 300,
}

# 全局工具调用线程池（最多 4 并发，避免 Agent 类工具并发时把 CPU/GPU 占满）
_TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chatsr-mcp")
_EXECUTOR_LOCK = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    """获取线程池；如果已 shutdown 则自动重建。"""
    global _TOOL_EXECUTOR
    with _EXECUTOR_LOCK:
        try:
            # 尝试提交一个无操作 task 来探测 executor 是否已 shutdown
            _TOOL_EXECUTOR.submit(lambda: None).cancel()
            return _TOOL_EXECUTOR
        except RuntimeError:
            _TOOL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="chatsr-mcp")
            return _TOOL_EXECUTOR


def shutdown_tool_executor(wait: bool = False) -> None:
    """应用关闭时优雅关闭工具线程池。

    供 FastAPI lifespan 或测试 fixture 调用。``wait=False`` 时不等待正在执行的工具完成。
    """
    global _TOOL_EXECUTOR
    with _EXECUTOR_LOCK:
        _TOOL_EXECUTOR.shutdown(wait=wait, cancel_futures=True)
        logger.info("MCP 工具线程池已关闭")

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_papers",
        "description": "列出本地 ChatSR 知识库中已索引的科研文献及其元数据（标题、作者、年份、标签、doc_hash）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "按标签过滤（可选）"},
                "year_from": {"type": "integer", "description": "起始年份（可选）"},
                "year_to": {"type": "integer", "description": "结束年份（可选）"},
                "favorite_only": {"type": "boolean", "description": "仅返回收藏文献"},
                "limit": {"type": "integer", "description": "返回数量上限，默认 50"},
            },
        },
    },
    {
        "name": "search_papers",
        "description": "在本地文献库中执行混合检索（稠密向量 + FTS5 + 重排），返回带页码、章节与原文片段的可溯源证据。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题或关键词"},
                "doc_hashes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "限定检索的文献 doc_hash 列表（可选）",
                },
                "top_k": {"type": "integer", "description": "返回片段数上限，默认 8"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_paper_outline",
        "description": "获取单篇文献的章节目录（section_id、标题、页码、字数）与表格清单（element_id）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hash": {"type": "string", "description": "文献的 doc_hash"},
            },
            "required": ["doc_hash"],
        },
    },
    {
        "name": "read_paper_section",
        "description": "按 section_id 分页读取单篇文献的章节原文窗口。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hash": {"type": "string", "description": "文献的 doc_hash"},
                "section_id": {"type": "string", "description": "章节 ID（来自 get_paper_outline）"},
                "offset": {"type": "integer", "description": "字符偏移量，默认 0"},
                "limit": {"type": "integer", "description": "读取字符数上限，默认 2000"},
            },
            "required": ["doc_hash", "section_id"],
        },
    },
    {
        "name": "read_paper_table",
        "description": "读取指定表格元素的完整 Markdown 内容。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hash": {"type": "string", "description": "文献的 doc_hash"},
                "element_id": {"type": "string", "description": "表格 element_id（来自 get_paper_outline）"},
                "limit": {"type": "integer", "description": "读取字符数上限，默认 1600"},
            },
            "required": ["doc_hash", "element_id"],
        },
    },
    {
        "name": "deep_read_paper",
        "description": "调用 ChatSR 自主精读 Agent 对单篇文献进行多步取证与引文核验，返回四模块结构化精读笔记。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hash": {"type": "string", "description": "文献的 doc_hash"},
                "question": {"type": "string", "description": "精读重点问题或关注的章节/公式（可选）"},
            },
            "required": ["doc_hash"],
        },
    },
    {
        "name": "compare_papers",
        "description": "调用多文献横向对比 Agent（2-5 篇），返回带原文引证的对比矩阵与综合归纳。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hashes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2 到 5 篇文献的 doc_hash 列表",
                },
                "question": {"type": "string", "description": "对比关注点（可选）"},
                "aspects": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "指定维度列表（可选：problem/method/data/metric/result/limitation）",
                },
            },
            "required": ["doc_hashes"],
        },
    },
    {
        "name": "export_bibtex",
        "description": "导出知识库文献的标准 BibTeX 条目，便于外部写作 Agent 直接生成 LaTeX \\cite{} 引用。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_hashes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "指定导出的 doc_hash 列表（省略则导出全部文献）",
                },
            },
        },
    },
    {
        "name": "list_personal_docs",
        "description": "列出用户个人知识库中的文稿与笔记清单（与科研文献库独立）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "关键词过滤（可选）"},
                "category": {"type": "string", "description": "分类过滤（可选）"},
                "limit": {"type": "integer", "description": "返回数量上限，默认 50"},
            },
        },
    },
    {
        "name": "search_personal_kb",
        "description": "混合检索用户个人知识库中的文稿、笔记与技术资料（Chroma 向量 + FTS5）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索问题或关键词"},
                "top_k": {"type": "integer", "description": "返回片段数上限，默认 6"},
                "category": {"type": "string", "description": "按分类过滤（可选）"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "create_personal_note",
        "description": "向用户个人知识库新建一条科研笔记或实验记录，并自动完成分块与向量/全文索引。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "笔记标题"},
                "content": {"type": "string", "description": "Markdown 正文内容"},
                "category": {"type": "string", "description": "分类名称（可选，默认科研笔记）"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "标签列表（可选）",
                },
            },
            "required": ["title", "content"],
        },
    },
]


class _ReaderCache:
    """按 doc_hash 复用已装配好的 DocumentReader。

    外部 Agent 的典型调用序列是 outline → read_section × N → read_table × M，
    每次工具调用都新建 reader 会把整篇论文的章节与元素重新装配一遍（同一篇解析 N+M 次）。
    这里做 5 分钟、最多 4 篇的短缓存；TTL 是为了文献重建索引后能自然过期。
    读操作按 entry 加锁串行，因为 DocumentReader 的角色推断带内部缓存状态。
    """

    def __init__(self, *, ttl_seconds: int = 300, max_entries: int = 4):
        self._ttl = ttl_seconds
        self._max = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, DocumentReader, threading.RLock]] = OrderedDict()

    def acquire(self, retriever: Any, doc_hash: str) -> tuple[DocumentReader, threading.RLock]:
        key = str(doc_hash or "").strip().lower()
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is not None and entry[0] > now:
                self._store.move_to_end(key)
                return entry[1], entry[2]
            self._store.pop(key, None)

        # 装配放在锁外，避免一篇大文献的解析阻塞其他文献的读请求。
        reader = DocumentReader(retriever, key)
        entry_lock = threading.RLock()
        with self._lock:
            self._store[key] = (now + self._ttl, reader, entry_lock)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)
        return reader, entry_lock


default_reader_cache = _ReaderCache()


class ChatSRMcpServer:
    """无状态 JSON-RPC 2.0 分派器，持有 AppContext（或轻量测试替身）。"""

    def __init__(self, context: Any, user_id: str = ""):
        self.context = context
        # 多用户模式下由 HTTP 端点注入当前登录用户，个人库工具一律按该用户隔离；
        # 单机模式（auth_enabled=False）或本地 stdio 桥接时为空串，表示不限用户。
        self.user_id = str(user_id or "")

    def _personal_owner(self) -> str:
        """返回个人库归属用户；开启认证却没拿到用户时拒绝，避免退化成全库访问。"""
        auth_enabled = bool(getattr(getattr(self.context, "config", None), "auth_enabled", False))
        if auth_enabled and not self.user_id:
            raise RuntimeError("当前 MCP 会话未绑定用户，无法访问个人知识库")
        return self.user_id

    def handle_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return self._error(None, -32600, "Invalid Request")
        req_id = payload.get("id")
        method = str(payload.get("method") or "").strip()
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

        if method == "notifications/initialized":
            return None
        if method == "ping":
            return self._ok(req_id, {})
        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": SERVER_INFO,
                },
            )
        if method == "tools/list":
            return self._ok(req_id, {"tools": _TOOLS})
        if method == "tools/call":
            name = str(params.get("name") or "").strip()
            args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            timeout = TOOL_TIMEOUTS.get(name, _DEFAULT_TIMEOUT)
            try:
                # 用线程池执行，future.result(timeout=...) 超时则抛 concurrent.futures.TimeoutError
                future = _get_executor().submit(self._call_tool, name, args)
                result_obj = future.result(timeout=timeout)
                text = (
                    result_obj
                    if isinstance(result_obj, str)
                    else json.dumps(result_obj, ensure_ascii=False, indent=2)
                )
                return self._ok(
                    req_id,
                    {"content": [{"type": "text", "text": text}], "isError": False},
                )
            except TimeoutError:
                logger.warning(f"MCP 工具 {name} 超时（{timeout}s），args={args}")
                return self._ok(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"Error: 工具 '{name}' 执行超时（{timeout}s）。"
                                    f"Agent 类工具（deep_read_paper / compare_papers）可能因 LLM 响应慢或 "
                                    f"文献过多导致超时，请缩小范围后重试。"
                                ),
                            }
                        ],
                        "isError": True,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception(f"MCP 工具 {name} 执行失败: {exc}")
                return self._ok(
                    req_id,
                    {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
                )
        if method == "resources/list":
            return self._ok(
                req_id,
                {
                    "resources": [
                        {
                            "uri": "chatsr://papers",
                            "name": "Indexed Papers",
                            "mimeType": "application/json",
                            "description": "本地知识库已索引科研文献清单",
                        },
                        {
                            "uri": "chatsr://skills",
                            "name": "Academic Skills",
                            "mimeType": "application/json",
                            "description": "已注册的 CCF-A 科研写作与审稿技能清单",
                        },
                        {
                            "uri": "chatsr://personal-kb",
                            "name": "Personal Knowledge Base",
                            "mimeType": "application/json",
                            "description": "个人知识库文稿与笔记清单",
                        },
                    ]
                },
            )
        if method == "resources/read":
            uri = str(params.get("uri") or "").strip()
            if uri == "chatsr://papers":
                data = self._tool_list_papers({})
                return self._ok(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(data, ensure_ascii=False, indent=2),
                            }
                        ]
                    },
                )
            if uri == "chatsr://skills":
                return self._ok(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(
                                    default_skill_registry.list_skills(),
                                    ensure_ascii=False,
                                    indent=2,
                                ),
                            }
                        ]
                    },
                )
            if uri == "chatsr://personal-kb":
                data = self._tool_list_personal_docs({})
                return self._ok(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(data, ensure_ascii=False, indent=2),
                            }
                        ]
                    },
                )
            return self._error(req_id, -32602, f"Unknown resource URI: {uri}")
        return self._error(req_id, -32601, f"Method not found: {method}")

    def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        if name == "list_papers":
            return self._tool_list_papers(args)
        if name == "search_papers":
            return self._tool_search_papers(args)
        if name == "get_paper_outline":
            return self._tool_get_paper_outline(args)
        if name == "read_paper_section":
            return self._tool_read_paper_section(args)
        if name == "read_paper_table":
            return self._tool_read_paper_table(args)
        if name == "deep_read_paper":
            return self._tool_deep_read_paper(args)
        if name == "compare_papers":
            return self._tool_compare_papers(args)
        if name == "export_bibtex":
            return self._tool_export_bibtex(args)
        if name == "list_personal_docs":
            return self._tool_list_personal_docs(args)
        if name == "search_personal_kb":
            return self._tool_search_personal_kb(args)
        if name == "create_personal_note":
            return self._tool_create_personal_note(args)
        raise ValueError(f"Unknown tool: {name}")

    def _require_retriever(self):
        model = getattr(self.context, "model", None)
        retriever = getattr(model, "hierarchical_retriever", None) if model is not None else None
        if retriever is None:
            raise RuntimeError("知识库检索器尚未就绪")
        return model, retriever

    def _tool_list_papers(self, args: dict[str, Any]) -> dict[str, Any]:
        kb_service = getattr(self.context, "kb_service", None)
        if kb_service is None:
            raise RuntimeError("KbService 不可用")
        model = getattr(self.context, "model", None)
        limit = max(1, min(int(args.get("limit") or 50), 200))
        tag = str(args.get("tag") or "").strip()
        # KbService.list_documents 只接受 keyword/tag/status/favorite，年份与收藏范围
        # 需要先经 resolve_scope_hashes 解析成 doc_hash 集合再在内存里过滤。
        scope = kb_service.resolve_scope_hashes(
            model,
            tags=[tag] if tag else None,
            year_from=args.get("year_from"),
            year_to=args.get("year_to"),
            favorite_only=bool(args.get("favorite_only")),
        )
        scope_lower = {str(h).strip().lower() for h in scope} if scope is not None else None

        rows: list[dict[str, Any]] = []
        page = 1
        while page <= 10:
            listing = kb_service.list_documents(model, page=page, page_size=200)
            batch = listing.get("items") or []
            rows.extend(batch)
            if len(batch) < 200 or len(rows) >= int(listing.get("total") or 0):
                break
            page += 1
        if scope_lower is not None:
            rows = [item for item in rows if str(item.get("doc_id") or "").strip().lower() in scope_lower]
        rows = rows[:limit]
        filtered_total = len(rows)

        items = [
            {
                "doc_hash": item.get("doc_id"),
                "title": item.get("title") or item.get("file_name"),
                "authors": item.get("authors") or "",
                "year": item.get("year"),
                "venue": item.get("venue") or "",
                "tags": item.get("tags") or [],
                "status": item.get("status"),
            }
            for item in rows
        ]
        total = filtered_total if scope_lower is not None else int(listing.get("total") or filtered_total)
        return {"total": total, "papers": items}

    def _tool_search_papers(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query 不能为空")
        model, _ = self._require_retriever()
        retrieval_svc = getattr(model, "retrieval_service", None) or getattr(
            model, "_retrieval_service", None
        )
        if retrieval_svc is None:
            raise RuntimeError("检索服务不可用")
        raw_hashes = args.get("doc_hashes")
        scope_hashes = (
            {str(h).strip().lower() for h in raw_hashes if str(h).strip()}
            if isinstance(raw_hashes, list) and raw_hashes
            else None
        )
        top_k = max(1, min(int(args.get("top_k") or 8), 20))
        refs = retrieval_svc.get_reference_results(
            query,
            scope_doc_hashes=scope_hashes,
            trace_ctx={},
        )
        return {"query": query, "count": min(len(refs), top_k), "references": list(refs[:top_k])}

    def _tool_get_paper_outline(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_hash = str(args.get("doc_hash") or "").strip()
        if not doc_hash:
            raise ValueError("doc_hash 不能为空")
        _, retriever = self._require_retriever()
        reader, reader_lock = default_reader_cache.acquire(retriever, doc_hash)
        with reader_lock:
            sections = [
                {
                    "section_id": sec["section_id"],
                    "section_number": sec.get("section_number") or "",
                    "section_title": sec.get("section_title") or "",
                    "page_start": sec.get("page_start"),
                    "page_end": sec.get("page_end"),
                    "char_count": len(sec.get("text") or ""),
                }
                for sec in reader.sections
                if not sec.get("is_noise_section")
            ]
            tables = [
                {
                    "element_id": tbl.get("element_id"),
                    "section_id": tbl.get("section_id"),
                    "section_title": tbl.get("section_title") or "",
                    "page": tbl.get("page"),
                    "char_count": len(tbl.get("text") or ""),
                }
                for tbl in reader.read_table_or_figure(max_items=12).get("tables") or []
            ]
            title = reader.title
            year = reader.year
        return {
            "doc_hash": reader.doc_hash,
            "title": title,
            "year": year,
            "sections": sections,
            "tables": tables,
        }

    def _tool_read_paper_section(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_hash = str(args.get("doc_hash") or "").strip()
        section_id = str(args.get("section_id") or "").strip()
        if not doc_hash or not section_id:
            raise ValueError("doc_hash 与 section_id 不能为空")
        _, retriever = self._require_retriever()
        reader, reader_lock = default_reader_cache.acquire(retriever, doc_hash)
        with reader_lock:
            section = reader.find_section(section_id)
            if section is None:
                raise ValueError(f"未找到章节：{section_id}")
            text = str(section.get("text") or "")
            section_title = section.get("section_title") or ""
            page_start = section.get("page_start")
            page_end = section.get("page_end")
            resolved_section_id = section["section_id"]
        offset = max(0, int(args.get("offset") or 0))
        limit = max(200, min(int(args.get("limit") or 2000), 6000))
        return {
            "doc_hash": reader.doc_hash,
            "section_id": resolved_section_id,
            "section_title": section_title,
            "page_start": page_start,
            "page_end": page_end,
            "offset": offset,
            "total_chars": len(text),
            "text": text[offset : offset + limit],
        }

    def _tool_read_paper_table(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_hash = str(args.get("doc_hash") or "").strip()
        element_id = str(args.get("element_id") or "").strip()
        if not doc_hash or not element_id:
            raise ValueError("doc_hash 与 element_id 不能为空")
        _, retriever = self._require_retriever()
        reader, reader_lock = default_reader_cache.acquire(retriever, doc_hash)
        limit = max(200, min(int(args.get("limit") or 1600), 6000))
        with reader_lock:
            for el in reader.elements:
                if str(el.get("element_id") or "") == element_id:
                    text = str(el.get("text") or "")
                    return {
                        "doc_hash": reader.doc_hash,
                        "element_id": element_id,
                        "section_title": el.get("section_title") or "",
                        "page": el.get("page"),
                        "text": text[:limit],
                    }
        raise ValueError(f"未找到表格元素：{element_id}")

    def _tool_deep_read_paper(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_hash = str(args.get("doc_hash") or "").strip()
        if not doc_hash:
            raise ValueError("doc_hash 不能为空")
        question = str(args.get("question") or "").strip()
        model, retriever = self._require_retriever()
        llm = getattr(model, "llm", None)
        agent = AgenticReadingAgent(retriever, llm)
        return agent.run(doc_hash, question=question, mode="auto")

    def _tool_compare_papers(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_hashes = args.get("doc_hashes")
        if not isinstance(doc_hashes, list) or len(doc_hashes) < 2:
            raise ValueError("doc_hashes 至少需要 2 篇文献")
        question = str(args.get("question") or "").strip()
        aspects = args.get("aspects") if isinstance(args.get("aspects"), list) else None
        model, retriever = self._require_retriever()
        llm = getattr(model, "llm", None)
        agent = ComparisonAgent(retriever, llm=llm)
        return agent.run([str(h) for h in doc_hashes], aspects=aspects, question=question)

    def _tool_export_bibtex(self, args: dict[str, Any]) -> str:
        kb_service = getattr(self.context, "kb_service", None)
        if kb_service is None:
            raise RuntimeError("KbService 不可用")
        model = getattr(self.context, "model", None)
        raw_hashes = args.get("doc_hashes")
        hashes = [str(h) for h in raw_hashes] if isinstance(raw_hashes, list) else None
        bibtex, _ = kb_service.export_bibtex(model, hashes)
        return bibtex

    def _tool_list_personal_docs(self, args: dict[str, Any]) -> dict[str, Any]:
        pkb = getattr(self.context, "personal_kb_service", None)
        if pkb is None:
            raise RuntimeError("PersonalKbService 不可用")
        return pkb.list_documents(
            keyword=str(args.get("keyword") or ""),
            category=str(args.get("category") or ""),
            page=1,
            page_size=max(1, min(int(args.get("limit") or 50), 200)),
            user_id=self._personal_owner(),
        )

    def _tool_search_personal_kb(self, args: dict[str, Any]) -> dict[str, Any]:
        pkb = getattr(self.context, "personal_kb_service", None)
        if pkb is None:
            raise RuntimeError("PersonalKbService 不可用")
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("query 不能为空")
        model = getattr(self.context, "model", None)
        hits = pkb.search(
            model,
            query,
            top_k=max(1, min(int(args.get("top_k") or 6), 20)),
            category=str(args.get("category") or ""),
            user_id=self._personal_owner(),
        )
        return {"query": query, "count": len(hits), "hits": hits}

    def _tool_create_personal_note(self, args: dict[str, Any]) -> dict[str, Any]:
        pkb = getattr(self.context, "personal_kb_service", None)
        if pkb is None:
            raise RuntimeError("PersonalKbService 不可用")
        title = str(args.get("title") or "").strip()
        content = str(args.get("content") or "").strip()
        if not title or not content:
            raise ValueError("title 和 content 不能为空")
        category = str(args.get("category") or "科研笔记").strip() or "科研笔记"
        raw_tags = args.get("tags")
        tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, list) else []
        model = getattr(self.context, "model", None)
        doc = pkb.create_note(
            model,
            title=title,
            content=content,
            category=category,
            tags=tags,
            user_id=self._personal_owner(),
        )
        return {"ok": True, "document": doc}

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
