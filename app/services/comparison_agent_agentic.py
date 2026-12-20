"""多文献对比工具循环 Agent：LLM 自主决定要读哪篇论文的哪个章节、哪张表，
按需取证后直接生成开放式对比分析。

与确定性流水线（`ComparisonAgent` / `_extract_matrix`）的区别：

1. 不强制扫完所有维度的所有章节——LLM 自己判断用户到底关心什么
   （比如用户问"哪个方法效果好"，LLM 可能只盯 result + method 两维，
    data/metric/limitation 按需补读而不是扫到底）
2. 每篇论文用短编号（d1、d2、... dn）操作，章节/表格同理，
   LLM 的工具调用天然支持"跨论文同时查同一章节角色"这类对比动作
3. final 输出是开放式中文分析（不是固定 N×M 矩阵），但每条论断
   必须附带逐字引文 + doc_index + section/table 编号，代码级校验
4. 确定性矩阵仍然保留——作为可选的补充视图，或在 LLM 不可用时兜底

模型不可用时，上层（chat_routes.ComparisonAgent 入口）自动回退到
_extract_matrix 路径，接口行为不变。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import bind_llm_temperature, is_fatal_llm_error
from app.services.reading_agent import (
    DocumentReader,
    _citation,
    _clean_text,
    _message_text,
    _parse_json_object,
    normalize_doc_hash,
)

MAX_STEPS = 15
MAX_CHARS = 6000
LLM_FATAL_PREFIX = "LLM_FATAL: "

_TOOL_GUIDE = """可用工具（LLM 必须严格按 JSON 协议调用）：
- list_sections: {"tool": "list_sections", "args": {"doc": "d1"}}  — 查看某篇论文目录
- read_section: {"tool": "read_section", "args": {"doc": "d1", "section": "s3", "offset": 0, "limit": 2000}}
- search:       {"tool": "search", "args": {"doc": "d1", "keyword": "attention", "limit": 5}}
- semantic_search: {"tool": "semantic_search", "args": {"doc": "d1", "query": "FID score", "limit": 4}}
- list_tables:  {"tool": "list_tables", "args": {"doc": "d2"}}
- read_table:   {"tool": "read_table", "args": {"doc": "d2", "table": "t1", "limit": 1200}}
- cross_search: {"tool": "cross_search", "args": {"docs": ["d1", "d2"], "keyword": "FID", "limit": 3}}
- cross_section:{"tool": "cross_section", "args": {"role": "method", "docs": ["d1", "d2"]}}

同一轮可以调多个工具：{"tools": [...], "why": "..."}
准备好结论时提交 final：{"final": {"claims": [...], "analysis": "..."}}"""

_SYSTEM_PROMPT = (
    "你是严谨的科研文献横向对比助手。用户给你一组论文和一个对比问题，"
    "你需要自主决定要读哪些章节、查哪些表格，逐步取证后给出深度对比分析。\n\n"
    "硬性纪律：\n"
    "1. 每条论断必须附带原文引文（逐字复制）+ 论文编号（d1/d2/...）+ "
    "章节/表格编号（sN / tN）。没有引文的论断视为幻觉。\n"
    "2. 只能依据你通过工具读到的原文，严禁使用外部知识编造实验结果、数值或结论。\n"
    "3. 区分「越低越优」指标（FID / Perplexity / Error / Latency）与「越高越优」"
    "（Accuracy / BLEU / PSNR），不要写裸编号。\n"
    "4. 每篇论文的章节/表格用短编号（d1s3 = 第 1 篇第 3 节，d2t1 = 第 2 篇第 1 表）"
    "引用，不要用 section_id 哈希。\n\n"
    "输出 final 时使用合法 JSON，不要 Markdown 代码块、不要多余说明：\n"
    '{"final": {\n'
    '  "claims": [\n'
    '    {"claim": "一句话论断（不超过 120 字）", '
    '"quotes": [{"doc": "d1", "ref": "s3", "text": "逐字原文..."}], '
    '"type": "comparison|method|result|limitation"},\n'
    '    ...\n'
    '  ],\n'
    '  "analysis": "## 横向对比分析\\n...（用 Markdown，引用写 d1s3 / d2t1）"\n'
    '}}\n'
)


class _ComparisonSession:
    """多文献对比会话：管理多个 DocumentReader + 跨文献工具分发 + 短编号映射。"""

    def __init__(self, retriever: Any, doc_ids: list[str], *, char_budget: int, max_steps: int):
        self.retriever = retriever
        self.doc_ids = [normalize_doc_hash(d) for d in doc_ids if normalize_doc_hash(d)]
        self.max_steps = max_steps
        self.char_budget = char_budget
        self.chars_read = 0
        self.trace: list[dict[str, Any]] = []
        self.last_result = ""
        self.invalid_steps = 0
        self.final_rejects = 0
        self.cache: dict[str, str] = {}

        # 打开所有论文
        self.readers: dict[str, DocumentReader] = {}  # doc_hash → reader
        self.doc_index_to_hash: dict[str, str] = {}   # "d1" → doc_hash
        self.hash_to_doc_index: dict[str, str] = {}   # doc_hash → "d1"

        for idx, doc_hash in enumerate(self.doc_ids, 1):
            try:
                reader = DocumentReader(retriever, doc_hash)
                self.readers[doc_hash] = reader
                alias = f"d{idx}"
                self.doc_index_to_hash[alias] = doc_hash
                self.hash_to_doc_index[doc_hash] = alias
            except Exception as exc:
                logger.warning(f"AgenticComparisonAgent 打开论文 {doc_hash} 失败: {exc}")

        self._doc_count = len(self.doc_ids)
        self.valid_doc_indices = {f"d{i}" for i in range(1, self._doc_count + 1)}

    @property
    def documents_meta(self) -> list[dict[str, Any]]:
        meta = []
        for idx, doc_hash in enumerate(self.doc_ids, 1):
            reader = self.readers.get(doc_hash)
            if reader is None:
                continue
            meta.append({
                "doc_index": f"d{idx}",
                "doc_hash": doc_hash,
                "title": reader.title,
                "year": reader.year,
                "section_count": len([s for s in reader.sections if not s["is_noise_section"]]),
                "table_count": sum(
                    1 for e in reader.elements
                    if str(e.get("element_type") or "").lower() == "table"
                ),
            })
        return meta

    # ---- 短编号解析 --------------------------------------------------------
    def _resolve_doc(self, doc_arg: str) -> tuple[str, DocumentReader] | None:
        doc_key = str(doc_arg or "").strip()
        if doc_key in self.doc_index_to_hash:
            doc_hash = self.doc_index_to_hash[doc_key]
        elif doc_key in self.readers:
            doc_hash = doc_key
        else:
            return None
        reader = self.readers.get(doc_hash)
        if reader is None:
            return None
        return doc_hash, reader

    def _resolve_section(self, reader: DocumentReader, section_arg: str) -> dict[str, Any] | None:
        sec_key = str(section_arg or "").strip()
        # 支持短编号 s1 / s2 / ...
        if re.fullmatch(r"s\d+", sec_key):
            try:
                target = int(sec_key[1:])
                visible = [s for s in reader.sections if not s["is_noise_section"]]
                if 1 <= target <= len(visible):
                    return visible[target - 1]
            except ValueError:
                pass
        # 支持完整 section_id
        return reader.find_section(sec_key)

    def _resolve_table(self, reader: DocumentReader, table_arg: str) -> dict[str, Any] | None:
        tbl_key = str(table_arg or "").strip()
        elements = [
            e for e in reader.elements
            if str(e.get("element_type") or "").lower() == "table"
        ]
        # 支持短编号 t1 / t2 / ...
        if re.fullmatch(r"t\d+", tbl_key):
            try:
                target = int(tbl_key[1:])
                if 1 <= target <= len(elements):
                    return elements[target - 1]
            except ValueError:
                pass
        # 支持完整 element_id
        for e in elements:
            if str(e.get("element_id") or "") == tbl_key:
                return e
        return None

    # ---- 文档目录（短编号）--------------------------------------------------
    def _doc_outline(self, doc_key: str) -> str | None:
        resolved = self._resolve_doc(doc_key)
        if resolved is None:
            return None
        _, reader = resolved
        lines = []
        for idx, section in enumerate(
            (s for s in reader.sections if not s["is_noise_section"]), 1
        ):
            lines.append(
                f"  s{idx} | [{reader.section_role(section):<11}] "
                f"{section['section_title']} (p.{section['page_start']}-{section['page_end']})"
            )
        tables = [
            e for e in reader.elements
            if str(e.get("element_type") or "").lower() == "table"
        ]
        for idx, table in enumerate(tables, 1):
            lines.append(
                f"  t{idx} | TABLE in {table.get('section_title', '')} "
                f"p.{table.get('page', '?')} ({len(str(table.get('text') or ''))} 字)"
            )
        meta = self.documents_meta
        doc_meta = next((m for m in meta if m["doc_index"] == doc_key), {})
        header = f"=== {doc_key}: {doc_meta.get('title', '?')} ({doc_meta.get('year', '')}) ==="
        return header + "\n" + "\n".join(lines)

    # ---- 工具分派 ----------------------------------------------------------
    def call_tool(self, tool: str, args: dict[str, Any]) -> str:
        try:
            if tool == "list_sections":
                return self._tool_list_sections(args)
            if tool == "read_section":
                return self._tool_read_section(args)
            if tool == "search":
                return self._tool_search(args)
            if tool == "semantic_search":
                return self._tool_semantic_search(args)
            if tool == "list_tables":
                return self._tool_list_tables(args)
            if tool == "read_table":
                return self._tool_read_table(args)
            if tool == "cross_search":
                return self._tool_cross_search(args)
            if tool == "cross_section":
                return self._tool_cross_section(args)
        except (TypeError, ValueError) as exc:
            return f"工具参数错误：{exc}"
        return (
            f"错误：未知工具 {tool}。只能使用 list_sections / read_section / search / "
            f"semantic_search / list_tables / read_table / cross_search / cross_section。"
        )

    def _tool_list_sections(self, args: dict[str, Any]) -> str:
        result = self._doc_outline(str(args.get("doc") or ""))
        return result or f"未找到论文 {args.get('doc')}"

    def _tool_read_section(self, args: dict[str, Any]) -> str:
        resolved = self._resolve_doc(str(args.get("doc") or ""))
        if resolved is None:
            return f"未找到论文 {args.get('doc')}"
        doc_hash, reader = resolved
        section = self._resolve_section(reader, str(args.get("section") or ""))
        if section is None:
            return f"未找到章节 {args.get('section')}"
        offset = int(args.get("offset") or 0)
        limit = int(args.get("limit") or 2000)
        text = str(section.get("text") or "")
        chunk = text[offset:offset + limit]
        self.chars_read += len(chunk)
        return (
            f"[{args.get('doc')} | {section['section_title']} "
            f"(p.{section['page_start']}-{section['page_end']})]\n{chunk}"
        )

    def _tool_search(self, args: dict[str, Any]) -> str:
        resolved = self._resolve_doc(str(args.get("doc") or ""))
        if resolved is None:
            return f"未找到论文 {args.get('doc')}"
        _, reader = resolved
        keyword = str(args.get("keyword") or "").strip()
        limit = int(args.get("limit") or 5)
        if not keyword:
            return "请提供 keyword"
        hits: list[str] = []
        for section in reader.sections:
            if section.get("is_noise_section"):
                continue
            text = str(section.get("text") or "")
            for m in re.finditer(re.escape(keyword), text, re.IGNORECASE):
                start = max(0, m.start() - 80)
                end = min(len(text), m.end() + 120)
                snippet = text[start:end].replace("\n", " ")
                sec_alias = self._section_alias(reader, section)
                hits.append(
                    f"  [{args.get('doc')}{sec_alias} p.{section['page_start']}] ...{snippet}..."
                )
                self.chars_read += len(snippet)
                if len(hits) >= limit:
                    break
            if len(hits) >= limit:
                break
        if not hits:
            return f"在 {args.get('doc')} 里没找到「{keyword}」"
        return f"在 {args.get('doc')} 里找到 {len(hits)} 处「{keyword}」：\n" + "\n".join(hits)

    def _tool_semantic_search(self, args: dict[str, Any]) -> str:
        resolved = self._resolve_doc(str(args.get("doc") or ""))
        if resolved is None:
            return f"未找到论文 {args.get('doc')}"
        doc_hash, reader = resolved
        query = str(args.get("query") or "").strip()
        limit = int(args.get("limit") or 4)
        retrieve_fn = getattr(reader.retriever, "retrieve_child_candidates", None)
        if not callable(retrieve_fn):
            return "该文献库不支持单篇语义检索"
        try:
            hits = retrieve_fn(query, topn=limit, allowed_doc_hashes={doc_hash})
        except Exception as exc:
            return f"语义检索失败：{exc}"
        if not hits:
            return f"在 {args.get('doc')} 里没找到语义相关「{query}」的片段"
        lines = []
        for hit in hits:
            text = _clean_text(getattr(hit, "text", "") or "")[:300]
            meta = getattr(hit, "metadata", None) or {}
            sec_id = str(meta.get("section_id") or "")
            page = meta.get("page") or meta.get("page_start") or "?"
            section = reader.find_section(sec_id) if sec_id else None
            sec_title = section["section_title"] if section else ""
            sec_alias = self._section_alias(reader, section) if section else ""
            lines.append(
                f"  [{args.get('doc')}{sec_alias} p.{page} {sec_title}] {text}"
            )
            self.chars_read += len(text)
        return f"在 {args.get('doc')} 里语义检索「{query}」：\n" + "\n".join(lines)

    def _tool_list_tables(self, args: dict[str, Any]) -> str:
        resolved = self._resolve_doc(str(args.get("doc") or ""))
        if resolved is None:
            return f"未找到论文 {args.get('doc')}"
        _, reader = resolved
        tables = [
            e for e in reader.elements
            if str(e.get("element_type") or "").lower() == "table"
        ]
        if not tables:
            return f"{args.get('doc')} 没有表格"
        lines = []
        for idx, t in enumerate(tables, 1):
            lines.append(
                f"  t{idx} | {t.get('section_title', '')} "
                f"p.{t.get('page', '?')} ({len(str(t.get('text') or ''))} 字)"
            )
        return f"{args.get('doc')} 的表格清单：\n" + "\n".join(lines)

    def _tool_read_table(self, args: dict[str, Any]) -> str:
        resolved = self._resolve_doc(str(args.get("doc") or ""))
        if resolved is None:
            return f"未找到论文 {args.get('doc')}"
        _, reader = resolved
        table = self._resolve_table(reader, str(args.get("table") or ""))
        if table is None:
            return f"未找到表格 {args.get('table')}"
        limit = int(args.get("limit") or 1200)
        text = str(table.get("text") or "")[:limit]
        self.chars_read += len(text)
        return (
            f"[{args.get('doc')} | 表 {args.get('table')} | "
            f"{table.get('section_title', '')} p.{table.get('page', '?')}]\n{text}"
        )

    def _tool_cross_search(self, args: dict[str, Any]) -> str:
        docs = args.get("docs") or []
        if isinstance(docs, str):
            docs = [docs]
        keyword = str(args.get("keyword") or "").strip()
        limit = int(args.get("limit") or 3)
        if not keyword:
            return "请提供 keyword"
        results = []
        for doc_key in docs:
            result = self._tool_search({"doc": doc_key, "keyword": keyword, "limit": limit})
            results.append(result)
        return "\n\n---\n\n".join(results)

    def _tool_cross_section(self, args: dict[str, Any]) -> str:
        docs = args.get("docs") or []
        if isinstance(docs, str):
            docs = [docs]
        role = str(args.get("role") or "").strip().lower()
        if not role:
            return "请提供 role（method / experiment / result / limitation 等）"
        results = []
        for doc_key in docs:
            resolved = self._resolve_doc(doc_key)
            if resolved is None:
                results.append(f"=== {doc_key}: 未找到论文 ===")
                continue
            _, reader = resolved
            matches = [
                s for s in reader.sections
                if not s.get("is_noise_section") and reader.section_role(s) == role
            ]
            if not matches:
                results.append(f"=== {doc_key}: 没有 {role} 角色的章节 ===")
                continue
            parts = []
            for section in matches[:2]:
                text = str(section.get("text") or "")[:1500]
                sec_alias = self._section_alias(reader, section)
                parts.append(
                    f"[{doc_key}{sec_alias} p.{section['page_start']}-{section['page_end']}]\n"
                    f"{text}"
                )
                self.chars_read += len(text)
            results.append(f"=== {doc_key} {role} ===\n" + "\n\n".join(parts))
        return "\n\n---\n\n".join(results)

    # ---- 辅助 --------------------------------------------------------------
    def _section_alias(self, reader: DocumentReader, section: dict[str, Any] | None) -> str:
        if section is None:
            return ""
        visible = [s for s in reader.sections if not s["is_noise_section"]]
        for idx, s in enumerate(visible, 1):
            if s.get("section_id") == section.get("section_id"):
                return f"s{idx}"
        return ""

    def bootstrap_prompt(self, question: str) -> str:
        """初始 HumanMessage：所有论文的目录 + 预读摘要 + 用户问题。"""
        parts = ["待对比文献目录：\n"]
        for meta in self.documents_meta:
            outline = self._doc_outline(meta["doc_index"])
            if outline:
                parts.append(outline)
        parts.append(f"\n用户问题：{question}")
        parts.append(
            "\n请自主决定要读哪些章节、查哪些表格，每轮调用工具取证。"
            "证据够了就提交 final JSON。"
        )
        return "\n".join(parts)


class AgenticComparisonAgent:
    """LLM 自主工具循环的多文献对比 Agent。"""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        *,
        max_steps: int = MAX_STEPS,
        on_progress: Callable[[str], None] | None = None,
        max_chars: int = MAX_CHARS,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_steps = max_steps
        self.on_progress = on_progress
        self.max_chars = max_chars

    def _bound_llm(self):
        return bind_llm_temperature(self.llm, 0.1)

    # ---- 主循环 ------------------------------------------------------------
    def run(self, doc_ids: list[str], *, question: str = "") -> dict[str, Any]:
        if self.llm is None:
            raise ValueError("模型未就绪，无法运行工具循环对比")
        session = _ComparisonSession(
            self.retriever, doc_ids,
            char_budget=self.max_chars, max_steps=self.max_steps,
        )
        if len(session.documents_meta) < 2:
            raise ValueError("对比至少需要 2 篇论文")

        messages: list[BaseMessage] = [
            SystemMessage(content=_SYSTEM_PROMPT + "\n\n" + _TOOL_GUIDE),
            HumanMessage(content=session.bootstrap_prompt(question)),
        ]

        final_payload: dict[str, Any] | None = None
        step = 0
        llm_errors = 0
        consecutive_repeats = 0
        fatal_error: str | None = None

        while True:
            step += 1
            if step > self.max_steps:
                break

            if step > 1:
                messages.append(HumanMessage(content=session.last_result))
                if len(messages) > 30:
                    tail = messages[-28:]
                    while tail and not isinstance(tail[0], AIMessage):
                        tail = tail[1:]
                    messages = messages[:2] + tail

            try:
                response = (self._bound_llm() or self.llm).invoke(messages)
                raw = _message_text(response)
            except Exception as exc:
                if is_fatal_llm_error(exc):
                    fatal_error = str(exc)
                    logger.warning(f"AgenticComparisonAgent 遇到不可恢复错误，中止：{exc}")
                    break
                llm_errors += 1
                if llm_errors > 3:
                    break
                time.sleep(1.5 * llm_errors)
                step -= 1
                if messages and isinstance(messages[-1], HumanMessage):
                    messages.pop()
                continue

            messages.append(AIMessage(content=raw))
            session.trace.append({"action": "llm", "step": step})

            payload = _parse_json_object(raw)
            if not isinstance(payload, dict):
                session.invalid_steps += 1
                session.last_result = "上一轮输出不是合法 JSON，请严格按协议输出。"
                if session.invalid_steps >= 3:
                    break
                continue
            session.invalid_steps = 0

            if isinstance(payload.get("final"), dict):
                final_payload = payload["final"]
                session.trace.append({"action": "final", "step": step})
                break

            calls_raw = payload.get("tools") or payload.get("tool")
            if isinstance(calls_raw, dict):
                calls_raw = [calls_raw]
            if not isinstance(calls_raw, list) or not calls_raw:
                calls_raw = [{"tool": payload.get("tool"), "args": payload.get("args", {})}]

            blocks: list[str] = []
            any_repeated = False
            all_cached = True

            for call in calls_raw:
                if not isinstance(call, dict):
                    continue
                tool = str(call.get("tool") or "").strip()
                args = call.get("args") if isinstance(call.get("args"), dict) else {}
                sig = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False)
                if sig in session.cache:
                    any_repeated = True
                    all_cached = False
                    text = f"（重复调用，上次结果）\n{session.cache[sig][:1000]}"
                else:
                    text = session.call_tool(tool, args)
                    session.cache[sig] = text
                    all_cached = False

                blocks.append(f"### {tool} {json.dumps(args, ensure_ascii=False)}\n{text}")
                session.trace.append({
                    "action": "tool", "step": step, "tool": tool, "args": args,
                })

            session.last_result = "\n\n".join(blocks)[:8000]

            if any_repeated and all_cached:
                consecutive_repeats += 1
            else:
                consecutive_repeats = 0

            if consecutive_repeats >= 2:
                session.last_result += (
                    "\n\n[强制收束] 已连续两轮重复调用，请立即提交 final JSON 结论。"
                )

            if session.chars_read >= session.char_budget:
                session.last_result += "\n读取预算已用尽，必须提交 final。"

        if not final_payload:
            if fatal_error:
                raise ValueError(f"{LLM_FATAL_PREFIX}{fatal_error}")
            raise ValueError("模型未在步数预算内提交结论")

        return self._build_result(session, final_payload, question)

    def _build_result(
        self, session: _ComparisonSession, final_payload: dict[str, Any], question: str,
    ) -> dict[str, Any]:
        claims_raw = final_payload.get("claims") or []
        verified_claims: list[dict[str, Any]] = []
        verified = 0
        unresolved = 0

        for entry in claims_raw:
            if not isinstance(entry, dict):
                continue
            claim = _clean_text(entry.get("claim"))[:200]
            if not claim:
                continue
            claim_type = str(entry.get("type") or "comparison").strip().lower() or "comparison"
            quotes_raw = entry.get("quotes") or []
            if isinstance(quotes_raw, dict):
                quotes_raw = [quotes_raw]
            if not isinstance(quotes_raw, list):
                quotes_raw = []
            verified_quotes = []
            for q in quotes_raw:
                if not isinstance(q, dict):
                    continue
                doc_key = str(q.get("doc") or "").strip()
                ref = str(q.get("ref") or "").strip()
                text = _clean_text(q.get("text"))[:500]
                resolved = session._resolve_doc(doc_key)
                if resolved is None:
                    unresolved += 1
                    continue
                _, reader = resolved
                section = None
                table = None
                if ref.startswith("s"):
                    section = session._resolve_section(reader, ref)
                elif ref.startswith("t"):
                    table = session._resolve_table(reader, ref)

                citation = ""
                page = None
                section_title = ""
                if section is not None:
                    loc, _ = reader.find_evidence_location(
                        section["section_id"], text or section.get("text", "")[:200]
                    )
                    if loc is None:
                        unresolved += 1
                        continue
                    page = loc
                    section_title = section["section_title"]
                    citation = _citation(
                        reader.title, section_title,
                        section["page_start"], section["page_end"],
                    )
                elif table is not None:
                    page = table.get("page")
                    section_title = table.get("section_title", "")
                    citation = _citation(
                        reader.title, section_title, page or 0, page or 0,
                    )
                else:
                    unresolved += 1
                    continue

                verified_quotes.append({
                    "doc": doc_key,
                    "doc_hash": reader.doc_hash,
                    "doc_title": reader.title,
                    "ref": ref,
                    "text": text,
                    "page": page,
                    "section_title": section_title,
                    "citation": citation,
                })
            if verified_quotes:
                verified += 1
                verified_claims.append({
                    "claim": claim,
                    "type": claim_type,
                    "quotes": verified_quotes,
                })

        analysis = str(final_payload.get("analysis") or "").strip()

        return {
            "agent": "comparison",
            "engine": "agentic",
            "mode": "agentic",
            "question": question,
            "documents": session.documents_meta,
            "claims": verified_claims,
            "analysis_markdown": analysis,
            "verified_claims": verified,
            "unresolved_quotes": unresolved,
            "trace": session.trace,
            "chars_read": session.chars_read,
            "char_budget": session.char_budget,
            "status": "ok" if verified > 0 and analysis else "partial",
        }

    # ---- 流式包装 ----------------------------------------------------------
    def stream_run(
        self, doc_ids: list[str], *, question: str = "",
    ) -> Iterator[dict[str, Any]]:
        """流式执行：yield 进度事件 + 最终完整结果（analysis 非流式，claims 已校验）。"""
        try:
            result = self.run(doc_ids, question=question)
        except Exception as exc:
            logger.warning(f"AgenticComparisonAgent.run 失败：{exc}")
            yield {"type": "error", "error": str(exc)}
            return

        yield {"type": "agentic_result", "data": result}
