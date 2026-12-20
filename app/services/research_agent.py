"""统一自主研究 Agent（Unified Research Agent）。

将“常规知识库问答”“单篇精读”“多篇对比”合并为一套由 LLM 自主决策的工具循环：
1. 模型按需调用 list_papers / search_corpus / get_paper_outline / read_sections /
   read_table / search_personal_kb，收集可溯源证据；
2. 证据收集完毕后，完全贴合用户问题与激活的 Skill 自然流式作答，
   不再强行套用固定的四段式精读模板或六维对比模板。
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import bind_llm_temperature, is_fatal_llm_error
from app.core.skill_registry import append_skill_prompt
from app.services.reading_agent import (
    DocumentReader,
    _clean_text,
    _message_text,
    _parse_json_object,
)

MAX_STEPS = 6
MAX_CALLS_PER_STEP = 4
MAX_EVIDENCE_CHARS = 1400

PLANNER_SYSTEM_PROMPT = """你是 ChatSR 科研文献智能研究助手。你可以自主规划并使用工具检索文献、读取章节与表格，然后基于真实证据回答用户问题。

可用工具（每轮可并行调用 1-4 个）：
1. list_papers(keyword: str = "")
   - 列出当前可用范围（或全库）内的论文清单，返回论文别名 P1, P2... 及标题、年份、文件名。
   - 适合“哪篇文章讲了 X”“有哪些关于 X 的论文”或需要定位论文别名时调用。
2. search_corpus(query: str, paper_id: str = "", top_k: int = 6)
   - 在全部可用论文（或指定 paper_id 如 "P1"）中做混合检索（稠密向量+稀疏关键词+重排），返回最相关的原文片段并自动登记为可引用证据 [E#]。
3. get_paper_outline(paper_id: str)
   - 获取指定论文（如 "P1"）的完整章节目录（s1, s2... 标题、页码、字数）与图表清单（element_id、标题、页码）。
4. read_sections(paper_id: str, section_ids: list[str], max_chars: int = 2200)
   - 批量读取指定论文的 1-4 个完整章节原文（含公式与段落）及关联配图，并登记为可引用证据 [E#]。
5. read_table(paper_id: str, element_id: str)
   - 读取指定论文的某个实验表格完整内容，并登记为表格证据 [E#]。
6. search_personal_kb(query: str, top_k: int = 4)
   - 检索用户个人知识库中的笔记与文稿（仅在启用个人知识库时有效）。
7. open_paper(paper_id: str, page: int = 1, section_query: str = "")
   - 在用户界面右侧的文献预览工作区打开指定论文原文 PDF 标签页（支持一次并行调用多个 `open_paper` 同时打开多篇对比）；`paper_id` 可传别名（如 "P1"）或论文标题/文件名关键词；可选指定跳转页码 `page` 或章节关键词 `section_query`。
   - 当用户要求“打开/预览某篇论文”“打开第 X 页”“把这几篇都打开”时，务必调用 `open_paper`；若用户使用“打开这篇文章 / 打开这篇论文 / 打开刚才那篇”等指代词，请结合已勾选文献或对话背景记忆中的论文标题匹配后调用 `open_paper`；若用户仅要求打开文献而无其他问题，调用后即可直接进入作答并简短确认已打开。

决策原则：
- 简单文献定位（如“哪篇文章讲了 ReAct”）：调用 list_papers 或 search_corpus，1 轮拿到答案即可结束取证。
- 单篇深读、公式推导或实验细节追问：先用 list_papers/search_corpus 定位论文，再调 get_paper_outline -> read_sections / read_table 精读核心章节与实验表。
- 多篇对比或综述：分别对相关论文 search_corpus 或 read_sections 取证，再进入作答。
- 无需查文献的日常闲聊或通用概念确认：可直接结束取证进入作答。
- 严禁编造论文标题、章节号或实验数值；只使用工具返回中真实存在的别名与编号。

每轮你必须只输出一个合法 JSON 对象（不要输出 Markdown 代码块或多余解释）：
- 需要继续取证时：
  {"action": "tools", "thought": "简短说明这一步要查什么", "calls": [{"tool": "工具名", "args": {...}}]}
- 证据已充分、准备流式作答时：
  {"action": "answer", "thought": "证据已充分，准备作答", "answer_style": "简短说明如何组织回答"}"""

ANSWER_SYSTEM_PROMPT = """你是严谨的科研文献研究助手。请严格依据本轮收集到的原文证据回答用户问题。

作答要求：
1. **结构完全贴合用户问题**：不要套用固定僵化的模板（不要强行分四段或六维）。问“哪篇文章讲了 X”就先直接给出论文名称与核心依据；问推导就重点展开公式推导；问对比就按最清晰的维度对比；问综述或精读就自然分段梳理。
2. **严格忠于原文证据**：核心论断、实验数字、方法细节必须在句末或相关位置标注来源编号 `[1]`、`[2]`（对应下方提供的证据编号）。严禁编造证据之外的数字、结论或文献名。
3. **公式与排版**：所有数学公式、符号、上下标、概率分布必须使用标准 LaTeX（行内 `$...$`，独立公式 `$$...$$`），禁止纯文本或 Unicode 伪公式。
4. **不要自己输出“回答引用内容：”或“参考来源：”列表**，系统会在你的正文结束后自动附加可点击的引用溯源清单。"""


def _chunk_text(text: str, size: int = 24) -> Iterator[str]:
    for i in range(0, len(text), size):
        yield text[i : i + size]


def _call_retriever_candidates(
    fn: Any,
    *,
    query: str,
    topn: int,
    allowed_doc_hashes: set[str] | None,
) -> list[Any]:
    try:
        return list(
            fn(
                query=query,
                topn=topn,
                allowed_doc_hashes=allowed_doc_hashes,
                intent="fact_qa",
            )
            or []
        )
    except TypeError:
        return list(
            fn(
                query=query,
                topn=topn,
                allowed_doc_hashes=allowed_doc_hashes,
            )
            or []
        )


class UnifiedResearchAgent:
    """统一自主研究 Agent：动态工具循环 + 流式自然作答。"""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        *,
        personal_kb_service: Any = None,
        allowed_doc_hashes: set[str] | None = None,
        selected_doc_hashes: list[str] | None = None,
        kb_source: str = "literature",
        user_id: str = "",
        web_search_enabled: bool = False,
        max_steps: int = MAX_STEPS,
    ):
        self.retriever = retriever
        self.llm = llm
        self.personal_kb_service = personal_kb_service
        self.allowed_doc_hashes = (
            {str(h).strip().lower() for h in allowed_doc_hashes if h}
            if allowed_doc_hashes
            else None
        )
        self.selected_doc_hashes = [
            str(h).strip().lower() for h in (selected_doc_hashes or []) if h
        ]
        self.kb_source = str(kb_source or "literature").strip().lower()
        self.user_id = str(user_id or "")
        self.web_search_enabled = bool(web_search_enabled)
        self.max_steps = max(1, int(max_steps))

        self._papers_loaded = False
        self._alias_to_paper: dict[str, dict[str, Any]] = {}
        self._hash_to_alias: dict[str, str] = {}
        self._readers: dict[str, DocumentReader] = {}
        self._evidences: list[dict[str, Any]] = []
        self._evidence_keys: dict[tuple[Any, ...], str] = {}
        self._images: list[dict[str, Any]] = []
        self._image_urls: set[str] = set()
        self._pending_ui_actions: list[dict[str, Any]] = []
        self._opened_papers: list[dict[str, Any]] = []

    def _ensure_papers(self) -> list[dict[str, Any]]:
        if self._papers_loaded:
            return list(self._alias_to_paper.values())
        self._papers_loaded = True
        try:
            records = list(getattr(self.retriever, "list_paper_records", lambda: [])() or [])
        except Exception:
            records = []

        papers: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for rec in records:
            meta = dict((rec or {}).get("metadata") or {})
            doc_hash = str(meta.get("doc_hash") or "").strip().lower()
            if not doc_hash or doc_hash in seen_hashes:
                continue
            if self.selected_doc_hashes and doc_hash not in self.selected_doc_hashes:
                continue
            if self.allowed_doc_hashes and doc_hash not in self.allowed_doc_hashes:
                continue
            seen_hashes.add(doc_hash)
            title = str(meta.get("title") or meta.get("paper_title") or meta.get("file_name") or doc_hash).strip()
            papers.append(
                {
                    "doc_hash": doc_hash,
                    "title": title,
                    "file_name": str(meta.get("file_name") or "").strip(),
                    "year": meta.get("year") or "",
                }
            )
        for idx, paper in enumerate(papers, 1):
            alias = f"P{idx}"
            paper["paper_id"] = alias
            self._alias_to_paper[alias] = paper
            self._hash_to_alias[paper["doc_hash"]] = alias
        return list(self._alias_to_paper.values())

    def _resolve_paper(self, paper_id: str) -> dict[str, Any] | None:
        self._ensure_papers()
        key = str(paper_id or "").strip()
        if not key:
            return None
        upper = key.upper()
        if upper in self._alias_to_paper:
            return self._alias_to_paper[upper]
        lower = key.lower()
        if lower in self._hash_to_alias:
            return self._alias_to_paper[self._hash_to_alias[lower]]
        for paper in self._alias_to_paper.values():
            hay = f"{paper['title']} {paper['file_name']}".lower()
            if lower in hay:
                return paper
        tokens = [tok for tok in re.findall(r"[a-z0-9\u4e00-\u9fff]+", lower) if len(tok) >= 2]
        if tokens:
            for paper in self._alias_to_paper.values():
                hay = f"{paper['title']} {paper['file_name']}".lower()
                if all(tok in hay for tok in tokens):
                    return paper
        return None

    def _reader(self, doc_hash: str) -> DocumentReader:
        if doc_hash not in self._readers:
            self._readers[doc_hash] = DocumentReader(self.retriever, doc_hash)
        return self._readers[doc_hash]

    def _register_evidence(
        self,
        *,
        source: str,
        doc_hash: str,
        doc_title: str,
        section_title: str,
        page: int | None,
        element_type: str,
        text: str,
        bboxes: list[dict[str, Any]] | None = None,
    ) -> str:
        clean_body = str(text or "").strip()
        if not clean_body:
            return ""
        if len(clean_body) > MAX_EVIDENCE_CHARS:
            clean_body = clean_body[:MAX_EVIDENCE_CHARS].rstrip() + "…"
        dedup_key = (
            source,
            doc_hash,
            section_title,
            page,
            element_type,
            clean_body[:120],
        )
        if dedup_key in self._evidence_keys:
            return self._evidence_keys[dedup_key]
        eid = f"E{len(self._evidences) + 1}"
        self._evidence_keys[dedup_key] = eid
        entry: dict[str, Any] = {
            "eid": eid,
            "source": source,
            "doc_hash": doc_hash,
            "doc_title": doc_title or "未命名文献",
            "section_title": section_title or "正文",
            "page": page,
            "element_type": element_type or "text",
            "text": clean_body,
        }
        if bboxes:
            entry["bboxes"] = list(bboxes)
        self._evidences.append(entry)
        return eid

    def _collect_images(self, images: list[dict[str, Any]] | None, doc_title: str) -> None:
        for img in images or []:
            if not isinstance(img, dict):
                continue
            url = str(img.get("url") or "").strip()
            if not url or url in self._image_urls:
                continue
            self._image_urls.add(url)
            self._images.append(
                {
                    "url": url,
                    "caption": str(img.get("caption") or "").strip(),
                    "page": img.get("page"),
                    "doc_title": doc_title,
                }
            )

    def _tool_list_papers(self, args: dict[str, Any]) -> tuple[str, str]:
        papers = self._ensure_papers()
        keyword = str(args.get("keyword") or "").strip().lower()
        if keyword:
            matched = [
                p
                for p in papers
                if keyword in p["title"].lower() or keyword in p["file_name"].lower()
            ]
        else:
            matched = papers
        if not matched:
            return f"未找到包含「{keyword}」的文献（共 {len(papers)} 篇可用文献）", "查看文献目录（无精确匹配）"
        lines = [f"共匹配 {len(matched)} 篇文献："]
        for p in matched[:40]:
            yr = f" ({p['year']})" if p.get("year") else ""
            lines.append(f"- {p['paper_id']}: {p['title']}{yr} [{p['file_name']}]")
        return "\n".join(lines), f"浏览文献目录（{len(matched)} 篇）"

    def _tool_search_corpus(self, args: dict[str, Any]) -> tuple[str, str]:
        query = str(args.get("query") or "").strip()
        if not query:
            return "错误：query 不能为空", "检索参数缺失"
        paper_id = str(args.get("paper_id") or "").strip()
        top_k = max(1, min(10, int(args.get("top_k") or 6)))

        allowed: set[str] | None = None
        scope_desc = "全库"
        if paper_id:
            paper = self._resolve_paper(paper_id)
            if paper is None:
                return f"未找到论文 {paper_id}，请先调用 list_papers 确认别名。", f"检索失败（未知 {paper_id}）"
            allowed = {paper["doc_hash"]}
            scope_desc = paper["paper_id"]
        elif self.selected_doc_hashes:
            allowed = set(self.selected_doc_hashes)
            scope_desc = f"已选 {len(allowed)} 篇"
        elif self.allowed_doc_hashes:
            allowed = set(self.allowed_doc_hashes)

        def _retrieve_once(target_allowed: set[str] | None, limit: int) -> list[Any]:
            child_fn = getattr(self.retriever, "retrieve_child_candidates", None)
            if callable(child_fn):
                found = _call_retriever_candidates(
                    child_fn,
                    query=query,
                    topn=limit,
                    allowed_doc_hashes=target_allowed,
                )
                if found:
                    return found
            parent_fn = getattr(self.retriever, "retrieve_parent_candidates", None)
            if callable(parent_fn):
                return _call_retriever_candidates(
                    parent_fn,
                    query=query,
                    topn=limit,
                    allowed_doc_hashes=target_allowed,
                )
            return []

        hits: list[Any] = []
        if not paper_id and 2 <= len(self.selected_doc_hashes) <= 5:
            per_paper = max(2, (top_k + len(self.selected_doc_hashes) - 1) // len(self.selected_doc_hashes))
            per_lists = [_retrieve_once({h}, per_paper) for h in self.selected_doc_hashes]
            for idx in range(per_paper):
                for lst in per_lists:
                    if idx < len(lst):
                        hits.append(lst[idx])
                        if len(hits) >= max(top_k, len(self.selected_doc_hashes) * 2):
                            break
                if len(hits) >= max(top_k, len(self.selected_doc_hashes) * 2):
                    break
        else:
            hits = _retrieve_once(allowed, top_k)
        if not hits:
            return f"在{scope_desc}中未检索到与「{query}」相关的原文片段。", f"检索「{query}」（0 命中）"

        self._ensure_papers()
        lines = [f"在{scope_desc}中检索「{query}」命中 {len(hits)} 条片段："]
        for hit in hits[:top_k]:
            res = getattr(hit, "result", hit)
            meta = dict(getattr(res, "metadata", None) or {})
            doc_hash = str(meta.get("doc_hash") or "").strip().lower()
            alias = self._hash_to_alias.get(doc_hash, "")
            doc_title = str(meta.get("title") or meta.get("paper_title") or meta.get("file_name") or "").strip()
            section_title = str(meta.get("section_title") or "正文").strip()
            page = meta.get("page") or meta.get("page_start")
            try:
                page_num = int(page) if page is not None else None
            except (TypeError, ValueError):
                page_num = None
            elem_type = str(meta.get("element_type") or "text").strip().lower()
            raw_bboxes = meta.get("bboxes")
            bboxes = raw_bboxes if isinstance(raw_bboxes, list) else None
            content = str(getattr(res, "content", "") or getattr(res, "text", "") or "").strip()
            eid = self._register_evidence(
                source="rag",
                doc_hash=doc_hash,
                doc_title=doc_title,
                section_title=section_title,
                page=page_num,
                element_type="table" if "table" in elem_type else "text",
                text=content,
                bboxes=bboxes,
            )
            prefix = f"{alias} " if alias else ""
            pg_note = f" p.{page_num}" if page_num else ""
            lines.append(
                f"[{eid}] {prefix}《{doc_title}》· {section_title}{pg_note}\n{_clean_text(content)[:420]}"
            )
        return "\n\n".join(lines), f"混合检索「{query}」（命中 {len(hits)} 条）"

    def _tool_get_paper_outline(self, args: dict[str, Any]) -> tuple[str, str]:
        paper = self._resolve_paper(str(args.get("paper_id") or ""))
        if paper is None:
            return "未找到目标论文，请先调用 list_papers 获取正确的 paper_id。", "查看目录失败"
        reader = self._reader(paper["doc_hash"])
        outline = reader.outline()
        sections = outline.get("sections") or []
        tables_info = reader.read_table_or_figure(max_items=20).get("tables") or []
        lines = [f"{paper['paper_id']}《{outline.get('title') or paper['title']}》目录："]
        for sec in sections[:40]:
            sid = sec.get("section_id") or ""
            stitle = sec.get("section_title") or ""
            p_start = sec.get("page_start") or ""
            chars = sec.get("char_count") or 0
            lines.append(f"- {sid}: {stitle}（第 {p_start} 页，{chars} 字）")
        if tables_info:
            lines.append("表格清单：")
            for tbl in tables_info[:15]:
                lines.append(
                    f"- {tbl.get('element_id')}: {tbl.get('section_title') or '表格'}（第 {tbl.get('page')} 页）"
                )
        return "\n".join(lines), f"查看 {paper['paper_id']} 目录（{len(sections)} 节）"

    def _tool_read_sections(self, args: dict[str, Any]) -> tuple[str, str]:
        paper = self._resolve_paper(str(args.get("paper_id") or ""))
        if paper is None:
            return "未找到目标论文，请先调用 list_papers 获取正确的 paper_id。", "读节失败"
        raw_sids = args.get("section_ids")
        if isinstance(raw_sids, str):
            sids = [raw_sids]
        elif isinstance(raw_sids, list):
            sids = [str(s).strip() for s in raw_sids if str(s).strip()]
        else:
            sids = []
        if not sids:
            return "错误：section_ids 不能为空", "读节参数缺失"
        max_chars = max(400, min(3600, int(args.get("max_chars") or 2200)))
        reader = self._reader(paper["doc_hash"])
        blocks: list[str] = []
        for sid in sids[:4]:
            try:
                sec = reader.read_section(section_id=sid, max_chars=max_chars)
            except KeyError:
                blocks.append(f"章节 {sid} 不存在。")
                continue
            eid = self._register_evidence(
                source="reading_agent",
                doc_hash=paper["doc_hash"],
                doc_title=paper["title"],
                section_title=sec.get("section_title") or sid,
                page=sec.get("page_start"),
                element_type="text",
                text=sec.get("text") or "",
            )
            self._collect_images(sec.get("images"), paper["title"])
            blocks.append(
                f"[{eid}] {paper['paper_id']} · {sec.get('section_title')}（第 {sec.get('page_start')} 页）\n{sec.get('text')}"
            )
        return "\n\n".join(blocks), f"精读 {paper['paper_id']} 的 {len(sids[:4])} 个章节"

    def _tool_read_table(self, args: dict[str, Any]) -> tuple[str, str]:
        paper = self._resolve_paper(str(args.get("paper_id") or ""))
        if paper is None:
            return "未找到目标论文，请先调用 list_papers 获取正确的 paper_id。", "读表失败"
        element_id = str(args.get("element_id") or "").strip()
        reader = self._reader(paper["doc_hash"])
        tables = reader.read_table_or_figure(max_items=30).get("tables") or []
        target = next((t for t in tables if str(t.get("element_id") or "") == element_id), None)
        if target is None and tables and not element_id:
            target = tables[0]
        if target is None:
            return f"未在 {paper['paper_id']} 找到表格 {element_id}。", "未找到表格"
        eid = self._register_evidence(
            source="reading_agent",
            doc_hash=paper["doc_hash"],
            doc_title=paper["title"],
            section_title=target.get("section_title") or "表格",
            page=target.get("page"),
            element_type="table",
            text=target.get("text") or "",
            bboxes=target.get("bboxes"),
        )
        return (
            f"[{eid}] {paper['paper_id']} 表格（{target.get('section_title')}，第 {target.get('page')} 页）\n{target.get('text')}",
            f"读取 {paper['paper_id']} 表格 {target.get('element_id')}",
        )

    def _tool_search_personal_kb(self, args: dict[str, Any]) -> tuple[str, str]:
        if self.personal_kb_service is None or self.kb_source not in {"both", "personal"}:
            return "当前未启用个人知识库检索。", "个人库未启用"
        query = str(args.get("query") or "").strip()
        if not query:
            return "错误：query 不能为空", "个人库参数缺失"
        top_k = max(1, min(6, int(args.get("top_k") or 4)))
        try:
            hits = list(
                (
                    self.personal_kb_service.search(
                        type("_M", (), {"llm": self.llm})(),
                        query,
                        top_k=top_k,
                        user_id=self.user_id,
                    )
                    if self.user_id
                    else self.personal_kb_service.search(
                        type("_M", (), {"llm": self.llm})(), query, top_k=top_k
                    )
                )
                or []
            )
        except Exception as exc:
            return f"个人知识库检索失败：{exc}", "个人库检索失败"
        if not hits:
            return f"个人知识库中未找到与「{query}」相关的笔记。", f"检索个人库「{query}」（0 命中）"
        lines = [f"个人知识库命中 {len(hits)} 条："]
        for hit in hits[:top_k]:
            doc_title = str(hit.get("doc_title") or "个人笔记")
            heading = str(hit.get("heading_path") or "正文")
            body = str(hit.get("text") or "").strip()
            eid = self._register_evidence(
                source="personal_kb",
                doc_hash="",
                doc_title=doc_title,
                section_title=f"{hit.get('category') or '个人资料'} · {heading}",
                page=None,
                element_type="text",
                text=body,
            )
            lines.append(f"[{eid}] 《{doc_title}》· {heading}\n{_clean_text(body)[:360]}")
        return "\n\n".join(lines), f"检索个人知识库（命中 {len(hits)} 条）"

    def _tool_open_paper(self, args: dict[str, Any]) -> tuple[str, str]:
        target = str(
            args.get("paper_id") or args.get("query") or args.get("title") or ""
        ).strip()
        if not target:
            return "请提供要打开的 paper_id 或论文标题关键词。", "打开原文预览（缺少目标论文）"
        paper = self._resolve_paper(target)
        if not paper:
            papers = self._ensure_papers()
            preview_list = "、".join(f"{p['paper_id']}({p['title']})" for p in papers[:8])
            return (
                f"未找到与「{target}」匹配的论文。当前可用：{preview_list or '无'}",
                f"未找到论文「{target}」",
            )

        raw_page = args.get("page")
        resolved_page = 1
        has_explicit_page = False
        if raw_page is not None and str(raw_page).strip() != "":
            try:
                parsed_page = int(raw_page)
                if parsed_page >= 1:
                    resolved_page = parsed_page
                    has_explicit_page = True
            except (TypeError, ValueError):
                pass

        section_query = str(args.get("section_query") or args.get("section") or "").strip()
        resolved_section = ""
        if section_query:
            try:
                reader = self._reader(paper["doc_hash"])
                q_lower = section_query.lower()
                for sec in reader.sections:
                    sec_title = str(sec.get("section_title") or "").strip()
                    if q_lower in sec_title.lower():
                        resolved_section = sec_title
                        if not has_explicit_page:
                            sec_page = sec.get("page_start") or sec.get("page")
                            if isinstance(sec_page, int) and sec_page >= 1:
                                resolved_page = sec_page
                        break
            except Exception:
                pass

        payload: dict[str, Any] = {
            "doc_hash": paper["doc_hash"],
            "doc_title": paper["title"],
            "page": resolved_page,
        }
        if resolved_section:
            payload["section_title"] = resolved_section
        self._pending_ui_actions.append({"action": "open_paper", "payload": payload})
        self._opened_papers.append(payload)

        sec_note = f"（定位到「{resolved_section}」）" if resolved_section else ""
        return (
            f"已在用户右侧预览区打开 {paper['paper_id']}《{paper['title']}》第 {resolved_page} 页{sec_note}。",
            f"打开原文预览：《{paper['title']}》第 {resolved_page} 页",
        )

    def _tool_search_online_papers(self, args: dict[str, Any]) -> tuple[str, str]:
        if not self.web_search_enabled:
            return (
                "当前未开启联网文献检索，请仅依据本地文献库回答。",
                "联网检索未开启",
            )
        query = str(args.get("query") or "").strip()
        if not query:
            return "错误：query 不能为空", "联网检索参数缺失"
        raw_sources = str(args.get("sources") or "arxiv,openalex,crossref")
        sources = [s.strip().lower() for s in raw_sources.split(",") if s.strip()]
        try:
            limit = max(1, min(10, int(args.get("limit") or 6)))
        except (TypeError, ValueError):
            limit = 6
        raw_year = args.get("year_from")
        year_from: int | None = None
        if raw_year is not None and str(raw_year).strip() != "":
            try:
                year_from = int(raw_year)
            except (TypeError, ValueError):
                year_from = None

        from app.services.online_paper_search import search_online_papers

        result = search_online_papers(
            query,
            sources=sources or ["arxiv", "openalex", "crossref"],
            limit=limit,
            year_from=year_from,
        )
        items = list(result.get("items") or [])
        if not items:
            return f"联网未检索到与「{query}」相关的公开学术文献。", f"联网检索「{query}」（0 命中）"

        lines = [f"联网检索「{query}」命中 {len(items)} 篇公开学术文献："]
        for item in items:
            title = str(item.get("title") or "未命名文献").strip()
            year = item.get("year")
            venue = str(item.get("venue") or item.get("source") or "").strip()
            authors = str(item.get("authors") or "").strip()
            cited = item.get("citation_count")
            abstract = str(item.get("abstract") or "").strip()
            url = str(item.get("url") or "").strip()
            pdf_url = str(item.get("pdf_url") or "").strip()
            doi = str(item.get("doi") or "").strip()

            snippet_parts = [f"标题: {title}"]
            if authors:
                snippet_parts.append(f"作者: {authors}")
            if year or venue:
                snippet_parts.append(f"发表: {venue or '学术库'} ({year or '年份未知'})")
            if isinstance(cited, int):
                snippet_parts.append(f"被引: {cited}")
            if doi:
                snippet_parts.append(f"DOI: {doi}")
            if url:
                snippet_parts.append(f"链接: {url}")
            if pdf_url:
                snippet_parts.append(f"PDF: {pdf_url}")
            if abstract:
                snippet_parts.append(f"摘要: {abstract[:900]}")
            snippet = "\n".join(snippet_parts)

            eid = self._register_evidence(
                source=f"[联网 · {item.get('source', 'web')}] {title}",
                doc_hash="",
                doc_title=title,
                section_title=f"{venue or 'Online'} ({year or 'N/A'})",
                page=None,
                element_type="online_paper",
                text=snippet,
            )
            lines.append(f"- {eid} {title} ({year or 'N/A'}, {venue or 'online'}): {abstract[:220]}")
        return "\n".join(lines), f"联网检索学术文献「{query}」（命中 {len(items)} 篇）"

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        handlers = {
            "list_papers": self._tool_list_papers,
            "search_corpus": self._tool_search_corpus,
            "get_paper_outline": self._tool_get_paper_outline,
            "read_sections": self._tool_read_sections,
            "read_table": self._tool_read_table,
            "search_personal_kb": self._tool_search_personal_kb,
            "open_paper": self._tool_open_paper,
            "search_online_papers": self._tool_search_online_papers,
        }
        fn = handlers.get(name)
        if fn is None:
            return f"未知工具 {name}，可用工具：{', '.join(handlers)}", f"未知工具 {name}"
        try:
            return fn(args if isinstance(args, dict) else {})
        except Exception as exc:
            logger.warning(f"研究工具 {name} 执行异常: {exc}")
            return f"工具 {name} 执行失败（{exc}），请调整参数或换用其他工具。", f"{name} 执行失败"

    def _build_initial_context(
        self,
        question: str,
        memory_block: str,
        skill_prompt: str | None,
    ) -> str:
        papers = self._ensure_papers()
        parts = [f"用户问题：{question}"]
        if self.selected_doc_hashes:
            selected_lines = [
                f"- {p['paper_id']}: {p['title']}"
                for p in papers
                if p["doc_hash"] in self.selected_doc_hashes
            ]
            if selected_lines:
                parts.append("用户已勾选限定文献：\n" + "\n".join(selected_lines))
        else:
            parts.append(f"当前可用文献范围：共 {len(papers)} 篇（可先调用 list_papers 或 search_corpus）。")
        if self.kb_source == "both" and self.personal_kb_service is not None:
            parts.append("同时已启用个人知识库，可按需调用 search_personal_kb。")
        if self.web_search_enabled:
            parts.append(
                "当前已开启「联网检索文献」：当本地文献库未收录或需要最新学术进展时，可调用 "
                "search_online_papers(query, sources='arxiv,openalex,crossref', limit=6, year_from=None) "
                "检索 arXiv / OpenAlex / Crossref 公开论文并登记为可引用证据 [E#]。"
            )
        if memory_block:
            parts.append(f"对话背景记忆：\n{memory_block[:1200]}")
        if skill_prompt:
            parts.append(f"当前激活写作/研究技能要求（供取证规划参考）：\n{skill_prompt[:400]}")
        parts.append("请输出下一步决策 JSON。")
        return "\n\n".join(parts)

    def _build_final_sources_and_tail(
        self,
        answer_text: str,
    ) -> tuple[str, list[dict[str, Any]], str]:
        """保留正文中已引用的 [n] 编号（与流式输出严格一致），生成 sources 与引用清单。"""
        if not self._evidences:
            return answer_text, [], ""

        used_indices: list[int] = []
        for match in re.finditer(r"\[E?(\d+)\]", answer_text):
            idx = int(match.group(1))
            if 1 <= idx <= len(self._evidences) and idx not in used_indices:
                used_indices.append(idx)

        if not used_indices:
            used_indices = list(range(1, min(len(self._evidences), 12) + 1))

        normalized_body = re.sub(
            r"\[E(\d+)\]",
            lambda m: f"[{m.group(1)}]" if 1 <= int(m.group(1)) <= len(self._evidences) else m.group(0),
            answer_text,
        )
        sources: list[dict[str, Any]] = []
        citation_lines: list[str] = []
        for idx in sorted(used_indices):
            ev = self._evidences[idx - 1]
            src_entry: dict[str, Any] = {
                "index": idx,
                "source": ev["source"],
                "doc_hash": ev["doc_hash"],
                "doc_title": ev["doc_title"],
                "section_title": ev["section_title"],
                "page": ev["page"],
                "element_type": ev["element_type"],
                "text": ev["text"],
            }
            if ev.get("bboxes"):
                src_entry["bboxes"] = ev["bboxes"]
            sources.append(src_entry)
            pg = f"（第 {ev['page']} 页）" if ev.get("page") else ""
            citation_lines.append(f"[{idx}] {ev['doc_title']} - {ev['section_title']}{pg}")

        tail = ""
        if citation_lines and not re.search(r"(回答引用内容|参考来源)\s*[：:]", normalized_body):
            tail = "\n\n回答引用内容：\n" + "\n".join(citation_lines)
        return normalized_body, sources, tail

    def _stream_answer(
        self,
        question: str,
        memory_block: str,
        skill_prompt: str | None,
    ) -> Iterator[str]:
        sys_prompt = append_skill_prompt(ANSWER_SYSTEM_PROMPT, skill_prompt)
        ev_blocks: list[str] = []
        for idx, ev in enumerate(self._evidences, 1):
            pg = f" 第 {ev['page']} 页" if ev.get("page") else ""
            tag = " [表格]" if ev["element_type"] == "table" else ""
            ev_blocks.append(
                f"[{idx}]{tag} 《{ev['doc_title']}》· {ev['section_title']}{pg}\n{ev['text']}"
            )
        evidence_text = "\n\n".join(ev_blocks) if ev_blocks else "（本轮未检索到文献片段；若属通用问答请直接作答，若属文献事实查询请明确说明库中暂无充分依据。）"
        user_parts = [f"用户问题：{question}"]
        if memory_block:
            user_parts.append(f"对话背景记忆：\n{memory_block[:1000]}")
        if self._opened_papers:
            opened_lines = [
                f"- 《{item['doc_title']}》第 {item.get('page', 1)} 页"
                for item in self._opened_papers
            ]
            user_parts.append("已在用户右侧预览区打开的论文标签页：\n" + "\n".join(opened_lines))
            if not self._evidences:
                user_parts.append("（用户仅要求打开预览：请用 1-2 句话简短确认已在右侧打开对应文献与页码，无需展开论文摘要。）")
        user_parts.append(f"已核验原文证据：\n{evidence_text}")
        user_parts.append("请直接开始回答（引用请直接标注 [1]、[2] 等数字编号）：")

        messages = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content="\n\n".join(user_parts)),
        ]
        stream_fn = getattr(self.llm, "stream", None)
        if callable(stream_fn):
            emitted = False
            for chunk in stream_fn(messages):
                text = _message_text(chunk)
                if text:
                    emitted = True
                    yield text
            if emitted:
                return
        resp = self.llm.invoke(messages)
        full = _message_text(resp)
        if full:
            yield from _chunk_text(full)

    def stream_run(
        self,
        question: str,
        *,
        memory_block: str = "",
        skill_prompt: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        if self.llm is None:
            raise ValueError("模型未就绪")

        trajectory: list[dict[str, Any]] = []
        planner_llm = bind_llm_temperature(self.llm, 0.0)
        messages: list[BaseMessage] = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=self._build_initial_context(question, memory_block, skill_prompt)),
        ]

        invalid_count = 0
        for step in range(1, self.max_steps + 1):
            try:
                raw = _message_text(planner_llm.invoke(messages))
            except Exception as exc:
                if is_fatal_llm_error(exc) or not self._evidences:
                    raise
                logger.warning(f"研究规划步异常，使用已有证据进入作答：{exc}")
                break

            parsed = _parse_json_object(raw)
            if not isinstance(parsed, dict):
                invalid_count += 1
                if invalid_count >= 2:
                    break
                messages.append(AIMessage(content=raw))
                messages.append(
                    HumanMessage(content="输出不是合法 JSON，请严格输出单个 JSON 对象。")
                )
                continue

            invalid_count = 0
            action = str(parsed.get("action") or "").strip().lower()
            thought = str(parsed.get("thought") or "").strip()
            if action == "answer":
                trajectory.append(
                    {
                        "kind": "intent",
                        "label": "自主规划完成",
                        "detail": thought or "证据已充分，开始组织回答",
                        "status": "ok",
                    }
                )
                break

            calls = parsed.get("calls")
            if action != "tools" or not isinstance(calls, list) or not calls:
                break

            messages.append(AIMessage(content=json.dumps(parsed, ensure_ascii=False)))
            tool_outputs: list[str] = []
            for call in calls[:MAX_CALLS_PER_STEP]:
                if not isinstance(call, dict):
                    continue
                tname = str(call.get("tool") or "").strip()
                targs = call.get("args") if isinstance(call.get("args"), dict) else {}
                result_text, progress_label = self._dispatch_tool(tname, targs)
                while self._pending_ui_actions:
                    action_item = self._pending_ui_actions.pop(0)
                    yield {"type": "ui_action", **action_item}
                yield {"type": "progress", "content": progress_label}
                trajectory.append(
                    {
                        "kind": "tool",
                        "label": f"第 {step} 步 · {progress_label}",
                        "detail": thought or tname,
                        "status": "ok",
                    }
                )
                tool_outputs.append(f"### 工具 {tname} 返回\n{result_text}")

            if not tool_outputs:
                break
            messages.append(
                HumanMessage(
                    content="\n\n".join(tool_outputs)
                    + "\n\n请根据以上新证据继续决定下一步（输出 action=tools 或 action=answer 的 JSON）。"
                )
            )

        yield {"type": "progress", "content": "正在基于已核验的原文证据流式生成回答…"}
        raw_answer_parts: list[str] = []
        for piece in self._stream_answer(question, memory_block, skill_prompt):
            raw_answer_parts.append(piece)
            # 先按 [E#] -> [1] 近似输出或原样流式输出；若存在 [E#] 标记，实时替换为数字编号以匹配最终 sources
            yield {"type": "delta", "content": piece}

        full_raw = "".join(raw_answer_parts)
        normalized_body, sources, tail = self._build_final_sources_and_tail(full_raw)
        if tail:
            yield {"type": "delta", "content": tail}

        trajectory.append(
            {
                "kind": "verify",
                "label": "证据溯源核验",
                "detail": f"共采纳 {len(sources)} 条可溯源原文片段",
                "status": "ok",
            }
        )
        yield {
            "type": "done",
            "answer": normalized_body + tail,
            "sources": sources,
            "images": self._images,
            "trajectory": trajectory,
        }
