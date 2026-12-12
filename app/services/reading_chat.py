"""把精读 Agent 的结果转成问答页可直接渲染的回答。

输出与常规问答保持一致：Markdown 正文（模块归纳，末尾 `[n]` 引用编号）
+ 「回答引用内容」清单（前端解析为 REFERENCES 区块）+ 文献配图。
"""

from __future__ import annotations

import re
from typing import Any

CATEGORY_ORDER = ["contributions", "method", "experiments", "limitations"]
CATEGORY_LABELS = {
    "contributions": "贡献与主张",
    "method": "方法与机制",
    "experiments": "实验与结果",
    "limitations": "局限与未来工作",
}

READING_INTENT_PATTERN = re.compile(
    r"(精读|细读|通读|深读|逐节|逐段|通篇|全文总结|读一遍|帮我读|详细读|"
    r"逐章|总结(一下)?这(篇|篇论文|篇文章)|这(篇|篇论文|篇文章)(主要)?(讲|说))"
)


def detect_reading_intent(message: str) -> bool:
    return bool(READING_INTENT_PATTERN.search(str(message or "")))


def build_reading_answer(
    result: dict[str, Any],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 (markdown, sources, images)，字段形状与 /api/chat/stream 现有事件一致。"""

    notes = result.get("notes") or {}
    summaries = result.get("summaries") or {}
    sources: list[dict[str, Any]] = []
    citation_lines: list[str] = []
    index_of: dict[str, int] = {}
    group_index: dict[tuple[Any, ...], int] = {}

    for category in CATEGORY_ORDER:
        for item in notes.get(category, []) or []:
            evidence_id = str(item.get("evidence_id") or "")
            if not evidence_id or evidence_id in index_of:
                continue
            element_id = str(item.get("element_id") or "").strip()
            paragraph_text = str(item.get("paragraph_text") or "").strip()
            if element_id:
                group_key: tuple[Any, ...] = ("elem", element_id)
            elif paragraph_text:
                group_key = (
                    "para",
                    str(item.get("section_title") or ""),
                    item.get("page_start"),
                    paragraph_text[:120],
                )
            else:
                group_key = ("ev", evidence_id)

            existing_idx = group_index.get(group_key)
            if existing_idx is not None:
                index_of[evidence_id] = existing_idx
                if item.get("bboxes"):
                    existing_source = sources[existing_idx - 1]
                    merged = list(existing_source.get("bboxes") or [])
                    for box in item["bboxes"]:
                        if box not in merged:
                            merged.append(box)
                    if merged:
                        existing_source["bboxes"] = merged
                continue

            index = len(sources) + 1
            index_of[evidence_id] = index
            group_index[group_key] = index
            source_entry: dict[str, Any] = {
                "index": index,
                "source": "reading_agent",
                "doc_hash": result.get("doc_hash") or "",
                "doc_title": result.get("title") or "",
                "section_title": item.get("section_title") or "",
                "page": item.get("page_start"),
                "element_type": item.get("element_type") or "text",
                "text": paragraph_text or item.get("text") or "",
            }
            if item.get("bboxes"):
                source_entry["bboxes"] = list(item["bboxes"])
            sources.append(source_entry)
            citation_lines.append(f"[{index}] {item.get('citation') or ''}")

    def map_marks(text: str) -> str:
        def repl(match: re.Match) -> str:
            index = index_of.get(match.group(1))
            return f"[{index}]" if index else ""

        mapped = re.sub(r"\[(E\d+)\]", repl, str(text or ""))
        return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", mapped)

    lines: list[str] = []
    llm_error = str(result.get("llm_error") or result.get("summary_error") or "").strip()
    summary_status = str(result.get("summary_status") or "").strip().lower()
    fallback_reason = str(result.get("fallback_reason") or "").strip()
    if llm_error:
        lines.append(
            f"> {llm_error}。以下先为你提取该文献各模块的原文关键摘录，恢复模型后可重新生成综合归纳。"
        )
        lines.append("")
    elif fallback_reason:
        lines.append(
            "> 本次自主精读没有完成，已切换为快速精读模式；"
            "换个更具体的问法（点明小节或公式）再试，通常会得到更细的归纳。"
        )
        lines.append("")
    if result.get("cached"):
        lines.append("> 以下为刚才同一问题的精读结果。")
        lines.append("")
    for category in CATEGORY_ORDER:
        label = CATEGORY_LABELS[category]
        summary = summaries.get(category) or {}
        text = map_marks(summary.get("text") or "").strip()
        lines.append(f"### {label}")
        if text:
            lines.append(text)
        else:
            items = notes.get(category, []) or []
            if items and (llm_error or summary_status in {"failed", "skipped", "disabled"}):
                for item in items[:3]:
                    idx = index_of.get(str(item.get("evidence_id") or ""))
                    snippet = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
                    if len(snippet) > 220:
                        snippet = snippet[:220].rstrip() + "…"
                    mark = f" [{idx}]" if idx else ""
                    lines.append(f"- {snippet}{mark}")
            elif items:
                first = index_of.get(str(items[0].get("evidence_id") or ""))
                tail = f"，原文见 [{first}]" if first else ""
                lines.append(f"模型判定该模块证据不足以归纳{tail}。")
            else:
                lines.append("本轮精读未取得该模块的可核验引文。")
        lines.append("")

    citations = citation_lines
    markdown = "\n".join(lines).rstrip()
    if citations:
        markdown += "\n\n回答引用内容：\n" + "\n".join(citations)
    else:
        markdown += "\n\n本次精读没有产生可核验的原文引用。"

    images: list[dict[str, Any]] = []
    for image in result.get("images") or []:
        images.append(
            {
                "url": image.get("url"),
                "caption": image.get("caption") or "",
                "page": image.get("page"),
                "doc_title": result.get("title") or "",
            }
        )
    return markdown, sources, images


def build_reading_trajectory(result: dict[str, Any]) -> list[dict[str, Any]]:
    """把精读 Agent 的 trace 转换成前端「思考与取证轨迹」结构化步骤列表。"""
    raw_trace = result.get("trace") or []
    steps: list[dict[str, Any]] = []
    for item in raw_trace:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip()
        if action == "prefill":
            secs = item.get("sections") or []
            steps.append(
                {
                    "kind": "prefill",
                    "label": "预读论文骨架",
                    "detail": f"已预读 {len(secs)} 个核心章节（摘要 / 引言 / 结论）",
                    "status": "ok",
                }
            )
        elif action == "memory_seed":
            secs = item.get("sections") or []
            steps.append(
                {
                    "kind": "memory",
                    "label": "复用阅读记忆",
                    "detail": f"沿用此前精读的 {len(secs)} 节摘录，聚焦未读缺口",
                    "status": "ok",
                }
            )
        elif action == "tool":
            tool = str(item.get("tool") or "tool")
            tool_label = {
                "list_sections": "查看目录",
                "read_section": "精读章节",
                "read_sections_batch": "批量精读",
                "search": "原文检索",
                "search_and_read": "检索并精读",
                "semantic_search": "语义检索",
                "list_elements": "查看图表清单",
                "read_table": "读取表格",
            }.get(tool, tool)
            why = str(item.get("why") or "").strip()
            chars = int(item.get("chars") or 0)
            args = item.get("args") or {}
            raw_sids = args.get("section_ids")
            sids_text = (
                ", ".join(str(x) for x in raw_sids)
                if isinstance(raw_sids, list)
                else str(raw_sids or "")
            )
            target = (
                args.get("section_id")
                or sids_text
                or args.get("keyword")
                or args.get("element_id")
                or ""
            )
            detail_parts = [part for part in (why, f"目标：{target}" if target else "", f"{chars} 字" if chars else "") if part]
            steps.append(
                {
                    "kind": "tool",
                    "label": f"第 {item.get('step', '?')} 步 · {tool_label}",
                    "detail": " · ".join(detail_parts) or "执行取证调用",
                    "status": "ok",
                }
            )
        elif action == "invalid_output":
            steps.append(
                {
                    "kind": "gate",
                    "label": f"第 {item.get('step', '?')} 步输出格式异常",
                    "detail": "非合法 JSON 格式，已退回重试",
                    "status": "warn",
                }
            )
        elif action == "final":
            steps.append(
                {
                    "kind": "verify",
                    "label": f"第 {item.get('step', '?')} 步提交精读结论",
                    "detail": "取证完成，进入引文逐字核验与模块归纳",
                    "status": "ok",
                }
            )
        elif action == "reject_final":
            steps.append(
                {
                    "kind": "gate",
                    "label": f"第 {item.get('step', '?')} 步质量闸门拦截",
                    "detail": str(item.get("reason") or "补充取证后重试"),
                    "status": "warn",
                }
            )
        elif action == "verify_quotes":
            verified = int(item.get("verified") or 0)
            unverified = int(item.get("unverified") or 0)
            steps.append(
                {
                    "kind": "verify",
                    "label": "引文逐字核验",
                    "detail": f"通过 {verified} 条" + (f"，过滤未核验 {unverified} 条" if unverified else ""),
                    "status": "ok" if verified else "warn",
                }
            )
        elif action == "read_section":
            steps.append(
                {
                    "kind": "tool",
                    "label": f"快速读取 {item.get('section_title') or ''}",
                    "detail": f"抽取 {item.get('snippets', 0)} 条关键摘录",
                    "status": "ok",
                }
            )
        elif action == "get_outline":
            steps.append(
                {
                    "kind": "outline",
                    "label": "扫描论文结构",
                    "detail": f"共 {item.get('sections', 0)} 节 · {item.get('tables', 0)} 表 · {item.get('images', 0)} 图",
                    "status": "ok",
                }
            )
    return steps


def chunk_markdown(text: str, size: int = 120) -> list[str]:
    """按段落切块，让前端逐段渲染而不是一次性吐出。"""
    chunks: list[str] = []
    buffer = ""
    for line in str(text or "").splitlines(keepends=True):
        if len(buffer) + len(line) > size and buffer:
            chunks.append(buffer)
            buffer = ""
        buffer += line
    if buffer:
        chunks.append(buffer)
    return chunks or [""]
