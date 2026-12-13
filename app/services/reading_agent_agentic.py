"""工具循环精读 Agent：读什么由模型决定，代码只负责取证与校验。

与确定性流水线（`reading_agent.ReaderAgent`）的区别：

1. 不再按章节角色标签挑选 Method / Experiments，而是把「列章节、读章节、检索原句、
   读表格」交给模型自己按需调用；
2. 初始前缀只发送一次静态论文目录与预读摘录，每轮工具调用与返回采用追加式多轮消息，
   章节原文存在外部事实库里，模型要细节就用 offset 续读，避免上下文被原文堆满；
3. 提交结论时要求每条论断附带逐字引文与 section_id，代码校验引文确实出现在原文中
   才编号 `E#`；对不上的整条丢弃，并记入 trace 的 `unverified` 计数。

模型不可用时，路由层回退到确定性流水线，接口行为不变。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import bind_llm_temperature
from app.services.reading_agent import (
    DocumentReader,
    ReadingAgent,
    _citation,
    _clean_text,
    _message_text,
    _parse_json_object,
    format_llm_error_hint,
)
from app.services.reading_agent_gates import (  # noqa: F401 - 转发导出，旧导入路径保持可用
    APPENDIX_TITLE_KEYS as APPENDIX_TITLE_KEYS,
)
from app.services.reading_agent_gates import (
    FORMULA_MARKERS as FORMULA_MARKERS,
)
from app.services.reading_agent_gates import (
    GATE_KIND_LABELS,
    HARD_GATE_KINDS,
    _section_display,
    _section_label,
    ensure_requested_in_summary,
    final_feedback,
    fuzzy_locate,
    locate,
    requested_targets,
)
from app.services.reading_agent_gates import (
    SECTION_CONTENT_CHECKS as SECTION_CONTENT_CHECKS,
)
from app.services.reading_agent_gates import (
    _extract_refs as _extract_refs,
)
from app.services.reading_agent_gates import (
    _mostly_covered as _mostly_covered,
)
from app.services.reading_agent_gates import (
    _norm as _norm,
)
from app.services.reading_agent_gates import (
    formula_tokens as formula_tokens,
)
from app.services.reading_agent_prompts import (  # noqa: F401 - 转发导出，旧导入路径保持可用
    CATEGORY_LABELS,
    CATEGORY_SECTION_HINTS,
    DEFAULT_ORDER,
    FULL_TEXT_MAX_CHARS,
    FULL_TEXT_MAX_SECTIONS,
    FULL_TEXT_SYSTEM_PROMPT,
    MAX_CALLS_PER_STEP,
    MAX_CHARS,
    MAX_LLM_RETRIES,
    MAX_NOTES_PER_CATEGORY,
    MAX_STEPS,
    READ_LIMIT,
    SYSTEM_PROMPT,
)
from app.services.reading_agent_prompts import (
    TOOL_GUIDE as TOOL_GUIDE,
)
from app.services.reading_agent_session import _ReadingSession
from app.services.reading_cache import reading_memory_cache

LLM_FATAL_PREFIX = "LLM_FATAL: "

_FATAL_LLM_ERROR_TOKENS = (
    "401",
    "402",
    "403",
    "404",
    "insufficient_balance",
    "insufficient balance",
    "invalid_api_key",
    "invalid api key",
    "authentication",
    "unauthorized",
    "model_not_found",
)


def _is_fatal_llm_error(exc: Exception) -> bool:
    """鉴权/余额/模型不存在等不可通过重试恢复的错误，应立即快速失败并回退。"""
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in {400, 401, 402, 403, 404}:
        return True
    lowered = str(exc or "").lower()
    return any(token in lowered for token in _FATAL_LLM_ERROR_TOKENS)


class AgenticReadingAgent:
    """模型自主决定阅读路径的精读 Agent，输出结构与确定性流水线兼容。"""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        *,
        max_steps: int = MAX_STEPS,
        on_progress: Callable[[str], None] | None = None,
        reuse_memory: bool = True,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_steps = max_steps
        self.on_progress = on_progress
        # 同一文献换问题再问时，是否带入此前精读抽到的摘录。
        self.reuse_memory = reuse_memory
        self._active_skill_prompt: str | None = None

    def _bound_llm(self):
        """工具循环与引文核验使用低温（0.1），降低 JSON 漂移与改写幻觉。"""
        return bind_llm_temperature(self.llm, 0.1)

    # ---- 主循环 --------------------------------------------------------
    def run(
        self,
        doc_id: str,
        *,
        focus: str = "",
        question: str = "",
        max_chars_per_section: int = 2400,
        mode: str = "tool",
        skill_prompt: str | None = None,
    ) -> dict[str, Any]:
        if self.llm is None:
            raise ValueError("模型未就绪，无法运行工具循环精读")
        self._active_skill_prompt = skill_prompt
        reader = DocumentReader(self.retriever, doc_id)
        session = _ReadingSession(reader, char_budget=MAX_CHARS, max_steps=self.max_steps)
        art = reader.read_table_or_figure(max_items=4)
        total_tables = sum(
            1
            for element in getattr(reader, "elements", [])
            if "table" in str(element.get("element_type") or "").lower()
        )
        doc_meta = {
            "title": reader.title,
            "year": reader.year,
            "section_count": len([s for s in reader.sections if not s["is_noise_section"]]),
            "chunk_count": sum(s["chunk_count"] for s in reader.sections),
            "table_count": max(total_tables, len(art["tables"])),
            "image_count": len(art["images"]),
        }
        intent = "；".join(bit for bit in [focus and f"侧重：{focus}", question] if bit)
        session.question = intent
        if self._full_text_eligible(reader, mode, intent):
            result = self._run_full_text(
                reader, session, focus=focus, intent=intent, doc_meta=doc_meta, art=art
            )
            if result is not None:
                return result
            logger.info("短文档全文模式未产出可核验结论，回退章节工具循环")
        if self.reuse_memory:
            seeded = session.seed_memory(reading_memory_cache.get(doc_id))
            if seeded:
                self._emit_progress(f"沿用此前精读的 {len(seeded)} 节摘录，只补读缺口")
                session.trace.append({"action": "memory_seed", "sections": seeded})
        try:
            return self._run_tool_loop(reader, session, focus, intent, doc_meta, art)
        finally:
            # 无论结论是否被接受，这次读到的原文摘录对同一文献的后续追问都有用。
            reading_memory_cache.put(doc_id, session)

    def _run_tool_loop(
        self,
        reader: DocumentReader,
        session: _ReadingSession,
        focus: str,
        intent: str,
        doc_meta: dict[str, Any],
        art: dict[str, Any],
    ) -> dict[str, Any]:
        prefilled = session.prefill_skeleton()
        if prefilled:
            self._emit_progress("已预读摘要与结论，正在梳理论文结构")
            session.trace.append({"action": "prefill", "sections": prefilled})
        final_payload: dict[str, Any] | None = None
        step = 0
        soft_cap = self.max_steps
        llm_errors = 0
        consecutive_repeats = 0
        fatal_error: str | None = None
        rank_query = (focus or "").strip() or intent
        # 严格保持前缀字节级稳定：SystemMessage + 静态论文目录/预读摘录作为固定前缀，
        # 每轮仅追加 AIMessage(raw) + HumanMessage(delta)，最大化 KV Prefix Cache 命中率。
        messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=session.bootstrap_prompt(question=rank_query, doc_meta=doc_meta)),
        ]
        while True:
            step += 1
            if step > soft_cap:
                break
            steps_left = soft_cap - step + 1
            pending_quotes: list[str] = []
            pending_tables: list[str] = []
            if step > 1:
                delta, pending_quotes, pending_tables = session.prepare_step_delta(
                    question=rank_query, steps_left=steps_left
                )
                messages.append(HumanMessage(content=delta))
                if len(messages) > 24:
                    tail = messages[-22:]
                    while tail and not isinstance(tail[0], AIMessage):
                        tail = tail[1:]
                    messages = messages[:2] + tail
            try:
                response = (self._bound_llm() or self.llm).invoke(messages)
                raw = _message_text(response)
            except Exception as exc:
                # 鉴权、余额不足、模型不存在等错误重试无意义，立即中断以便路由快速回退。
                if _is_fatal_llm_error(exc):
                    fatal_error = format_llm_error_hint(exc)
                    logger.warning(f"工具循环精读遇到不可恢复的模型错误，立即中止：{exc}")
                    break
                # 单次网络 / 服务端瞬时错误不应让整次精读回退：退避后重跑同一轮。
                llm_errors += 1
                logger.warning(f"工具循环精读调用失败（第 {step} 步，第 {llm_errors} 次）：{exc}")
                if llm_errors > MAX_LLM_RETRIES:
                    break
                time.sleep(1.5 * llm_errors)
                step -= 1
                if step >= 1 and messages and isinstance(messages[-1], HumanMessage):
                    messages.pop()
                continue
            session.commit_reported(pending_quotes, pending_tables)
            messages.append(AIMessage(content=raw))
            native_calls = self._extract_native_tool_calls(response)
            if native_calls is not None:
                payload = {"tools": native_calls, "why": ""}
            else:
                payload = _parse_json_object(raw)
                if not isinstance(payload, dict):
                    logger.debug(f"精读第 {step} 步输出无法解析：{raw[:300]}")
                    session.invalid_steps += 1
                    session.last_result = "上一轮输出不是合法 JSON，请严格按协议输出一个 JSON 对象。"
                    session.trace.append({"action": "invalid_output", "step": step})
                    if session.invalid_steps >= 3:
                        break
                    continue
            # 本轮输出为合法 JSON，重置连续格式错误计数。
            session.invalid_steps = 0

            if isinstance(payload.get("final"), dict):
                self._normalize_final(payload["final"], session)
                kind, feedback = self._final_feedback(payload["final"], reader, session)
                if feedback and session.chars_read < session.char_budget - 3000:
                    hard = kind in HARD_GATE_KINDS
                    if session.final_rejects >= 3:
                        logger.warning(
                            f"精读 final 连续不合格，按当前版本收束：[{kind}] {feedback}"
                        )
                    elif steps_left <= 1 and hard and soft_cap < self.max_steps + 2:
                        soft_cap = self.max_steps + 2
                        self._reject_final(
                            session, step=step, kind=kind, feedback=feedback, recent=True
                        )
                        logger.info(f"最后一步 final 不合格，延长 {soft_cap - step} 步补证")
                        continue
                    elif steps_left >= 2:
                        self._reject_final(
                            session, step=step, kind=kind, feedback=feedback, recent=True
                        )
                        continue
                    elif hard:
                        self._reject_final(session, step=step, kind=kind, feedback=feedback)
                        continue
                final_payload = payload["final"]
                session.trace.append({"action": "final", "step": step})
                break

            calls = self._parse_calls(payload)
            whys = [call["why"] for call in calls if call["why"]]
            why = " / ".join(dict.fromkeys(whys))[:160]
            blocks: list[str] = []
            names: list[str] = []
            repeated_any = False
            all_cached = bool(calls)
            for call in calls:
                tool, args = call["tool"], call["args"]
                self._report_progress(session, tool, args)
                signature = json.dumps(
                    {"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False
                )
                repeated = signature in session.cache
                repeated_any = repeated_any or repeated
                all_cached = all_cached and repeated
                if repeated:
                    text = f"（重复调用，以下为上次结果）\n{session.cache[signature][:1200]}"
                else:
                    text = self._call_tool(session, tool, args)
                    session.cache[signature] = text
                session._call_signatures.append(signature)
                label = f"{tool} {json.dumps(args, ensure_ascii=False)}".strip()
                names.append(label)
                blocks.append(f"### {len(blocks)}. {label}\n{text}")
                session.trace.append(
                    {
                        "action": "tool",
                        "step": step,
                        "tool": tool,
                        "args": args,
                        "why": call["why"],
                        "repeated": repeated,
                        "chars": len(text),
                        "chars_total": session.chars_read,
                    }
                )
                if session.chars_read >= session.char_budget:
                    if len(calls) > len(blocks):
                        blocks.append("（读取预算已用尽，本轮剩余调用未执行）")
                    break
            result = "\n\n".join(blocks)
            logger.debug(f"精读第 {step} 步：{'; '.join(names)} why={why}")
            # 一轮多个调用时结果按调用拼接；上限 8000 字，足以放下 4 个 2000 字的读取窗口。
            session.last_result = result[:8000]
            if all_cached:
                consecutive_repeats += 1
            else:
                consecutive_repeats = 0
            if repeated_any:
                session.invalid_steps = 0
                if consecutive_repeats >= 2:
                    session.last_result += (
                        "\n\n[强制收束] 已连续两轮重复调用无新增证据，请立即基于已有摘录提交 final JSON 结论，不要继续重复查询。"
                    )
                elif all_cached:
                    session.last_result += (
                        "\n\n[提示] 本轮所有调用均已读过且无新增证据，请改读未读章节、更换关键词，或直接提交 final 结论。"
                    )
                else:
                    session.last_result += (
                        "\n（重复调用）标注为重复的调用之前已读过，结果为上次内容，原文摘录已在此前消息中下发；"
                        "请改读未读章节，或立即提交 final。"
                    )
            if session.chars_read >= session.char_budget:
                session.last_result += "\n读取预算已用尽，必须提交 final。"

        if not final_payload:
            if fatal_error:
                raise ValueError(f"{LLM_FATAL_PREFIX}{fatal_error}")
            raise ValueError("模型未在步数预算内提交结论")

        notes, verification = self._verify_notes(reader, final_payload)
        if verification["verified"] == 0:
            raise ValueError("模型提交的引文无法在原文中定位")

        return self._build_result(
            reader,
            notes,
            verification,
            final_payload,
            focus=focus,
            intent=intent,
            doc_meta=doc_meta,
            art=art,
            trace=session.trace,
            sections_read=sorted(session.ledger.keys()),
            chars_read=session.chars_read,
            char_budget=session.char_budget,
            mode="tool",
        )

    @staticmethod
    def _full_text_eligible(reader: DocumentReader, mode: str, intent: str) -> bool:
        """短论文一次性全文；长论文、点名小节或附录时继续章节循环。"""
        mode = (mode or "auto").strip().lower()
        if mode == "tool":
            return False
        sections = [section for section in reader.sections if not section["is_noise_section"]]
        total_chars = sum(len(section["text"]) for section in sections)
        if total_chars > FULL_TEXT_MAX_CHARS or len(sections) > FULL_TEXT_MAX_SECTIONS:
            return False
        if mode == "full":
            return True
        text = str(intent or "")
        if re.search(r"\b\d{1,2}(?:\.\d{1,2})+\b", text):
            return False
        if "附录" in text or "appendix" in text.lower():
            return False
        if any(key in text for key in ("逐节", "按章节", "每一节")):
            return False
        return True

    def _run_full_text(
        self,
        reader: DocumentReader,
        session: _ReadingSession,
        *,
        focus: str,
        intent: str,
        doc_meta: dict[str, Any],
        art: dict[str, Any],
    ) -> dict[str, Any] | None:
        sections = [section for section in reader.sections if not section["is_noise_section"]]
        parts = []
        for section in sections:
            parts.append(
                f"[{session.section_alias(section['section_id'])} | {_section_label(section)} "
                f"{section['section_title']} | 第 {section['page_start']}-{section['page_end']} 页]\n"
                f"{section['text']}"
            )
        document = "\n\n".join(parts)
        human = (
            f"论文：{doc_meta['title']}（{doc_meta.get('year') or '年份未知'}）\n"
            f"用户意图：{intent or '（未指定，按标准精读处理）'}\n"
            f"章节数：{len(sections)}；全文 {len(document)} 字。\n\n{document}\n\n"
            "请直接输出 final JSON。"
        )
        for attempt in range(2):
            try:
                response = self.llm.invoke(
                    [SystemMessage(content=FULL_TEXT_SYSTEM_PROMPT), HumanMessage(content=human)]
                )
                raw = _message_text(response)
            except Exception as exc:
                logger.warning(f"全文模式调用失败：{exc}")
                if _is_fatal_llm_error(exc):
                    raise ValueError(f"{LLM_FATAL_PREFIX}{format_llm_error_hint(exc)}") from exc
                return None
            payload = _parse_json_object(raw)
            if isinstance(payload, dict) and isinstance(payload.get("final"), dict):
                self._normalize_final(payload["final"], session)
                notes, verification = self._verify_notes(reader, payload["final"])
                if (
                    verification["verified"] > 0
                    and len([category for category, values in notes.items() if values]) >= 2
                ):
                    trace = [
                        {
                            "action": "full_text",
                            "step": 1,
                            "chars": len(document),
                            "sections": len(sections),
                            "attempt": attempt + 1,
                        }
                    ]
                    return self._build_result(
                        reader,
                        notes,
                        verification,
                        payload["final"],
                        focus=focus,
                        intent=intent,
                        doc_meta=doc_meta,
                        art=art,
                        trace=trace,
                        sections_read=[section["section_id"] for section in sections],
                        chars_read=len(document),
                        char_budget=MAX_CHARS,
                        mode="full",
                    )
            human += (
                "\n上一轮没有给出可核验的 final；只输出一个 JSON 对象，quote 必须逐字复制全文原句。"
            )
        return None

    def _build_result(
        self,
        reader: DocumentReader,
        notes: dict[str, list[dict[str, Any]]],
        verification: dict[str, Any],
        final_payload: dict[str, Any],
        *,
        focus: str,
        intent: str,
        doc_meta: dict[str, Any],
        art: dict[str, Any],
        trace: list[dict[str, Any]],
        sections_read: list[str],
        chars_read: int,
        char_budget: int,
        mode: str,
    ) -> dict[str, Any]:
        agent = ReadingAgent(self.retriever, llm=self.llm)
        self._emit_progress("取证完成，正在归纳四个模块")
        all_evidence = [item for values in notes.values() for item in values]
        terms = ReadingAgent._key_terms(reader, all_evidence)
        coverage = {category: len(notes.get(category, [])) for category in CATEGORY_LABELS}
        missing = [category for category, count in coverage.items() if count == 0]
        status = "complete" if not missing else "partial" if all_evidence else "insufficient"
        required = [
            group["label"] if group["kind"] == "appendix" else f"{group['label']}（{display}）"
            for group in requested_targets(intent, reader)
            for display in [_section_display(group["sections"][0])]
        ]
        summary = agent._summarize(
            reader,
            notes,
            intent or focus,
            required=required,
            skill_prompt=self._active_skill_prompt,
        )
        if summary["status"] != "ok":
            fallback_summaries = self._fallback_claim_summaries(notes)
            if fallback_summaries:
                summary = {"summaries": fallback_summaries, "status": "fallback"}
        summary = ensure_requested_in_summary(summary, notes, intent, reader)
        citations = list(dict.fromkeys(item["citation"] for item in all_evidence))
        return {
            "agent": "reading",
            "engine": "agent",
            "mode": mode,
            "doc_hash": reader.doc_hash,
            "title": reader.title,
            "year": reader.year,
            "focus": focus,
            "focus_category": ReadingAgent._focus_category(focus),
            "outline": reader.outline(),
            "notes": notes,
            "summaries": summary["summaries"],
            "summary_status": summary["status"],
            "key_terms": terms,
            "note_markdown": ReadingAgent._markdown(
                reader, notes, terms, missing, focus=focus, summaries=summary["summaries"]
            ),
            "trace": trace + [{"action": "verify_quotes", **verification}],
            "coverage": coverage,
            "coverage_ratio": round(
                len([count for count in coverage.values() if count]) / len(coverage), 2
            ),
            "evidence_count": len(all_evidence),
            "missing_notes": missing,
            "citations": citations,
            "status": status,
            "sections_read": sections_read,
            "budget": {
                "max_sections": doc_meta["section_count"],
                "sections_read": len(sections_read),
                "remaining": max(0, char_budget - chars_read),
                # 一轮可含多个工具调用，按出现过的不同 step 编号计轮数，而不是 trace 条数。
                "steps": max(1, len({item.get("step") for item in trace if item.get("step")})),
                "max_steps": self.max_steps,
            },
            "tables": art["tables"],
            "images": art["images"],
            "review": _clean_text(final_payload.get("review"))[:300],
        }

    @staticmethod
    def _fallback_claim_summaries(
        notes: dict[str, list[dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """当最终归纳 LLM 调用失败时，利用已核验的逐条 claim 拼接可读摘要，避免丢失精读成果。"""
        summaries: dict[str, dict[str, Any]] = {}
        for category in DEFAULT_ORDER:
            parts: list[str] = []
            cites: list[str] = []
            for item in notes.get(category, []) or []:
                claim = _clean_text(item.get("claim"))
                eid = str(item.get("evidence_id") or "").strip()
                if not claim:
                    continue
                suffix = f" [{eid}]" if eid else ""
                parts.append(f"{claim.rstrip('。；;')}{suffix}")
                if eid and eid not in cites:
                    cites.append(eid)
            if parts:
                summaries[category] = {"text": "；".join(parts) + "。", "citations": cites}
        return summaries

    # ---- 结论质量反馈 --------------------------------------------------
    @staticmethod
    def _reject_final(
        session: _ReadingSession,
        *,
        step: int,
        kind: str,
        feedback: str,
        recent: bool = False,
    ) -> None:
        """退回 final：把准确的类别和理由交还给模型，并写入轨迹。"""
        session.final_rejects += 1
        session.last_result = f"结论暂不接受（{GATE_KIND_LABELS.get(kind, kind)}）：{feedback}"
        session.trace.append(
            {"action": "reject_final", "step": step, "kind": kind, "reason": feedback}
        )
        logger.debug(f"精读 final 退回（第 {step} 步，{kind}）：{feedback}")

    def _report_progress(self, session: _ReadingSession, tool: str, args: dict[str, Any]) -> None:
        """向调用方报告“正在读哪一节”，供问答页展示精读进度。"""
        if self.on_progress is None:
            return
        if tool == "read_section":
            section = session._resolve_section(str(args.get("section_id") or "")) or {}
            detail = _section_display(section) if section else str(args.get("section_id") or "")
            text = f"正在精读 {detail}"
        elif tool == "read_sections_batch":
            raw_ids = args.get("section_ids")
            count = len(raw_ids) if isinstance(raw_ids, list) else (1 if raw_ids else 0)
            text = f"正在批量精读 {count} 个章节"
        elif tool == "search_and_read":
            keyword = str(args.get("keyword") or "")[:30]
            text = f"正在检索并读取 “{keyword}”"
        elif tool == "semantic_search":
            query_txt = str(args.get("query") or "")[:30]
            text = f"正在语义检索 “{query_txt}”"
        elif tool == "read_table":
            text = "正在读取结果表格"
        elif tool == "list_elements":
            text = "正在查看表格与配图清单"
        elif tool == "search":
            keyword = str(args.get("keyword") or args.get("query") or "")[:30]
            text = f"正在原文中检索 “{keyword}”"
        elif tool == "list_sections":
            text = "正在梳理论文结构"
        else:
            text = "正在取证"
        self._emit_progress(text)

    def _emit_progress(self, text: str) -> None:
        if self.on_progress is None:
            return
        try:
            self.on_progress(text)
        except Exception as exc:  # 进度回调不能影响精读本身
            logger.debug(f"精读进度回调失败：{exc}")

    @staticmethod
    def _final_feedback(
        payload: dict[str, Any], reader: DocumentReader, session: _ReadingSession
    ) -> tuple[str, str]:
        """审计 final 的引文与覆盖；实现见 reading_agent_gates.final_feedback。"""
        return final_feedback(payload, reader, session)

    @staticmethod
    def _normalize_final(final: dict[str, Any], session: _ReadingSession) -> None:
        """把 final 里的短编号 / 引用号换成完整 section_id 与原句。

        ``"s12#2"``、``{"q": "s12#2"}`` 或 ``{"section_id": "s12", "text": ...}``；
        闸门与引文校验只认完整形式。
        """
        notes = final.get("notes")
        if not isinstance(notes, list):
            return
        for note in notes:
            if not isinstance(note, dict):
                continue
            raw_quotes = note.get("quotes")
            if isinstance(raw_quotes, (str, dict)):
                raw_quotes = [raw_quotes]
            resolved: list[dict[str, Any]] = []
            for quote in raw_quotes if isinstance(raw_quotes, list) else []:
                ref = quote
                if isinstance(quote, dict):
                    if "ref" not in quote and "q" not in quote:
                        quote["section_id"] = session.resolve_id(quote.get("section_id"))
                        resolved.append(quote)
                        continue
                    ref = quote.get("ref", quote.get("q"))
                hit = session.resolve_quote_ref(str(ref or ""))
                if hit is not None:
                    resolved.append({"section_id": hit[0], "text": hit[1]})
                else:
                    resolved.append({"section_id": "", "text": f"[{ref}]"})
            note["quotes"] = resolved

    @staticmethod
    def _extract_native_tool_calls(response: Any) -> list[dict[str, Any]] | None:
        """兼容原生 tool_calls 响应格式（LangChain AIMessage.tool_calls），免去 JSON 解析重试。"""
        raw_calls = getattr(response, "tool_calls", None)
        if not isinstance(raw_calls, list) or not raw_calls:
            return None
        parsed: list[dict[str, Any]] = []
        for item in raw_calls[:MAX_CALLS_PER_STEP]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name:
                continue
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            parsed.append({"tool": name, "args": args, "why": ""})
        return parsed or None

    @staticmethod
    def _parse_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
        """一轮的工具调用列表：优先 ``tools`` 数组，兼容旧的 ``tool``/``args`` 单调用写法。"""
        raw = payload.get("tools")
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list) or not raw:
            raw = [{"tool": payload.get("tool"), "args": payload.get("args")}]
        top_why = _clean_text(payload.get("why"))[:160]
        calls: list[dict[str, Any]] = []
        for item in raw[:MAX_CALLS_PER_STEP]:
            if not isinstance(item, dict):
                continue
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            item_why = _clean_text(item.get("why"))[:160] or top_why
            calls.append(
                {
                    "tool": str(item.get("tool") or "").strip(),
                    "args": args,
                    "why": item_why,
                }
            )
        return calls or [{"tool": "", "args": {}, "why": top_why}]

    # ---- 工具分派 ------------------------------------------------------
    def _call_tool(self, session: _ReadingSession, tool: str, args: dict[str, Any]) -> str:
        try:
            if tool == "list_sections":
                return session.list_sections()
            if tool == "read_section":
                return session.read_section(
                    str(args.get("section_id") or ""),
                    offset=int(args.get("offset") or 0),
                    limit=int(args.get("limit") or READ_LIMIT),
                )
            if tool == "read_sections_batch":
                raw_ids = args.get("section_ids") or []
                return session.read_sections_batch(
                    [str(item) for item in raw_ids] if isinstance(raw_ids, list) else [],
                    limit=int(args.get("limit") or 1600),
                )
            if tool == "search":
                return session.search(
                    str(args.get("keyword") or ""), limit=int(args.get("limit") or 8)
                )
            if tool == "search_and_read":
                return session.search_and_read(
                    str(args.get("keyword") or ""),
                    max_sections=int(args.get("max_sections") or 2),
                    limit=int(args.get("limit") or 1400),
                )
            if tool == "semantic_search":
                return session.semantic_search(
                    str(args.get("query") or ""),
                    limit=int(args.get("limit") or 6),
                )
            if tool == "list_elements":
                return session.list_elements()
            if tool == "read_table":
                return session.read_table(
                    str(args.get("element_id") or ""), limit=int(args.get("limit") or 1200)
                )
        except (TypeError, ValueError) as exc:
            return f"工具参数错误：{exc}"
        return (
            f"错误：未知工具 {tool}。只能使用 list_sections / read_section / read_sections_batch"
            " / search / search_and_read / semantic_search / list_elements / read_table。"
        )

    # ---- 引文校验 ------------------------------------------------------
    def _verify_notes(
        self, reader: DocumentReader, payload: dict[str, Any]
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        raw_notes = payload.get("notes")
        if not isinstance(raw_notes, list):
            raw_notes = []
        notes: dict[str, list[dict[str, Any]]] = {category: [] for category in CATEGORY_LABELS}
        seen: dict[str, dict[str, Any]] = {}
        verified = corrected = unverified = rejected = 0
        failures: list[str] = []

        for entry in raw_notes:
            if not isinstance(entry, dict):
                continue
            category = str(entry.get("category") or "").strip()
            if category not in CATEGORY_LABELS:
                rejected += 1
                continue
            claim = _clean_text(entry.get("claim"))[:200]
            quotes = entry.get("quotes")
            if isinstance(quotes, dict):
                quotes = [quotes]
            if not isinstance(quotes, list):
                quotes = []
            for quote in quotes:
                if not isinstance(quote, dict):
                    continue
                text = _clean_text(quote.get("text"))[:1000]
                section_id = str(quote.get("section_id") or "").strip()
                if len(text) < 12:
                    unverified += 1
                    continue
                located, fixed = locate(reader, section_id, text)
                matched_text = None
                if located is None:
                    located, fixed, matched_text = fuzzy_locate(reader, section_id, text)
                if located is None:
                    unverified += 1
                    failures.append(text[:60])
                    continue
                if matched_text:
                    text = matched_text
                    corrected += 1
                if fixed:
                    corrected += 1
                key = _norm(text)
                if key in seen:
                    existing = seen[key]
                    if claim and claim not in existing.get("claims", []):
                        existing.setdefault("claims", []).append(claim)
                    continue
                if len(notes[category]) >= MAX_NOTES_PER_CATEGORY:
                    break
                matched_el = reader.find_evidence_element(located["section_id"], text)
                loc_page = (
                    max(1, int(float(matched_el["page"])))
                    if matched_el and matched_el.get("page")
                    else None
                )
                loc_bboxes = list(matched_el.get("bboxes") or []) if matched_el else []
                page_start = loc_page or located["page_start"]
                page_end = loc_page or located["page_end"]
                evidence = {
                    "category": category,
                    "text": text,
                    "element_id": str(matched_el.get("element_id") or "") if matched_el else "",
                    "paragraph_text": str(matched_el.get("text") or "") if matched_el else "",
                    "claim": claim,
                    "claims": [claim] if claim else [],
                    "matched_terms": [],
                    "section_id": located["section_id"],
                    "section_title": located["section_title"],
                    "section_number": located["section_number"],
                    "page_start": page_start,
                    "page_end": page_end,
                    "element_type": located.get("element_type", "text"),
                    "bboxes": loc_bboxes,
                    "citation": _citation(
                        reader.title,
                        located["section_title"],
                        page_start,
                        page_end,
                    ),
                }
                seen[key] = evidence
                notes[category].append(evidence)
                verified += 1

        evidence_id = 0
        for category in DEFAULT_ORDER:
            for item in notes[category]:
                evidence_id += 1
                item["evidence_id"] = f"E{evidence_id}"

        declared = payload.get("missing")
        declared_missing = [str(item) for item in declared] if isinstance(declared, list) else []
        return notes, {
            "verified": verified,
            "corrected": corrected,
            "unverified": unverified,
            "rejected": rejected,
            "declared_missing": [c for c in declared_missing if c in CATEGORY_LABELS],
            "failed_samples": failures[:3],
        }
