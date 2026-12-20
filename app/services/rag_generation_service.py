import json
import os
import re

from loguru import logger

from app.api.route_utils import clamp_generation_params
from app.core.cot_selector import needs_cot_reasoning
from app.core.rag_common import TABLE_SOURCE_MARKER
from app.core.rag_defaults import (
    DEFAULT_CONTEXT_LEN,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
)
from app.core.rag_history_manager import RagHistoryManager
from app.core.rag_prompts import (
    DIRECT_ANSWER_STATIC_SYSTEM_PROMPT,
    DIRECT_ANSWER_USER_CONTEXT_TEMPLATE,
    PROMPT_TEMPLATE,
    RAG_SYSTEM_INSTRUCTIONS,
    RAG_SYSTEM_INSTRUCTIONS_COT,
)
from app.core.skill_registry import append_skill_prompt
from app.services.rag_retrieval_service import DocumentSelectionRequiredError

DEFAULT_MAX_LENGTH = DEFAULT_MAX_NEW_TOKENS
DOCUMENT_SELECTION_REQUIRED_MESSAGE = DocumentSelectionRequiredError.DEFAULT_MESSAGE
DOCUMENT_SINGLE_SELECTION_REQUIRED_MESSAGE = DocumentSelectionRequiredError.SINGLE_DOCUMENT_MESSAGE

# 检索不到证据时不再调用生成模型，直接给出可操作的拒答说明，避免“无依据作答”。
ABSTAIN_MESSAGE = (
    "本次检索没有找到与该问题相关的文献证据，为避免给出无依据的回答，这里不作答。\n\n"
    "可以这样处理：①换一种问法，或补上论文中的专业术语；②在右侧“参与检索的文档”中勾选相关文献；"
    "③检查“检索范围（标签 / 年份 / 收藏）”是否设置过窄；④若该文献尚未入库，去「文献库管理」补齐索引。"
)
CITATION_UNRESOLVED_NOTE = "（未能识别回答中的引用标记，以下为本轮检索到的全部来源，仅供参考）"
NO_SOURCE_TEXT = "无可用来源"
# 右侧引用原文面板最多展示的字符数，避免超长章节塞满前端消息体
MAX_SOURCE_DETAIL_CHARS = 4000


def _abstain_enabled() -> bool:
    """拒答开关：默认开启；设置 CHATSR_ABSTAIN=0 可退回“无证据也生成”的旧行为。"""
    return str(os.getenv("CHATSR_ABSTAIN", "1")).strip().lower() not in ("0", "false", "off", "no")


class RagGenerationService:
    def __init__(self, rag):
        self.rag = rag

    @staticmethod
    def _document_selection_prompt(intent, selected_doc_paths) -> str:
        normalized = (intent or "").strip().lower() if isinstance(intent, str) else ""
        if normalized != "document_overview":
            return ""
        if isinstance(selected_doc_paths, str):
            selected_doc_paths = [selected_doc_paths]
        selected_count = len(
            [
                file_path
                for file_path in (selected_doc_paths or [])
                if isinstance(file_path, str) and file_path.strip()
            ]
        )
        if selected_count <= 0:
            return DOCUMENT_SELECTION_REQUIRED_MESSAGE
        if selected_count != 1:
            return DOCUMENT_SINGLE_SELECTION_REQUIRED_MESSAGE
        return ""

    def _prepare_generation(
        self,
        query: str,
        context_len: int,
        history,
        history_summary="",
        selected_doc_paths=None,
        trace_ctx=None,
        intent=None,
        sub_queries=None,
        scope_doc_hashes=None,
        memory_block: str = "",
        attachment_context=None,
    ):
        prepared = self.rag._retrieval_service.build_prompt_and_references(
            query=query,
            context_len=context_len,
            selected_doc_paths=selected_doc_paths,
            trace_ctx=trace_ctx,
            history=history,
            history_summary=history_summary,
            intent=intent,
            sub_queries=sub_queries,
            scope_doc_hashes=scope_doc_hashes,
            memory_block=memory_block,
            attachment_context=attachment_context,
        )
        if isinstance(prepared, tuple) and len(prepared) >= 3:
            prompt, reference_results, images = prepared[0], prepared[1], prepared[2]
        else:
            prompt, reference_results = prepared  # 兼容旧返回结构（部分测试替身）
            images = []
        if not isinstance(images, list):
            images = []
        logger.debug(f"prompt_preview: {prompt[:300]}...(共 {len(prompt)} 字符)")
        model_history = [list(pair) for pair in history]
        model_history.append([prompt, ""])
        return model_history, reference_results, images

    def _get_limit(self, key: str, default_value):
        limits = getattr(self.rag, "generation_limits", {}) or {}
        return limits.get(key, default_value)

    @staticmethod
    def _extract_source_line(reference_item: str) -> str:
        first_line = (reference_item.splitlines() or [""])[0].strip()
        match = re.match(r"^\[(\d+)\]\s*\(来源:\s*(.*?)\)\s*$", first_line)
        if match:
            idx = match.group(1).strip()
            source = match.group(2).strip()
            if idx and source:
                return f"[{idx}] {source}"
        return ""

    @staticmethod
    def _strip_source_prefix(source_line: str) -> str:
        stripped = re.sub(r"^\[\d+\]\s*", "", (source_line or "").strip())
        return stripped.strip()

    def _collect_source_lines(self, reference_results) -> list[str]:
        source_lines: list[str] = []
        seen = set()
        for item in reference_results or []:
            source_line = self._extract_source_line(item)
            if not source_line:
                continue
            # 去重键使用去掉编号后的来源描述：同一章节/页的多个 chunk 会生成多行
            # “来源”文本，只在引用列表里出现一次。
            key = self._strip_source_prefix(source_line).lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            source_lines.append(source_line)
        return source_lines

    @staticmethod
    def _extract_source_index(reference_item: str) -> int | None:
        first_line = (str(reference_item or "").splitlines() or [""])[0].strip()
        match = re.match(r"^\[(\d+)\]\s*\(", first_line)
        if not match:
            return None
        try:
            return int(match.group(1))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _compact_reference_for_attribution(reference_item: str, max_chars: int = 900) -> str:
        text = str(reference_item or "").strip()
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rstrip() + "\n...[truncated]"

    @staticmethod
    def _parse_used_source_indexes(raw_text: str, max_index: int) -> list[int] | None:
        text = str(raw_text or "").strip()
        if not text:
            return None
        array_match = re.search(r"\[[^\]]*\]", text)
        if array_match:
            try:
                parsed = json.loads(array_match.group(0))
                if isinstance(parsed, list):
                    values = parsed
                else:
                    values = []
            except json.JSONDecodeError:
                values = re.findall(r"\d+", array_match.group(0))
        else:
            lowered = text.lower()
            if any(marker in lowered for marker in ("none", "no source", "no sources", "[]")):
                values = []
            else:
                values = re.findall(r"\d+", text)
                if not values:
                    return None

        indexes: list[int] = []
        seen = set()
        for value in values:
            try:
                idx = int(value)
            except (TypeError, ValueError):
                continue
            if idx < 1 or idx > max_index or idx in seen:
                continue
            seen.add(idx)
            indexes.append(idx)
        return indexes

    @staticmethod
    def _extract_citation_markers(text: str, max_index: int) -> list[int]:
        """从回答正文中抽取显式引用标记 [n]，作为归属解析失败时的兜底。"""
        markers: list[int] = []
        seen = set()
        for raw in re.findall(r"\[(\d{1,3})\]", str(text or "")):
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if idx < 1 or idx > max_index or idx in seen:
                continue
            seen.add(idx)
            markers.append(idx)
        return markers

    def _warn_out_of_range_markers(self, response: str, reference_count: int) -> None:
        """引用一致性检查：回答里出现超出本轮来源数量的编号时告警，便于排查幻觉引用。"""
        if reference_count <= 0:
            return
        indexes = []
        for raw in re.findall(r"\[(\d{1,3})\]", str(response or "")):
            try:
                indexes.append(int(raw))
            except (TypeError, ValueError):
                continue
        out_of_range = sorted({idx for idx in indexes if idx > reference_count})
        if out_of_range:
            logger.warning(
                f"citation_out_of_range indexes={out_of_range} reference_count={reference_count}"
            )

    def _resolve_citation_selection(
        self, response: str, reference_results
    ) -> tuple[list[str], str]:
        """解析回答实际使用的来源，返回 (来源列表, 解析方式)。

        解析方式：empty / attributed / attributed_empty / marker / unresolved。
        回答里已有合法 [n] 标记时直接使用，避免再发一次“回答+全部来源”的
        LLM 归属请求；只有没有标记时才调用模型，最后才落到全量标注兜底。
        """
        if not reference_results:
            return [], "empty"
        by_index: dict[int, str] = {}
        for fallback_index, item in enumerate(reference_results, start=1):
            source_index = self._extract_source_index(item) or fallback_index
            by_index[source_index] = item

        markers = self._extract_citation_markers(response, len(reference_results))
        if markers:
            selected = [by_index[idx] for idx in markers if idx in by_index]
            if selected:
                return selected, "marker"

        references = "\n\n".join(
            self._compact_reference_for_attribution(item)
            for item in reference_results
            if str(item or "").strip()
        )
        used_indexes = None
        try:
            raw_indexes = self.rag.chains.reference_attribution.invoke(
                {
                    "response": response.strip(),
                    "references": references,
                }
            ).strip()
            used_indexes = self._parse_used_source_indexes(raw_indexes, len(reference_results))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"reference attribution failed, fallback to citation markers: {exc}")

        if used_indexes is not None:
            if not used_indexes:
                return [], "attributed_empty"
            selected = [by_index[idx] for idx in used_indexes if idx in by_index]
            return selected, "attributed"

        logger.warning(
            "reference attribution unresolved, listing all retrieved sources with a note"
        )
        return list(reference_results), "unresolved"

    def _build_reference_tail(self, response: str, reference_results) -> str:
        return self._render_reference_tail(response, reference_results)[0]

    def _render_reference_tail(
        self, response: str, reference_results, reference_meta: dict[int, dict] | None = None
    ) -> tuple[str, list[dict]]:
        selected_results, resolution = self._resolve_citation_selection(response, reference_results)
        self._warn_out_of_range_markers(response, len(reference_results or []))
        sources = self._collect_source_details(selected_results, reference_meta=reference_meta)
        ordered_sources = [item["source"] for item in sources]
        note = ""
        if not ordered_sources:
            ordered_sources = [NO_SOURCE_TEXT]
            sources = []
        elif resolution == "unresolved":
            note = CITATION_UNRESOLVED_NOTE
        rendered = [f"[{index}] {item}" for index, item in enumerate(ordered_sources, start=1)]
        body = "\n".join(rendered)
        if note:
            body = f"{note}\n{body}"
        return "\n\n回答引用内容：\n" + body, sources

    @staticmethod
    def _parse_reference_payload(reference_item: str) -> tuple[str, str] | None:
        """从格式化的引用块里拆出“来源描述”和原文段。"""
        text = str(reference_item or "").strip()
        if not text:
            return None
        first_line, _, rest = text.partition("\n")
        match = re.match(r"^\[(\d+)\]\s*\(来源:\s*(.*)\)\s*$", first_line.strip())
        if not match:
            return None
        source = match.group(2).strip()
        passage = rest.strip()
        if passage.startswith('"'):
            passage = passage[1:]
        if passage.endswith('"'):
            passage = passage[:-1]
        return source, passage.strip()

    @staticmethod
    def _clean_source_passage(passage: str) -> str:
        """去掉检索上下文块的内部元信息头与扩展上下文，只保留被引用的原文段。"""
        text = str(passage or "").strip()
        for marker in ("【内容】", "【章节完整内容】"):
            index = text.rfind(marker)
            if index >= 0:
                text = text[index + len(marker) :].strip()
                break
        # 引用块尾部可能带“【上下文】/【扩展上下文】”，右侧面板只展示引用原文段本身
        for stop_marker in ("【上下文】", "【扩展上下文】", "【相关上下文】"):
            stop_index = text.find(stop_marker)
            if stop_index >= 0:
                text = text[:stop_index].strip()
        return text.strip()

    def _collect_source_details(
        self, reference_results, reference_meta: dict[int, dict] | None = None
    ) -> list[dict]:
        """按来源聚合同一章节/页的多个 chunk，输出与引用编号一一对应的原文段。"""
        groups: dict[str, dict] = {}
        order: list[str] = []
        seen_texts: dict[str, set[str]] = {}
        meta_lookup = reference_meta if isinstance(reference_meta, dict) else {}
        for item in reference_results or []:
            parsed = self._parse_reference_payload(item)
            if not parsed:
                continue
            orig_index = self._extract_source_index(item)
            source, passage = parsed
            if not source:
                continue
            # 表格来源带类型标记：剥离标记后展示，同时把类型带进结构化 sources，
            # 前端据此在回答末尾展示“表格数据来源”。
            is_table = source.rstrip().endswith(TABLE_SOURCE_MARKER)
            if is_table:
                source = source.rstrip()[: -len(TABLE_SOURCE_MARKER)].rstrip()
            if not source:
                continue
            if source not in groups:
                page_match = re.search(r"\(第\s*(\d+)\s*页\)\s*$", source)
                page = int(page_match.group(1)) if page_match else None
                head = source[: page_match.start()].strip() if page_match else source
                doc_title, _, section_title = head.partition(" - ")
                groups[source] = {
                    "source": source,
                    "doc_title": doc_title.strip(),
                    "section_title": section_title.strip(),
                    "page": page,
                    "element_type": "table" if is_table else "text",
                    "doc_hash": "",
                    "bboxes": [],
                    "ref_indexes": [],
                    "texts": [],
                }
                seen_texts[source] = set()
                order.append(source)
            if orig_index is not None:
                if orig_index not in groups[source]["ref_indexes"]:
                    groups[source]["ref_indexes"].append(orig_index)
                extra = meta_lookup.get(orig_index) or {}
                if extra.get("doc_hash") and not groups[source]["doc_hash"]:
                    groups[source]["doc_hash"] = str(extra["doc_hash"])
                if extra.get("bboxes"):
                    groups[source]["bboxes"].extend(extra["bboxes"][:12])
            if passage:
                passage = self._clean_source_passage(passage)
            if passage and passage not in seen_texts[source]:
                seen_texts[source].add(passage)
                groups[source]["texts"].append(passage)

        details: list[dict] = []
        for index, source in enumerate(order, start=1):
            group = groups[source]
            merged = "\n\n".join(group["texts"]).strip()
            if len(merged) > MAX_SOURCE_DETAIL_CHARS:
                merged = merged[:MAX_SOURCE_DETAIL_CHARS].rstrip() + "\n…（原文过长，已截断）"
            entry: dict = {
                "index": index,
                "source": group["source"],
                "doc_title": group["doc_title"],
                "section_title": group["section_title"],
                "page": group["page"],
                "element_type": group.get("element_type", "text"),
                "text": merged,
            }
            if group.get("doc_hash"):
                entry["doc_hash"] = group["doc_hash"]
            if group.get("bboxes"):
                entry["bboxes"] = group["bboxes"][:12]
            if group.get("ref_indexes"):
                entry["ref_indexes"] = group["ref_indexes"]
            details.append(entry)
        return details

    def _ensure_reference_tail(self, response: str, reference_results) -> str:
        return self._ensure_reference_tail_with_sources(response, reference_results)[0]

    def _ensure_reference_tail_with_sources(
        self, response: str, reference_results, reference_meta: dict[int, dict] | None = None
    ) -> tuple[str, list[dict]]:
        text = re.sub(
            r"\n{2,}(回答引用内容|参考来源)\s*[：:][\s\S]*$",
            "",
            (response or "").strip(),
            flags=re.IGNORECASE,
        )
        tail, sources = self._render_reference_tail(
            text, reference_results, reference_meta=reference_meta
        )
        return (text + tail).strip(), sources

    @staticmethod
    def _sanitize_generation_params(
        max_new_tokens: int, context_len: int, temperature: float, limits: dict | None = None
    ) -> tuple[int, int, float]:
        return clamp_generation_params(
            max_length=max_new_tokens,
            context_len=context_len,
            temperature=temperature,
            limits=limits or {},
        )

    @staticmethod
    def _resolve_generation_window(context_len: int, max_new_tokens: int) -> tuple[int, int]:
        safe_ctx = max(16, int(context_len or 16))
        safe_tokens = max(1, int(max_new_tokens or 1))
        max_tokens = max(safe_ctx - 8, 1)
        if safe_tokens > max_tokens:
            safe_tokens = max_tokens
        return safe_tokens, max(safe_ctx - safe_tokens - 8, 1)

    def _bind_stream_params(
        self, max_tokens: int, temperature: float, context_len: int, repetition_penalty: float = 1.0
    ):
        """根据 LLM 类型绑定流式生成参数，返回 bound_llm。"""
        llm = self.rag.llm
        llm_class = llm.__class__.__name__
        bind_kwargs = {"temperature": temperature}
        if llm_class == "ChatOllama":
            bind_kwargs["num_predict"] = max_tokens
            bind_kwargs["num_ctx"] = context_len
        elif llm_class == "LocalHFChatModel":
            bind_kwargs["max_new_tokens"] = max_tokens
            bind_kwargs["context_len"] = context_len
            bind_kwargs["repetition_penalty"] = repetition_penalty
        else:
            bind_kwargs["max_tokens"] = max_tokens
        return llm.bind(**bind_kwargs)

    def stream_generate_answer(
        self,
        max_new_tokens=DEFAULT_MAX_LENGTH,
        temperature=DEFAULT_TEMPERATURE,
        repetition_penalty=1.0,
        context_len=DEFAULT_CONTEXT_LEN,
        history=None,
        history_summary=None,
        system_prompt=None,
        query: str | None = None,
    ):
        """使用 LangChain LLM 流式生成回答。

        所有模型类型 (Ollama / OpenAI API / Anthropic API / 本地 HF) 统一通过
        self.rag.llm (BaseChatModel) 的 .stream() 方法获取流式输出。
        """
        safe_tokens, safe_ctx, safe_temp = self._sanitize_generation_params(
            max_new_tokens=max_new_tokens,
            context_len=context_len,
            temperature=temperature,
            limits=getattr(self.rag, "generation_limits", {}),
        )
        effective_system_prompt = system_prompt
        default_prompt_used = False
        if (
            effective_system_prompt is None
            and getattr(self.rag, "prompt_template", None) == PROMPT_TEMPLATE
        ):
            effective_system_prompt = RAG_SYSTEM_INSTRUCTIONS
            default_prompt_used = True

        # Phase 4: CoT 动态启用
        if default_prompt_used and query:
            try:
                if needs_cot_reasoning(self.rag.llm, query):
                    effective_system_prompt = RAG_SYSTEM_INSTRUCTIONS_COT
                    logger.debug("stream_generate_answer: CoT prompt enabled for query")
            except Exception:
                pass

        if effective_system_prompt:
            messages = RagHistoryManager.project_messages(
                history or [],
                system_prompt=str(effective_system_prompt),
                summary=history_summary or "",
            )
        else:
            messages = self.rag._get_chat_input(history=history, history_summary=history_summary)
        bound_llm = self._bind_stream_params(safe_tokens, safe_temp, safe_ctx, repetition_penalty)
        try:
            for chunk in bound_llm.stream(messages):
                text = chunk.content if hasattr(chunk, "content") else str(chunk)
                if text and text != "</s>":
                    yield text
        except Exception as exc:
            logger.error(f"LLM streaming error: {exc}")
            raise RuntimeError(f"LLM streaming error: {exc}") from exc

    def answer_without_retrieval(
        self,
        query: str,
        max_length: int = DEFAULT_MAX_LENGTH,
        context_len: int = DEFAULT_CONTEXT_LEN,
        temperature: float = DEFAULT_TEMPERATURE,
        history=None,
        history_summary=None,
        memory_block: str = "",
        skill_prompt: str | None = None,
    ):
        """不检索知识库，仅凭会话记忆/历史与模型通用知识流式作答。"""
        history = list(history or [])
        history_summary = history_summary or ""
        if not self.rag.enable_history:
            history, history_summary = [], ""

        user_prompt = DIRECT_ANSWER_USER_CONTEXT_TEMPLATE.format(
            memory_block=(memory_block or "").strip() or "无",
            history_summary=history_summary.strip() or "无",
            query_str=query,
        )
        sys_prompt = append_skill_prompt(DIRECT_ANSWER_STATIC_SYSTEM_PROMPT, skill_prompt)
        response = ""
        for chunk in self.stream_generate_answer(
            max_new_tokens=max_length,
            temperature=temperature,
            context_len=context_len,
            history=history + [[user_prompt, ""]],
            history_summary="",
            system_prompt=sys_prompt,
        ):
            response += chunk
            yield chunk

        yield {
            "history": history + [[query, response]],
            "history_summary": history_summary,
            "abstained": False,
            "images": [],
            "sources": [],
            "retrieval_mode": "direct",
        }

    def predict_stream(
        self,
        query: str,
        max_length: int = DEFAULT_MAX_LENGTH,
        context_len: int = DEFAULT_CONTEXT_LEN,
        temperature: float = DEFAULT_TEMPERATURE,
        history=None,
        history_summary=None,
        selected_doc_paths=None,
        trace_ctx=None,
        intent=None,
        sub_queries=None,
        scope_doc_hashes=None,
        memory_block: str = "",
        attachment_context=None,
        direct_answer: bool = False,
        skill_prompt: str | None = None,
    ):
        history = history or []
        history_summary = history_summary or ""

        if direct_answer:
            yield from self.answer_without_retrieval(
                query=query,
                max_length=max_length,
                context_len=context_len,
                temperature=temperature,
                history=history,
                history_summary=history_summary,
                memory_block=memory_block,
                skill_prompt=skill_prompt,
            )
            return

        if not self.rag.enable_history:
            history, history_summary = [], ""

        selection_prompt = self._document_selection_prompt(intent, selected_doc_paths)
        if selection_prompt:
            yield selection_prompt
            yield {
                "history": history + [[query, selection_prompt]],
                "history_summary": history_summary,
            }
            return

        try:
            model_history, reference_results, images = self._prepare_generation(
                query=query,
                context_len=context_len,
                history=history,
                history_summary=history_summary,
                selected_doc_paths=selected_doc_paths,
                trace_ctx=trace_ctx,
                intent=intent,
                sub_queries=sub_queries,
                scope_doc_hashes=scope_doc_hashes,
                memory_block=memory_block,
                attachment_context=attachment_context,
            )
        except DocumentSelectionRequiredError as exc:
            selection_prompt = str(exc) or DOCUMENT_SELECTION_REQUIRED_MESSAGE
            yield selection_prompt
            yield {
                "history": history + [[query, selection_prompt]],
                "history_summary": history_summary,
            }
            return

        if not reference_results and _abstain_enabled():
            # 无证据即拒答：不进入生成阶段，避免模型凭参数化知识编造答案。
            logger.bind(
                session_id=(trace_ctx or {}).get("session_id", ""),
                query_id=(trace_ctx or {}).get("query_id", ""),
            ).info("answer_abstained_no_evidence")
            yield ABSTAIN_MESSAGE
            yield {
                "history": history + [[query, ABSTAIN_MESSAGE]],
                "history_summary": history_summary,
                "abstained": True,
                "abstain_reason": "no_evidence",
                "retrieval_trail": (trace_ctx or {}).get("retrieval_trail"),
            }
            return

        static_sys = (
            RAG_SYSTEM_INSTRUCTIONS
            if getattr(self.rag, "prompt_template", None) == PROMPT_TEMPLATE
            else None
        )
        if static_sys and skill_prompt:
            static_sys = append_skill_prompt(static_sys, skill_prompt)
        response = ""
        for chunk in self.stream_generate_answer(
            max_new_tokens=max_length,
            temperature=temperature,
            context_len=context_len,
            history=model_history,
            history_summary=history_summary,
            system_prompt=static_sys,
        ):
            response += chunk
            yield chunk

        raw_ref_meta = getattr(
            getattr(self.rag, "_retrieval_service", None), "last_reference_meta_by_index", None
        )
        reference_meta = dict(raw_ref_meta) if isinstance(raw_ref_meta, dict) else None
        final_response, reference_sources = self._ensure_reference_tail_with_sources(
            response, reference_results, reference_meta=reference_meta
        )
        suffix = final_response[len(response) :]
        if suffix:
            yield suffix
        response = final_response

        yield {
            "history": history + [[query, response]],
            "history_summary": history_summary,
            "abstained": False,
            "images": images,
            "sources": reference_sources,
            "retrieval_trail": (trace_ctx or {}).get("retrieval_trail"),
        }

    def predict(
        self,
        query: str,
        max_length: int = DEFAULT_MAX_LENGTH,
        context_len: int = DEFAULT_CONTEXT_LEN,
        temperature: float = DEFAULT_TEMPERATURE,
        selected_doc_paths=None,
        trace_ctx=None,
        intent=None,
        scope_doc_hashes=None,
        sub_queries=None,
    ):
        if not self.rag.enable_history:
            self.rag.history, self.rag.history_summary = [], ""

        selection_prompt = self._document_selection_prompt(intent, selected_doc_paths)
        if selection_prompt:
            response = selection_prompt
            self.rag.history.append([query, response])
            self.rag.history, self.rag.history_summary = self.rag.compress_history_if_needed(
                self.rag.history,
                self.rag.history_summary,
            )
            return response, []

        try:
            model_history, reference_results, images = self._prepare_generation(
                query=query,
                context_len=context_len,
                history=self.rag.history,
                history_summary=self.rag.history_summary,
                selected_doc_paths=selected_doc_paths,
                trace_ctx=trace_ctx,
                intent=intent,
                sub_queries=sub_queries,
                scope_doc_hashes=scope_doc_hashes,
            )
        except DocumentSelectionRequiredError as exc:
            response = str(exc) or DOCUMENT_SELECTION_REQUIRED_MESSAGE
            self.rag.history.append([query, response])
            self.rag.history, self.rag.history_summary = self.rag.compress_history_if_needed(
                self.rag.history,
                self.rag.history_summary,
            )
            return response, []

        if not reference_results and _abstain_enabled():
            self.rag.history.append([query, ABSTAIN_MESSAGE])
            self.rag.history, self.rag.history_summary = self.rag.compress_history_if_needed(
                self.rag.history,
                self.rag.history_summary,
            )
            return ABSTAIN_MESSAGE, []

        response = "".join(
            self.stream_generate_answer(
                max_new_tokens=max_length,
                temperature=temperature,
                context_len=context_len,
                history=model_history,
                history_summary=self.rag.history_summary,
            )
        ).strip()
        response = self._ensure_reference_tail(response, reference_results)
        self.rag.history.append([query, response])
        self.rag.history, self.rag.history_summary = self.rag.compress_history_if_needed(
            self.rag.history, self.rag.history_summary
        )
        return response, reference_results
