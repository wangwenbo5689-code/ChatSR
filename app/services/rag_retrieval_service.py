import json
import os
import re
from typing import Any

from loguru import logger

from app.core.hierarchical_types import FusedResult
from app.core.rag_common import add_source_numbers
from app.core.rag_defaults import (
    DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE,
)
from app.core.rag_hash_utils import file_md5_hex_32
from app.core.retrieval_strategies import get_strategy
from app.core.section_filters import (
    is_experiment_section_metadata,
    is_gap_section_metadata,
    is_method_section_metadata,
    is_survey_section_metadata,
    is_table_element_metadata,
)


class DocumentSelectionRequiredError(RuntimeError):
    DEFAULT_MESSAGE = "请先在右侧文档列表选择一篇要概述的文档，然后再让我总结整篇论文。"
    SINGLE_DOCUMENT_MESSAGE = "文档级概述一次只能选择一篇文档，请只保留一篇后再试。"

    def __init__(self, message: str | None = None):
        super().__init__(message or self.DEFAULT_MESSAGE)


class RagRetrievalService:
    HIERARCHICAL_RETRIEVE_TOP_N = DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE
    VALID_INTENTS = {"document_overview", "general_overview", "fact_qa"}
    # 改写变体上限（响应优先默认值）：每个变体都会触发一次完整的稠密+BM25+重排子检索，
    # 变体数直接决定检索延迟。可通过 retrieval_strategy 的
    # fact_query_max_variants / general_overview_query_max_variants 覆盖。
    FACT_QUERY_MAX_VARIANTS = 3
    GENERAL_OVERVIEW_QUERY_MAX_VARIANTS = 2
    COMPARISON_ASPECTS = {
        "problem": ("problem", "motivation", "task"),
        "method": ("method", "approach", "architecture"),
        "data": ("dataset", "benchmark", "corpus"),
        "metric": ("metric", "evaluation", "measure"),
        "result": ("result", "performance", "outperform"),
        "limitation": ("limitation", "future work", "gap"),
    }

    def __init__(self, rag):
        self.rag = rag
        self.strategy = getattr(rag, "retrieval_strategy", {}) or {}
        self._orchestrator = None
        self.last_evidence_report: dict[str, Any] = {}

    def _get_strategy_number(self, key: str, default: float) -> float:
        value = self.strategy.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    def _get_dynamic_selection(
        self, intent: str, default_keep: float, default_min: int, default_max: int
    ) -> tuple[float, int, int]:
        dynamic = (self.strategy or {}).get("dynamic_selection", {}) or {}
        intent_cfg = dynamic.get(intent, {}) or {}
        keep_ratio = intent_cfg.get("keep_ratio", default_keep)
        min_keep = intent_cfg.get("min_keep", default_min)
        max_keep = intent_cfg.get("max_keep", default_max)
        try:
            return float(keep_ratio), int(min_keep), int(max_keep)
        except (TypeError, ValueError):
            return float(default_keep), int(default_min), int(default_max)

    @staticmethod
    def _extract_retrieval_data(ret_dict) -> list[dict]:
        blocks = ret_dict.get("blocks", [])
        citations = ret_dict.get("citations", [])
        results = []
        for i, block in enumerate(blocks):
            if isinstance(block, str) and block.strip():
                citation = citations[i] if i < len(citations) else {}
                results.append({"text": block.strip(), "metadata": citation})

        if results:
            return results

        context = ret_dict.get("context", "").strip()
        no_result_markers = ("未找到相关内容", "无该类文章")
        if (
            context
            and not any(marker in context for marker in no_result_markers)
            and "相关文献内容" not in context
        ):
            return [{"text": context, "metadata": {}}]
        return []

    def build_prompt_and_references(
        self,
        query: str,
        context_len: int,
        selected_doc_paths=None,
        trace_ctx=None,
        history=None,
        history_summary=None,
        intent=None,
        sub_queries=None,
        scope_doc_hashes=None,
        memory_block: str = "",
        attachment_context=None,
    ) -> tuple[str, list[str], list[dict[str, Any]]]:
        effective_history_summary = "\n\n".join(
            part for part in [history_summary, memory_block] if part
        )
        if attachment_context:
            # 对话附件模式：上下文只来自附件，不调用知识库检索。
            formatted_references = list(attachment_context.get("references") or [])
            context_str = "\n".join(formatted_references)
            images: list[dict[str, Any]] = []
            return (
                self.rag.prompt_template.format(
                    context_str=context_str,
                    query_str=query,
                    memory_block=memory_block,
                ),
                formatted_references,
                images,
            )

        reference_data = self.get_reference_results(
            query,
            selected_doc_paths=selected_doc_paths,
            trace_ctx=trace_ctx,
            history=history,
            history_summary=effective_history_summary,
            intent=intent,
            sub_queries=sub_queries,
            scope_doc_hashes=scope_doc_hashes,
        )
        if reference_data:
            formatted_references = add_source_numbers(reference_data)
            reserved_chars = len(self.rag.prompt_template) + len(memory_block or "")
            context_str = "\n".join(formatted_references)[: max(context_len - reserved_chars, 0)]
        else:
            context_str = ""
            formatted_references = []
        images = self._collect_reference_images(reference_data)
        return (
            self.rag.prompt_template.format(
                context_str=context_str,
                query_str=query,
                memory_block=memory_block,
            ),
            formatted_references,
            images,
        )

    @staticmethod
    def _collect_reference_images(
        reference_data: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """从命中 chunk 的元数据里汇总图片，仅用于回答末尾展示，不进入 prompt。"""
        images: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in reference_data or []:
            meta = item.get("metadata") or {}
            raw = meta.get("images")
            if not raw:
                continue
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
            else:
                parsed = raw
            if not isinstance(parsed, list):
                continue
            for entry in parsed:
                if not isinstance(entry, dict):
                    continue
                url = str(entry.get("url") or "").strip()
                if not url or url in seen:
                    continue
                seen.add(url)
                images.append(
                    {
                        "url": url,
                        "caption": str(entry.get("caption") or "").strip(),
                        "page": entry.get("page"),
                        "doc_title": meta.get("paper_title") or meta.get("title") or "",
                    }
                )
        return images

    @staticmethod
    def _normalize_selected_doc_paths(selected_doc_paths) -> list[str]:
        if isinstance(selected_doc_paths, str):
            return [selected_doc_paths]
        if not selected_doc_paths:
            return []
        return [
            file_path
            for file_path in selected_doc_paths
            if isinstance(file_path, str) and file_path.strip()
        ]

    @staticmethod
    def _resolve_allowed_doc_hashes(selected_doc_paths) -> set[str] | None:
        selected_paths = RagRetrievalService._normalize_selected_doc_paths(selected_doc_paths)
        if not selected_paths:
            return None
        allowed_hashes: set[str] = set()
        for file_path in selected_paths:
            try:
                allowed_hashes.add(file_md5_hex_32(file_path))
            except Exception as exc:
                logger.warning(f"skip selected file hash due to error: {file_path}, {exc}")
        return allowed_hashes or None

    @staticmethod
    def _count_selected_doc_paths(selected_doc_paths) -> int:
        return len(RagRetrievalService._normalize_selected_doc_paths(selected_doc_paths))

    @staticmethod
    def _require_single_document_selection(
        selected_count: int, allowed_doc_hashes: set[str] | None
    ) -> str:
        if selected_count <= 0 or not allowed_doc_hashes:
            raise DocumentSelectionRequiredError()
        if selected_count != 1 or len(allowed_doc_hashes) != 1:
            raise DocumentSelectionRequiredError(
                DocumentSelectionRequiredError.SINGLE_DOCUMENT_MESSAGE
            )
        return next(iter(allowed_doc_hashes))

    def _validate_document_scope(
        self,
        intent: str,
        selected_count: int,
        allowed_doc_hashes: set[str] | None,
    ) -> str | None:
        """文档概述必须锁定单篇；其他意图不限制文档范围。"""
        if intent != "document_overview":
            return None
        return self._require_single_document_selection(selected_count, allowed_doc_hashes)

    def _resolve_intent_once(self, query: str, intent: str | None = None) -> str:
        """已有合法意图时原样使用，只有缺失或非法时才调用分类器。"""
        normalized = (intent or "").strip().lower() if isinstance(intent, str) else ""
        if normalized in self.VALID_INTENTS:
            return normalized
        return self.rag.query_expander.classify_intent(query)

    def _expand_query_with_optional_history(
        self, query: str, history=None, history_summary=None
    ) -> list[str]:
        try:
            return self.rag._expand_query(
                query,
                history=history,
                history_summary=history_summary,
            )
        except TypeError:
            return self.rag._expand_query(query)

    @staticmethod
    def _dedupe_queries(queries: list[str], limit: int) -> list[str]:
        final: list[str] = []
        seen: set[str] = set()
        for query in queries:
            cleaned = re.sub(r"\s+", " ", str(query or "")).strip()
            if not cleaned:
                continue
            normalized = cleaned.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            final.append(cleaned)
            if len(final) >= limit:
                break
        return final

    @staticmethod
    def _split_fact_query(query: str) -> list[str]:
        parts = re.split(r"[？?。；;]+", query or "")
        splitters = ("相比之下", "作为对比", "同时", "以及", "此外", "并且")
        segments: list[str] = []
        for part in parts:
            candidates = [part]
            for splitter in splitters:
                next_candidates: list[str] = []
                for candidate in candidates:
                    next_candidates.extend(candidate.split(splitter))
                candidates = next_candidates
            for candidate in candidates:
                cleaned = candidate.strip(" ，,、：:")
                if len(cleaned) >= 8:
                    segments.append(cleaned)
        return segments or [query]

    @staticmethod
    def _build_fact_alias_query(query: str) -> str:
        alias_map = (
            ("训练数据", "training data dataset data source training mix weight"),
            ("数据集", "dataset"),
            ("来源", "data source source"),
            ("权重", "weight training mix"),
            ("参数", "parameters n params"),
            ("层数", "layers"),
            ("隐藏层", "hidden size"),
            ("注意力头", "attention heads"),
            ("错误率", "error rate top-1 top-5"),
            ("验证集", "validation set"),
            ("计算复杂度", "FLOPs complexity"),
            ("成功率", "success rate"),
            ("平均", "average"),
            ("分数", "score"),
            ("方差调度", "variance schedule beta"),
            ("扩散", "diffusion"),
            ("简化目标", "simplified training objective"),
            ("缩放定律", "scaling laws"),
            ("损失", "loss"),
            ("计算", "compute"),
            ("常数项", "constant term"),
            ("公式", "formula equation"),
            ("外部知识", "external knowledge"),
            ("适应性", "adaptability"),
            ("微调", "fine-tuning"),
            ("检索增强", "retrieval augmented generation RAG"),
            ("表", "table"),
        )
        aliases: list[str] = []
        for marker, alias in alias_map:
            if marker in query:
                aliases.append(alias)
        ascii_terms = re.findall(r"[A-Za-z][A-Za-z0-9_.+-]*|\d+(?:\.\d+)?%?", query or "")
        return " ".join(ascii_terms + aliases).strip()

    @staticmethod
    def _clean_generated_fact_query(text: str) -> str:
        for line in re.split(r"[\n\r]+", text or ""):
            cleaned = re.sub(r"^(\d+[\.\)]|[-*•])\s*", "", line).strip(" \t\"`'")
            cleaned = re.sub(
                r"^(english\s+)?(retrieval\s+)?query\s*[:：]\s*", "", cleaned, flags=re.IGNORECASE
            )
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if cleaned:
                return cleaned
        return ""

    @staticmethod
    def _clean_generated_query_line(text: str) -> str:
        cleaned = re.sub(r"^\s*(?:\d+[\.\)]|[-*])\s*", "", text or "")
        cleaned = cleaned.strip(" \t`\"'[]")
        cleaned = re.sub(
            r"^(english\s+)?(retrieval\s+)?(sub[-\s]?query|query|rewrite|variant)(?:\s+\d+)?\s*:\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.strip(" \t`\"',;")
        return re.sub(r"\s+", " ", cleaned).strip()

    def _parse_generated_english_queries(self, generated: str, *, limit: int) -> list[str]:
        raw_lines = [line for line in re.split(r"[\n\r]+", generated or "") if line.strip()]
        if len(raw_lines) == 1:
            raw_lines = [line for line in re.split(r"\s*;\s*", raw_lines[0]) if line.strip()]
        cleaned = [self._clean_generated_query_line(line) for line in raw_lines]
        return self._dedupe_queries(cleaned, limit=limit)

    def _generate_english_queries(
        self, original_query: str, *, intent_label: str, prompt: str, limit: int
    ) -> list[str]:
        chains = getattr(self.rag, "chains", None)
        if not chains or not hasattr(chains, "generate_text"):
            return self._dedupe_queries([original_query], limit=limit)

        try:
            generated = chains.generate_text(prompt, temperature=0.0, max_tokens=160)
        except Exception as exc:
            logger.warning(f"{intent_label} query rewrite failed, using original query: {exc}")
            return self._dedupe_queries([original_query], limit=limit)

        parsed = self._parse_generated_english_queries(str(generated or ""), limit=limit)
        return parsed or self._dedupe_queries([original_query], limit=limit)

    def _build_fact_english_sub_queries_with_generator(self, original_query: str) -> list[str]:
        limit = int(
            self._get_strategy_number("fact_query_max_variants", self.FACT_QUERY_MAX_VARIANTS)
        )
        prompt = (
            "Split the following academic fact question into English retrieval sub-queries.\n"
            "Preserve paper titles, model names, dataset names, numbers, symbols, formulas, and table names.\n"
            f"Return at most {limit} sub-queries. If the question is simple, return one sub-query.\n"
            "Use English only. Do not answer the question. Output one sub-query per line, with no explanation.\n\n"
            f"Question:\n{original_query}"
        )
        return self._generate_english_queries(
            original_query,
            intent_label="fact_qa",
            prompt=prompt,
            limit=limit,
        )

    def _build_overview_english_rewrite_queries_with_generator(
        self, original_query: str
    ) -> list[str]:
        limit = int(
            self._get_strategy_number(
                "general_overview_query_max_variants", self.GENERAL_OVERVIEW_QUERY_MAX_VARIANTS
            )
        )
        prompt = (
            "Rewrite the following academic overview question into English retrieval query variants.\n"
            "Each variant should represent the full original question, not a separate sub-question.\n"
            "Focus on broad concepts, methods, contributions, comparisons, limitations, and section-level keywords.\n"
            f"Return at most {limit} rewritten queries. If one query is enough, return one query.\n"
            "Use English only. Do not answer the question. Output one rewritten query per line, with no explanation.\n\n"
            f"Question:\n{original_query}"
        )
        return self._generate_english_queries(
            original_query,
            intent_label="general_overview",
            prompt=prompt,
            limit=limit,
        )

    def _rewrite_sub_query_to_english(self, sub_query: str, *, intent_label: str) -> str:
        chains = getattr(self.rag, "chains", None)
        if not chains or not hasattr(chains, "generate_text"):
            return sub_query

        if intent_label == "general_overview":
            instruction = (
                "Rewrite the following academic overview question segment into ONE concise English retrieval query.\n"
                "Focus on broad concepts, methods, contributions, comparisons, limitations, and section-level keywords.\n"
            )
        else:
            instruction = (
                "Rewrite the following academic question segment into ONE concise English retrieval query.\n"
                "Preserve paper titles, model names, dataset names, numbers, symbols, formulas, and table names.\n"
            )
        prompt = (
            instruction
            + "Use English only, with keywords likely to appear in the paper. Output only the rewritten query.\n\n"
            f"Question segment:\n{sub_query}"
        )
        try:
            generated = chains.generate_text(prompt, temperature=0.0, max_tokens=80)
        except Exception as exc:
            logger.warning(f"{intent_label} query rewrite failed, using original segment: {exc}")
            return sub_query
        return self._clean_generated_fact_query(str(generated or "")) or sub_query

    def _rewrite_fact_sub_query_to_english(self, sub_query: str) -> str:
        return self._rewrite_sub_query_to_english(sub_query, intent_label="fact_qa")

    def _build_fact_english_queries(self, original_query: str) -> list[str]:
        return self._build_fact_english_sub_queries_with_generator(original_query)

    @staticmethod
    def _split_overview_query(query: str) -> list[str]:
        return RagRetrievalService._split_fact_query(query)

    def _rewrite_overview_sub_query_to_english(self, sub_query: str) -> str:
        return self._rewrite_sub_query_to_english(sub_query, intent_label="general_overview")

    def _build_general_overview_english_queries(self, original_query: str) -> list[str]:
        return self._build_overview_english_rewrite_queries_with_generator(original_query)

    def _log_trace(self, trace_ctx, event: str, **fields):
        """结构化检索日志：事件名固定，字段随阶段补充，便于回放一次问答。"""
        payload = {
            "session_id": (trace_ctx or {}).get("session_id", ""),
            "query_id": (trace_ctx or {}).get("query_id", ""),
        }
        payload.update(fields)
        logger.bind(**payload).info(event)

    @staticmethod
    def _merge_scope_filter(
        allowed_doc_hashes: set[str] | None,
        scope_doc_hashes: set[str] | None,
    ) -> set[str] | None:
        """把「知识库标注筛选」与「用户勾选文档」合并为检索范围。

        None 表示该侧没有限制；两侧都有效时取交集（勾选与标签都必须命中）。
        """
        if scope_doc_hashes is None:
            return allowed_doc_hashes
        scope = {str(value) for value in scope_doc_hashes if value}
        if allowed_doc_hashes is None:
            return scope
        return set(allowed_doc_hashes) & scope

    def build_expanded_queries(
        self,
        query: str,
        intent: str,
        *,
        history=None,
        history_summary=None,
        strategy_id: str | None = None,
    ) -> list[str]:
        """按意图/策略生成用于召回的查询集合。"""
        enriched_query = self.enrich_strategy_query(query, strategy_id)
        if intent == "fact_qa":
            return self._build_fact_english_queries(enriched_query)
        if intent == "general_overview":
            return self._build_general_overview_english_queries(enriched_query)
        return self._expand_query_with_optional_history(
            enriched_query,
            history=history,
            history_summary=history_summary,
        )

    def enrich_strategy_query(self, query: str, strategy_id: str | None = None) -> str:
        """给检索查询补策略术语，只在第一条查询上补，避免变体数膨胀。"""
        spec = get_strategy(strategy_id) if strategy_id else None
        if spec is None or not spec.query_hints:
            return query
        text = str(query or "").strip()
        hints = " ".join(spec.query_hints)
        if not text:
            return hints
        if all(hint.lower() in text.lower() for hint in spec.query_hints[:2]):
            return text
        return f"{text} {hints}".strip()

    def enrich_strategy_queries(
        self, queries: list[str], strategy_id: str | None = None
    ) -> list[str]:
        """保留原有变体，只增强第一条查询。"""
        items = [str(query or "").strip() for query in (queries or []) if str(query or "").strip()]
        if not items:
            return []
        enriched = self.enrich_strategy_query(items[0], strategy_id)
        return self._dedupe_queries([enriched] + items[1:], limit=max(len(items), 1))

    def run_document_overview_pipeline(self, query: str, doc_hash: str) -> list[dict]:
        """文档级概述流水线：锁定单篇，按章节骨架还原全文纲要。"""
        return self._run_document_overview(query=query, doc_hash=doc_hash)

    def run_fact_qa_pipeline(
        self, expanded_queries: list[str], allowed_doc_hashes: set[str] | None
    ) -> list[dict]:
        """事实问答流水线：element 召回 → 父级章节重排 → 上下文装配。"""
        return self._run_fused_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            "fact_qa",
            retriever="retrieve_child_candidates",
            builder="build_context_from_fused_results",
            intent_label="fact_qa",
        )

    def run_general_overview_pipeline(
        self, expanded_queries: list[str], allowed_doc_hashes: set[str] | None
    ) -> list[dict]:
        """一般概述流水线：章节级召回 → 章节重排 → 父章节上下文装配。"""
        return self._run_fused_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            "general_overview",
            retriever="retrieve_parent_candidates",
            builder="build_context_from_parents",
            intent_label="general_overview",
        )

    def run_strategy_pipeline(
        self,
        *,
        strategy_id: str,
        query: str,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
        selected_count: int = 0,
        doc_hash: str = "",
        history: list[Any] | None = None,
        history_summary: str | None = None,
    ) -> list[dict]:
        """按策略 id 分发到独立检索链路。"""
        spec = get_strategy(strategy_id)
        if spec.pipeline == "document_overview":
            return self.run_document_overview_pipeline(query, doc_hash)
        if spec.pipeline == "general_overview":
            return self.run_general_overview_pipeline(expanded_queries, allowed_doc_hashes)
        if spec.pipeline == "method_mechanism":
            return self.run_method_mechanism_pipeline(expanded_queries, allowed_doc_hashes)
        if spec.pipeline == "experiment_results":
            return self.run_experiment_results_pipeline(expanded_queries, allowed_doc_hashes)
        if spec.pipeline == "survey_lineage":
            return self.run_survey_lineage_pipeline(
                query, expanded_queries, allowed_doc_hashes
            )
        if spec.pipeline == "gap_analysis":
            return self.run_gap_analysis_pipeline(
                query, expanded_queries, allowed_doc_hashes
            )
        if spec.pipeline == "follow_up":
            return self.run_follow_up_pipeline(
                query,
                expanded_queries,
                allowed_doc_hashes,
                history=history,
                history_summary=history_summary,
            )
        if spec.pipeline == "per_document_fact":
            return self._run_per_document_fact(
                expanded_queries,
                allowed_doc_hashes,
                max_documents=spec.max_documents,
            )
        if spec.pipeline == "none":
            return []
        return self.run_fact_qa_pipeline(expanded_queries, allowed_doc_hashes)

    def run_method_mechanism_pipeline(
        self, expanded_queries: list[str], allowed_doc_hashes: set[str] | None
    ) -> list[dict]:
        """方法机制：只召回 Method 章节内的元素；无命中时回退方法章节级上下文。"""
        references = self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_child_candidates",
            builder="build_context_from_fused_results",
            intent="fact_qa",
            intent_label="fact_qa",
            predicate_kind="element_predicate",
            predicate=lambda meta: (
                is_method_section_metadata(meta) and not is_table_element_metadata(meta)
            ),
            topn=36,
        )
        if references:
            return references
        return self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_parent_candidates",
            builder="build_context_from_parents",
            intent="general_overview",
            intent_label="general_overview",
            predicate_kind="section_predicate",
            predicate=is_method_section_metadata,
            topn=36,
        )

    def run_experiment_results_pipeline(
        self, expanded_queries: list[str], allowed_doc_hashes: set[str] | None
    ) -> list[dict]:
        """实验结果：只召回表格元素或 Experiment/Results 章节元素。"""
        references = self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_child_candidates",
            builder="build_context_from_fused_results",
            intent="fact_qa",
            intent_label="fact_qa",
            predicate_kind="element_predicate",
            predicate=lambda meta: (
                is_table_element_metadata(meta) or is_experiment_section_metadata(meta)
            ),
            topn=48,
        )
        if references:
            return references
        return self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_parent_candidates",
            builder="build_context_from_parents",
            intent="general_overview",
            intent_label="general_overview",
            predicate_kind="section_predicate",
            predicate=is_experiment_section_metadata,
            topn=36,
        )

    def run_survey_lineage_pipeline(
        self,
        query: str,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
    ) -> list[dict]:
        """综述脉络：枚举论文层，按摘要 + 引言/相关工作/结论章节取证。"""
        retriever = getattr(self.rag, "hierarchical_retriever", None)
        build_context = getattr(retriever, "build_survey_context", None)
        if callable(build_context):
            references = build_context(query, allowed_doc_hashes=allowed_doc_hashes)
            if references:
                return list(references)
        # 索引缺少 paper 记录时，退化为只扫描综述型章节，而不是普通事实检索。
        return self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_parent_candidates",
            builder="build_context_from_parents",
            intent="general_overview",
            intent_label="general_overview",
            predicate_kind="section_predicate",
            predicate=is_survey_section_metadata,
            topn=36,
        )

    def run_gap_analysis_pipeline(
        self,
        query: str,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
    ) -> list[dict]:
        """空白分析：扫描局限/未来工作/讨论/结论章节；无命中时只召回这类章节。"""
        retriever = getattr(self.rag, "hierarchical_retriever", None)
        build_context = getattr(retriever, "build_gap_context", None)
        if callable(build_context):
            references = build_context(query, allowed_doc_hashes=allowed_doc_hashes)
            if references:
                return list(references)
        return self._run_filtered_pipeline(
            expanded_queries,
            allowed_doc_hashes,
            retriever_method="retrieve_parent_candidates",
            builder="build_context_from_parents",
            intent="general_overview",
            intent_label="general_overview",
            predicate_kind="section_predicate",
            predicate=is_gap_section_metadata,
            topn=36,
        )

    def run_follow_up_pipeline(
        self,
        query: str,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
        *,
        history: list[Any] | None = None,
        history_summary: str | None = None,
    ) -> list[dict]:
        """追问：把上一轮用户问题拼进检索查询，只补本轮缺失槽位。"""
        contextual_query = self._contextual_follow_up_query(query, history)
        queries = self._dedupe_queries(
            [contextual_query] + list(expanded_queries or []), limit=4
        )
        if not queries:
            queries = [contextual_query]
        self._log_trace(
            {"history_summary": history_summary or ""},
            "follow_up_retrieval",
            contextual_query=contextual_query[:120],
            query_count=len(queries),
        )
        return self.run_fact_qa_pipeline(queries, allowed_doc_hashes)

    def _run_filtered_pipeline(
        self,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
        *,
        retriever_method: str,
        builder: str,
        intent: str,
        intent_label: str,
        predicate_kind: str,
        predicate,
        topn: int | None = None,
    ) -> list[dict]:
        """带章节/元素过滤的融合检索，供方法、实验、空白策略复用。"""
        per_query_lists: list[list[FusedResult]] = []
        for query in expanded_queries:
            candidates = self._safe_retrieve_filtered(
                query,
                allowed_doc_hashes,
                intent,
                method=retriever_method,
                predicate_kind=predicate_kind,
                predicate=predicate,
                topn=topn,
            )
            if candidates:
                candidates.sort(key=lambda item: float(item.fused_score), reverse=True)
                per_query_lists.append(candidates)
        if not per_query_lists:
            return []

        fused = self._fuse_fused_result_lists_rrf(
            fused_lists=per_query_lists,
            id_getter=lambda item: str(item.result.id or "").strip(),
        )
        if not fused:
            return []

        defaults = {
            "fact_qa": (0.6, 2, 6),
            "general_overview": (0.65, 2, 6),
        }
        default_keep, min_k, max_k = defaults.get(intent_label, (0.6, 2, 6))
        keep_ratio, min_keep, max_keep = self._get_dynamic_selection(
            intent_label, default_keep, min_k, max_k
        )
        final = self._select_dynamic_candidates(
            fused_items=fused, keep_ratio=keep_ratio, min_keep=min_keep, max_keep=max_keep
        )
        last_query = expanded_queries[-1] if expanded_queries else ""
        payload = getattr(self.rag.hierarchical_retriever, builder)(final, query=last_query)
        return self._extract_retrieval_data(payload)

    def _safe_retrieve_filtered(
        self,
        query: str,
        allowed_doc_hashes: set[str] | None,
        intent: str,
        *,
        method: str,
        predicate_kind: str,
        predicate,
        topn: int | None = None,
    ) -> list[FusedResult]:
        fn = getattr(self.rag.hierarchical_retriever, method)
        resolved_topn = int(
            topn
            or self._get_strategy_number(
                "element_candidate_pool_size", self.HIERARCHICAL_RETRIEVE_TOP_N
            )
        )
        kwargs = {
            "query": query,
            "topn": resolved_topn,
            "allowed_doc_hashes": allowed_doc_hashes,
            "intent": intent,
            predicate_kind: predicate,
        }
        try:
            return fn(**kwargs)
        except TypeError:
            # 兼容旧检索器/测试替身：没有过滤参数时退回原方法，但策略层仍记录降级。
            logger.warning(f"retriever does not support {predicate_kind}, fallback to unfiltered")
            return self._safe_retrieve(query, allowed_doc_hashes, intent, method=method)

    @staticmethod
    def _contextual_follow_up_query(query: str, history: list[Any] | None) -> str:
        last_user_query = ""
        for pair in reversed(list(history or [])):
            if isinstance(pair, (list, tuple)) and pair:
                last_user_query = str(pair[0] or "").strip()
                if last_user_query:
                    break
        current = str(query or "").strip()
        if last_user_query and last_user_query not in current:
            return f"{last_user_query}；追问：{current}"
        return current

    def _run_per_document_fact(
        self,
        expanded_queries: list[str],
        allowed_doc_hashes: set[str] | None,
        *,
        max_documents: int = 5,
    ) -> list[dict]:
        """跨文献对比：按维度拆解，每篇文献 × 每个维度分别取证。"""
        hashes = self._resolve_strategy_doc_hashes(allowed_doc_hashes, max_documents=max_documents)
        if not hashes:
            return self.run_fact_qa_pipeline(expanded_queries, allowed_doc_hashes)

        merged: list[Any] = []
        base_query = expanded_queries[0] if expanded_queries else ""
        for doc_hash in hashes:
            for aspect, hints in self.COMPARISON_ASPECTS.items():
                aspect_query = f"{base_query} {' '.join(hints)}".strip()
                references = self.run_fact_qa_pipeline([aspect_query], {doc_hash})
                for reference in references:
                    merged.append(
                        self._annotate_comparison_reference(reference, aspect, doc_hash)
                    )
        return self._dedupe_references(merged)

    @staticmethod
    def _annotate_comparison_reference(reference: Any, aspect: str, doc_hash: str) -> dict:
        if isinstance(reference, dict):
            annotated = dict(reference)
            metadata = dict(annotated.get("metadata") or {})
        else:
            annotated = {"text": str(reference or "")}
            metadata = {}
        metadata["comparison_aspect"] = aspect
        metadata["comparison_doc_hash"] = doc_hash
        metadata["comparison_doc_title"] = (
            metadata.get("paper_title") or metadata.get("title") or doc_hash
        )
        annotated["metadata"] = metadata
        return annotated

    def _resolve_strategy_doc_hashes(
        self, allowed_doc_hashes: set[str] | None, *, max_documents: int = 5
    ) -> list[str]:
        if allowed_doc_hashes is not None:
            return [str(value) for value in sorted(allowed_doc_hashes) if value][:max_documents]
        retriever = getattr(self.rag, "hierarchical_retriever", None)
        list_records = getattr(retriever, "list_paper_records", None)
        if not callable(list_records):
            return []
        hashes: list[str] = []
        try:
            records = list_records() or []
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"list paper records failed for comparison: {exc}")
            return []
        for record in records:
            metadata = (record or {}).get("metadata") or {}
            value = str(metadata.get("doc_hash") or "").strip()
            if value and value not in hashes:
                hashes.append(value)
            if len(hashes) >= max_documents:
                break
        return hashes

    @staticmethod
    def _dedupe_references(references: list[Any]) -> list[Any]:
        deduped: list[Any] = []
        seen: set[str] = set()
        for reference in references or []:
            if isinstance(reference, dict):
                metadata = reference.get("metadata") or {}
                key = "|".join(
                    str(part or "")
                    for part in (
                        reference.get("text") or reference.get("content") or "",
                        metadata.get("doc_hash") or metadata.get("paper_id") or "",
                        metadata.get("section_id") or "",
                        metadata.get("page") or "",
                        metadata.get("comparison_aspect") or "",
                    )
                )
            else:
                key = str(reference or "")
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(reference)
        return deduped

    def _graph_enabled(self) -> bool:
        value = os.getenv("CHATSR_QA_GRAPH", "1")
        return str(value).strip().lower() not in ("0", "false", "off", "no")

    def _get_orchestrator(self):
        if not self._graph_enabled():
            return None
        if self._orchestrator is None:
            from app.core.qa_graph import QaOrchestrator

            self._orchestrator = QaOrchestrator(self)
        return self._orchestrator

    def _run_orchestrated(
        self,
        *,
        query,
        classified_intent,
        selected_count,
        allowed_doc_hashes,
        history,
        history_summary,
        sub_queries,
        trace_ctx,
    ):
        """按状态图执行一次检索编排；图不可用或执行异常时返回 None 触发回退。"""
        try:
            orchestrator = self._get_orchestrator()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"qa graph unavailable, fallback to pipelines: {exc}")
            return None
        if orchestrator is None:
            return None
        try:
            result = orchestrator.run(
                query=query,
                intent=classified_intent,
                selected_count=selected_count,
                allowed_doc_hashes=allowed_doc_hashes,
                history=history,
                history_summary=history_summary,
                planned_queries=sub_queries,
                trace_ctx=trace_ctx,
            )
        except DocumentSelectionRequiredError:
            self._log_trace(trace_ctx, "document_selection_required", intent=classified_intent)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"qa graph execution failed, fallback to pipelines: {exc}")
            return None
        if result is None:
            return None
        self._log_trace(
            trace_ctx,
            "retrieval_orchestrated",
            intent=result.get("intent") or classified_intent,
            strategy_id=result.get("strategy_id") or "",
            strategy_scores=result.get("strategy_scores") or {},
            reference_count=len(result.get("references") or []),
            retries=result.get("retries", 0),
            sufficiency=result.get("sufficiency", 0.0),
            evidence_sufficient=bool(result.get("evidence_sufficient")),
            missing_slots=result.get("missing_slots") or [],
            abstained=bool(result.get("abstained")),
        )
        self.last_evidence_report = result.get("evidence_report") or {}
        if result.get("abstained"):
            return []
        return list(result.get("references") or [])

    def get_reference_results(
        self,
        query: str,
        selected_doc_paths=None,
        trace_ctx=None,
        history=None,
        history_summary=None,
        intent=None,
        sub_queries=None,
        scope_doc_hashes=None,
    ):
        trace_ctx = trace_ctx or {}
        selected_count = self._count_selected_doc_paths(selected_doc_paths)
        allowed_doc_hashes = self._resolve_allowed_doc_hashes(selected_doc_paths)
        allowed_doc_hashes = self._merge_scope_filter(allowed_doc_hashes, scope_doc_hashes)
        classified_intent = self._resolve_intent_once(query, intent=intent)

        # 标签/年份/收藏筛选后没有任何已索引文献命中：直接判为空证据，交给生成侧拒答。
        if (
            classified_intent != "document_overview"
            and allowed_doc_hashes is not None
            and not allowed_doc_hashes
        ):
            self._log_trace(trace_ctx, "retrieval_scope_empty", intent=classified_intent)
            return []

        self._log_trace(trace_ctx, "retrieval_started", intent=classified_intent)

        references = self._run_orchestrated(
            query=query,
            classified_intent=classified_intent,
            selected_count=selected_count,
            allowed_doc_hashes=allowed_doc_hashes,
            history=history,
            history_summary=history_summary,
            sub_queries=sub_queries,
            trace_ctx=trace_ctx,
        )
        if references is not None:
            return references

        return self._run_legacy_pipeline(
            query=query,
            classified_intent=classified_intent,
            selected_count=selected_count,
            allowed_doc_hashes=allowed_doc_hashes,
            history=history,
            history_summary=history_summary,
            sub_queries=sub_queries,
            trace_ctx=trace_ctx,
        )

    def _run_legacy_pipeline(
        self,
        *,
        query: str,
        classified_intent: str,
        selected_count: int,
        allowed_doc_hashes: set[str] | None,
        history,
        history_summary,
        sub_queries,
        trace_ctx,
    ):
        """过程式回退路径：与图编排等价的 if/elif 分发。"""
        if classified_intent == "document_overview":
            try:
                doc_hash = self._validate_document_scope(
                    classified_intent, selected_count, allowed_doc_hashes
                )
            except DocumentSelectionRequiredError:
                self._log_trace(trace_ctx, "document_selection_required", intent=classified_intent)
                raise
            return self.run_document_overview_pipeline(query=query, doc_hash=doc_hash)

        expanded_queries = list(sub_queries or [])
        if not expanded_queries:
            expanded_queries = self.build_expanded_queries(
                query,
                classified_intent,
                history=history,
                history_summary=history_summary,
            )
        if classified_intent == "fact_qa":
            return self.run_fact_qa_pipeline(expanded_queries, allowed_doc_hashes)
        return self.run_general_overview_pipeline(expanded_queries, allowed_doc_hashes)

    def _run_document_overview(self, query: str, doc_hash: str):
        payload = self.rag.hierarchical_retriever.build_document_overview_context(
            doc_hash=doc_hash,
            query=query,
        )
        return self._extract_retrieval_data(payload)

    def _run_fused_pipeline(
        self, expanded_queries, allowed_doc_hashes, intent, *, retriever, builder, intent_label
    ):
        default_keep, min_k, max_k = {"fact_qa": (0.6, 2, 6), "general_overview": (0.65, 2, 6)}[
            intent_label
        ]
        per_query_lists: list[list[FusedResult]] = []
        for eq in expanded_queries:
            candidates = self._safe_retrieve(eq, allowed_doc_hashes, intent, method=retriever)
            if candidates:
                candidates.sort(key=lambda item: float(item.fused_score), reverse=True)
                per_query_lists.append(candidates)

        if not per_query_lists:
            return []

        fused = self._fuse_fused_result_lists_rrf(
            fused_lists=per_query_lists,
            id_getter=lambda item: str(item.result.id or "").strip(),
        )
        if not fused:
            return []

        keep_ratio, min_keep, max_keep = self._get_dynamic_selection(
            intent_label, default_keep, min_k, max_k
        )
        final = self._select_dynamic_candidates(
            fused_items=fused, keep_ratio=keep_ratio, min_keep=min_keep, max_keep=max_keep
        )
        last_query = expanded_queries[-1] if expanded_queries else ""
        payload = getattr(self.rag.hierarchical_retriever, builder)(final, query=last_query)
        return self._extract_retrieval_data(payload)

    def _safe_retrieve(self, query, allowed_doc_hashes, intent, *, method):
        fn = getattr(self.rag.hierarchical_retriever, method)
        topn = int(
            self._get_strategy_number(
                "element_candidate_pool_size", self.HIERARCHICAL_RETRIEVE_TOP_N
            )
        )
        try:
            return fn(query=query, topn=topn, allowed_doc_hashes=allowed_doc_hashes, intent=intent)
        except TypeError:
            try:
                return fn(query, intent=intent)
            except TypeError:
                return fn(query)

    def _fuse_fused_result_lists_rrf(
        self,
        fused_lists: list[list[FusedResult]],
        id_getter,
    ) -> list[FusedResult]:
        if not fused_lists:
            return []
        rrf_k = self._get_strategy_number("cross_query_rrf_k", 60)
        rrf_scale = self._get_strategy_number("cross_query_rrf_scale", 100.0)
        score_map: dict[str, float] = {}
        result_map: dict[str, FusedResult] = {}

        for fused_list in fused_lists:
            for rank, item in enumerate(fused_list, start=1):
                item_id = str(id_getter(item) or "").strip()
                if not item_id:
                    continue
                score_map[item_id] = score_map.get(item_id, 0.0) + (rrf_scale / (rrf_k + rank))
                if item_id not in result_map:
                    result_map[item_id] = item

        fused: list[FusedResult] = []
        for item_id, score in sorted(score_map.items(), key=lambda kv: kv[1], reverse=True):
            base_item = result_map[item_id]
            fused.append(
                FusedResult(
                    result=base_item.result,
                    fused_score=float(score),
                    source_scores={"cross_query_rrf": float(score)},
                )
            )
        return fused

    @staticmethod
    def _select_dynamic_candidates(
        fused_items: list[FusedResult],
        keep_ratio: float,
        min_keep: int,
        max_keep: int,
    ) -> list[FusedResult]:
        if not fused_items:
            return []
        fused_sorted = sorted(fused_items, key=lambda item: float(item.fused_score), reverse=True)
        top_score = float(fused_sorted[0].fused_score)
        threshold = top_score * keep_ratio
        selected = [item for item in fused_sorted if float(item.fused_score) >= threshold]

        if len(selected) < min_keep:
            selected = fused_sorted[: min(min_keep, len(fused_sorted))]
        if len(selected) > max_keep:
            selected = selected[:max_keep]
        return selected
