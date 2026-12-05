"""检索服务的查询改写面：意图归一、中→英子查询改写、变体去重与策略术语增强。

方法从 RagRetrievalService 拆出；依赖 self.rag 上的 query_expander / chains，
以及核心类的 _get_strategy_number 与 *QUERY_MAX_VARIANTS 类常量。
"""

import re

from loguru import logger

from app.core.retrieval_strategies import get_strategy


class RagQueryExpansionMixin:
    """查询改写与扩展：不触碰向量库，只产出最终用于召回的查询列表。"""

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

    def _split_overview_query(self, query: str) -> list[str]:
        return self._split_fact_query(query)

    def _rewrite_overview_sub_query_to_english(self, sub_query: str) -> str:
        return self._rewrite_sub_query_to_english(sub_query, intent_label="general_overview")

    def _build_general_overview_english_queries(self, original_query: str) -> list[str]:
        return self._build_overview_english_rewrite_queries_with_generator(original_query)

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
