"""
RAG 查询扩展器（LangChain LCEL 版）

使用 LCEL 链替代直接 LLM 调用，实现意图分类、查询优化和子查询生成。
"""

import json
import re

from loguru import logger

from app.core.chains import Chains
from app.core.rag_defaults import (
    DEFAULT_HISTORY_KEEP_TURNS,
    DEFAULT_HISTORY_SUMMARY_TURNS,
    DEFAULT_INTENT_CLASSIFICATION_MAX_NEW_TOKENS,
    DEFAULT_INTENT_ERROR_DETAIL_MAX_LENGTH,
    DEFAULT_QUERY_CANDIDATE_MAX_LENGTH,
    DEFAULT_SUMMARY_MAX_NEW_TOKENS,
    DEFAULT_SUMMARY_TEMPERATURE,
)
from app.core.rag_history_manager import RagHistoryManager
from app.core.rag_prompts import (
    KB_RETRIEVAL_DECISION_PROMPT_TEMPLATE,
    QUERY_PLAN_PROMPT_TEMPLATE,
)


class IntentClassificationError(RuntimeError):
    """意图分类错误"""


class RagQueryExpander:
    """RAG 查询扩展器（LangChain LCEL 版）"""

    MAX_SUB_QUERIES = 3

    def __init__(
        self,
        chains: Chains,
        history_summary_turns: int = DEFAULT_HISTORY_SUMMARY_TURNS,
        history_keep_turns: int = DEFAULT_HISTORY_KEEP_TURNS,
    ):
        """初始化查询扩展器

        Args:
            chains: LCEL 链集合
            history_summary_turns: 摘要轮次
            history_keep_turns: 保留轮次
        """
        self.chains = chains
        self.history_manager = RagHistoryManager(
            stream_generate_answer=self._stream_summary,
            summary_turns=history_summary_turns,
            keep_turns=history_keep_turns,
        )

    def generate_summary(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_SUMMARY_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_SUMMARY_TEMPERATURE,
    ) -> str:
        """通用文本生成，兼容旧接口（供 RetrievalService 的英文查询改写使用）"""
        if not prompt:
            return ""
        try:
            return self.chains.generate_text(
                prompt,
                temperature=temperature,
                max_tokens=max_new_tokens,
            )
        except Exception as exc:
            logger.warning(f"generate_summary 失败: {exc}")
            return ""

    def _stream_summary(
        self,
        *,
        history=None,
        max_new_tokens=DEFAULT_SUMMARY_MAX_NEW_TOKENS,
        temperature=DEFAULT_SUMMARY_TEMPERATURE,
        **_kwargs,
    ):
        """兼容 RagHistoryManager 的 stream_generate_answer 接口"""
        prompt = ""
        if history and isinstance(history, list) and history[0]:
            prompt = str(history[0][0] or "")
        if not prompt:
            return iter(())
        text = self.generate_summary(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        return iter([text] if text else [])

    def _build_history_context(
        self,
        kept_history: list[list[str]],
        new_summary: str,
        memory_block: str = "",
    ) -> str:
        """构建历史上下文文本。

        结构化记忆提供主题、已确认结论和未决问题；对话摘要只提供脉络、
        术语和偏好。两者互补，避免重复结论占用上下文。
        """
        context_parts: list[str] = []
        if memory_block.strip():
            context_parts.append(f"结构化会话记忆（仅用于指代和承接，不作事实依据）：\n{memory_block.strip()}")
        if new_summary:
            context_parts.append(f"更早对话摘要：\n{new_summary}")
        recent_dialogue = self.history_manager.format_history_pairs(kept_history)
        if recent_dialogue:
            context_parts.append(f"最近2轮对话：\n{recent_dialogue}")
        return "\n\n".join(context_parts).strip()

    def _prepare_history_context(
        self,
        history: list[list[str]],
        history_summary: str,
        use_history: bool,
    ) -> tuple:
        if not use_history or not history:
            return [], history_summary or ""

        keep_turns = self.history_manager.keep_turns
        kept_history = history[-keep_turns:] if keep_turns else []
        older_history = history[:-keep_turns] if keep_turns else history
        summary = history_summary or ""
        if not older_history:
            return kept_history, summary

        summary_turns = (
            older_history[-self.history_manager.summary_turns :]
            if self.history_manager.summary_turns
            else []
        )
        dialogue_str = self.history_manager.format_history_pairs(summary_turns)
        if not dialogue_str:
            return kept_history, summary

        # 使用 LCEL 摘要链
        try:
            generated = self.chains.summary.invoke(
                {
                    "old_summary": summary or "（无）",
                    "dialogue_str": dialogue_str,
                }
            )
            if generated and generated.strip():
                summary = generated.strip()
        except Exception as exc:
            logger.warning(f"历史摘要生成失败: {exc}, 使用已有摘要继续")
        return kept_history, summary

    def _optimize_query(self, query: str, history_context: str, should_optimize: bool) -> str:
        """根据历史上下文优化查询。"""
        if not should_optimize or not history_context:
            return query

        try:
            optimized_raw = self.chains.query_optimization.invoke(
                {
                    "history_context": history_context,
                    "query_str": query,
                }
            )
            optimized_candidate = re.sub(r"\s+", " ", (optimized_raw or "")).strip(" \t\"'")
            if optimized_candidate:
                return optimized_candidate
        except Exception as exc:
            logger.warning(f"查询优化失败: {exc}, 使用原始查询继续生成子查询")
        return query

    def _parse_sub_queries(self, expansion_result: str, optimized_query: str) -> list[str]:
        """清洗并截断子查询结果。"""
        raw_lines = re.split(r"[\n\r;；]+", expansion_result or "")
        cleaned_queries: list[str] = []
        seen = set()
        for line in raw_lines:
            candidate = re.sub(r"^(\d+[\.\)]|[-*•])\s*", "", line).strip(" \t\"'`")
            candidate = re.sub(r"\s+", " ", candidate).strip()
            if len(candidate) < 2:
                continue
            if len(candidate) > DEFAULT_QUERY_CANDIDATE_MAX_LENGTH:
                continue
            if "：" in candidate and len(candidate.split("：", 1)[0]) <= 6:
                continue
            normalized = candidate.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            cleaned_queries.append(candidate)

        if optimized_query.lower() not in seen:
            cleaned_queries.insert(0, optimized_query)
        return cleaned_queries[: self.MAX_SUB_QUERIES]

    def expand(
        self,
        query: str,
        enabled: bool,
        history: list[list[str]] | None = None,
        history_summary: str | None = None,
        use_history: bool = True,
        memory_block: str = "",
    ) -> list[str]:
        """扩展查询

        Args:
            query: 查询文本
            enabled: 是否启用查询扩展
            history: 历史对话记录
            history_summary: 历史对话摘要
            use_history: 是否启用历史上下文
            memory_block: 结构化会话记忆块

        Returns:
            List[str]: 扩展后的查询列表
        """
        if not enabled:
            return [query]

        processed_history = history or []
        processed_summary = history_summary or ""

        kept_history, new_summary = self._prepare_history_context(
            history=processed_history,
            history_summary=processed_summary,
            use_history=use_history,
        )
        history_context = self._build_history_context(
            kept_history,
            new_summary,
            memory_block=memory_block,
        )
        should_optimize = bool(processed_history) and use_history
        optimized_query = self._optimize_query(query, history_context, should_optimize)

        # 使用 LCEL 查询改写链生成子查询
        logger.info(f"扩展查询: {query}")
        try:
            expansion_result = self.chains.query_rewrite.invoke(
                {
                    "optimized_query": optimized_query,
                }
            )
            final_queries = self._parse_sub_queries(expansion_result, optimized_query)
            logger.info(f"生成子查询: {final_queries}")
            return final_queries
        except Exception as exc:
            logger.warning(f"查询扩展失败: {exc}, 回退到原始查询")
            return [query]

    def classify_intent(self, query: str) -> str:
        """分类意图（使用 LCEL 链）

        Args:
            query: 查询文本

        Returns:
            str: 意图类别

        Raises:
            IntentClassificationError: 意图分类失败
        """
        logger.info(f"分类查询意图: {query}")
        try:
            result = self.chains.intent.invoke({"query_str": query})
        except Exception as exc:
            err = IntentClassificationError("意图分类失败：模型调用异常")
            err.detail = str(exc)
            raise err from exc

        cleaned = re.sub(r"[`\"'" "'']", "", result or "").strip().lower()
        match = re.match(r"^(document_overview|general_overview|fact_qa)\s*$", cleaned)
        if match:
            return match.group(1)
        err = IntentClassificationError("意图分类失败：模型未返回有效类别")
        err.detail = (result or "")[:DEFAULT_INTENT_ERROR_DETAIL_MAX_LENGTH]
        raise err

    def should_use_kb(
        self,
        query: str,
        *,
        memory_block: str = "",
        history: list[list[str]] | None = None,
        history_summary: str = "",
    ) -> bool:
        """判断当前问题是否还需要检索知识库。

        只有会话记忆/最近对话已经足够回答时才返回 False；任何异常、
        解析失败或信息不足都返回 True，保持“默认检索”的安全行为。
        """
        memory_text = (memory_block or "").strip()
        summary_text = (history_summary or "").strip()
        if summary_text:
            memory_text = (
                f"{memory_text}\n\n历史摘要：\n{summary_text}" if memory_text else f"历史摘要：\n{summary_text}"
            )
        recent_pairs = list(history or [])[-4:]
        if not memory_text and not recent_pairs:
            return True

        recent_dialogue = self.history_manager.format_history_pairs(recent_pairs)
        prompt = KB_RETRIEVAL_DECISION_PROMPT_TEMPLATE.format(
            memory_block=memory_text or "无",
            recent_dialogue=recent_dialogue or "无",
            query_str=query,
        )
        try:
            raw = self.chains.generate_text(
                prompt,
                temperature=0.0,
                max_tokens=DEFAULT_INTENT_CLASSIFICATION_MAX_NEW_TOKENS * 4,
            )
        except Exception as exc:
            logger.warning(f"知识库检索门控失败，回退为检索: {exc}")
            return True

        decision = self._parse_kb_decision(raw)
        logger.info(f"知识库检索门控: use_kb={decision} raw={str(raw or '')[:120]}")
        return decision

    @staticmethod
    def _parse_kb_decision(raw: str) -> bool:
        """解析门控 JSON；无法确认时一律返回 True。"""
        text = str(raw or "").strip()
        text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip("` \n")
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and "use_kb" in payload:
                value = payload.get("use_kb")
                if isinstance(value, bool):
                    return value
                normalized = str(value or "").strip().lower()
                if normalized in {"false", "no", "0", "否", "不检索"}:
                    return False
                if normalized in {"true", "yes", "1", "是", "检索"}:
                    return True
        return True

    def plan_query(
        self,
        query: str,
        *,
        enabled: bool = True,
        history: list[list[str]] | None = None,
        history_summary: str | None = None,
        memory_block: str = "",
        use_history: bool = True,
    ) -> dict:
        """一次调用完成意图分类和检索子查询生成。

        这是问答主链路的默认入口：把原先“意图分类 + 英文子查询生成”
        两次串行 LLM 调用合并为一次结构化输出。解析失败时回退到旧的
        分类/扩展路径，保证行为可降级。
        """
        logger.info(f"规划查询: {query}")
        kept_history: list[list[str]] = []
        if use_history and history:
            keep_turns = self.history_manager.keep_turns
            kept_history = history[-keep_turns:] if keep_turns else []
        # 这里只复用已有摘要，不在每次问答前额外调用摘要模型。
        history_context = self._build_history_context(
            kept_history,
            history_summary or "",
            memory_block=memory_block,
        )
        max_queries = self.MAX_SUB_QUERIES if enabled else 1
        prompt = QUERY_PLAN_PROMPT_TEMPLATE.format(
            max_queries=max_queries,
            history_context=history_context or "无",
            query_str=query,
        )
        try:
            raw = self.chains.generate_text(prompt, temperature=0.0, max_tokens=320)
        except Exception as exc:
            err = IntentClassificationError("查询规划失败：模型调用异常")
            err.detail = str(exc)
            raise err from exc

        parsed = self._parse_plan_payload(raw, query, enabled=enabled)
        if parsed:
            logger.info(
                f"查询规划完成: use_kb={parsed.get('use_kb', True)} intent={parsed['intent']} queries={parsed['queries']}"
            )
            return parsed

        logger.warning(f"查询规划解析失败: {raw[:120]}")
        err = IntentClassificationError("查询规划失败：模型未返回有效 JSON")
        err.detail = str(raw or "")[:DEFAULT_INTENT_ERROR_DETAIL_MAX_LENGTH]
        raise err

    def plan_and_gate(
        self,
        query: str,
        *,
        enabled: bool = True,
        history: list[list[str]] | None = None,
        history_summary: str | None = None,
        memory_block: str = "",
        use_history: bool = True,
        has_explicit_scope: bool = False,
    ) -> dict:
        """单次 LLM 调用同时完成“是否需要检索知识库 + 意图路由 + 子查询生成”，降低首字延迟。"""
        plan = self.plan_query(
            query,
            enabled=enabled,
            history=history,
            history_summary=history_summary,
            memory_block=memory_block,
            use_history=use_history,
        )
        use_kb = True if has_explicit_scope else bool(plan.get("use_kb", True))
        return {
            "use_kb": use_kb,
            "intent": plan["intent"],
            "queries": plan["queries"],
        }

    def _parse_plan_payload(self, raw: str, query: str, *, enabled: bool) -> dict | None:
        text = str(raw or "").strip()
        text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip("` \n")
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None

        intent = str(payload.get("intent") or "").strip().lower()
        if intent not in {"document_overview", "general_overview", "fact_qa"}:
            return None
        raw_use_kb = payload.get("use_kb", True)
        if isinstance(raw_use_kb, bool):
            use_kb = raw_use_kb
        else:
            use_kb = str(raw_use_kb or "").strip().lower() not in {
                "false",
                "no",
                "0",
                "否",
                "不检索",
            }
        if intent == "document_overview" or not enabled:
            return {"use_kb": use_kb, "intent": intent, "queries": [query]}

        raw_queries = payload.get("queries") or payload.get("sub_queries") or []
        if not isinstance(raw_queries, list):
            return None
        queries: list[str] = []
        seen = set()
        for item in raw_queries:
            cleaned = str(item or "").strip().strip("\"'")
            cleaned = re.sub(r"^[\-\*\d\.\)、]+\s*", "", cleaned).strip()
            if not cleaned:
                continue
            normalized = cleaned.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            queries.append(cleaned[:DEFAULT_QUERY_CANDIDATE_MAX_LENGTH])
            if len(queries) >= self.MAX_SUB_QUERIES:
                break
        return {"use_kb": use_kb, "intent": intent, "queries": queries or [query]}
