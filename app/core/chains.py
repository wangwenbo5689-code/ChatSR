"""
LCEL 链集中定义

使用 LangChain Expression Language (LCEL) 构建所有 LLM 链，
替代原有的手动编排逻辑。链的构建依赖运行时传入的 llm 实例。
"""


from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.core.rag_defaults import (
    DEFAULT_INTENT_CLASSIFICATION_MAX_NEW_TOKENS,
    DEFAULT_INTENT_CLASSIFICATION_TEMPERATURE,
    DEFAULT_QUERY_EXPANSION_MAX_NEW_TOKENS,
    DEFAULT_QUERY_EXPANSION_TEMPERATURE,
    DEFAULT_QUERY_OPTIMIZATION_MAX_NEW_TOKENS,
    DEFAULT_SUMMARY_MAX_NEW_TOKENS,
    DEFAULT_SUMMARY_TEMPERATURE,
)
from app.core.rag_prompts import (
    INTENT_CLASSIFICATION_PROMPT,
    QUERY_OPTIMIZATION_PROMPT,
    QUERY_REWRITE_PROMPT,
    REFERENCE_ATTRIBUTION_PROMPT,
    SUMMARY_PROMPT,
)


def _bind_llm(
    llm: BaseChatModel,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """绑定 LLM 参数，自动适配不同模型类型的参数名。

    ChatOllama 使用 num_predict，ChatOpenAI/ChatAnthropic 使用 max_tokens，
    LocalHFChatModel 使用 max_new_tokens。
    """
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        llm_class = llm.__class__.__name__
        if llm_class == "ChatOllama":
            kwargs["num_predict"] = max_tokens
        elif llm_class == "LocalHFChatModel":
            kwargs["max_new_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
    return llm.bind(**kwargs) if kwargs else llm


class Chains:
    """LCEL 链集合，在 Rag 初始化时构建。

    每个链都是 RunnableSerializable，支持 .invoke() / .stream() / .astream()。
    """

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.parser = StrOutputParser()

        # 意图分类链: {"query_str": "..."} → str
        self.intent = (
            INTENT_CLASSIFICATION_PROMPT
            | _bind_llm(
                llm,
                temperature=DEFAULT_INTENT_CLASSIFICATION_TEMPERATURE,
                max_tokens=DEFAULT_INTENT_CLASSIFICATION_MAX_NEW_TOKENS,
            )
            | self.parser
        )

        # 查询优化链: {"history_context": "...", "query_str": "..."} → str
        self.query_optimization = (
            QUERY_OPTIMIZATION_PROMPT
            | _bind_llm(
                llm,
                temperature=DEFAULT_SUMMARY_TEMPERATURE,
                max_tokens=DEFAULT_QUERY_OPTIMIZATION_MAX_NEW_TOKENS,
            )
            | self.parser
        )

        # 查询改写链: {"optimized_query": "..."} → str
        self.query_rewrite = (
            QUERY_REWRITE_PROMPT
            | _bind_llm(
                llm,
                temperature=DEFAULT_QUERY_EXPANSION_TEMPERATURE,
                max_tokens=DEFAULT_QUERY_EXPANSION_MAX_NEW_TOKENS,
            )
            | self.parser
        )

        # 摘要链: {"old_summary": "...", "dialogue_str": "..."} → str
        self.summary = (
            SUMMARY_PROMPT
            | _bind_llm(
                llm,
                temperature=DEFAULT_SUMMARY_TEMPERATURE,
                max_tokens=DEFAULT_SUMMARY_MAX_NEW_TOKENS,
            )
            | self.parser
        )

        # 引用归因链: {"response": "...", "references": "..."} → str
        self.reference_attribution = (
            REFERENCE_ATTRIBUTION_PROMPT
            | _bind_llm(llm, temperature=0.0, max_tokens=80)
            | self.parser
        )

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """通用文本生成（替代原 generate_summary 的直接调用方式）。

        Args:
            prompt: 提示文本
            temperature: 温度覆盖
            max_tokens: 最大 token 数覆盖

        Returns:
            生成的文本
        """
        from langchain_core.messages import HumanMessage

        bound_llm = _bind_llm(self.llm, temperature=temperature, max_tokens=max_tokens)
        result = bound_llm.invoke([HumanMessage(content=prompt)])
        return result.content if hasattr(result, "content") else str(result)
