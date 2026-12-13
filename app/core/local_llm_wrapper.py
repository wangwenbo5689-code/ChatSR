"""
本地 HuggingFace 模型 Runnable 封装

将 TextIteratorStreamer + Thread 的原生流式逻辑封装为 LangChain Runnable，
保留原生流式性能，不走 LangChain 内置的 pipeline 流式。
"""

from collections.abc import Iterator
from threading import Thread
from typing import Any

import torch
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict
from transformers import TextIteratorStreamer

from app.core.rag_defaults import (
    DEFAULT_CONTEXT_LEN,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
)


class LocalHFChatModel(BaseChatModel):
    """本地 HuggingFace 模型封装，保留原生 TextIteratorStreamer 流式。

    通过 Runnable 接口暴露 .invoke() / .stream()，但流式实现
    仍使用 transformers 的 TextIteratorStreamer + Thread，不走 LangChain pipeline。
    """

    model: Any = None
    tokenizer: Any = None
    device: Any = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    repetition_penalty: float = 1.0
    context_len: int = DEFAULT_CONTEXT_LEN

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "local_hf_model"

    def _convert_messages_to_ids(self, messages: list[BaseMessage]):
        """将 LangChain 消息列表转为模型 input_ids"""
        conv_messages = []
        for msg in messages:
            role = msg.type  # "human", "ai", "system"
            if role == "human":
                conv_messages.append({"role": "user", "content": msg.content})
            elif role == "ai":
                conv_messages.append({"role": "assistant", "content": msg.content})
            elif role == "system":
                conv_messages.append({"role": "system", "content": msg.content})
        input_ids = self.tokenizer.apply_chat_template(
            conversation=conv_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        return input_ids.to(self.model.device)

    @staticmethod
    def _resolve_generation_window(context_len: int, max_new_tokens: int) -> tuple:
        safe_ctx = max(16, int(context_len or 16))
        safe_tokens = max(1, int(max_new_tokens or 1))
        max_tokens = max(safe_ctx - 8, 1)
        if safe_tokens > max_tokens:
            safe_tokens = max_tokens
        return safe_tokens, max(safe_ctx - safe_tokens - 8, 1)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> ChatResult:
        """非流式生成"""
        text = "".join(self._stream(messages, stop=stop, run_manager=run_manager, **kwargs))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    @torch.inference_mode()
    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> Iterator[ChatGeneration]:
        """原生 TextIteratorStreamer 流式生成"""
        max_new_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)
        temperature = kwargs.get("temperature", self.temperature)
        repetition_penalty = kwargs.get("repetition_penalty", self.repetition_penalty)
        context_len = kwargs.get("context_len", self.context_len)

        streamer = TextIteratorStreamer(
            self.tokenizer, timeout=60.0, skip_prompt=True, skip_special_tokens=True
        )
        input_ids = self._convert_messages_to_ids(messages)
        max_tokens, max_src_len = self._resolve_generation_window(context_len, max_new_tokens)
        input_ids = input_ids[-max_src_len:]

        thread = Thread(
            target=self.model.generate,
            kwargs=dict(
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                repetition_penalty=repetition_penalty,
                streamer=streamer,
            ),
        )
        thread.start()
        for chunk in streamer:
            if chunk and chunk != "</s>":
                yield ChatGeneration(message=AIMessage(content=chunk))

    def stream(self, messages: list[BaseMessage], **kwargs) -> Iterator[AIMessage]:
        """便捷流式接口，返回 AIMessage 迭代器"""
        for chunk in self._stream(messages, **kwargs):
            yield chunk.message
