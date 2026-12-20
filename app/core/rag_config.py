"""结构化 RAG 配置对象，收敛 Rag.__init__ 的 45 个平铺参数。"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, field
from typing import Any

from app.core.rag_defaults import (
    DEFAULT_API_TIMEOUT,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_GENERATE_MODEL_NAME,
    DEFAULT_GENERATE_MODEL_TYPE,
    DEFAULT_HISTORY_KEEP_TURNS,
    DEFAULT_HISTORY_SUMMARY_TURNS,
    DEFAULT_OLLAMA_HOST,
)


@dataclass
class LlmConfig:
    generate_model_type: str = DEFAULT_GENERATE_MODEL_TYPE
    generate_model_name_or_path: str = DEFAULT_GENERATE_MODEL_NAME
    lora_model_name_or_path: str | None = None
    ollama_host: str | None = DEFAULT_OLLAMA_HOST
    api_base_url: str | None = None
    api_key: str | None = None
    api_protocol: str | None = None
    api_timeout: int = DEFAULT_API_TIMEOUT
    api_version: str | None = None
    device: str | None = None
    int8: bool = False
    int4: bool = False


@dataclass
class EmbeddingConfig:
    embedding_provider: str = "local"
    embedding_model_name_or_path: str | None = None
    embedding_api_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_api_timeout: int = 60
    embedding_batch_size: int = 16
    embedding_use_fp16: bool = True
    embedding_local_fallback_path: str | None = None


@dataclass
class RerankConfig:
    rerank_provider: str = "local"
    rerank_model_name_or_path: str | None = None
    rerank_api_base_url: str | None = None
    rerank_api_key: str | None = None
    rerank_api_model: str | None = None
    rerank_api_timeout: int = 30
    rerank_batch_size: int = 8
    rerank_use_fp16: bool = True
    rerank_fallback_local: bool = True


@dataclass
class DoclingConfig:
    docling_use_ocr: bool = True
    docling_table_structure: bool = True
    docling_formula_enrichment: bool | None = None


@dataclass
class HistoryConfig:
    enable_history: bool = True
    history_summary: str = ""
    history_summary_turns: int = DEFAULT_HISTORY_SUMMARY_TURNS
    history_keep_last_turns: int = DEFAULT_HISTORY_KEEP_TURNS


@dataclass
class RagConfig:
    """Rag 顶层结构化配置，可无损展开为 Rag.__init__ 关键字参数。"""

    llm: LlmConfig = field(default_factory=LlmConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    docling: DoclingConfig = field(default_factory=DoclingConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    corpus_files: str | list[str] | None = None
    save_corpus_emb_dir: str = "./corpus_embs/"
    chroma_persist_directory: str = "./corpus_embs/chroma"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    query_expansion: bool = True
    generation_limits: dict[str, Any] | None = None
    retrieval_strategy: dict[str, Any] | None = None

    def to_init_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        for sub in (self.llm, self.embedding, self.rerank, self.docling, self.history):
            kwargs.update(asdict(sub))
        kwargs.update(
            {
                "corpus_files": self.corpus_files,
                "save_corpus_emb_dir": self.save_corpus_emb_dir,
                "chroma_persist_directory": self.chroma_persist_directory,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "query_expansion": self.query_expansion,
                "generation_limits": self.generation_limits,
                "retrieval_strategy": self.retrieval_strategy,
            }
        )
        return kwargs

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> RagConfig:
        """从 Rag.__init__ 的平铺关键字参数反向构建结构化 RagConfig。

        字段归属规则：根据 LlmConfig / EmbeddingConfig / RerankConfig /
        DoclingConfig / HistoryConfig 各自的 dataclass 签名分流，
        剩余字段归属顶层 RagConfig。
        """
        kwargs = dict(kwargs or {})

        def _extract(sub_cls: type) -> dict[str, Any]:
            params = inspect.signature(sub_cls).parameters
            extracted: dict[str, Any] = {}
            for name in list(params.keys()):
                if name in kwargs:
                    extracted[name] = kwargs.pop(name)
            return extracted

        llm = LlmConfig(**_extract(LlmConfig))
        embedding = EmbeddingConfig(**_extract(EmbeddingConfig))
        rerank = RerankConfig(**_extract(RerankConfig))
        docling = DoclingConfig(**_extract(DoclingConfig))
        history = HistoryConfig(**_extract(HistoryConfig))

        # 剩余字段直接作为 RagConfig 顶层字段（过滤掉 __init__ 不认识的）
        top_params = inspect.signature(cls).parameters
        top_kwargs = {k: v for k, v in kwargs.items() if k in top_params}

        return cls(
            llm=llm,
            embedding=embedding,
            rerank=rerank,
            docling=docling,
            history=history,
            **top_kwargs,
        )
