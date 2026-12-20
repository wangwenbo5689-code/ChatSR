"""
RAG 主类（LangChain 重构版）

生成模型统一通过 llm_factory.create_llm() 创建 LangChain BaseChatModel，
LCEL 链通过 Chains 类集中管理，检索/历史/服务层均委托给对应 service。
"""

import os
from typing import Any

from loguru import logger

from app.core.docling_extractor import create_docling_extractor, has_local_formula_model
from app.core.hierarchical_retriever import HierarchicalChromaRetriever
from app.core.rag_common import (
    _merge_generation_limits,
    _merge_retrieval_strategy,
)
from app.core.rag_config import RagConfig
from app.core.rag_defaults import (
    API_KEY_ENV_NAMES,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    DEFAULT_API_PROTOCOL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_API_VERSION,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CONTEXT_LEN,
    DEFAULT_GENERATE_MODEL_NAME,
    DEFAULT_GENERATE_MODEL_TYPE,
    DEFAULT_HISTORY_KEEP_TURNS,
    DEFAULT_HISTORY_SUMMARY_TURNS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_RERANK_MODEL_NAME,
    DEFAULT_TEMPERATURE,
    EMBEDDING_MODEL_NAME,
)
from app.core.rag_generation_model import init_generation_model, resolve_default_device
from app.core.rag_history_manager import RagHistoryManager
from app.core.rag_prompts import PROMPT_TEMPLATE
from app.core.rag_query_expander import RagQueryExpander
from app.services.rag_document_service import RagDocumentService
from app.services.rag_generation_service import RagGenerationService
from app.services.rag_index_service import RagIndexService
from app.services.rag_ingestion_service import RagIngestionService
from app.services.rag_persistence_service import RagPersistenceService
from app.services.rag_retrieval_service import RagRetrievalService


class Rag:
    @classmethod
    def from_config(cls, config: RagConfig) -> "Rag":
        """从结构化 RagConfig 创建 Rag 实例（推荐入口，保留 Rag(**kwargs) 兼容）。

        RagConfig 可通过 ``RagConfig.from_kwargs(flat_dict)`` 从旧格式反向构建。
        """
        return cls(**config.to_init_kwargs())

    def __init__(
        self,
        generate_model_type: str = DEFAULT_GENERATE_MODEL_TYPE,
        generate_model_name_or_path: str = DEFAULT_GENERATE_MODEL_NAME,
        lora_model_name_or_path: str | None = None,
        corpus_files: str | list[str] | None = None,
        save_corpus_emb_dir: str = "./corpus_embs/",
        device: str | None = None,
        int8: bool = False,
        int4: bool = False,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        rerank_model_name_or_path: str | None = None,
        enable_history: bool = True,
        ollama_host: str | None = DEFAULT_OLLAMA_HOST,
        history_summary: str = "",
        history_summary_turns: int = DEFAULT_HISTORY_SUMMARY_TURNS,
        history_keep_last_turns: int = DEFAULT_HISTORY_KEEP_TURNS,
        docling_use_ocr: bool = True,
        docling_table_structure: bool = True,
        docling_formula_enrichment: bool | None = None,
        query_expansion: bool = True,
        chroma_persist_directory: str = "./corpus_embs/chroma",
        generation_limits: dict[str, Any] | None = None,
        retrieval_strategy: dict[str, Any] | None = None,
        api_base_url: str | None = None,
        api_key: str | None = None,
        api_protocol: str | None = None,
        api_timeout: int = DEFAULT_API_TIMEOUT,
        api_version: str | None = None,
        embedding_provider: str = "local",
        embedding_model_name_or_path: str | None = None,
        embedding_api_base_url: str | None = None,
        embedding_api_key: str | None = None,
        embedding_api_timeout: int = 60,
        embedding_batch_size: int = 16,
        embedding_use_fp16: bool = True,
        embedding_local_fallback_path: str | None = None,
        rerank_provider: str = "local",
        rerank_api_base_url: str | None = None,
        rerank_api_key: str | None = None,
        rerank_api_model: str | None = None,
        rerank_api_timeout: int = 30,
        rerank_batch_size: int = 8,
        rerank_use_fp16: bool = True,
        rerank_fallback_local: bool = True,
        config: RagConfig | None = None,
    ):
        """初始化 RAG 模型

        Args:
            generate_model_type: 生成模型类型，默认为 "ollama"
            generate_model_name_or_path: 生成模型名称或路径，默认值来自 rag_defaults.py
            lora_model_name_or_path: LoRA 模型名称或路径
            corpus_files: 语料文件
            save_corpus_emb_dir: 保存语料嵌入的目录，默认为 ./corpus_embs/
            device: 设备，默认为 None，自动选择 GPU 或 CPU
            int8: 是否使用 int8 量化，默认为 False
            int4: 是否使用 int4 量化，默认为 False
            chunk_size: 分块大小，默认值来自 rag_defaults.py
            chunk_overlap: 分块重叠，默认值来自 rag_defaults.py
            rerank_model_name_or_path: 重排模型名称或路径，默认为本地 models/bge-reranker-base
            enable_history: 是否启用历史记录，默认为 True
            ollama_host: Ollama 主机地址，默认值来自 rag_defaults.py
            history_summary: 当前会话的压缩记忆
            docling_use_ocr: 是否在 Docling 提取器中启用 OCR
            docling_table_structure: 是否启用 Docling 表格结构提取（TableFormer）
            query_expansion: 是否启用查询扩展
            chroma_persist_directory: Chroma 持久化目录
        """

        if config is not None:
            cfg = config.to_init_kwargs()
            generate_model_type = cfg["generate_model_type"]
            generate_model_name_or_path = cfg["generate_model_name_or_path"]
            lora_model_name_or_path = cfg["lora_model_name_or_path"]
            corpus_files = cfg["corpus_files"]
            save_corpus_emb_dir = cfg["save_corpus_emb_dir"]
            device = cfg["device"]
            int8 = cfg["int8"]
            int4 = cfg["int4"]
            chunk_size = cfg["chunk_size"]
            chunk_overlap = cfg["chunk_overlap"]
            rerank_model_name_or_path = cfg["rerank_model_name_or_path"]
            enable_history = cfg["enable_history"]
            ollama_host = cfg["ollama_host"]
            history_summary = cfg["history_summary"]
            history_summary_turns = cfg["history_summary_turns"]
            history_keep_last_turns = cfg["history_keep_last_turns"]
            docling_use_ocr = cfg["docling_use_ocr"]
            docling_table_structure = cfg["docling_table_structure"]
            docling_formula_enrichment = cfg["docling_formula_enrichment"]
            query_expansion = cfg["query_expansion"]
            chroma_persist_directory = cfg["chroma_persist_directory"]
            generation_limits = cfg["generation_limits"]
            retrieval_strategy = cfg["retrieval_strategy"]
            api_base_url = cfg["api_base_url"]
            api_key = cfg["api_key"]
            api_protocol = cfg["api_protocol"]
            api_timeout = cfg["api_timeout"]
            api_version = cfg["api_version"]
            embedding_provider = cfg["embedding_provider"]
            embedding_model_name_or_path = cfg["embedding_model_name_or_path"]
            embedding_api_base_url = cfg["embedding_api_base_url"]
            embedding_api_key = cfg["embedding_api_key"]
            embedding_api_timeout = cfg["embedding_api_timeout"]
            embedding_batch_size = cfg["embedding_batch_size"]
            embedding_use_fp16 = cfg["embedding_use_fp16"]
            embedding_local_fallback_path = cfg["embedding_local_fallback_path"]
            rerank_provider = cfg["rerank_provider"]
            rerank_api_base_url = cfg["rerank_api_base_url"]
            rerank_api_key = cfg["rerank_api_key"]
            rerank_api_model = cfg["rerank_api_model"]
            rerank_api_timeout = cfg["rerank_api_timeout"]
            rerank_batch_size = cfg["rerank_batch_size"]
            rerank_use_fp16 = cfg["rerank_use_fp16"]
            rerank_fallback_local = cfg["rerank_fallback_local"]

        self.device: Any = device or resolve_default_device()
        self.chunk_metadata: dict[str, dict[str, Any]] = {}
        self.logger = logger
        self.prompt_template = PROMPT_TEMPLATE
        self.save_corpus_emb_dir = save_corpus_emb_dir
        self.rerank_model_name_or_path = rerank_model_name_or_path or DEFAULT_RERANK_MODEL_NAME
        self.embedding_model_name_or_path = embedding_model_name_or_path or EMBEDDING_MODEL_NAME
        self.embedding_config: dict[str, Any] = {
            "provider": embedding_provider,
            "api_base_url": embedding_api_base_url,
            "api_key": embedding_api_key,
            "api_timeout": embedding_api_timeout,
            "batch_size": embedding_batch_size,
            "use_fp16": embedding_use_fp16,
            "fallback_local_path": embedding_local_fallback_path,
        }
        self.rerank_config: dict[str, Any] = {
            "provider": rerank_provider,
            "api_base_url": rerank_api_base_url,
            "api_key": rerank_api_key,
            "api_model": rerank_api_model,
            "api_timeout": rerank_api_timeout,
            "batch_size": rerank_batch_size,
            "use_fp16": rerank_use_fp16,
            "fallback_local": rerank_fallback_local,
        }
        self.chroma_persist_directory = chroma_persist_directory
        self.use_docling = True
        self.docling_academic_chunker: Any = None
        self._docling_use_ocr = docling_use_ocr
        self._docling_table_structure = docling_table_structure
        if docling_formula_enrichment is None:
            env_flag = os.environ.get("CHATSR_DOCLING_FORMULA_ENRICHMENT", "").strip().lower()
            if env_flag in {"1", "true", "yes", "on"}:
                resolved_formula = True
            elif env_flag in {"0", "false", "no", "off"}:
                resolved_formula = False
            else:
                resolved_formula = has_local_formula_model()
        else:
            resolved_formula = bool(docling_formula_enrichment)
        self._docling_formula_enrichment = resolved_formula
        self._docling_extractor: Any = None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._init_retriever(rerank_model_name_or_path)
        self._init_generator(
            generate_model_type,
            generate_model_name_or_path,
            lora_model_name_or_path,
            ollama_host,
            int8,
            int4,
            api_base_url,
            api_key,
            api_protocol,
            api_timeout,
            api_version,
        )
        self._init_config(
            enable_history,
            history_summary,
            history_summary_turns,
            history_keep_last_turns,
            query_expansion,
            generation_limits,
            retrieval_strategy,
        )
        self._init_services()

        self._index_service.sync_runtime_indexes()
        self.corpus_files = corpus_files
        if corpus_files:
            self.add_corpus(corpus_files)

    @property
    def docling_extractor(self):
        """首次导入/解析文档时才初始化 Docling，避免纯问答启动白等。"""
        if getattr(self, "_docling_extractor", None) is None:
            self._docling_extractor = self._init_docling(
                getattr(self, "_docling_use_ocr", True),
                getattr(self, "_docling_table_structure", True),
                getattr(self, "_docling_formula_enrichment", False),
            )
        return self._docling_extractor

    @docling_extractor.setter
    def docling_extractor(self, value):
        self._docling_extractor = value

    def _init_docling(
        self,
        docling_use_ocr: bool,
        docling_table_structure: bool,
        docling_formula_enrichment: bool = False,
    ):
        extractor = create_docling_extractor(
            use_ocr=docling_use_ocr,
            ocr_language=None,
            enable_table_structure=docling_table_structure,
            table_structure_mode="accurate",
            enable_formula_enrichment=docling_formula_enrichment,
        )
        if not extractor:
            raise RuntimeError("Docling is required but not available.")
        logger.info("Docling document extractor enabled")
        return extractor

    def _init_retriever(self, rerank_model_name_or_path):
        self.hierarchical_retriever = HierarchicalChromaRetriever(
            persist_directory=self.chroma_persist_directory,
            embedding_model_name_or_path=getattr(
                self, "embedding_model_name_or_path", EMBEDDING_MODEL_NAME
            ),
            device=str(self.device),
            rerank_model_name_or_path=rerank_model_name_or_path or DEFAULT_RERANK_MODEL_NAME,
            embedding_config=getattr(self, "embedding_config", None),
            rerank_config=getattr(self, "rerank_config", None),
        )
        logger.info(f"Using hierarchical Chroma backend: {self.chroma_persist_directory}")

    def _init_generator(
        self,
        gen_model_type,
        gen_model_name_or_path,
        lora_name,
        ollama_host,
        int8,
        int4,
        api_base_url,
        api_key,
        api_protocol,
        api_timeout,
        api_version,
    ):
        """初始化生成器（LangChain 版）。

        使用 llm_factory.create_llm() 统一创建 LangChain BaseChatModel，
        替代原有的三路分支 (ollama / api / local) 手动初始化逻辑。
        本地 HF 模型仍需先加载 model+tokenizer，然后传给工厂函数。
        """
        from app.core.llm_factory import (
            _is_api_model_type as is_api_model_type,
        )
        from app.core.llm_factory import (
            _resolve_api_key as resolve_api_key,
        )
        from app.core.llm_factory import (
            create_llm,
        )

        normalized_type = (gen_model_type or DEFAULT_GENERATE_MODEL_TYPE).strip().lower()
        self.use_ollama = normalized_type == "ollama"
        self.use_api = is_api_model_type(normalized_type)
        self.generate_model_type = normalized_type

        # 保留 legacy 属性供 __str__ 及后向兼容
        self.ollama_host: str | None = None
        self.ollama_model: str | None = None
        self.api_base_url: str | None = None
        self.api_key: str = ""
        self.api_model: str | None = None
        self.api_protocol: str = DEFAULT_API_PROTOCOL
        self.api_timeout: int = DEFAULT_API_TIMEOUT
        self.api_version: str = DEFAULT_API_VERSION
        self.gen_model: Any = None
        self.tokenizer: Any = None
        self.llm = None
        self.chains = None

        # 工厂参数
        factory_ollama_host = None
        factory_api_base_url = None
        factory_api_key = None
        factory_api_protocol = None
        factory_api_timeout = api_timeout or DEFAULT_API_TIMEOUT
        factory_api_version = None

        if self.use_ollama:
            self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)
            self.ollama_model = gen_model_name_or_path
            factory_ollama_host = self.ollama_host
            logger.info(f"Using Ollama model: {self.ollama_model} at {self.ollama_host}")
        elif self.use_api:
            configured_model = str(gen_model_name_or_path or "").strip()
            if not configured_model or configured_model == DEFAULT_GENERATE_MODEL_NAME:
                configured_model = (
                    os.getenv("CHATSR_LLM_MODEL")
                    or os.getenv("DEEPSEEK_MODEL")
                    or DEFAULT_API_MODEL_NAME
                )
            self.api_model = configured_model
            self.api_protocol = (
                (api_protocol or os.getenv("CHATSR_LLM_API_PROTOCOL") or DEFAULT_API_PROTOCOL)
                .strip()
                .lower()
            )
            self.api_base_url = (
                api_base_url
                or os.getenv("CHATSR_LLM_API_BASE_URL")
                or os.getenv("DEEPSEEK_BASE_URL")
                or os.getenv("OPENAI_BASE_URL")
                or DEFAULT_API_BASE_URL
            )
            self.api_key = resolve_api_key(api_key)
            self.api_timeout = int(api_timeout or DEFAULT_API_TIMEOUT)
            self.api_version = (
                api_version or os.getenv("CHATSR_LLM_API_VERSION") or DEFAULT_API_VERSION
            )
            if not self.api_key:
                names = ", ".join(API_KEY_ENV_NAMES)
                raise ValueError(
                    f"API generation selected but no API key was provided. Set one of: {names}"
                )
            logger.info(
                f"Using API model: {self.api_model} via {self.api_protocol} endpoint {self.api_base_url}"
            )
            factory_api_base_url = self.api_base_url
            factory_api_key = self.api_key
            factory_api_protocol = self.api_protocol
            factory_api_timeout = self.api_timeout
            factory_api_version = self.api_version
        else:
            # 本地 HF 模型：先加载 model + tokenizer
            self.gen_model, self.tokenizer = self._init_gen_model(
                normalized_type,
                gen_model_name_or_path,
                peft_name=lora_name,
                int8=int8,
                int4=int4,
            )

        # 统一创建 LangChain BaseChatModel
        self.llm = create_llm(
            gen_model_type=normalized_type,
            gen_model_name_or_path=gen_model_name_or_path,
            ollama_host=factory_ollama_host,
            api_base_url=factory_api_base_url,
            api_key=factory_api_key,
            api_protocol=factory_api_protocol,
            api_timeout=factory_api_timeout,
            api_version=factory_api_version,
            device=self.device,
            gen_model=self.gen_model,
            tokenizer=self.tokenizer,
            max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            temperature=DEFAULT_TEMPERATURE,
            context_len=DEFAULT_CONTEXT_LEN,
        )

    def _init_services(self):
        """初始化所有服务（LangChain 版）。

        先创建 Chains(self.llm) 集中管理 LCEL 链，然后传递给
        RagQueryExpander 和 RagHistoryManager。
        """
        from app.core.chains import Chains

        self.chains = Chains(self.llm)
        self.history_manager = RagHistoryManager(
            self.stream_generate_answer,
            summary_turns=self.history_summary_turns,
            keep_turns=self.history_keep_last_turns,
        )
        self.query_expander = RagQueryExpander(
            self.chains,
            history_summary_turns=self.history_summary_turns,
            history_keep_turns=self.history_keep_last_turns,
        )
        self._index_service = RagIndexService(self)
        self._document_service = RagDocumentService(self)
        self._ingestion_service = RagIngestionService(self)
        self._retrieval_service = RagRetrievalService(self)
        self._generation_service = RagGenerationService(self)
        self._persistence_service = RagPersistenceService(self)

    @property
    def index_service(self) -> RagIndexService:
        return self._index_service

    @property
    def document_service(self) -> RagDocumentService:
        return self._document_service

    @property
    def ingestion_service(self) -> RagIngestionService:
        return self._ingestion_service

    @property
    def retrieval_service(self) -> RagRetrievalService:
        return self._retrieval_service

    @property
    def generation_service(self) -> RagGenerationService:
        return self._generation_service

    @property
    def persistence_service(self) -> RagPersistenceService:
        return self._persistence_service

    def _init_config(
        self,
        enable_history,
        history_summary,
        history_summary_turns,
        history_keep_last_turns,
        query_expansion,
        generation_limits,
        retrieval_strategy,
    ):
        self.history: list[list[str]] = []
        self.enable_history = enable_history
        self.history_summary = history_summary or ""
        resolved_summary_turns = (
            DEFAULT_HISTORY_SUMMARY_TURNS
            if history_summary_turns is None
            else history_summary_turns
        )
        resolved_keep_turns = (
            DEFAULT_HISTORY_KEEP_TURNS
            if history_keep_last_turns is None
            else history_keep_last_turns
        )
        self.history_summary_turns = max(int(resolved_summary_turns), 0)
        self.history_keep_last_turns = max(int(resolved_keep_turns), 0)
        self.query_expansion = query_expansion
        self.generation_limits = _merge_generation_limits(generation_limits)
        self.retrieval_strategy = _merge_retrieval_strategy(retrieval_strategy)

    def __str__(self):
        """字符串表示

        Returns:
            str: 字符串表示
        """
        llm_desc = self.llm.__class__.__name__ if self.llm else "N/A"
        if self.use_ollama:
            return f"Hierarchical retriever: {self.hierarchical_retriever}, Generate model: {llm_desc}(Ollama:{self.ollama_model})"
        if self.use_api:
            return f"Hierarchical retriever: {self.hierarchical_retriever}, Generate model: {llm_desc}(API:{self.api_model})"
        return f"Hierarchical retriever: {self.hierarchical_retriever}, Generate model: {llm_desc}({self.gen_model})"

    def _init_gen_model(
        self,
        gen_model_type: str,
        gen_model_name_or_path: str,
        peft_name: str | None = None,
        int8: bool = False,
        int4: bool = False,
    ):
        """初始化生成模型（本地 HF 模型专用）

        Args:
            gen_model_type: 模型类型
            gen_model_name_or_path: 模型名称或路径
            peft_name: PEFT 模型名称
            int8: 是否使用 int8 量化
            int4: 是否使用 int4 量化

        Returns:
            模型和分词器
        """
        return init_generation_model(
            device=self.device,
            gen_model_type=gen_model_type,
            gen_model_name_or_path=gen_model_name_or_path,
            peft_name=peft_name,
            int8=int8,
            int4=int4,
        )

    def _get_chat_input(self, history=None, history_summary=None):
        """获取聊天输入，返回 LangChain BaseMessage 列表。

        所有模型类型 (Ollama / API / 本地 HF) 统一返回 List[BaseMessage]，
        LangChain ChatModel 内部负责将消息转换为对应后端所需的格式。
        LocalHFChatModel._convert_messages_to_ids 会调用 tokenizer.apply_chat_template。

        Args:
            history: 历史记录 (List[List[str]] 格式)
            history_summary: 历史摘要

        Returns:
            List[BaseMessage]: LangChain 消息列表
        """
        return RagHistoryManager.history_pairs_to_messages(
            history or [],
            history_summary or "",
        )

    def _expand_query(
        self,
        query: str,
        history: list[list[str]] | None = None,
        history_summary: str | None = None,
    ) -> list[str]:
        """扩展查询

        Args:
            query: 查询文本

        Returns:
            List[str]: 扩展后的查询列表
        """
        return self.query_expander.expand(
            query=query,
            enabled=self.query_expansion,
            history=self.history if history is None else history,
            history_summary=self.history_summary if history_summary is None else history_summary,
            use_history=self.enable_history,
        )

    def compress_history_if_needed(self, history, history_summary):
        """如果需要，压缩历史记录

        Args:
            history: 历史记录
            history_summary: 历史摘要

        Returns:
            压缩后的历史记录和摘要
        """
        return self.history_manager.compress_if_needed(
            history=history,
            history_summary=history_summary,
            enable_history=self.enable_history,
        )

    def stream_generate_answer(
        self,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
        repetition_penalty=1.0,
        context_len=DEFAULT_CONTEXT_LEN,
        history=None,
        history_summary=None,
    ):
        """流式生成回答

        使用 LangChain BaseChatModel.stream() 统一流式生成。
        LocalHFChatModel 内部已使用 @torch.inference_mode()。

        Args:
            max_new_tokens: 最大新令牌数
            temperature: 温度
            repetition_penalty: 重复惩罚
            context_len: 上下文长度
            history: 历史记录
            history_summary: 历史摘要

        Yields:
            生成的回答片段
        """
        yield from self._generation_service.stream_generate_answer(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            context_len=context_len,
            history=history,
            history_summary=history_summary,
        )

    def add_corpus(self, files: str | list[str], persist_files: bool = True):
        """添加语料

        Args:
            files: 语料文件
            persist_files: 是否持久化文件
        """
        if not hasattr(self, "_ingestion_service"):
            self._ingestion_service = RagIngestionService(self)
        self._ingestion_service.add_corpus(files, persist_files=persist_files)

    def resolve_embedding_dir(self, corpus_files=None):
        """解析嵌入目录

        Args:
            corpus_files: 语料文件

        Returns:
            嵌入目录路径
        """
        # Only the active Chroma directory is supported; legacy corpus-hash snapshots are ignored.
        return self.chroma_persist_directory

    def predict_stream(
        self,
        query: str,
        max_length: int = DEFAULT_MAX_NEW_TOKENS,
        context_len: int = DEFAULT_CONTEXT_LEN,
        temperature: float = DEFAULT_TEMPERATURE,
        history=None,
        history_summary=None,
        selected_doc_paths=None,
        trace_ctx=None,
        intent=None,
        sub_queries=None,
        scope_doc_hashes=None,
        memory_block="",
        attachment_context=None,
        direct_answer=False,
        skill_prompt=None,
    ):
        """流式预测

        Args:
            query: 查询文本
            max_length: 最大长度
            context_len: 上下文长度
            temperature: 温度
            history: 历史记录
            history_summary: 历史摘要
            selected_doc_paths: 选定的文档路径

        Yields:
            预测结果
        """
        yield from self._generation_service.predict_stream(
            query=query,
            max_length=max_length,
            context_len=context_len,
            temperature=temperature,
            history=history,
            history_summary=history_summary,
            selected_doc_paths=selected_doc_paths,
            trace_ctx=trace_ctx,
            intent=intent,
            sub_queries=sub_queries,
            scope_doc_hashes=scope_doc_hashes,
            memory_block=memory_block,
            attachment_context=attachment_context,
            direct_answer=direct_answer,
            skill_prompt=skill_prompt,
        )

    def save_corpus_emb(self):
        """保存语料嵌入

        Returns:
            保存结果
        """
        if not hasattr(self, "_persistence_service"):
            self._persistence_service = RagPersistenceService(self)
        return self._persistence_service.save_corpus_emb()

    def load_corpus_emb(self, emb_dir: str):
        """加载语料嵌入

        Args:
            emb_dir: 嵌入目录

        Returns:
            加载结果
        """
        if not hasattr(self, "_persistence_service"):
            self._persistence_service = RagPersistenceService(self)
        return self._persistence_service.load_corpus_emb(emb_dir)
