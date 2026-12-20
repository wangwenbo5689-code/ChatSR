# ============================================================
# API 运行时配置模块
#
# 功能：
# - 定义 CLI 参数解析
# - 构建不可变的运行时配置对象
# - 集中管理所有可配置参数
# ============================================================
import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config_loader import (
    get_bool,
    get_int,
    get_str,
    load_config,
    load_dotenv,
    plaintext_key_warnings,
)
from app.core.llm_settings_store import merge_llm_settings
from app.core.model_settings_store import merge_model_settings
from app.core.rag_defaults import (
    API_GENERATE_MODEL_TYPES,
    DEFAULT_ALLOWED_EXTS,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL_NAME,
    DEFAULT_API_PROTOCOL,
    DEFAULT_API_TIMEOUT,
    DEFAULT_API_VERSION,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CORS_ORIGINS,
    DEFAULT_EMBEDDING_API_BASE_URL,
    DEFAULT_EMBEDDING_API_TIMEOUT,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_GENERATE_MODEL_NAME,
    DEFAULT_GENERATE_MODEL_TYPE,
    DEFAULT_HISTORY_KEEP_TURNS,
    DEFAULT_HISTORY_SUMMARY_TURNS,
    DEFAULT_MAX_FILE_SIZE_MB,
    DEFAULT_MAX_FILES_PER_UPLOAD,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_RERANK_API_BASE_URL,
    DEFAULT_RERANK_API_MODEL,
    DEFAULT_RERANK_API_TIMEOUT,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MODEL_NAME,
    DEFAULT_RERANK_PROVIDER,
    EMBEDDING_API_KEY_ENV_NAMES,
    EMBEDDING_MODEL_NAME,
    RERANK_API_KEY_ENV_NAMES,
    default_generation_limits,
    default_retrieval_strategy,
)

# 设置 HuggingFace 镜像站点，加速模型下载
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


# ============================================================
# ApiRuntimeConfig - 运行时配置数据类
#
# 使用 @dataclass(frozen=True) 使其不可变
# 所有字段在创建后无法修改，保证配置一致性
# ============================================================
@dataclass(frozen=True)
class ApiRuntimeConfig:
    """API 运行时配置（不可变数据类）"""

    # -------- 路径配置 --------
    project_root: Path  # 项目根目录
    data_dir: Path  # 数据目录 (data/)
    local_corpus_dir: Path  # 本地语料目录 (data/local_corpus/)
    session_store_path: str  # 会话存储文件路径

    # -------- 文件上传配置 --------
    allowed_exts: tuple[str, ...]  # 允许上传的文件扩展名
    max_files_per_upload: int  # 单次上传最大文件数
    max_file_size_mb: int  # 单个文件最大大小 (MB)

    # -------- CORS 配置 --------
    cors_origins: tuple[str, ...]  # 允许的跨域来源

    # -------- 生成与检索配置 --------
    generation_limits: dict[str, Any]  # 生成参数限制
    retrieval_strategy: dict[str, Any]  # 检索策略配置

    # -------- 模型初始化参数 --------
    model_init_kwargs: dict[str, object]  # 传递给模型的参数

    # -------- HTTP 服务监听（放在末尾，带默认值） --------
    server_host: str = "127.0.0.1"
    server_port: int = 8000

    # -------- 多用户认证（默认为关闭，保持单机/测试兼容） --------
    auth_enabled: bool = False
    auth_invite_code: str = "LAB-CHATSR"


# ============================================================
# parse_runtime_args - CLI 参数解析
#
# 使用 argparse 解析命令行参数
# 支持通过 --前缀传递参数给应用程序
#
# 返回: (namespace, unknown_args) 元组
# ============================================================
def parse_runtime_args():
    """解析 CLI 参数。

    默认值优先级：命令行参数 > 环境变量 > config.ini > 内置默认值。
    （命令行显式传入时由 argparse 覆盖；否则用下面计算出的 default。）
    """
    # 获取项目根目录 (向上两级)
    project_root = Path(__file__).resolve().parents[2]

    # 先加载 .env 文件（零依赖纯 Python 解析，只补全不覆盖已存在的环境变量）
    load_dotenv()

    # 加载 config.ini（不存在则返回空字典，自动回退到内置默认值）
    # 页面保存的 LLM / Embedding / Rerank 设置作为本地覆盖，优先级高于 config.ini、低于环境变量。
    cfg = merge_model_settings(merge_llm_settings(load_config()))

    # 扫描 config.ini 是否有未被环境变量覆盖的明文 API Key，后续在 build_runtime_config 输出告警
    cfg["_plaintext_key_warnings"] = plaintext_key_warnings(cfg)

    def _env(*names: str) -> str | None:
        """返回第一个非空环境变量的值。"""
        for name in names:
            value = os.getenv(name)
            if value:
                return value
        return None

    parser = argparse.ArgumentParser(description="ChatSR - 基于 FastAPI 的本地 RAG 问答服务")

    # -------- HTTP 服务监听 --------
    parser.add_argument(
        "--host",
        type=str,
        default=_env("CHATSR_HOST") or get_str(cfg, "host", "127.0.0.1"),
        help="服务监听地址 (默认: 127.0.0.1；需要局域网访问时显式改为 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(_env("CHATSR_PORT") or get_int(cfg, "port", 8000)),
        help="服务监听端口 (默认: 8000)",
    )
    auth_env = _env("CHATSR_AUTH_ENABLED")
    auth_default = (
        auth_env.strip().lower() in {"1", "true", "yes", "on"}
        if auth_env is not None
        else get_bool(cfg, "enabled", False)
    )
    parser.add_argument(
        "--auth-enabled",
        action=argparse.BooleanOptionalAction,
        default=auth_default,
        help="是否启用课题组多用户登录认证",
    )
    parser.add_argument(
        "--auth-invite-code",
        type=str,
        default=_env("CHATSR_INVITE_CODE") or get_str(cfg, "invite_code", "LAB-CHATSR"),
        help="学生自助注册邀请码",
    )

    # -------- 模型配置 --------
    parser.add_argument(
        "--gen_model_type",
        type=str,
        default=_env("CHATSR_GEN_MODEL_TYPE")
        or get_str(cfg, "gen_model_type", DEFAULT_GENERATE_MODEL_TYPE),
        help=f"生成模型类型 (默认: {DEFAULT_GENERATE_MODEL_TYPE})",
    )
    parser.add_argument(
        "--gen_model_name",
        type=str,
        default=_env("CHATSR_GEN_MODEL_NAME")
        or get_str(cfg, "gen_model_name", DEFAULT_GENERATE_MODEL_NAME),
        help=f"生成模型名称 (默认: {DEFAULT_GENERATE_MODEL_NAME})",
    )
    parser.add_argument(
        "--lora_model",
        type=str,
        default=_env("CHATSR_LORA_MODEL") or get_str(cfg, "lora_model", None),
        help="LoRA 模型路径 (可选)",
    )
    def _resolve_model_or_path(raw: str | None, default: str) -> str:
        """若值像本地路径（相对项目根目录存在或以 models/、./、../ 开头）则解析为绝对路径，否则原样保留（如 BAAI/bge-m3）。"""
        value = str(raw or "").strip()
        if not value:
            return default
        candidate = Path(value)
        if candidate.is_absolute():
            return str(candidate)
        project_candidate = project_root / candidate
        if project_candidate.exists() or value.startswith(("models/", "models\\", "./", ".\\", "../")):
            return str(project_candidate)
        return value

    # -------- Embedding 配置（可插拔：local FP16 / api） --------
    embedding_provider_default = (
        _env("CHATSR_EMBEDDING_PROVIDER")
        or get_str(cfg, "embedding_provider", DEFAULT_EMBEDDING_PROVIDER)
        or DEFAULT_EMBEDDING_PROVIDER
    )
    parser.add_argument(
        "--embedding_provider",
        type=str,
        default=embedding_provider_default,
        help=f"Embedding 后端类型: local 或 api (默认: {DEFAULT_EMBEDDING_PROVIDER})",
    )
    parser.add_argument(
        "--embedding_model_name",
        type=str,
        default=_resolve_model_or_path(
            _env("CHATSR_EMBEDDING_MODEL") or get_str(cfg, "embedding_model_name", None),
            EMBEDDING_MODEL_NAME,
        ),
        help=f"Embedding 模型名或本地目录 (默认: {EMBEDDING_MODEL_NAME})",
    )
    parser.add_argument(
        "--embedding_api_base_url",
        type=str,
        default=_env("CHATSR_EMBEDDING_API_BASE_URL")
        or get_str(cfg, "embedding_api_base_url", DEFAULT_EMBEDDING_API_BASE_URL),
        help=f"Embedding API Base URL (默认: {DEFAULT_EMBEDDING_API_BASE_URL})",
    )
    parser.add_argument(
        "--embedding_api_key",
        type=str,
        default=_env(*EMBEDDING_API_KEY_ENV_NAMES) or get_str(cfg, "embedding_api_key", None),
        help="Embedding API Key（建议通过环境变量提供）",
    )
    parser.add_argument(
        "--embedding_api_timeout",
        type=int,
        default=int(
            _env("CHATSR_EMBEDDING_API_TIMEOUT")
            or get_int(cfg, "embedding_api_timeout", DEFAULT_EMBEDDING_API_TIMEOUT)
        ),
        help=f"Embedding API 超时秒数 (默认: {DEFAULT_EMBEDDING_API_TIMEOUT})",
    )
    parser.add_argument(
        "--embedding_batch_size",
        type=int,
        default=int(
            _env("CHATSR_EMBEDDING_BATCH_SIZE")
            or get_int(cfg, "embedding_batch_size", DEFAULT_EMBEDDING_BATCH_SIZE)
        ),
        help=f"Embedding 编码批大小 (默认: {DEFAULT_EMBEDDING_BATCH_SIZE})",
    )
    parser.add_argument(
        "--embedding_local_fallback_path",
        type=str,
        default=_resolve_model_or_path(
            _env("CHATSR_EMBEDDING_LOCAL_FALLBACK")
            or get_str(cfg, "embedding_local_fallback_path", None),
            str(project_root / "models" / "bge-m3"),
        ),
        help="API Embedding 不可用时的同模型本地 FP16 回退目录（默认: models/bge-m3）",
    )
    parser.add_argument(
        "--embedding_use_fp16",
        dest="embedding_use_fp16",
        action="store_true",
        help="CUDA 上以 FP16 半精度加载本地 Embedding 模型（节省约一半显存）",
    )
    parser.add_argument(
        "--no_embedding_use_fp16",
        dest="embedding_use_fp16",
        action="store_false",
        help="禁用本地 Embedding FP16，回退 FP32",
    )
    parser.set_defaults(embedding_use_fp16=get_bool(cfg, "embedding_use_fp16", True))

    # -------- Rerank 配置（可插拔：local FP16 / api / none） --------
    parser.add_argument(
        "--rerank_provider",
        type=str,
        default=_env("CHATSR_RERANK_PROVIDER")
        or get_str(cfg, "rerank_provider", DEFAULT_RERANK_PROVIDER),
        help=f"重排后端类型: local / api / none (默认: {DEFAULT_RERANK_PROVIDER})",
    )
    parser.add_argument(
        "--rerank_model_name",
        type=str,
        default=_resolve_model_or_path(
            _env("CHATSR_RERANK_MODEL") or get_str(cfg, "rerank_model_name", None),
            DEFAULT_RERANK_MODEL_NAME,
        ),
        help=f"本地重排模型名称或路径 (默认: {DEFAULT_RERANK_MODEL_NAME})",
    )
    parser.add_argument(
        "--rerank_api_base_url",
        type=str,
        default=_env("CHATSR_RERANK_API_BASE_URL")
        or get_str(cfg, "rerank_api_base_url", DEFAULT_RERANK_API_BASE_URL),
        help=f"Rerank API Base URL (默认: {DEFAULT_RERANK_API_BASE_URL})",
    )
    parser.add_argument(
        "--rerank_api_key",
        type=str,
        default=_env(*RERANK_API_KEY_ENV_NAMES) or get_str(cfg, "rerank_api_key", None),
        help="Rerank API Key（留空时自动复用 Embedding/SiliconFlow/Bailian/Jina 环境变量）",
    )
    parser.add_argument(
        "--rerank_api_model",
        type=str,
        default=_env("CHATSR_RERANK_API_MODEL")
        or get_str(cfg, "rerank_api_model", DEFAULT_RERANK_API_MODEL),
        help=f"Rerank API 模型名 (默认: {DEFAULT_RERANK_API_MODEL})",
    )
    parser.add_argument(
        "--rerank_api_timeout",
        type=int,
        default=int(
            _env("CHATSR_RERANK_API_TIMEOUT")
            or get_int(cfg, "rerank_api_timeout", DEFAULT_RERANK_API_TIMEOUT)
        ),
        help=f"Rerank API 超时秒数 (默认: {DEFAULT_RERANK_API_TIMEOUT})",
    )
    parser.add_argument(
        "--rerank_batch_size",
        type=int,
        default=int(
            _env("CHATSR_RERANK_BATCH_SIZE")
            or get_int(cfg, "rerank_batch_size", DEFAULT_RERANK_BATCH_SIZE)
        ),
        help=f"本地重排批大小 (默认: {DEFAULT_RERANK_BATCH_SIZE})",
    )
    parser.add_argument(
        "--rerank_use_fp16",
        dest="rerank_use_fp16",
        action="store_true",
        help="CUDA 上以 FP16 半精度加载本地重排模型",
    )
    parser.add_argument(
        "--no_rerank_use_fp16",
        dest="rerank_use_fp16",
        action="store_false",
        help="禁用本地重排 FP16",
    )
    parser.set_defaults(rerank_use_fp16=get_bool(cfg, "rerank_use_fp16", True))
    parser.add_argument(
        "--rerank_fallback_local",
        dest="rerank_fallback_local",
        action="store_true",
        help="API 重排不可用时自动回退到本地重排模型",
    )
    parser.add_argument(
        "--no_rerank_fallback_local",
        dest="rerank_fallback_local",
        action="store_false",
        help="禁用 API 重排的本地回退",
    )
    parser.set_defaults(rerank_fallback_local=get_bool(cfg, "rerank_fallback_local", True))
    parser.add_argument(
        "--device",
        type=str,
        default=_env("CHATSR_DEVICE") or get_str(cfg, "device", None),
        help="运行设备，如 'cuda' 或 'cpu' (默认: 自动选择)",
    )

    # -------- 语料配置 --------
    parser.add_argument(
        "--corpus_files",
        type=str,
        default=_env("CHATSR_CORPUS_FILES") or get_str(cfg, "corpus_files", ""),
        help="预加载的语料文件路径，多个用逗号分隔 (默认: 空)",
    )
    parser.add_argument(
        "--int4",
        action="store_true",
        help="启用 INT4 量化 (减小模型体积，降低显存)",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="启用 INT8 量化 (平衡模型体积和性能)",
    )

    # -------- 分块配置 --------
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=int(_env("CHATSR_CHUNK_SIZE") or get_int(cfg, "chunk_size", DEFAULT_CHUNK_SIZE)),
        help=f"文档分块大小，按 token 计 (默认: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=int(
            _env("CHATSR_CHUNK_OVERLAP") or get_int(cfg, "chunk_overlap", DEFAULT_CHUNK_OVERLAP)
        ),
        help=f"相邻分块之间的重叠 token 数 (默认: {DEFAULT_CHUNK_OVERLAP})",
    )

    # -------- 历史记录配置 --------
    parser.add_argument(
        "--history_max_turns",
        type=int,
        default=int(
            _env("CHATSR_HISTORY_MAX_TURNS")
            or get_int(cfg, "history_max_turns", DEFAULT_HISTORY_SUMMARY_TURNS)
        ),
        help=f"生成历史摘要时使用的最近历史轮次 (默认: {DEFAULT_HISTORY_SUMMARY_TURNS})",
    )
    parser.add_argument(
        "--history_keep_last_turns",
        type=int,
        default=int(
            _env("CHATSR_HISTORY_KEEP_TURNS")
            or get_int(cfg, "history_keep_last_turns", DEFAULT_HISTORY_KEEP_TURNS)
        ),
        help=f"压缩后保留的最后几轮对话 (默认: {DEFAULT_HISTORY_KEEP_TURNS})",
    )

    # -------- Ollama 配置 --------
    parser.add_argument(
        "--ollama_host",
        type=str,
        default=_env("OLLAMA_HOST") or get_str(cfg, "ollama_host", DEFAULT_OLLAMA_HOST),
        help=f"Ollama 服务地址 (默认: {DEFAULT_OLLAMA_HOST})",
    )

    # -------- Hosted LLM API config --------
    parser.add_argument(
        "--api_base_url",
        type=str,
        default=_env("CHATSR_LLM_API_BASE_URL", "DEEPSEEK_BASE_URL")
        or get_str(cfg, "api_base_url", DEFAULT_API_BASE_URL),
        help=f"LLM API base URL (default: {DEFAULT_API_BASE_URL})",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=_env("CHATSR_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")
        or get_str(cfg, "api_key", None),
        help="LLM API key. Prefer environment variables instead of passing secrets on the command line.",
    )
    parser.add_argument(
        "--api_protocol",
        type=str,
        default=_env("CHATSR_LLM_API_PROTOCOL")
        or get_str(cfg, "api_protocol", DEFAULT_API_PROTOCOL),
        choices=("anthropic", "openai"),
        help=f"LLM API protocol (default: {DEFAULT_API_PROTOCOL})",
    )
    parser.add_argument(
        "--api_timeout",
        type=int,
        default=int(
            _env("CHATSR_LLM_API_TIMEOUT") or get_int(cfg, "api_timeout", DEFAULT_API_TIMEOUT)
        ),
        help=f"LLM API request timeout seconds (default: {DEFAULT_API_TIMEOUT})",
    )
    parser.add_argument(
        "--api_version",
        type=str,
        default=_env("CHATSR_LLM_API_VERSION") or get_str(cfg, "api_version", DEFAULT_API_VERSION),
        help=f"Anthropic-compatible API version header (default: {DEFAULT_API_VERSION})",
    )

    # -------- Docling PDF config --------
    parser.add_argument(
        "--docling_use_ocr",
        dest="docling_use_ocr",
        action="store_true",
        help="启用 Docling OCR 识别",
    )
    parser.add_argument(
        "--no_docling_use_ocr",
        dest="docling_use_ocr",
        action="store_false",
        help="禁用 Docling OCR 识别",
    )
    parser.set_defaults(docling_use_ocr=get_bool(cfg, "docling_use_ocr", True))

    parser.add_argument(
        "--docling_table_structure",
        dest="docling_table_structure",
        action="store_true",
        help="启用 Docling 表格结构提取 (TableFormer)",
    )
    parser.add_argument(
        "--no_docling_table_structure",
        dest="docling_table_structure",
        action="store_false",
        help="禁用 Docling 表格结构提取",
    )
    parser.set_defaults(docling_table_structure=get_bool(cfg, "docling_table_structure", True))

    parser.add_argument(
        "--docling_formula_enrichment",
        dest="docling_formula_enrichment",
        action="store_true",
        help="启用 Docling 公式 LaTeX 解码（需先预下载 code_formula 模型）",
    )
    parser.add_argument(
        "--no_docling_formula_enrichment",
        dest="docling_formula_enrichment",
        action="store_false",
        help="禁用 Docling 公式解码",
    )
    parser.set_defaults(
        docling_formula_enrichment=get_bool(cfg, "docling_formula_enrichment", False)
    )

    # -------- 查询扩展配置 --------
    parser.add_argument(
        "--query_expansion",
        dest="query_expansion",
        action="store_true",
        help="启用查询扩展 (子查询生成、意图分类)",
    )
    parser.add_argument(
        "--no_query_expansion",
        dest="query_expansion",
        action="store_false",
        help="禁用查询扩展",
    )
    parser.set_defaults(query_expansion=get_bool(cfg, "query_expansion", True))

    # -------- Chroma 向量数据库配置 --------
    parser.add_argument(
        "--chroma_persist_directory",
        type=str,
        default=_env("CHATSR_CHROMA_DIR")
        or get_str(
            cfg,
            "chroma_persist_directory",
            str(project_root / "corpus_embs" / "chroma"),
            as_path=True,
        ),
        help="Chroma 向量数据库持久化目录 (默认: corpus_embs/chroma)",
    )

    parsed_args, unknown = parser.parse_known_args()
    # 把明文 Key 告警附加到 namespace，供 build_runtime_config 在启动时输出
    parsed_args._plaintext_key_warnings = cfg.get("_plaintext_key_warnings")
    return parsed_args, unknown


# ============================================================
# build_runtime_config - 构建运行时配置
#
# 将解析后的 CLI 参数组装成 ApiRuntimeConfig 对象
# 定义默认的生成/检索参数
#
# 参数:
#     args: argparse.Namespace 对象，包含解析后的 CLI 参数
#
# 返回:
#     ApiRuntimeConfig: 不可变的运行时配置对象
# ============================================================
def build_runtime_config(args) -> ApiRuntimeConfig:
    """构建运行时配置"""
    from loguru import logger

    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"

    # 输出明文 API Key 告警（从 parse_runtime_args 内部的 config 字典中获取）
    warnings = getattr(args, "_plaintext_key_warnings", None)
    if isinstance(warnings, list):
        for msg in warnings:
            logger.warning(msg)

    # 解析预加载语料文件
    corpus_files = [item.strip() for item in (args.corpus_files or "").split(",") if item.strip()]

    # ============================================================
    # 生成参数限制
    #
    # 用于校验用户请求的生成参数是否在合理范围内
    # ============================================================
    generation_limits: dict[str, Any] = default_generation_limits()

    # ============================================================
    # 检索策略配置
    #
    # 控制分层检索的各个环节参数
    # ============================================================
    retrieval_strategy: dict[str, Any] = default_retrieval_strategy()
    gen_model_type = str(args.gen_model_type or DEFAULT_GENERATE_MODEL_TYPE).strip().lower()
    gen_model_name = args.gen_model_name
    if gen_model_type in API_GENERATE_MODEL_TYPES and gen_model_name == DEFAULT_GENERATE_MODEL_NAME:
        gen_model_name = (
            os.getenv("CHATSR_LLM_MODEL") or os.getenv("DEEPSEEK_MODEL") or DEFAULT_API_MODEL_NAME
        )

    # ============================================================
    # 构建并返回配置对象
    # ============================================================
    return ApiRuntimeConfig(
        # -------- 路径配置 --------
        project_root=project_root,
        data_dir=data_dir,
        local_corpus_dir=data_dir / "local_corpus",
        session_store_path=str(data_dir / "sessions" / "sessions.db"),
        # -------- HTTP 服务监听 --------
        server_host=getattr(args, "host", "127.0.0.1"),
        server_port=int(getattr(args, "port", 8000)),
        # -------- 多用户认证 --------
        auth_enabled=bool(getattr(args, "auth_enabled", False)),
        auth_invite_code=str(getattr(args, "auth_invite_code", "LAB-CHATSR") or "LAB-CHATSR"),
        # -------- 文件上传配置 --------
        allowed_exts=DEFAULT_ALLOWED_EXTS,
        max_files_per_upload=DEFAULT_MAX_FILES_PER_UPLOAD,
        max_file_size_mb=DEFAULT_MAX_FILE_SIZE_MB,
        # -------- CORS 配置 --------
        cors_origins=DEFAULT_CORS_ORIGINS,
        # -------- 生成与检索配置 --------
        generation_limits=generation_limits,
        retrieval_strategy=retrieval_strategy,
        # -------- 模型初始化参数 --------
        model_init_kwargs={
            # 模型类型与名称
            "generate_model_type": gen_model_type,
            "generate_model_name_or_path": gen_model_name,
            "lora_model_name_or_path": args.lora_model,
            # 语料配置
            "corpus_files": corpus_files,
            "save_corpus_emb_dir": str(project_root / "corpus_embs"),
            # 设备配置
            "device": args.device,
            # 量化配置
            "int4": args.int4,
            "int8": args.int8,
            # 分块配置
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
            # Embedding 配置（可插拔：local FP16 / api）
            "embedding_provider": getattr(args, "embedding_provider", DEFAULT_EMBEDDING_PROVIDER),
            "embedding_model_name_or_path": getattr(
                args, "embedding_model_name", EMBEDDING_MODEL_NAME
            ),
            "embedding_api_base_url": getattr(
                args, "embedding_api_base_url", DEFAULT_EMBEDDING_API_BASE_URL
            ),
            "embedding_api_key": getattr(args, "embedding_api_key", None),
            "embedding_api_timeout": int(
                getattr(args, "embedding_api_timeout", DEFAULT_EMBEDDING_API_TIMEOUT)
            ),
            "embedding_batch_size": int(
                getattr(args, "embedding_batch_size", DEFAULT_EMBEDDING_BATCH_SIZE)
            ),
            "embedding_use_fp16": bool(getattr(args, "embedding_use_fp16", True)),
            "embedding_local_fallback_path": getattr(
                args, "embedding_local_fallback_path", str(project_root / "models" / "bge-m3")
            ),
            # 重排模型（可插拔：local FP16 / api / none）
            "rerank_provider": getattr(args, "rerank_provider", DEFAULT_RERANK_PROVIDER),
            "rerank_model_name_or_path": args.rerank_model_name,
            "rerank_api_base_url": getattr(
                args, "rerank_api_base_url", DEFAULT_RERANK_API_BASE_URL
            ),
            "rerank_api_key": getattr(args, "rerank_api_key", None),
            "rerank_api_model": getattr(args, "rerank_api_model", DEFAULT_RERANK_API_MODEL),
            "rerank_api_timeout": int(
                getattr(args, "rerank_api_timeout", DEFAULT_RERANK_API_TIMEOUT)
            ),
            "rerank_batch_size": int(getattr(args, "rerank_batch_size", DEFAULT_RERANK_BATCH_SIZE)),
            "rerank_use_fp16": bool(getattr(args, "rerank_use_fp16", True)),
            "rerank_fallback_local": bool(getattr(args, "rerank_fallback_local", True)),
            # 历史记录
            "enable_history": True,
            "history_summary_turns": args.history_max_turns,
            "history_keep_last_turns": args.history_keep_last_turns,
            # Ollama 配置
            "ollama_host": args.ollama_host,
            "api_base_url": getattr(args, "api_base_url", DEFAULT_API_BASE_URL),
            "api_key": getattr(args, "api_key", None),
            "api_protocol": getattr(args, "api_protocol", DEFAULT_API_PROTOCOL),
            "api_timeout": getattr(args, "api_timeout", DEFAULT_API_TIMEOUT),
            "api_version": getattr(args, "api_version", DEFAULT_API_VERSION),
            # Docling 配置
            "docling_use_ocr": args.docling_use_ocr,
            "docling_table_structure": args.docling_table_structure,
            "docling_formula_enrichment": bool(
                getattr(args, "docling_formula_enrichment", False)
            ),
            # 查询扩展
            "query_expansion": args.query_expansion,
            # Chroma 配置
            "chroma_persist_directory": args.chroma_persist_directory,
            # 传递给服务的配置
            "generation_limits": generation_limits,
            "retrieval_strategy": retrieval_strategy,
        },
    )
