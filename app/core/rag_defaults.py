from copy import deepcopy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDING_MODEL_PATH = PROJECT_ROOT / "models" / "all-MiniLM-L12-v2"
EMBEDDING_MODEL_NAME = str(EMBEDDING_MODEL_PATH)
EMBEDDING_MODEL_DIRNAME = EMBEDDING_MODEL_PATH.name
DEFAULT_EMBEDDING_PROVIDER = "local"  # local | api
DEFAULT_EMBEDDING_API_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_EMBEDDING_API_MODEL = "BAAI/bge-m3"
DEFAULT_EMBEDDING_API_TIMEOUT = 60
DEFAULT_EMBEDDING_BATCH_SIZE = 16
DEFAULT_EMBEDDING_MAX_LENGTH = 512
EMBEDDING_API_KEY_ENV_NAMES = (
    "CHATSR_EMBEDDING_API_KEY",
    "SILICONFLOW_API_KEY",
    "DASHSCOPE_API_KEY",
    "JINA_API_KEY",
    "OPENAI_API_KEY",
)

RERANK_MODEL_PATH = PROJECT_ROOT / "models" / "bge-reranker-base"
DEFAULT_RERANK_MODEL_NAME = str(RERANK_MODEL_PATH)
DEFAULT_RERANK_PROVIDER = "local"  # local | api | none
DEFAULT_RERANK_API_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_RERANK_API_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANK_API_TIMEOUT = 30
DEFAULT_RERANK_BATCH_SIZE = 8
RERANK_API_KEY_ENV_NAMES = (
    "CHATSR_RERANK_API_KEY",
    "CHATSR_EMBEDDING_API_KEY",
    "SILICONFLOW_API_KEY",
    "DASHSCOPE_API_KEY",
    "JINA_API_KEY",
    "COHERE_API_KEY",
)
# 默认使用 DeepSeek API（不依赖本地/Ollama 生成模型）
DEFAULT_GENERATE_MODEL_TYPE = "deepseek"
DEFAULT_GENERATE_MODEL_NAME = "qwen2.5:3b"  # 仅 ollama 使用
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
API_GENERATE_MODEL_TYPES = ("api", "openai_api", "openai-compatible", "deepseek")
# DeepSeek 提供 OpenAI 兼容接口，协议使用 openai，模型名为 deepseek-chat / deepseek-reasoner
DEFAULT_API_PROTOCOL = "openai"
DEFAULT_API_BASE_URL = "https://api.deepseek.com"
DEFAULT_API_MODEL_NAME = "deepseek-chat"
DEFAULT_API_TIMEOUT = 120
DEFAULT_API_VERSION = "2023-06-01"
API_KEY_ENV_NAMES = ("CHATSR_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")

DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 48
MIN_CHUNK_SIZE = 64
DEFAULT_TEXT_ENCODER_MAX_LENGTH = 512

DEFAULT_MAX_NEW_TOKENS = 4096
MIN_MAX_NEW_TOKENS = 64
MAX_MAX_NEW_TOKENS = 8192
DEFAULT_CONTEXT_LEN = 32768
MIN_CONTEXT_LEN = 1024
MAX_CONTEXT_LEN = 65536
DEFAULT_TEMPERATURE = 0.3
DEFAULT_FACTUAL_TEMPERATURE = 0.1
DEFAULT_CREATIVE_TEMPERATURE = 0.4
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 1.0

DEFAULT_SUMMARY_MAX_NEW_TOKENS = 600
DEFAULT_SUMMARY_TEMPERATURE = DEFAULT_TEMPERATURE
DEFAULT_QUERY_OPTIMIZATION_MAX_NEW_TOKENS = 120
DEFAULT_QUERY_EXPANSION_MAX_NEW_TOKENS = 200
DEFAULT_QUERY_EXPANSION_TEMPERATURE = 0.2
DEFAULT_INTENT_CLASSIFICATION_MAX_NEW_TOKENS = 20
DEFAULT_INTENT_CLASSIFICATION_TEMPERATURE = 0.0
DEFAULT_QUERY_CANDIDATE_MAX_LENGTH = 120
DEFAULT_INTENT_ERROR_DETAIL_MAX_LENGTH = 200

DEFAULT_HISTORY_SUMMARY_TURNS = 5
DEFAULT_HISTORY_KEEP_TURNS = 2

DEFAULT_ALLOWED_EXTS = (".pdf", ".docx")
DEFAULT_MAX_FILES_PER_UPLOAD = 10
DEFAULT_MAX_FILE_SIZE_MB = 20
DEFAULT_CORS_ORIGINS = ("http://localhost:8000", "http://127.0.0.1:8000")
FILE_READ_CHUNK_SIZE_BYTES = 1024 * 1024

DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE = 24
DEFAULT_PARENT_RERANK_TOP_K = 5
DEFAULT_CROSS_QUERY_RRF_K = 60.0
DEFAULT_CROSS_QUERY_RRF_SCALE = 100.0
DEFAULT_ELEMENT_BASE_RECALL = DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE
DEFAULT_HYBRID_RETRIEVE_TOP_N = 8
DEFAULT_PAPER_RETRIEVER_TOP_K = 10
DEFAULT_ELEMENT_RETRIEVER_TOP_K = 20

DEFAULT_GENERATION_LIMITS: dict[str, Any] = {
    "max_length_default": DEFAULT_MAX_NEW_TOKENS,
    "max_length_min": MIN_MAX_NEW_TOKENS,
    "max_length_max": MAX_MAX_NEW_TOKENS,
    "context_len_default": DEFAULT_CONTEXT_LEN,
    "context_len_min": MIN_CONTEXT_LEN,
    "context_len_max": MAX_CONTEXT_LEN,
    "temperature_default": DEFAULT_TEMPERATURE,
    "temperature_min": MIN_TEMPERATURE,
    "temperature_max": MAX_TEMPERATURE,
}

DEFAULT_RETRIEVAL_STRATEGY: dict[str, Any] = {
    "element_candidate_pool_size": DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE,
    "cross_query_rrf_k": DEFAULT_CROSS_QUERY_RRF_K,
    "cross_query_rrf_scale": DEFAULT_CROSS_QUERY_RRF_SCALE,
    "dynamic_selection": {
        "fact_qa": {"keep_ratio": 0.6, "min_keep": 2, "max_keep": 6},
        "general_overview": {"keep_ratio": 0.7, "min_keep": 4, "max_keep": 12},
        "survey_lineage": {"keep_ratio": 0.75, "min_keep": 4, "max_keep": 14},
        "gap_analysis": {"keep_ratio": 0.7, "min_keep": 3, "max_keep": 10},
    },
}

DEFAULT_HIERARCHICAL_RETRIEVER_CONFIG: dict[str, Any] = {
    "element_base_recall": 32,
    "parent_rerank_top_k": 6,
    "enable_rerank": True,
    "score_scale_factor": 100.0,
    "fact_original_weight": 0.5,
    "fact_rerank_weight": 0.5,
    "overview_original_weight": 0.4,
    "overview_rerank_weight": 0.6,
    "child_rank_percentile_keep": 0.65,
    "child_rerank_threshold": 0.65,
    "parent_prescreen_threshold": 0.40,
    "parent_rerank_threshold": 0.7,
    "parent_rerank_threshold_overview": 0.60,
    "cross_query_rrf_k": DEFAULT_CROSS_QUERY_RRF_K,
    "cross_query_rrf_scale": DEFAULT_CROSS_QUERY_RRF_SCALE,
    "dynamic_score_threshold": 0.6,
    "dynamic_min_keep_fact": 2,
    "dynamic_max_keep_fact": 6,
    "support_bonus_weight": 0.3,
    "child_count_bonus_weight": 0.15,
    "support_bonus_weight_fact": 0.3,
    "child_count_bonus_weight_fact": 0.1,
    "support_bonus_weight_overview": 0.30,
    "child_count_bonus_weight_overview": 0.20,
}


def default_generation_limits() -> dict[str, Any]:
    return deepcopy(DEFAULT_GENERATION_LIMITS)


def default_retrieval_strategy() -> dict[str, Any]:
    return deepcopy(DEFAULT_RETRIEVAL_STRATEGY)


def default_hierarchical_retriever_config() -> dict[str, Any]:
    return deepcopy(DEFAULT_HIERARCHICAL_RETRIEVER_CONFIG)
