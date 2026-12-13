"""可插拔 Embedding 后端：支持本地 FP16 模型（含 BGE-M3 / MiniLM / text2vec）与 OpenAI 兼容 Embedding API。

4 GB 显存友好设计：
- CUDA 设备默认启用 FP16 半精度加载，显存占用减半（BGE-M3 仅约 1.15 GB）；
- 强制微批编码（默认 batch_size=16），避免大文档入库一次性塞满显存；
- 发生 CUDA OOM 时自动清理显存并逐条/CPU 回退，不中断服务；
- 自动识别 CLS 池化（BGE 系列）与 Mean 池化（MiniLM / text2vec / E5）。
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from langchain_core.embeddings import Embeddings
from loguru import logger

from app.core.rag_defaults import (
    DEFAULT_EMBEDDING_API_BASE_URL,
    DEFAULT_EMBEDDING_API_MODEL,
    DEFAULT_EMBEDDING_API_TIMEOUT,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_TEXT_ENCODER_MAX_LENGTH,
    EMBEDDING_API_KEY_ENV_NAMES,
    EMBEDDING_MODEL_NAME,
)


def resolve_embedding_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and str(explicit_key).strip():
        return str(explicit_key).strip()
    for env_name in EMBEDDING_API_KEY_ENV_NAMES:
        value = os.getenv(env_name)
        if value and value.strip():
            return value.strip()
    return ""


def _is_cuda_device(device: str) -> bool:
    return str(device or "").strip().lower().startswith("cuda") and torch.cuda.is_available()


def _detect_pooling_mode(model_name_or_path: str, explicit_pooling: str | None = None) -> str:
    """优先读取 sentence-transformers 的 1_Pooling/config.json，其次按模型家族推断。"""
    if explicit_pooling and explicit_pooling.strip().lower() in {"cls", "mean"}:
        return explicit_pooling.strip().lower()
    model_dir = Path(model_name_or_path)
    pooling_cfg = model_dir / "1_Pooling" / "config.json"
    if pooling_cfg.is_file():
        try:
            data = json.loads(pooling_cfg.read_text(encoding="utf-8"))
            if data.get("pooling_mode_cls_token") and not data.get("pooling_mode_mean_tokens"):
                return "cls"
            if data.get("pooling_mode_mean_tokens"):
                return "mean"
        except (OSError, json.JSONDecodeError):
            pass
    lowered = str(model_name_or_path or "").lower()
    if "bge-" in lowered or "bge_" in lowered:
        return "cls"
    return "mean"


def _detect_default_max_length(model_name_or_path: str, requested: int | None) -> int:
    if requested is not None and requested > 0:
        return int(requested)
    lowered = str(model_name_or_path or "").lower()
    if "bge-m3" in lowered or "jina-embeddings-v3" in lowered:
        return 1024
    return DEFAULT_TEXT_ENCODER_MAX_LENGTH


@lru_cache(maxsize=8)
def _load_embedding_components(
    model_name_or_path: str,
    device: str,
    use_fp16: bool = True,
) -> tuple[Any, Any, str]:
    """加载本地嵌入模型组件，CUDA 下默认使用 FP16 节省显存。"""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    target_device = device if _is_cuda_device(device) else "cpu"
    load_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if target_device.startswith("cuda") and use_fp16:
        load_kwargs["torch_dtype"] = torch.float16
    model = AutoModel.from_pretrained(model_name_or_path, **load_kwargs)
    model.to(target_device)
    model.eval()
    dtype_name = str(next(model.parameters()).dtype)
    logger.info(
        f"加载本地 Embedding 模型: {model_name_or_path} (device={target_device}, dtype={dtype_name})"
    )
    return tokenizer, model, target_device


class ProjectEmbeddingFunction:
    """Chroma EmbeddingFunction：本地 HuggingFace 向量模型（FP16 + 微批 + OOM 自愈）。"""

    provider = "local"

    def __init__(
        self,
        model_name_or_path: str = EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        max_length: int | None = None,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        use_fp16: bool = True,
        pooling: str | None = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = str(device)
        self.use_fp16 = bool(use_fp16)
        self.batch_size = max(1, int(batch_size or DEFAULT_EMBEDDING_BATCH_SIZE))
        self.max_length = _detect_default_max_length(model_name_or_path, max_length)
        self.pooling = _detect_pooling_mode(model_name_or_path, pooling)
        self.tokenizer, self.model, self.runtime_device = _load_embedding_components(
            self.model_name_or_path,
            self.device,
            use_fp16=self.use_fp16,
        )

    @property
    def model_identifier(self) -> str:
        path = Path(self.model_name_or_path)
        return path.name if path.exists() else str(self.model_name_or_path)

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        masked = last_hidden_state.float() * mask
        summed = torch.sum(masked, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / denom

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden_state[:, 0].float()
        return self._mean_pool(last_hidden_state, attention_mask)

    def name(self) -> str:
        return "project_embedding_function"

    def _encode_batch(self, texts: list[str], device: str) -> list[list[float]]:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = self.model(**batch)
        pooled = self._pool(outputs.last_hidden_state, batch["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.detach().cpu().tolist()

    @torch.inference_mode()
    def __call__(self, input: list[str]) -> list[list[float]]:
        """生成嵌入向量（ChromaDB EmbeddingFunction 接口），按微批执行防 OOM。"""
        if not input:
            return []

        vectors: list[list[float]] = []
        step = self.batch_size
        for start in range(0, len(input), step):
            chunk = input[start : start + step]
            try:
                vectors.extend(self._encode_batch(chunk, self.runtime_device))
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or not self.runtime_device.startswith(
                    "cuda"
                ):
                    raise
                logger.warning("Embedding CUDA OOM，清理显存后降级为单条/CPU 编码")
                torch.cuda.empty_cache()
                try:
                    for single in chunk:
                        vectors.extend(self._encode_batch([single], self.runtime_device))
                except RuntimeError:
                    torch.cuda.empty_cache()
                    self.model.float().to("cpu")
                    self.runtime_device = "cpu"
                    vectors.extend(self._encode_batch(chunk, "cpu"))
        return vectors

    def embed_query(self, input: list[str] | str) -> list[list[float]]:
        """兼容 ChromaDB 1.x collection.query(query_texts=...) 调用约定。"""
        texts = [input] if isinstance(input, str) else list(input)
        return self(texts)


def _same_embedding_model_family(api_model: str, local_path: str) -> bool:
    """只有当本地目录名与 API 模型同名（如 models/bge-m3 ↔ BAAI/bge-m3）时才允许同空间回退，严禁混用不同维度向量空间。"""
    api_leaf = str(api_model or "").strip().lower().split("/")[-1]
    local_leaf = Path(str(local_path or "").strip()).name.lower()
    return bool(api_leaf and local_leaf and api_leaf == local_leaf)


class ApiEmbeddingFunction:
    """OpenAI 兼容 Embedding API（硅基流动 / 阿里云百炼 / Jina / OpenAI 通用）。

    当配置了同模型本地目录（如 models/bge-m3 对应 BAAI/bge-m3）且该目录存在时，
    断网或 API 异常会自动懒加载本地 FP16 同模型兜底，保持 1024 维向量空间完全一致。
    """

    provider = "api"

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_API_MODEL,
        api_base_url: str = DEFAULT_EMBEDDING_API_BASE_URL,
        api_key: str | None = None,
        timeout: int = DEFAULT_EMBEDDING_API_TIMEOUT,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        fallback_local_path: str | None = None,
        device: str = "cpu",
        use_fp16: bool = True,
        max_input_chars: int = 8000,
    ):
        self.model_name = str(model_name or DEFAULT_EMBEDDING_API_MODEL).strip()
        self.api_base_url = str(api_base_url or DEFAULT_EMBEDDING_API_BASE_URL).strip().rstrip("/")
        self.api_key = resolve_embedding_api_key(api_key)
        self.fallback_local_path = str(fallback_local_path or "").strip() or None
        self.device = str(device or "cpu")
        self.use_fp16 = bool(use_fp16)
        self.max_input_chars = max(512, int(max_input_chars or 8000))
        self._local_fallback: ProjectEmbeddingFunction | None = None
        if not self.api_key and not self._can_use_local_fallback():
            raise ValueError(
                "已启用 API Embedding，但未配置密钥。请设置 config.ini 中的 embedding_api_key "
                f"或环境变量：{', '.join(EMBEDDING_API_KEY_ENV_NAMES)}"
            )
        self.timeout = max(5, int(timeout or DEFAULT_EMBEDDING_API_TIMEOUT))
        self.batch_size = max(1, min(int(batch_size or DEFAULT_EMBEDDING_BATCH_SIZE), 32))
        self.tokenizer = None

    def _can_use_local_fallback(self) -> bool:
        if not self.fallback_local_path:
            return False
        path = Path(self.fallback_local_path)
        if not path.is_dir():
            return False
        if not _same_embedding_model_family(self.model_name, self.fallback_local_path):
            logger.warning(
                f"忽略不匹配的本地 Embedding 回退目录 ({self.fallback_local_path} ≠ {self.model_name})，避免污染向量空间"
            )
            return False
        return True

    def _get_local_fallback(self) -> ProjectEmbeddingFunction:
        if self._local_fallback is None:
            if not self._can_use_local_fallback() or not self.fallback_local_path:
                raise RuntimeError("没有可用的同模型本地 Embedding 回退目录")
            logger.warning(
                f"Embedding API 不可用，切换同模型本地 FP16 回退: {self.fallback_local_path}"
            )
            self._local_fallback = ProjectEmbeddingFunction(
                model_name_or_path=self.fallback_local_path,
                device=self.device,
                batch_size=self.batch_size,
                use_fp16=self.use_fp16,
            )
        return self._local_fallback

    @property
    def model_identifier(self) -> str:
        return self.model_name

    def name(self) -> str:
        return "api_embedding_function"

    def _endpoint(self) -> str:
        if self.api_base_url.endswith("/embeddings"):
            return self.api_base_url
        return f"{self.api_base_url}/embeddings"

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(float(v) * float(v) for v in vec))
        if norm <= 1e-12:
            return [float(v) for v in vec]
        return [float(v) / norm for v in vec]

    def _post_batch(self, texts: list[str]) -> list[list[float]]:
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "input": texts,
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self._endpoint(), headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise RuntimeError(
                f"Embedding API 返回条数不匹配：请求 {len(texts)} 条，返回 {len(items) if isinstance(items, list) else 'invalid'}"
            )
        ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
        return [self._l2_normalize(item["embedding"]) for item in ordered]

    @staticmethod
    def _sanitize_text(text: str, limit: int) -> str:
        cleaned = str(text or "").strip()
        if not cleaned:
            return " "
        if len(cleaned) > limit:
            return cleaned[:limit]
        return cleaned

    @staticmethod
    def _is_bad_request_error(exc: Exception) -> bool:
        response = getattr(exc, "response", None)
        return getattr(response, "status_code", None) == 400

    def _encode_batch_resilient(self, batch: list[str]) -> list[list[float]]:
        """发送一个批次到 Embedding API；遇到 400（常见于超大表格超 token 限额）时自动二分拆批并对超长单条渐进截断。"""
        try:
            return self._post_batch(batch)
        except Exception as exc:
            if not self._is_bad_request_error(exc):
                raise
            if len(batch) > 1:
                mid = len(batch) // 2
                logger.warning(
                    f"API Embedding 批次({len(batch)} 条) 触发 400，二分拆批重试"
                )
                return self._encode_batch_resilient(batch[:mid]) + self._encode_batch_resilient(
                    batch[mid:]
                )
            single = batch[0]
            for cap in (4000, 2000, 1000):
                if len(single) <= cap:
                    continue
                logger.warning(
                    f"API Embedding 单条文本({len(single)} 字符) 触发 400，截断至 {cap} 字符重试"
                )
                try:
                    return self._post_batch([self._sanitize_text(single, cap)])
                except Exception as retry_exc:
                    if not self._is_bad_request_error(retry_exc):
                        raise
            raise

    def __call__(self, input: list[str]) -> list[list[float]]:
        if not input:
            return []
        cleaned = [self._sanitize_text(text, self.max_input_chars) for text in input]
        if not self.api_key and self._can_use_local_fallback():
            return self._get_local_fallback()(cleaned)
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(cleaned), self.batch_size):
                batch = cleaned[start : start + self.batch_size]
                vectors.extend(self._encode_batch_resilient(batch))
            return vectors
        except Exception as exc:
            if self._can_use_local_fallback():
                logger.warning(f"API Embedding 请求失败 ({exc})，自动回退同模型本地 FP16 编码")
                return self._get_local_fallback()(cleaned)
            raise

    def embed_query(self, input: list[str] | str) -> list[list[float]]:
        """兼容 ChromaDB 1.x collection.query(query_texts=...) 调用约定。"""
        texts = [input] if isinstance(input, str) else list(input)
        return self(texts)


def create_embedding_function(
    *,
    provider: str = DEFAULT_EMBEDDING_PROVIDER,
    model_name_or_path: str = EMBEDDING_MODEL_NAME,
    device: str = "cpu",
    api_base_url: str | None = None,
    api_key: str | None = None,
    api_timeout: int = DEFAULT_EMBEDDING_API_TIMEOUT,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    use_fp16: bool = True,
    max_length: int | None = None,
    fallback_local_path: str | None = None,
) -> ProjectEmbeddingFunction | ApiEmbeddingFunction:
    """统一创建本地或 API Embedding 实例。"""
    normalized = str(provider or DEFAULT_EMBEDDING_PROVIDER).strip().lower()
    if normalized in {"api", "openai", "openai_compatible", "siliconflow", "bailian", "jina"}:
        resolved_model = str(model_name_or_path or "").strip()
        if not resolved_model or Path(resolved_model).exists():
            resolved_model = DEFAULT_EMBEDDING_API_MODEL
        logger.info(
            f"使用 API Embedding: model={resolved_model} base_url={api_base_url or DEFAULT_EMBEDDING_API_BASE_URL}"
        )
        return ApiEmbeddingFunction(
            model_name=resolved_model,
            api_base_url=api_base_url or DEFAULT_EMBEDDING_API_BASE_URL,
            api_key=api_key,
            timeout=api_timeout,
            batch_size=batch_size,
            fallback_local_path=fallback_local_path,
            device=device,
            use_fp16=use_fp16,
        )
    return ProjectEmbeddingFunction(
        model_name_or_path=model_name_or_path or EMBEDDING_MODEL_NAME,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
        use_fp16=use_fp16,
    )


class LangChainEmbeddings(Embeddings):
    """LangChain Embeddings 适配器，包装本地或 API EmbeddingFunction。"""

    def __init__(self, embedding_fn: ProjectEmbeddingFunction | ApiEmbeddingFunction):
        self._fn = embedding_fn

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._fn(texts)

    def embed_query(self, text: str) -> list[float]:
        result = self._fn([text])
        return result[0] if result else []


def create_embeddings(
    model_name_or_path: str = EMBEDDING_MODEL_NAME,
    device: str = "cpu",
    **kwargs: Any,
) -> LangChainEmbeddings:
    fn = create_embedding_function(
        model_name_or_path=model_name_or_path,
        device=device,
        **kwargs,
    )
    return LangChainEmbeddings(fn)
