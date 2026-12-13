import math
import os
import re
from pathlib import Path
from typing import Any

from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.rag_defaults import (
    DEFAULT_RERANK_API_BASE_URL,
    DEFAULT_RERANK_API_MODEL,
    DEFAULT_RERANK_API_TIMEOUT,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_MODEL_NAME,
    DEFAULT_RERANK_PROVIDER,
    DEFAULT_TEXT_ENCODER_MAX_LENGTH,
    RERANK_API_KEY_ENV_NAMES,
)


def resolve_rerank_api_key(explicit_key: str | None = None) -> str:
    if explicit_key and str(explicit_key).strip():
        return str(explicit_key).strip()
    for env_name in RERANK_API_KEY_ENV_NAMES:
        value = os.getenv(env_name)
        if value and value.strip():
            return value.strip()
    return ""


_FORMULA_QUERY_RE = re.compile(
    r"(公式|推导|损失|目标函数|简化目标|变分|下界|方程|证明|equation|formula|loss|objective|derivation|bound)",
    re.IGNORECASE,
)
_TABLE_QUERY_RE = re.compile(
    r"(表格|数值|实验结果|指标|分数|准确率|bleu|fid|rouge|table|benchmark|metric|score|ablation|消融)",
    re.IGNORECASE,
)


def _to_relevance_prob(score: float, *, is_probability: bool) -> float:
    if is_probability and 0.0 <= score <= 1.0:
        return float(score)
    clamped = max(-30.0, min(30.0, float(score)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _query_element_multiplier(query: str, result: FusedResult) -> float:
    """按问题意图对公式/表格类元素施加温和加权，不破坏原有排序稳定性。"""
    q = str(query or "")
    meta = result.result.metadata or {}
    el_type = str(meta.get("element_type") or meta.get("source_type") or "").lower()
    if _FORMULA_QUERY_RE.search(q):
        content = str(result.result.content or "")
        if el_type == "equation" or "$$" in content or "\\frac" in content or "\\mathbb" in content:
            return 1.06
    if _TABLE_QUERY_RE.search(q) and el_type == "table":
        return 1.06
    return 1.0


_GENERIC_EN_TERMS = frozenset(
    {
        "experiment",
        "experiments",
        "dataset",
        "datasets",
        "benchmark",
        "benchmarks",
        "metric",
        "metrics",
        "result",
        "results",
        "table",
        "tables",
        "method",
        "methods",
        "approach",
        "architecture",
        "implementation",
        "algorithm",
        "compare",
        "comparison",
        "difference",
        "baseline",
        "survey",
        "lineage",
        "prior",
        "work",
        "evolution",
        "limitation",
        "limitations",
        "future",
        "gap",
        "unexplored",
        "paper",
        "model",
        "models",
        "error",
        "score",
        "value",
        "nature",
        "science",
        "ieee",
        "arxiv",
        "large",
        "language",
        "learning",
        "neural",
        "network",
        "training",
        "prediction",
        "complex",
        "what",
        "which",
        "where",
        "when",
        "with",
        "from",
        "that",
        "this",
        "does",
        "into",
        "their",
        "about",
        "between",
    }
)
_DISTINCTIVE_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9_-]*|[A-Z]{2,}[0-9-]*|[A-Za-z]+_[A-Za-z0-9]+|[A-Za-z]+-\d+|[A-Z][a-z]{3,})\b"
)


def _extract_distinctive_entities(query: str) -> list[str]:
    """提取查询中具区分度的英文专名/缩写/公式变量（过滤策略提示词与通用词）。"""
    found: list[str] = []
    seen: set[str] = set()
    for match in _DISTINCTIVE_ENTITY_RE.findall(str(query or "")):
        low = match.lower()
        if low in _GENERIC_EN_TERMS or low in seen:
            continue
        seen.add(low)
        found.append(low)
    return found


def _candidate_grounding_text(item: FusedResult) -> str:
    """拼接候选正文与来源元数据（含文件名、章节路径），用于低置信灰区实体核验。"""
    meta = item.result.metadata or {}
    parts = [
        str(item.result.content or ""),
        str(meta.get("paper_title") or ""),
        str(meta.get("doc_title") or ""),
        str(meta.get("title") or ""),
        str(meta.get("file_path") or ""),
        str(meta.get("source") or ""),
        str(meta.get("section_title") or ""),
        str(meta.get("section_hierarchy") or ""),
    ]
    return " ".join(p for p in parts if p)


def _prune_rerank_noise(
    ranked: list[tuple[FusedResult, float]],
    *,
    is_probability: bool,
    min_keep: int = 2,
    abstain_prob_threshold: float = 0.05,
    query: str = "",
) -> list[FusedResult]:
    """剪除低相关噪声分块；当 API 重排置信度过低或灰区候选完全不含问题核心实体时判空触发拒答。"""
    if not ranked:
        return []
    probs = [_to_relevance_prob(raw, is_probability=is_probability) for _, raw in ranked]
    top_prob = max(probs)
    if is_probability and top_prob < abstain_prob_threshold:
        rescued = False
        if query and top_prob >= 0.015:
            entities = _extract_distinctive_entities(query)
            if entities:
                top_corpus = " ".join(_candidate_grounding_text(item) for item, _ in ranked[:5]).lower()
                if any(ent in top_corpus for ent in entities):
                    rescued = True
                    logger.info(
                        f"API Rerank 处于低分但实体命中区 (top_prob={top_prob:.4f})，"
                        f"头部候选命中实体 {entities}，保留候选证据"
                    )
        if not rescued:
            logger.info(
                f"API Rerank 最高相关性概率低于硬阈值 (top_prob={top_prob:.4f} < "
                f"{abstain_prob_threshold})，判定无相关证据"
            )
            return []
    if is_probability and top_prob < 0.35 and query:
        entities = _extract_distinctive_entities(query)
        if entities:
            top_corpus = " ".join(_candidate_grounding_text(item) for item, _ in ranked[:5]).lower()
            if not any(ent in top_corpus for ent in entities):
                logger.info(
                    f"API Rerank 处于低置信灰区 (top_prob={top_prob:.4f}) 且头部候选完全未命中"
                    f"核心实体 {entities}，判定无相关证据"
                )
                return []
    if len(ranked) <= min_keep:
        return [item for item, _ in ranked]
    if top_prob < 0.35:
        return [item for item, _ in ranked]
    floor = min(0.03, top_prob * 0.05)
    kept: list[FusedResult] = []
    for idx, ((item, _), prob) in enumerate(zip(ranked, probs, strict=False)):
        if idx < min_keep or prob >= floor:
            kept.append(item)
    return kept


def _rerank_max_length(model_name_or_path: str) -> int:
    lowered = str(model_name_or_path or "").lower()
    if "jina-reranker-v2" in lowered or "bge-reranker-v2-m3" in lowered:
        return 1024
    return DEFAULT_TEXT_ENCODER_MAX_LENGTH

logger: Any
try:
    from loguru import logger as _logger

    logger = _logger
except ModuleNotFoundError:
    import logging

    logger = logging.getLogger(__name__)


class ResultFuser:
    """结果融合器

    用于融合不同检索方法的结果，支持 RRF 融合策略
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """初始化结果融合器

        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.similarity_threshold = self.config.get("similarity_threshold", 0.5)
        self.rrf_k = self.config.get("rrf_k", 60)
        self.score_scale_factor = self.config.get("score_scale_factor", 100.0)

    def _rrf_fuse(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        level: str,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> list[RetrievalResult]:
        """使用 RRF 融合稠密和稀疏检索结果

        标准 RRF：按排序位置累积分，支持 dense/sparse 的可调权重

        Args:
            dense_results: 稠密检索结果
            sparse_results: 稀疏检索结果
            level: 检索层级
            dense_weight: 稠密结果权重
            sparse_weight: 稀疏结果权重

        Returns:
            List[RetrievalResult]: 融合后的结果
        """
        score_map: dict[str, float] = {}
        result_map: dict[str, RetrievalResult] = {}
        sorted_dense = sorted(dense_results, key=lambda item: item.score, reverse=True)
        for rank, result in enumerate(sorted_dense, start=1):
            doc_id = result.id
            # 引入 score_scale_factor 使分数量级更大 (默认 100x)
            score_map[doc_id] = score_map.get(doc_id, 0.0) + dense_weight * (
                self.score_scale_factor / (self.rrf_k + rank)
            )
            if doc_id not in result_map:
                result_map[doc_id] = result

        sorted_sparse = sorted(sparse_results, key=lambda item: item.score, reverse=True)
        for rank, result in enumerate(sorted_sparse, start=1):
            doc_id = result.id
            # 引入 score_scale_factor 使分数量级更大 (默认 100x)
            score_map[doc_id] = score_map.get(doc_id, 0.0) + sparse_weight * (
                self.score_scale_factor / (self.rrf_k + rank)
            )
            if doc_id not in result_map:
                result_map[doc_id] = result

        fused_results = []
        for doc_id, rrf_score in sorted(score_map.items(), key=lambda item: item[1], reverse=True):
            if doc_id in result_map:
                result = result_map[doc_id]
                fused_results.append(
                    RetrievalResult(
                        id=result.id,
                        content=result.content,
                        score=rrf_score,
                        level=level,
                        metadata=result.metadata,
                    )
                )
        return fused_results

    def _filter_low_score(
        self, results: list[FusedResult], threshold: float | None = None
    ) -> list[FusedResult]:
        """过滤低分数结果

        Args:
            results: 融合结果列表
            threshold: 相对阈值（score/max_score），不传则使用默认配置

        Returns:
            List[FusedResult]: 过滤后的结果
        """
        if not results:
            return results
        max_score = max(item.fused_score for item in results)
        if max_score <= 0:
            return results
        effective_threshold = self.similarity_threshold if threshold is None else float(threshold)
        return [item for item in results if item.fused_score / max_score >= effective_threshold]


class ResultReranker:
    """可插拔结果重排器：支持本地 FP16 模型与云端 Rerank API（含离线本地回退）。"""

    provider: str = DEFAULT_RERANK_PROVIDER
    api_key: str = ""
    fallback_local: bool = False
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE
    max_length: int = DEFAULT_TEXT_ENCODER_MAX_LENGTH
    runtime_device: str = "cpu"

    def __init__(
        self,
        model_name_or_path: str = DEFAULT_RERANK_MODEL_NAME,
        device: str = "cpu",
        config: dict[str, Any] | None = None,
        *,
        provider: str = DEFAULT_RERANK_PROVIDER,
        api_base_url: str | None = None,
        api_key: str | None = None,
        api_model: str | None = None,
        api_timeout: int = DEFAULT_RERANK_API_TIMEOUT,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        use_fp16: bool = True,
        fallback_local: bool = True,
    ):
        self.model_name_or_path = model_name_or_path or DEFAULT_RERANK_MODEL_NAME
        self.device = str(device or "cpu")
        self.config = config or {}
        self.score_scale_factor = self.config.get("score_scale_factor", 100.0)
        self.provider = str(provider or DEFAULT_RERANK_PROVIDER).strip().lower()
        self.api_base_url = str(api_base_url or DEFAULT_RERANK_API_BASE_URL).strip().rstrip("/")
        self.api_key = resolve_rerank_api_key(api_key)
        resolved_api_model = str(api_model or "").strip()
        if not resolved_api_model:
            if self.model_name_or_path and not Path(self.model_name_or_path).exists():
                resolved_api_model = self.model_name_or_path
            else:
                resolved_api_model = DEFAULT_RERANK_API_MODEL
        self.api_model = resolved_api_model
        self.api_timeout = max(5, int(api_timeout or DEFAULT_RERANK_API_TIMEOUT))
        self.batch_size = max(1, int(batch_size or DEFAULT_RERANK_BATCH_SIZE))
        self.use_fp16 = bool(use_fp16)
        self.fallback_local = bool(fallback_local)
        self.max_length = _rerank_max_length(self.model_name_or_path)
        self.runtime_device = self.device
        self.rerank_tokenizer: Any = None
        self.rerank_model: Any = None
        self._local_load_attempted = False

        if self.provider in {"none", "off", "disabled"}:
            logger.info("已禁用重排模型 (rerank_provider=none)")
            return
        if self._is_api_provider():
            if not self.api_key:
                logger.warning(
                    "rerank_provider=api 但未提供密钥，回退本地重排模型"
                    if self.fallback_local
                    else "rerank_provider=api 但未提供密钥，将跳过重排"
                )
                if self.fallback_local:
                    self._load_model()
            else:
                logger.info(
                    f"启用 API 重排: model={self.api_model} base_url={self.api_base_url}"
                )
            return
        self._load_model()

    def _is_api_provider(self) -> bool:
        return self.provider in {"api", "siliconflow", "bailian", "dashscope", "jina", "cohere"}

    def _load_model(self):
        """加载本地重排模型（CUDA 自动启用 FP16，支持 jina-reranker-v2 等自定义代码模型）。"""
        if self._local_load_attempted:
            return
        self._local_load_attempted = True
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = self.device.lower().startswith("cuda") and torch.cuda.is_available()
            target_device = self.device if use_cuda else "cpu"
            load_kwargs: dict[str, Any] = {"trust_remote_code": True}
            if use_cuda and self.use_fp16:
                load_kwargs["torch_dtype"] = torch.float16

            self.rerank_tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path, trust_remote_code=True
            )
            self.rerank_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name_or_path, **load_kwargs
            )
            self.rerank_model.to(target_device)
            self.rerank_model.eval()
            self.runtime_device = target_device
            dtype_name = str(next(self.rerank_model.parameters()).dtype)
            logger.info(
                f"加载本地重排模型: {self.model_name_or_path} "
                f"(device={target_device}, dtype={dtype_name}, max_len={self.max_length})"
            )
        except Exception as exc:
            logger.warning(f"加载重排模型失败: {exc}")
            self.rerank_tokenizer = None
            self.rerank_model = None

    def _rerank_endpoint(self) -> str:
        if self.api_base_url.endswith(("/rerank", "/text-rerank")):
            return self.api_base_url
        return f"{self.api_base_url}/rerank"

    def _score_with_api(self, query: str, contents: list[str]) -> list[float]:
        import httpx

        endpoint = self._rerank_endpoint()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        is_dashscope_native = "text-rerank" in endpoint
        if is_dashscope_native:
            payload: dict[str, Any] = {
                "model": self.api_model,
                "input": {"query": query, "documents": contents},
                "parameters": {"top_n": len(contents), "return_documents": False},
            }
        else:
            payload = {
                "model": self.api_model,
                "query": query,
                "documents": contents,
                "top_n": len(contents),
                "return_documents": False,
            }

        with httpx.Client(timeout=self.api_timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        raw_results = (
            (data.get("output") or {}).get("results")
            if is_dashscope_native
            else data.get("results")
        )
        if not isinstance(raw_results, list):
            raise RuntimeError("Rerank API 返回格式异常，缺少 results 列表")

        scores = [0.0] * len(contents)
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            score = item.get("relevance_score", item.get("score"))
            if isinstance(idx, int) and 0 <= idx < len(contents) and score is not None:
                scores[idx] = float(score)
        return scores

    def _apply_model_scores(
        self,
        results: list[FusedResult],
        model_scores: list[float],
        top_k: int | None,
        original_score_weight: float,
        rerank_score_weight: float,
        *,
        query: str = "",
        is_probability: bool = False,
    ) -> list[FusedResult]:
        normalized_original_weight, normalized_rerank_weight = self._normalize_blend_weights(
            original_score_weight=original_score_weight,
            rerank_score_weight=rerank_score_weight,
        )
        rank_fusion_scores = self._fuse_scores_by_rank(
            [float(item.fused_score) for item in results],
            [float(score) for score in model_scores],
            original_weight=normalized_original_weight,
            model_weight=normalized_rerank_weight,
            scale_factor=self.score_scale_factor,
        )
        paired: list[tuple[FusedResult, float]] = []
        for index, result in enumerate(results):
            raw_score = float(model_scores[index])
            result.source_scores["rerank_raw"] = raw_score
            bonus = _query_element_multiplier(query, result) if query else 1.0
            result.fused_score = rank_fusion_scores[index] * bonus
            paired.append((result, raw_score))
        paired.sort(key=lambda pair: pair[0].fused_score, reverse=True)
        pruned = _prune_rerank_noise(
            paired,
            is_probability=is_probability,
            min_keep=2,
            query=query,
        )
        return pruned[:top_k] if top_k else pruned

    def rerank(
        self,
        query: str,
        results: list[FusedResult],
        top_k: int | None = None,
        original_score_weight: float = 0.3,
        rerank_score_weight: float = 0.7,
    ) -> list[FusedResult]:
        if not results or self.provider in {"none", "off", "disabled"}:
            return results[:top_k] if top_k else results

        if self._is_api_provider() and self.api_key:
            contents = [item.result.content for item in results]
            try:
                api_scores = self._score_with_api(query, contents)
                return self._apply_model_scores(
                    results,
                    api_scores,
                    top_k,
                    original_score_weight=original_score_weight,
                    rerank_score_weight=rerank_score_weight,
                    query=query,
                    is_probability=True,
                )
            except Exception as exc:
                logger.warning(f"API 重排失败 ({self.api_model}): {exc}")
                if self.fallback_local:
                    self._load_model()

        if self.rerank_model is not None and self.rerank_tokenizer is not None:
            return self._rerank_with_model(
                query,
                results,
                top_k,
                original_score_weight=original_score_weight,
                rerank_score_weight=rerank_score_weight,
            )
        return results[:top_k] if top_k else results

    def _score_local_pairs(self, pairs: list[list[str]], device: str) -> list[float]:
        inputs = self.rerank_tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.max_length,
        )
        inputs_on_device = {key: value.to(device) for key, value in inputs.items()}
        logits = self.rerank_model(**inputs_on_device, return_dict=True).logits
        if logits.ndim > 1 and logits.shape[-1] > 1:
            logits = logits[:, -1]
        return logits.view(-1).float().cpu().tolist()

    def _rerank_with_model(
        self,
        query: str,
        results: list[FusedResult],
        top_k: int | None,
        original_score_weight: float,
        rerank_score_weight: float,
    ) -> list[FusedResult]:
        contents = [item.result.content for item in results]
        try:
            import torch

            tokenizer = self.rerank_tokenizer
            model = self.rerank_model
            if tokenizer is None or model is None:
                return results[:top_k] if top_k else results

            pairs = [[query, content] for content in contents]
            all_scores: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(pairs), self.batch_size):
                    batch = pairs[start : start + self.batch_size]
                    try:
                        all_scores.extend(self._score_local_pairs(batch, self.runtime_device))
                    except RuntimeError as exc:
                        if "out of memory" not in str(
                            exc
                        ).lower() or not self.runtime_device.startswith("cuda"):
                            raise
                        logger.warning("重排 CUDA OOM，清理显存后降级 CPU 重排")
                        torch.cuda.empty_cache()
                        model.float().to("cpu")
                        self.runtime_device = "cpu"
                        all_scores.extend(self._score_local_pairs(batch, "cpu"))

            return self._apply_model_scores(
                results,
                all_scores,
                top_k,
                original_score_weight=original_score_weight,
                rerank_score_weight=rerank_score_weight,
                query=query,
                is_probability=False,
            )
        except Exception as exc:
            logger.warning(f"重排模型失败: {exc}, 保持融合排序")
            return results[:top_k] if top_k else results

    @staticmethod
    def _normalize_blend_weights(
        original_score_weight: float,
        rerank_score_weight: float,
    ) -> tuple[float, float]:
        """归一化权重

        Args:
            original_score_weight: 原始分数权重
            rerank_score_weight: 重排分数权重

        Returns:
            tuple[float, float]: 归一化后的权重
        """
        total_weight = max(original_score_weight + rerank_score_weight, 1e-8)
        return original_score_weight / total_weight, rerank_score_weight / total_weight

    @staticmethod
    def _normalize_scores_min_max(scores: list[float]) -> list[float]:
        """将分数归一化到 [0, 1] 区间。"""
        if not scores:
            return []
        min_score = min(scores)
        max_score = max(scores)
        span = max_score - min_score
        if span <= 1e-8:
            return [0.5 for _ in scores]
        return [(score - min_score) / span for score in scores]

    @staticmethod
    def _rank_positions(scores: list[float]) -> list[int]:
        """返回每个分数在降序排序下的名次（1-based）。"""
        if not scores:
            return []
        ranked_indices = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
        ranks = [0] * len(scores)
        for rank, idx in enumerate(ranked_indices):
            ranks[idx] = rank + 1
        return ranks

    @staticmethod
    def _fuse_scores_by_rank(
        original_scores: list[float],
        model_scores: list[float],
        original_weight: float,
        model_weight: float,
        rank_bias: int = 60,
        scale_factor: float = 100.0,
    ) -> list[float]:
        """按位次做融合：w_orig/(rank_orig + bias) + w_model/(rank_model + bias)。"""
        if not original_scores or not model_scores:
            return []
        if len(original_scores) != len(model_scores):
            raise ValueError("original_scores 和 model_scores 长度不一致")
        original_ranks = ResultReranker._rank_positions(original_scores)
        model_ranks = ResultReranker._rank_positions(model_scores)
        return [
            (
                (original_weight / (rank_orig + rank_bias))
                + (model_weight / (rank_model + rank_bias))
            )
            * scale_factor
            for rank_orig, rank_model in zip(original_ranks, model_ranks, strict=False)
        ]
