
from functools import lru_cache
from typing import Any

import torch
from langchain_core.embeddings import Embeddings

from app.core.rag_defaults import DEFAULT_TEXT_ENCODER_MAX_LENGTH, EMBEDDING_MODEL_NAME


@lru_cache(maxsize=8)
def _load_embedding_components(model_name_or_path: str, device: str) -> tuple[Any, Any]:
    """加载嵌入模型组件

    Args:
        model_name_or_path: 模型名称或路径
        device: 运行设备

    Returns:
        Tuple[Any, Any]: 分词器和模型
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name_or_path, trust_remote_code=True)
    model.to(device)
    model.eval()
    return tokenizer, model


class ProjectEmbeddingFunction:
    """Chroma EmbeddingFunction: 使用本地 all-MiniLM-L12-v2 模型生成向量"""

    def __init__(
        self,
        model_name_or_path: str = EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        max_length: int = DEFAULT_TEXT_ENCODER_MAX_LENGTH,
    ):
        """初始化嵌入函数

        Args:
            model_name_or_path: 模型名称或路径
            device: 运行设备
            max_length: 最大序列长度
        """
        self.model_name_or_path = model_name_or_path
        self.device = str(device)
        self.max_length = max_length
        self.tokenizer, self.model = _load_embedding_components(
            self.model_name_or_path, self.device
        )

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """均值池化"""
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        masked = last_hidden_state * mask
        summed = torch.sum(masked, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / denom

    def name(self) -> str:
        return "project_embedding_function"

    @torch.inference_mode()
    def __call__(self, input: list[str]) -> list[list[float]]:
        """生成嵌入向量（ChromaDB EmbeddingFunction 接口）"""
        if not input:
            return []

        batch = self.tokenizer(
            input,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(self.device) for k, v in batch.items()}

        outputs = self.model(**batch)
        pooled = self._mean_pool(outputs.last_hidden_state, batch["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized.detach().cpu().tolist()


class LangChainEmbeddings(Embeddings):
    """LangChain Embeddings 适配器，包装 ProjectEmbeddingFunction。

    实现 langchain_core.embeddings.Embeddings 接口，
    供 langchain_chroma.Chroma 使用。
    """

    def __init__(self, embedding_fn: ProjectEmbeddingFunction):
        self._fn = embedding_fn

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed 一组文档文本"""
        return self._fn(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed 查询文本"""
        result = self._fn([text])
        return result[0] if result else []


def create_embeddings(
    model_name_or_path: str = EMBEDDING_MODEL_NAME,
    device: str = "cpu",
) -> LangChainEmbeddings:
    """创建 LangChain Embeddings 实例

    Args:
        model_name_or_path: 嵌入模型路径
        device: 运行设备

    Returns:
        LangChainEmbeddings: 兼容 langchain_chroma 的 Embeddings 实例
    """
    fn = ProjectEmbeddingFunction(
        model_name_or_path=model_name_or_path,
        device=device,
    )
    return LangChainEmbeddings(fn)
