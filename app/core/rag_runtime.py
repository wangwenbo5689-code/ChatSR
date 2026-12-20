from dataclasses import dataclass
from typing import Any

from app.core.rag import Rag
from app.core.rag_config import RagConfig


@dataclass
class RagRuntime:
    """RAG 运行态容器，承载已初始化的 Rag 实例。"""

    rag: Rag

    def __getattr__(self, item: str):
        # 透传到底层 Rag，保持现有调用兼容。
        return getattr(self.rag, item)

    def __str__(self) -> str:
        return str(self.rag)


class RagBootstrap:
    """负责构建 RagRuntime，隔离初始化流程。"""

    @staticmethod
    def create_runtime(model_init_kwargs: dict[str, Any]) -> RagRuntime:
        # 推荐路径：先把平铺 dict 转为结构化 RagConfig，再用 Rag.from_config()
        # 老路径 Rag(**model_init_kwargs) 仍然完全兼容。
        config = RagConfig.from_kwargs(model_init_kwargs)
        rag = Rag.from_config(config)
        return RagRuntime(rag=rag)
