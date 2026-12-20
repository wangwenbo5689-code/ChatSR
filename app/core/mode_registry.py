"""轻量级科研模式注册表（Execution Modes Registry）。

参考 deepseek-harness 的执行模式组合思想，将附件问答、多文献对比、单篇精读、
直接问答与常规知识库检索的路由条件集中声明，避免路由判断散落在多个模块。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ModeContext:
    """单轮问答的模式路由上下文。"""

    message: str
    has_attachment: bool = False
    kb_retrieval_enabled: bool = True
    selected_count: int = 0
    deep_mode: bool = False
    compare_mode: bool = False
    compare_intent: bool = False
    reading_intent: bool = False
    llm_intent: str | None = None


@dataclass(frozen=True)
class ResearchModeSpec:
    """科研模式声明：名称、优先级、匹配器与轨迹开关。"""

    mode_id: str
    label: str
    priority: int
    matcher: Callable[[ModeContext], bool]
    supports_trajectory: bool = True


class ModeRegistry:
    """按优先级解析当前问答应进入的执行模式。"""

    def __init__(self, specs: list[ResearchModeSpec] | None = None):
        self._specs: list[ResearchModeSpec] = sorted(
            specs or [], key=lambda item: item.priority
        )

    def register(self, spec: ResearchModeSpec) -> None:
        self._specs = [item for item in self._specs if item.mode_id != spec.mode_id]
        self._specs.append(spec)
        self._specs.sort(key=lambda item: item.priority)

    def get(self, mode_id: str) -> ResearchModeSpec | None:
        for spec in self._specs:
            if spec.mode_id == mode_id:
                return spec
        return None

    def list_modes(self) -> list[ResearchModeSpec]:
        return list(self._specs)

    def resolve(self, ctx: ModeContext) -> ResearchModeSpec:
        for spec in self._specs:
            if spec.matcher(ctx):
                return spec
        raise LookupError("No matching research mode registered")


def _build_default_registry() -> ModeRegistry:
    return ModeRegistry(
        [
            ResearchModeSpec(
                mode_id="attachment",
                label="附件直读问答",
                priority=10,
                matcher=lambda ctx: ctx.has_attachment,
                supports_trajectory=False,
            ),
            ResearchModeSpec(
                mode_id="comparison",
                label="多文献六维对比",
                priority=20,
                matcher=lambda ctx: (
                    not ctx.has_attachment
                    and ctx.kb_retrieval_enabled
                    and 2 <= ctx.selected_count <= 5
                    and (
                        ctx.compare_mode
                        or ctx.llm_intent == "comparison"
                        or (ctx.llm_intent is None and ctx.compare_intent)
                    )
                ),
            ),
            ResearchModeSpec(
                mode_id="reading",
                label="单篇深度精读",
                priority=30,
                matcher=lambda ctx: (
                    not ctx.has_attachment
                    and ctx.kb_retrieval_enabled
                    and (
                        ctx.llm_intent == "reading"
                        or (
                            ctx.llm_intent is None
                            and ctx.selected_count == 1
                            and (ctx.reading_intent or ctx.deep_mode)
                        )
                    )
                ),
            ),
            ResearchModeSpec(
                mode_id="direct",
                label="直接对话（关闭检索）",
                priority=40,
                matcher=lambda ctx: not ctx.has_attachment and not ctx.kb_retrieval_enabled,
                supports_trajectory=False,
            ),
            ResearchModeSpec(
                mode_id="kb_qa",
                label="知识库混合检索问答",
                priority=50,
                matcher=lambda _: True,
            ),
        ]
    )


default_mode_registry = _build_default_registry()
