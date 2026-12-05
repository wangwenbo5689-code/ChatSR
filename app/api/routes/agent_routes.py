"""P2 科研 Agent 路由：精读与多文献对比。"""

from fastapi import APIRouter, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.services.comparison_agent import ASPECTS, ComparisonAgent
from app.services.reading_agent import ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_cache import reading_result_cache

router = APIRouter(prefix="/api/agents", tags=["research-agents"])


class ReadingRequest(BaseModel):
    doc_id: str = Field(..., min_length=8, description="文献 doc_hash")
    focus: str = Field("", description="精读侧重点，如方法、实验、局限")
    question: str = Field("", description="用户原始问题，作为精读意图上下文")
    max_sections: int = Field(8, ge=1, le=20, description="最多读取章节数（classic 引擎）")
    max_chars_per_section: int = Field(2400, ge=200, le=8000, description="单章节读取字符上限")
    summarize: bool = Field(True, description="是否用大模型对证据做分模块归纳")
    engine: str = Field("agent", description="agent = 模型自主决定阅读路径；classic = 确定性流水线")
    mode: str = Field(
        "auto",
        description="agent 引擎模式：auto = 短论文全文、长论文章节循环；full = 强制全文；tool = 强制工具循环",
    )
    use_cache: bool = Field(True, description="是否读写结果缓存；评测与回归时关闭")
    reuse_memory: bool = Field(
        True, description="是否带入同一文献此前精读抽到的摘录（追问时省去重读）；评测时关闭"
    )


class ComparisonRequest(BaseModel):
    doc_ids: list[str] = Field(..., min_length=2, max_length=5, description="文献 doc_hash 列表")
    aspects: list[str] | None = Field(None, description="对比维度，默认全部")
    question: str = Field("", description="本次对比关注的问题")
    max_chars_per_section: int = Field(2400, ge=200, le=8000, description="单章节读取字符上限")


def _retriever(request: Request):
    model = get_app_context(request).model
    retriever = getattr(model, "hierarchical_retriever", None)
    if retriever is None:
        raise HTTPException(status_code=503, detail="向量索引尚未就绪")
    return retriever


def _run(action, error_detail: str):
    try:
        return action()
    except HTTPException:
        raise
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"文献或章节不存在：{exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception(exc)
        raise HTTPException(status_code=500, detail=error_detail) from exc


@router.get("/aspects")
def agent_aspects():
    return {"aspects": [{"key": key, "label": value["label"]} for key, value in ASPECTS.items()]}


@router.post("/reading")
def run_reading_agent(request: Request, payload: ReadingRequest):
    retriever = _retriever(request)
    model = get_app_context(request).model
    llm = getattr(model, "llm", None) if payload.summarize else None
    fallback_reason = ""
    if payload.engine == "agent" and llm is not None:
        cached = (
            reading_result_cache.get(payload.doc_id, payload.question, payload.mode)
            if payload.use_cache
            else None
        )
        if cached is not None:
            return cached
        try:
            result = AgenticReadingAgent(retriever, llm, reuse_memory=payload.reuse_memory).run(
                payload.doc_id,
                focus=payload.focus,
                question=payload.question,
                max_chars_per_section=payload.max_chars_per_section,
                mode=payload.mode,
            )
            if payload.use_cache:
                reading_result_cache.put(payload.doc_id, payload.question, payload.mode, result)
            return result
        except ValueError as exc:
            logger.warning(f"工具循环精读未完成，回退经典流水线：{exc}")
            fallback_reason = str(exc)[:200]
    agent = ReadingAgent(retriever, llm=llm)
    result = _run(
        lambda: agent.run(
            payload.doc_id,
            focus=payload.focus,
            max_sections=payload.max_sections,
            max_chars_per_section=payload.max_chars_per_section,
        ),
        "精读失败",
    )
    if fallback_reason:
        result["fallback_reason"] = fallback_reason
    return result


@router.post("/comparison")
def run_comparison_agent(request: Request, payload: ComparisonRequest):
    retriever = _retriever(request)
    agent = ComparisonAgent(retriever)
    return _run(
        lambda: agent.run(
            payload.doc_ids,
            aspects=payload.aspects,
            question=payload.question,
            max_chars_per_section=payload.max_chars_per_section,
        ),
        "多文献对比失败",
    )
