"""P2 科研 Agent 路由：精读与多文献对比。"""

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.services.comparison_agent import ASPECTS, ComparisonAgent
from app.services.reading_agent import ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_cache import comparison_result_cache, reading_result_cache

router = APIRouter(
    prefix="/api/agents",
    tags=["research-agents"],
    dependencies=[Depends(get_current_user)],
)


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
    use_cache: bool = Field(True, description="是否读写对比结果缓存；重建/删除文献时自动失效")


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
        cache_query = f"{payload.focus}\n{payload.question}".strip()
        cached = (
            reading_result_cache.get(payload.doc_id, cache_query, payload.mode)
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
                reading_result_cache.put(payload.doc_id, cache_query, payload.mode, result)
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
    if payload.use_cache:
        cached = comparison_result_cache.get(
            payload.doc_ids,
            payload.aspects,
            payload.question,
            payload.max_chars_per_section,
        )
        if cached is not None:
            return cached
    model = get_app_context(request).model
    llm = getattr(model, "llm", None)
    agent = ComparisonAgent(retriever, llm=llm)
    result = _run(
        lambda: agent.run(
            payload.doc_ids,
            aspects=payload.aspects,
            question=payload.question,
            max_chars_per_section=payload.max_chars_per_section,
        ),
        "多文献对比失败",
    )
    if payload.use_cache:
        comparison_result_cache.put(
            payload.doc_ids,
            payload.aspects,
            payload.question,
            payload.max_chars_per_section,
            result,
        )
    return result


@router.post("/comparison/stream")
def stream_comparison_agent(request: Request, payload: ComparisonRequest):
    retriever = _retriever(request)
    if payload.use_cache:
        cached = comparison_result_cache.get(
            payload.doc_ids,
            payload.aspects,
            payload.question,
            payload.max_chars_per_section,
        )
        if cached is not None:
            def _cached_stream():
                yield f"data: {json.dumps({'type': 'matrix', 'data': cached}, ensure_ascii=False)}\n\n"
                done = {
                    "type": "done",
                    "synthesis_mode": cached.get("synthesis_mode") or "extractive",
                    "synthesis_markdown": cached.get("synthesis_markdown") or "",
                    "cached": True,
                }
                yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"

            return StreamingResponse(
                _cached_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

    model = get_app_context(request).model
    llm = getattr(model, "llm", None)
    agent = ComparisonAgent(retriever, llm=llm)

    stream_iter = _run(
        lambda: agent.stream_run(
            payload.doc_ids,
            aspects=payload.aspects,
            question=payload.question,
            max_chars_per_section=payload.max_chars_per_section,
        ),
        "多文献对比失败",
    )
    # 提前拉出第一个事件（matrix），让 400/404 校验错误在开流前以标准 HTTP 状态码返回
    first_event = _run(lambda: next(stream_iter), "多文献对比失败")

    def _event_generator():
        matrix_snapshot = (
            dict(first_event["data"])
            if isinstance(first_event, dict) and isinstance(first_event.get("data"), dict)
            else None
        )
        yield f"data: {json.dumps(first_event, ensure_ascii=False)}\n\n"
        try:
            for event in stream_iter:
                if (
                    payload.use_cache
                    and matrix_snapshot is not None
                    and isinstance(event, dict)
                    and event.get("type") == "done"
                ):
                    final_snapshot = dict(matrix_snapshot)
                    final_snapshot["synthesis_mode"] = event.get("synthesis_mode") or "extractive"
                    final_snapshot["synthesis_markdown"] = event.get("synthesis_markdown") or ""
                    comparison_result_cache.put(
                        payload.doc_ids,
                        payload.aspects,
                        payload.question,
                        payload.max_chars_per_section,
                        final_snapshot,
                    )
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception(exc)
            err = {"type": "error", "message": "综合结论流式生成失败"}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
