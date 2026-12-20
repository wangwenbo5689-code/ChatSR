"""联网学术文献检索与一键下载入库路由。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.services.auth_service import AuthUser
from app.services.online_paper_search import (
    OnlinePaperSearchError,
    download_online_paper_pdf,
    search_online_papers,
)
from app.services.upload_job_manager import BufferedUpload

router = APIRouter(dependencies=[Depends(get_current_user)])


class OnlineImportRequest(BaseModel):
    pdf_url: str = Field(..., min_length=1, description="论文 PDF 直链")
    title: str = Field("", description="论文标题（用于生成文件名）")


@router.get("/api/online/search")
def online_search(
    q: str = Query(..., min_length=1, max_length=300, description="学术检索关键词"),
    sources: str = Query("arxiv,openalex,crossref", description="逗号分隔数据源"),
    limit: int = Query(8, ge=1, le=20, description="返回最大条数"),
    year_from: int | None = Query(None, ge=1900, le=2100, description="起始发表年份"),
):
    src_list = [s.strip().lower() for s in str(sources or "").split(",") if s.strip()]
    try:
        return search_online_papers(
            q,
            sources=src_list or ["arxiv", "openalex", "crossref"],
            limit=limit,
            year_from=year_from,
        )
    except OnlinePaperSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/online/import")
def online_import(
    request: Request,
    body: OnlineImportRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    try:
        raw_pdf, filename = download_online_paper_pdf(
            body.pdf_url,
            title=body.title,
        )
    except OnlinePaperSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = context.upload_job_manager.start_job(
        corpus_service=context.corpus_service,
        kb_service=context.kb_service,
        model=context.model,
        rag_lock=context.rag_lock,
        buffered=[BufferedUpload(filename, raw_pdf)],
        owner_id=user.user_id,
    )
    return {"ok": True, "filename": filename, **job}
