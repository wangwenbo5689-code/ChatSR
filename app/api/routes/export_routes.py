"""Markdown 与 Word (.docx) 文档及会话导出路由。"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.services.auth_service import AuthUser
from app.services.export_service import (
    build_content_disposition,
    markdown_to_docx_bytes,
    sanitize_filename,
    session_to_markdown,
)

router = APIRouter(prefix="/api", tags=["export"])

_DOCX_MEDIA_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


class ExportDocumentRequest(BaseModel):
    """通用 Markdown / Word 导出请求体。"""

    markdown: str = Field(..., min_length=1, description="待导出的 Markdown 内容")
    format: Literal["md", "docx"] = Field("docx", description="导出格式：md 或 docx")
    title: str = Field("", description="可选文档标题")
    filename: str = Field("", description="可选文件名（不含扩展名亦可）")


def _export_response(
    markdown_text: str,
    fmt: Literal["md", "docx"],
    *,
    title: str = "",
    filename: str = "",
) -> Response:
    base_name = filename or title or "chatsr-export"
    out_name = sanitize_filename(base_name, fmt)
    headers = {"Content-Disposition": build_content_disposition(out_name)}
    if fmt == "md":
        content = (markdown_text or "").strip()
        if title.strip() and not content.lstrip().startswith("# "):
            content = f"# {title.strip()}\n\n{content}" if content else f"# {title.strip()}"
        return Response(
            content=(content + "\n").encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers=headers,
        )
    docx_bytes = markdown_to_docx_bytes(markdown_text, title=title)
    return Response(content=docx_bytes, media_type=_DOCX_MEDIA_TYPE, headers=headers)


@router.post("/export/document")
def export_document(
    payload: ExportDocumentRequest,
    _user: AuthUser = Depends(get_current_user),
):
    return _export_response(
        payload.markdown,
        payload.format,
        title=payload.title,
        filename=payload.filename,
    )


@router.get("/sessions/{session_id}/export")
def export_session(
    request: Request,
    session_id: str,
    format: Literal["md", "docx"] = Query("docx"),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    if user.user_id:
        get_row = getattr(context.session_store, "get_session_row", None)
        if callable(get_row):
            row = get_row(session_id)
            if row is None or not context.session_store.is_owned_by(row, user.user_id):
                raise HTTPException(status_code=404, detail="会话不存在")
    session = context.session_store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    md_text = session_to_markdown(session)
    return _export_response(
        md_text,
        format,
        title="",
        filename=str(session.get("title") or "chatsr-session"),
    )
