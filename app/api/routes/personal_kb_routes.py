"""个人知识库（个人笔记、技术文稿与个人资料）管理与检索路由。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.api.route_utils import run_action
from app.services.auth_service import AuthUser

router = APIRouter(prefix="/api/personal-kb", tags=["personal-knowledge-base"])


class PersonalNoteCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)
    category: str = Field("通用笔记", max_length=32)
    tags: list[str] = Field(default_factory=list)


class PersonalDocPatch(BaseModel):
    title: str | None = Field(None, max_length=120)
    content: str | None = None
    category: str | None = Field(None, max_length=32)
    tags: list[str] | None = None


class PersonalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(6, ge=1, le=20)
    category: str = ""
    doc_ids: list[str] = Field(default_factory=list)


@router.get("/overview")
def personal_kb_overview(request: Request, user: AuthUser = Depends(get_current_user)):
    context = get_app_context(request)
    return run_action(
        lambda: context.personal_kb_service.overview(context.model, user_id=user.user_id),
        "获取个人知识库概览失败",
    )


@router.get("/documents")
def personal_kb_documents(
    request: Request,
    keyword: str = "",
    category: str = "",
    tag: str = "",
    page: int = 1,
    page_size: int = 50,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    return run_action(
        lambda: context.personal_kb_service.list_documents(
            keyword=keyword,
            category=category,
            tag=tag,
            page=page,
            page_size=page_size,
            user_id=user.user_id,
        ),
        "获取个人知识库列表失败",
    )


@router.get("/documents/{doc_id}")
def personal_kb_document_detail(
    request: Request,
    doc_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    return run_action(
        lambda: {"document": context.personal_kb_service.get_document(doc_id, user_id=user.user_id)},
        "获取个人资料详情失败",
        key_error_detail="未找到该个人资料",
    )


@router.post("/notes")
def personal_kb_create_note(
    request: Request,
    payload: PersonalNoteCreate,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    try:
        doc = context.personal_kb_service.create_note(
            context.model,
            title=payload.title,
            content=payload.content,
            category=payload.category,
            tags=payload.tags,
            user_id=user.user_id,
        )
        return {"ok": True, "document": doc}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/upload")
def personal_kb_upload(
    request: Request,
    files: list[UploadFile] = File(...),
    category: str = Form("个人资料"),
    tags_json: str = Form(""),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    created: list[dict] = []
    errors: list[str] = []
    for file in files:
        try:
            raw = file.file.read(context.config.max_file_size_mb * 1024 * 1024 + 1)
            if len(raw) > context.config.max_file_size_mb * 1024 * 1024:
                errors.append(f"{file.filename}: 文件超过大小限制")
                continue
            doc = context.personal_kb_service.upload_file(
                context.model,
                filename=file.filename or "note.txt",
                raw_bytes=raw,
                category=category,
                tags=tags_json,
                user_id=user.user_id,
            )
            created.append(doc)
        except (ValueError, RuntimeError) as exc:
            errors.append(f"{file.filename}: {exc}")
        finally:
            file.file.close()
    if not created and errors:
        raise HTTPException(status_code=400, detail="；".join(errors))
    return {"ok": True, "created": created, "errors": errors}


@router.patch("/documents/{doc_id}")
def personal_kb_update(
    request: Request,
    doc_id: str,
    payload: PersonalDocPatch,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    return run_action(
        lambda: {
            "ok": True,
            "document": context.personal_kb_service.update_document(
                context.model,
                doc_id,
                title=payload.title,
                content=payload.content,
                category=payload.category,
                tags=payload.tags,
                user_id=user.user_id,
            ),
        },
        "更新个人资料失败",
        key_error_detail="未找到该个人资料",
    )


@router.delete("/documents/{doc_id}")
def personal_kb_delete(
    request: Request,
    doc_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    deleted = context.personal_kb_service.delete_document(
        context.model, doc_id, user_id=user.user_id
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="未找到该个人资料")
    return {"ok": True, "deleted": True}


@router.post("/documents/{doc_id}/reindex")
def personal_kb_reindex(
    request: Request,
    doc_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    return run_action(
        lambda: {
            "ok": True,
            "document": context.personal_kb_service.reindex_document(
                context.model, doc_id, user_id=user.user_id
            ),
        },
        "重建个人资料索引失败",
        key_error_detail="未找到该个人资料",
    )


@router.post("/search")
def personal_kb_search(
    request: Request,
    payload: PersonalSearchRequest,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    return run_action(
        lambda: {
            "hits": context.personal_kb_service.search(
                context.model,
                payload.query,
                top_k=payload.top_k,
                category=payload.category,
                doc_ids=payload.doc_ids or None,
                user_id=user.user_id,
            )
        },
        "检索个人知识库失败",
    )
