"""科研文献知识库管理路由。

接口分层：
- /api/kb/overview          文献库概览（索引规模、存储占用、标签分布）
- /api/kb/documents         文献列表 + 关键词/标签/状态/收藏筛选 + 排序分页
- /api/kb/documents/{id}    单篇详情（元数据 + 章节结构）
- /api/kb/documents/{id}    元数据维护（PATCH）与删除（DELETE）
- /api/kb/documents/{id}/reindex  单篇重建索引
- /api/kb/index-pending     批量补齐未索引文献
- /api/kb/index-report      全库索引一致性扫描（只读）
- /api/kb/repair-index      全库修复缺失索引
- /api/kb/dedupe-enrich     去重、回填元数据并由 LLM 生成/刷新主题标签
- /api/kb/export            文献清单导出（csv/json）
- /api/kb/tags              标签体系查询
- /api/kb/figures/{hash}/{file}  文献内嵌图片访问
"""

import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user, require_admin
from app.api.route_utils import run_action

router = APIRouter(
    prefix="/api/kb",
    tags=["knowledge-base"],
    dependencies=[Depends(get_current_user)],
)

_DOC_HASH_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_FIGURE_FILENAME_RE = re.compile(r"^p[0-9]{1,4}_[0-9]{1,3}\.png$")


class KbDocumentPatch(BaseModel):
    """文献元数据更新请求体。"""

    title: str | None = Field(None, description="文献标题")
    authors: str | None = Field(None, description="作者")
    year: int | None = Field(None, description="发表年份")
    venue: str | None = Field(None, description="期刊或会议")
    tags: list[str] | None = Field(None, description="标签列表")
    note: str | None = Field(None, description="备注")
    favorite: bool | None = Field(None, description="是否收藏")


class KbBatchDeleteRequest(BaseModel):
    """批量删除文献请求体。"""

    doc_ids: list[str] = Field(..., min_length=1, max_length=200, description="待删除文献 ID 列表")
    delete_file: bool = Field(False, description="是否同时删除本地源文件")


@router.get("/overview")
def kb_overview(request: Request):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.overview(context.model),
        "获取知识库概览失败",
    )


@router.get("/tags")
def kb_tags(request: Request):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.list_tags(),
        "获取标签列表失败",
    )


@router.get("/bibtex")
def kb_bibtex(request: Request, doc_hashes: str = ""):
    context = get_app_context(request)
    hashes = [h.strip() for h in (doc_hashes or "").split(",") if h.strip()]

    def _export():
        bibtex, count = context.kb_service.export_bibtex(context.model, hashes or None)
        return {"bibtex": bibtex, "count": count}

    return run_action(_export, "导出 BibTeX 失败")


@router.get("/figures/{doc_hash}/{filename}")
def kb_figure(request: Request, doc_hash: str, filename: str):
    """访问被索引文献的内嵌图片（检索结果附带展示）。"""
    if not _DOC_HASH_RE.match(doc_hash) or not _FIGURE_FILENAME_RE.match(filename):
        raise HTTPException(status_code=404, detail="图片不存在")
    context = get_app_context(request)
    if context.model is None:
        raise HTTPException(status_code=503, detail="模型尚未加载")
    base_dir = (Path(context.model.save_corpus_emb_dir) / "figures").resolve()
    target = (base_dir / doc_hash / filename).resolve()
    if base_dir not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(
        str(target),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/documents")
def kb_list_documents(
    request: Request,
    keyword: str = "",
    tag: str = "",
    status: str = "",
    sort: str = "updated_desc",
    page: int = 1,
    page_size: int = 20,
    favorite: bool = False,
):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.list_documents(
            context.model,
            keyword=keyword,
            tag=tag,
            status=status,
            sort=sort,
            page=page,
            page_size=page_size,
            favorite=favorite,
        ),
        "获取文献列表失败",
    )


@router.get("/documents/{doc_id}")
def kb_document_detail(request: Request, doc_id: str):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.get_document(context.model, doc_id),
        "获取文献详情失败",
    )


@router.api_route("/documents/{doc_id}/pdf", methods=["GET", "HEAD"])
def kb_document_pdf(request: Request, doc_id: str):
    """安全返回知识库文献原 PDF，供前端引用抽屉按页跳转预览（支持 Range 流式加载）。"""
    if not _DOC_HASH_RE.match(str(doc_id or "").strip().lower()):
        raise HTTPException(status_code=404, detail="文献不存在")
    context = get_app_context(request)
    if context.model is None:
        raise HTTPException(status_code=503, detail="模型尚未加载")
    detail = run_action(
        lambda: context.kb_service.get_document(context.model, doc_id),
        "获取文献 PDF 失败",
    )
    file_path = (detail.get("document") or {}).get("file_path")
    if not file_path:
        raise HTTPException(status_code=404, detail="原 PDF 文件不存在")
    corpus_root = Path(context.kb_service.corpus_dir).resolve()
    target = Path(file_path).resolve()
    if (
        corpus_root not in target.parents
        or not target.is_file()
        or target.suffix.lower() != ".pdf"
    ):
        raise HTTPException(status_code=404, detail="原 PDF 文件不存在")
    return FileResponse(
        str(target),
        media_type="application/pdf",
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "private, max-age=3600",
        },
    )


@router.patch("/documents/{doc_id}")
def kb_update_document(request: Request, doc_id: str, payload: KbDocumentPatch):
    context = get_app_context(request)
    patch = payload.model_dump(exclude_unset=True)
    return run_action(
        lambda: context.kb_service.update_document(context.model, doc_id, patch),
        "更新文献元数据失败",
    )


@router.delete("/documents/{doc_id}", dependencies=[Depends(require_admin)])
def kb_delete_document(request: Request, doc_id: str, delete_file: bool = False):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.delete_document(
            context.model,
            context.rag_lock,
            doc_id,
            delete_file=delete_file,
        ),
        "删除文献失败",
    )


@router.post("/documents/batch-delete", dependencies=[Depends(require_admin)])
def kb_batch_delete_documents(request: Request, payload: KbBatchDeleteRequest):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.batch_delete_documents(
            context.model,
            context.rag_lock,
            payload.doc_ids,
            delete_file=payload.delete_file,
        ),
        "批量删除文献失败",
    )


@router.post("/documents/{doc_id}/reindex")
def kb_reindex_document(request: Request, doc_id: str):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.reindex_document(
            context.model,
            context.rag_lock,
            doc_id,
        ),
        "重建文献索引失败",
    )


@router.post("/index-pending")
def kb_index_pending(request: Request):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.index_pending(context.model, context.rag_lock),
        "补齐文献索引失败",
    )


@router.get("/index-report")
def kb_index_report(request: Request):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.index_report(context.model),
        "扫描索引一致性失败",
    )


@router.post("/repair-index", dependencies=[Depends(require_admin)])
def kb_repair_index(request: Request, dry_run: bool = False):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.repair_index(
            context.model,
            context.rag_lock,
            dry_run=dry_run,
        ),
        "修复文献索引失败",
    )


@router.post("/dedupe-enrich", dependencies=[Depends(require_admin)])
def kb_dedupe_enrich(request: Request, delete_duplicates: bool = True):
    context = get_app_context(request)
    return run_action(
        lambda: context.kb_service.dedupe_and_enrich(
            context.model,
            context.rag_lock,
            delete_duplicates=delete_duplicates,
        ),
        "去重并补元数据失败",
    )


@router.get("/export")
def kb_export(request: Request, format: str = "csv"):
    context = get_app_context(request)

    def _export() -> Response:
        content, media_type, filename = context.kb_service.export_payload(context.model, format)
        return Response(
            content=content.encode("utf-8"),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return run_action(_export, "导出文献清单失败")
