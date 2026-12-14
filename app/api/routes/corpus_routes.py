"""本地语料文件列表与同步/异步上传路由。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.api.route_utils import run_action
from app.services.auth_service import AuthUser
from app.services.upload_job_manager import BufferedUpload

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.get("/api/corpus/files")
def list_local_corpus_files(request: Request):
    context = get_app_context(request)
    files = context.corpus_service.list_local_corpus_items()
    return {
        "count": len(files),
        "files": files,
    }


@router.post("/api/upload")
def upload_files(
    request: Request,
    files: list[UploadFile] = File(...),
):
    context = get_app_context(request)

    def _ingest():
        result = context.corpus_service.ingest_uploads(
            files=files,
            model=context.model,
            rag_lock=context.rag_lock,
        )
        context.kb_service.invalidate_storage_cache()
        return result

    return run_action(_ingest, "上传文件失败")


@router.post("/api/upload/async")
async def upload_files_async(
    request: Request,
    files: list[UploadFile] = File(...),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    buffered: list[BufferedUpload] = []
    for item in files:
        raw = await item.read()
        buffered.append(BufferedUpload(item.filename or "upload.pdf", raw))
    return context.upload_job_manager.start_job(
        corpus_service=context.corpus_service,
        kb_service=context.kb_service,
        model=context.model,
        rag_lock=context.rag_lock,
        buffered=buffered,
        owner_id=user.user_id,
    )


@router.get("/api/upload/jobs/{job_id}")
def get_upload_job(
    request: Request,
    job_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    job = context.upload_job_manager.get_job(job_id, owner_id=user.user_id)
    if job is None:
        raise HTTPException(status_code=404, detail="上传任务不存在")
    return {"ok": True, **job}
