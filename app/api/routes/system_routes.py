
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.services.llm_settings_service import (
    LlmSettingsError,
    apply_llm_profile,
    delete_llm_profile,
    read_llm_settings,
    test_llm_connection,
    update_llm_settings,
)

router = APIRouter()

_LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _require_local_request(request: Request) -> None:
    """LLM 写入/测试会触达外部服务与密钥，只允许本机页面调用。"""
    client_host = request.client.host if request.client else ""
    if client_host not in _LOCAL_CLIENT_HOSTS:
        raise HTTPException(status_code=403, detail="LLM 设置仅允许在本机访问")


class LlmSettingsPayload(BaseModel):
    gen_model_type: str = Field("deepseek", description="API 模型类型")
    gen_model_name: str = Field(..., description="模型名，例如 deepseek-chat")
    api_protocol: str = Field("openai", description="openai 或 anthropic")
    api_base_url: str = Field(..., description="API Base URL")
    api_key: str | None = Field(None, description="API Key；留空时沿用当前或档案密钥")
    api_timeout: int = Field(120, ge=5, le=600, description="请求超时秒数")
    api_version: str = Field("", description="Anthropic API 版本")
    profile_id: str | None = Field(None, description="编辑已有配置时传入")
    profile_name: str | None = Field(None, description="配置名称")
    apply: bool = Field(True, description="保存后是否立即应用到运行时")


@router.get("/api/health")
def health(request: Request):
    """
    健康检查

    返回内容：
    - ok: 整体健康状态（所有检查通过才为 true）
    - checks: 各组件详细状态
        - model: 模型加载状态
        - corpus_service: 语料服务状态
        - session_store: 会话存储状态
    - details: 额外详细信息
    """
    context = get_app_context(request)

    model_loaded = context.model is not None
    corpus_service_ok = context.corpus_service is not None
    session_store_ok = context.session_store is not None

    details = {}
    if model_loaded and context.model is not None:
        try:
            details["chunk_count"] = context.model.hierarchical_retriever.get_index_counts().get(
                "element", 0
            )
        except Exception:
            details["chunk_count"] = "unknown"

    return {
        "ok": model_loaded and corpus_service_ok and session_store_ok,
        "checks": {
            "model_loaded": model_loaded,
            "corpus_service_ok": corpus_service_ok,
            "session_store_ok": session_store_ok,
        },
        "details": details,
    }


@router.get("/api/system/config")
def system_config(request: Request):
    context = get_app_context(request)
    return {
        "generation_limits": context.config.generation_limits,
        "retrieval_strategy": context.config.retrieval_strategy,
    }


@router.get("/api/system/llm")
def get_llm_settings(request: Request):
    """读取 LLM API 设置；API Key 只返回掩码。"""
    return read_llm_settings(get_app_context(request))


@router.patch("/api/system/llm")
def patch_llm_settings(payload: LlmSettingsPayload, request: Request):
    """保存一条 LLM 配置；apply=true 时同时热应用。"""
    _require_local_request(request)
    try:
        return update_llm_settings(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/llm/profiles/{profile_id}/apply")
def apply_llm_settings_profile(profile_id: str, request: Request):
    """把指定配置档案应用到当前运行时。"""
    _require_local_request(request)
    try:
        return apply_llm_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/system/llm/profiles/{profile_id}")
def delete_llm_settings_profile(profile_id: str, request: Request):
    """删除指定配置档案，不强制切换当前运行时。"""
    _require_local_request(request)
    try:
        return delete_llm_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/llm/test")
def test_llm_settings(payload: LlmSettingsPayload, request: Request):
    """按提交配置发起一次极短请求，验证模型服务连通性；不保存配置。"""
    _require_local_request(request)
    try:
        return test_llm_connection(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
