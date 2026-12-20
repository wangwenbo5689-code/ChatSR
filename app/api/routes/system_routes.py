
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user, require_admin
from app.core.skill_registry import default_skill_registry
from app.services.llm_settings_service import (
    LlmSettingsError,
    apply_llm_profile,
    delete_llm_profile,
    list_available_llm_models,
    read_llm_settings,
    test_llm_connection,
    update_llm_settings,
)
from app.services.model_settings_service import (
    apply_embedding_profile,
    apply_rerank_profile,
    delete_embedding_profile,
    delete_rerank_profile,
    read_embedding_settings,
    read_rerank_settings,
    test_embedding_connection,
    test_rerank_connection,
    update_embedding_settings,
    update_rerank_settings,
)

router = APIRouter()

_LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _require_local_request(request: Request) -> None:
    """单机无认证模式下限制仅本机访问；开启多用户认证后由 require_admin 鉴权。"""
    state = getattr(request.app, "state", None)
    context = getattr(state, "context", None)
    if context is not None and getattr(getattr(context, "config", None), "auth_enabled", False):
        return
    client_host = request.client.host if request.client else ""
    if client_host not in _LOCAL_CLIENT_HOSTS:
        raise HTTPException(status_code=403, detail="LLM 设置仅允许在本机访问")
    for header in ("x-forwarded-for", "x-real-ip"):
        forwarded = (request.headers.get(header) or "").split(",")[0].strip()
        if forwarded and forwarded not in _LOCAL_CLIENT_HOSTS:
            raise HTTPException(status_code=403, detail="LLM 设置仅允许在本机直连访问")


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


class EmbeddingSettingsPayload(BaseModel):
    embedding_provider: str = Field("api", description="api 或 local")
    embedding_model_name: str = Field(..., description="嵌入模型名或本地路径")
    embedding_api_base_url: str = Field("", description="Embedding API Base URL")
    embedding_api_key: str | None = Field(None, description="API Key；留空沿用当前密钥")
    embedding_api_timeout: int = Field(60, ge=5, le=300, description="超时秒数")
    embedding_batch_size: int = Field(16, ge=1, le=64, description="编码批大小")
    profile_id: str | None = Field(None, description="编辑已有配置时传入")
    profile_name: str | None = Field(None, description="配置名称")
    apply: bool = Field(True, description="保存后是否立即热应用")


class RerankSettingsPayload(BaseModel):
    rerank_provider: str = Field("api", description="api、local 或 none")
    rerank_api_model: str = Field("", description="API 重排模型名")
    rerank_model_name: str = Field("", description="本地重排模型路径")
    rerank_api_base_url: str = Field("", description="Rerank API Base URL")
    rerank_api_key: str | None = Field(None, description="API Key；留空沿用当前密钥")
    rerank_api_timeout: int = Field(30, ge=5, le=300, description="超时秒数")
    profile_id: str | None = Field(None, description="编辑已有配置时传入")
    profile_name: str | None = Field(None, description="配置名称")
    apply: bool = Field(True, description="保存后是否立即热应用")


class SkillUpsertPayload(BaseModel):
    id: str = Field(..., min_length=2, max_length=49, description="技能 ID（小写字母、数字、连字符或下划线）")
    name: str = Field(..., min_length=1, max_length=80, description="技能名称")
    short_label: str = Field("", max_length=24, description="简短标签")
    description: str = Field("", max_length=300, description="技能简介")
    recommended_modes: list[str] = Field(default_factory=list, description="推荐模式")
    temperature_hint: float | None = Field(None, ge=0.0, le=1.5, description="推荐温度")
    prompt: str = Field(..., min_length=1, description="技能系统提示词正文（Markdown）")
    enabled: bool = Field(True, description="是否启用")


class SkillTogglePayload(BaseModel):
    enabled: bool = Field(..., description="是否启用")


@router.get("/api/skills", dependencies=[Depends(get_current_user)])
def list_skills(include_prompt: bool = False, include_disabled: bool = False):
    """列出科研写作、审稿与选题技能。"""
    return {
        "skills": default_skill_registry.list_skills(
            include_prompt=include_prompt,
            include_disabled=include_disabled,
        )
    }


@router.post("/api/skills", dependencies=[Depends(require_admin)])
def create_skill(payload: SkillUpsertPayload, request: Request):
    """新增或覆盖保存一条科研技能。"""
    _require_local_request(request)
    try:
        saved = default_skill_registry.save_skill(
            skill_id=payload.id,
            name=payload.name,
            short_label=payload.short_label,
            description=payload.description,
            recommended_modes=payload.recommended_modes,
            temperature_hint=payload.temperature_hint,
            prompt=payload.prompt,
            enabled=payload.enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "skill": saved.to_dict(include_prompt=True),
        "skills": default_skill_registry.list_skills(include_prompt=True, include_disabled=True),
    }


@router.put("/api/skills/{skill_id}", dependencies=[Depends(require_admin)])
def update_skill(skill_id: str, payload: SkillUpsertPayload, request: Request):
    """更新指定 ID 的科研技能。"""
    _require_local_request(request)
    try:
        saved = default_skill_registry.save_skill(
            skill_id=skill_id,
            name=payload.name,
            short_label=payload.short_label,
            description=payload.description,
            recommended_modes=payload.recommended_modes,
            temperature_hint=payload.temperature_hint,
            prompt=payload.prompt,
            enabled=payload.enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "skill": saved.to_dict(include_prompt=True),
        "skills": default_skill_registry.list_skills(include_prompt=True, include_disabled=True),
    }


@router.patch("/api/skills/{skill_id}/toggle", dependencies=[Depends(require_admin)])
def toggle_skill(skill_id: str, payload: SkillTogglePayload, request: Request):
    """启用或停用指定科研技能。"""
    _require_local_request(request)
    try:
        saved = default_skill_registry.set_enabled(skill_id, payload.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "skill": saved.to_dict(include_prompt=True),
        "skills": default_skill_registry.list_skills(include_prompt=True, include_disabled=True),
    }


@router.delete("/api/skills/{skill_id}", dependencies=[Depends(require_admin)])
def delete_skill(skill_id: str, request: Request):
    """删除指定科研技能。"""
    _require_local_request(request)
    try:
        deleted = default_skill_registry.delete_skill(skill_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="技能不存在")
    return {
        "deleted": True,
        "skills": default_skill_registry.list_skills(include_prompt=True, include_disabled=True),
    }


@router.post("/api/skills/reload", dependencies=[Depends(require_admin)])
def reload_skills(request: Request):
    """重新扫描 skills 目录下的 SKILL.md 文件。"""
    _require_local_request(request)
    default_skill_registry.reload()
    return {
        "skills": default_skill_registry.list_skills(include_prompt=True, include_disabled=True)
    }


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
        try:
            if hasattr(context.model.hierarchical_retriever, "get_embedding_status"):
                details["embedding"] = context.model.hierarchical_retriever.get_embedding_status()
        except Exception:
            pass
    if context.embedding_service is not None and hasattr(
        context.embedding_service, "get_bootstrap_status"
    ):
        details["corpus_bootstrap"] = context.embedding_service.get_bootstrap_status()

    return {
        "ok": model_loaded and corpus_service_ok and session_store_ok,
        "checks": {
            "model_loaded": model_loaded,
            "corpus_service_ok": corpus_service_ok,
            "session_store_ok": session_store_ok,
        },
        "details": details,
    }


@router.get("/api/system/config", dependencies=[Depends(get_current_user)])
def system_config(request: Request):
    context = get_app_context(request)
    return {
        "generation_limits": context.config.generation_limits,
        "retrieval_strategy": context.config.retrieval_strategy,
    }


@router.get("/api/system/llm/models", dependencies=[Depends(get_current_user)])
def get_available_llm_models(request: Request):
    """列出可供对话切换的模型档案与已注册适配器（不含敏感密钥）。"""
    return list_available_llm_models(get_app_context(request))


@router.get("/api/system/llm", dependencies=[Depends(require_admin)])
def get_llm_settings(request: Request):
    """读取 LLM API 设置；API Key 只返回掩码。"""
    _require_local_request(request)
    return read_llm_settings(get_app_context(request))


@router.patch("/api/system/llm", dependencies=[Depends(require_admin)])
def patch_llm_settings(payload: LlmSettingsPayload, request: Request):
    """保存一条 LLM 配置；apply=true 时同时热应用。"""
    _require_local_request(request)
    try:
        return update_llm_settings(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/llm/profiles/{profile_id}/apply", dependencies=[Depends(require_admin)])
def apply_llm_settings_profile(profile_id: str, request: Request):
    """把指定配置档案应用到当前运行时。"""
    _require_local_request(request)
    try:
        return apply_llm_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/system/llm/profiles/{profile_id}", dependencies=[Depends(require_admin)])
def delete_llm_settings_profile(profile_id: str, request: Request):
    """删除指定配置档案，不强制切换当前运行时。"""
    _require_local_request(request)
    try:
        return delete_llm_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/llm/test", dependencies=[Depends(require_admin)])
def test_llm_settings(payload: LlmSettingsPayload, request: Request):
    """按提交配置发起一次极短请求，验证模型服务连通性；不保存配置。"""
    _require_local_request(request)
    try:
        return test_llm_connection(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/system/embedding", dependencies=[Depends(require_admin)])
def get_embedding_settings(request: Request):
    """读取嵌入模型 API 设置；API Key 只返回掩码。"""
    _require_local_request(request)
    return read_embedding_settings(get_app_context(request))


@router.patch("/api/system/embedding", dependencies=[Depends(require_admin)])
def patch_embedding_settings(payload: EmbeddingSettingsPayload, request: Request):
    """保存嵌入模型设置；apply=true 时热替换运行时。"""
    _require_local_request(request)
    try:
        return update_embedding_settings(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/embedding/profiles/{profile_id}/apply", dependencies=[Depends(require_admin)])
def apply_embedding_settings_profile(profile_id: str, request: Request):
    """把指定嵌入模型配置档案应用到当前运行时。"""
    _require_local_request(request)
    try:
        return apply_embedding_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/system/embedding/profiles/{profile_id}", dependencies=[Depends(require_admin)])
def delete_embedding_settings_profile(profile_id: str, request: Request):
    """删除指定嵌入模型配置档案。"""
    _require_local_request(request)
    try:
        return delete_embedding_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/embedding/test", dependencies=[Depends(require_admin)])
def test_embedding_settings(payload: EmbeddingSettingsPayload, request: Request):
    """验证 Embedding API 连通性；不保存配置。"""
    _require_local_request(request)
    try:
        return test_embedding_connection(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/system/rerank", dependencies=[Depends(require_admin)])
def get_rerank_settings(request: Request):
    """读取重排模型 API 设置；API Key 只返回掩码。"""
    _require_local_request(request)
    return read_rerank_settings(get_app_context(request))


@router.patch("/api/system/rerank", dependencies=[Depends(require_admin)])
def patch_rerank_settings(payload: RerankSettingsPayload, request: Request):
    """保存重排模型设置；apply=true 时热替换运行时。"""
    _require_local_request(request)
    try:
        return update_rerank_settings(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/rerank/profiles/{profile_id}/apply", dependencies=[Depends(require_admin)])
def apply_rerank_settings_profile(profile_id: str, request: Request):
    """把指定重排模型配置档案应用到当前运行时。"""
    _require_local_request(request)
    try:
        return apply_rerank_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/system/rerank/profiles/{profile_id}", dependencies=[Depends(require_admin)])
def delete_rerank_settings_profile(profile_id: str, request: Request):
    """删除指定重排模型配置档案。"""
    _require_local_request(request)
    try:
        return delete_rerank_profile(get_app_context(request), profile_id)
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/system/rerank/test", dependencies=[Depends(require_admin)])
def test_rerank_settings(payload: RerankSettingsPayload, request: Request):
    """验证 Rerank API 连通性；不保存配置。"""
    _require_local_request(request)
    try:
        return test_rerank_connection(get_app_context(request), payload.model_dump())
    except LlmSettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
