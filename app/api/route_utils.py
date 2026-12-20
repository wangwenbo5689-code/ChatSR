from fastapi import HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from app.core.rag_defaults import default_generation_limits


def require_non_empty_text(value: str, detail: str) -> str:
    text = (value or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail=detail)
    return text


def require_valid_identifier(value: str, validator, detail: str) -> str:
    if not validator(value):
        raise HTTPException(status_code=400, detail=detail)
    return value


def require_text_max_length(
    value: str,
    max_length: int,
    empty_detail: str,
    *,
    too_long_detail: str | None = None,
) -> str:
    text = require_non_empty_text(value, empty_detail)
    if len(text) > max_length:
        raise HTTPException(
            status_code=400,
            detail=too_long_detail or f"长度不能超过{max_length}个字符",
        )
    return text


def run_action(
    action,
    error_detail: str,
    *,
    status_code: int = 500,
    key_error_detail: str | None = None,
):
    try:
        return action()
    except HTTPException:
        raise
    except KeyError as exc:
        if key_error_detail is not None:
            raise HTTPException(status_code=404, detail=key_error_detail) from exc
        raise
    except Exception as exc:
        logger.exception(exc)
        raise HTTPException(status_code=status_code, detail=error_detail) from exc


def clamp_generation_params(
    *,
    max_length,
    context_len,
    temperature,
    limits,
):
    """将生成参数钳制在配置限制范围内。

    对 None 值用默认值填充，超出边界时裁剪到合法范围内。
    不抛出异常，由 Pydantic 模型在前置层完成校验。
    """
    defaults = default_generation_limits()
    defaults.update(limits or {})

    max_length = int(max_length or defaults["max_length_default"])
    context_len = int(context_len or defaults["context_len_default"])
    temperature = float(temperature if temperature is not None else defaults["temperature_default"])

    max_length = max(
        int(defaults["max_length_min"]), min(max_length, int(defaults["max_length_max"]))
    )
    context_len = max(
        int(defaults["context_len_min"]), min(context_len, int(defaults["context_len_max"]))
    )
    temperature = max(
        float(defaults["temperature_min"]), min(temperature, float(defaults["temperature_max"]))
    )
    return max_length, context_len, temperature


def parse_selected_doc_paths(doc_paths_json, corpus_service):
    """解析并验证用户选择的文档路径列表。

    从 JSON 字符串解析出文档路径，并与本地语料文件交叉比对，
    过滤掉不存在的路径。
    """
    import json

    try:
        selected = json.loads(doc_paths_json or "[]")
    except json.JSONDecodeError:
        return []

    if not isinstance(selected, list):
        return []

    local_files = set(corpus_service.list_local_corpus_files())
    return [path for path in selected if isinstance(path, str) and path in local_files]


def parse_scope_tags(tags_json) -> list[str]:
    """解析检索范围标签（JSON 数组或逗号分隔文本）。"""
    import json

    raw = (tags_json or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        return [str(item).strip() for item in parsed if str(item).strip()]
    return [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]


class ChatStreamForm(BaseModel):
    """聊天流式请求的表单参数模型"""

    message: str = Field(..., min_length=1, description="用户消息")
    session_id: str = Field(..., min_length=1, description="会话ID")
    max_length: int | None = Field(None, ge=1, description="最大生成长度")
    context_len: int | None = Field(None, ge=1, description="上下文长度")
    temperature: float | None = Field(None, ge=0, description="温度参数")
    selected_doc_paths_json: str = Field("[]", description="选中文档路径 JSON")
    scope_tags_json: str = Field("[]", description="检索范围标签（JSON 数组）")
    scope_year_from: int | None = Field(None, ge=0, description="检索范围起始年份")
    scope_year_to: int | None = Field(None, ge=0, description="检索范围结束年份")
    scope_favorite_only: bool = Field(False, description="仅检索已收藏文献")
    attachment_id: str | None = Field(None, description="对话附件 ID；提供时绕过知识库检索")
    kb_retrieval_enabled: bool = Field(
        True, description="是否开启知识库检索；关闭时只用模型与会话记忆回答"
    )
    deep_mode: bool = Field(
        False, description="是否开启深度推导模式（单篇自主多步翻阅章节与公式表格）"
    )
    compare_mode: bool = Field(
        False, description="是否强制触发多文献六维对比 Agent（选中 2-5 篇文献时生效）"
    )
    comparison_aspects_json: str = Field("[]", description="可选：指定对比维度 JSON 数组")
    skill_id: str | None = Field(None, description="可选：激活的科研写作/审稿技能 ID")
    kb_source: str = Field(
        "literature",
        description="检索数据源：literature（科研文献库）/ personal（个人知识库）/ both（双库联合）",
    )
    model_profile_id: str | None = Field(None, description="可选：本轮对话使用的模型配置档案 ID")
    model_name: str | None = Field(None, description="可选：覆盖该适配器下的具体模型 ID")
    thinking_enabled: bool | None = Field(None, description="可选：是否开启深度思考 thinking")
    reasoning_effort: str | None = Field(None, description="可选：推理强度 low / medium / high")
    web_search_enabled: bool = Field(False, description="可选：是否允许联网检索学术文献")
