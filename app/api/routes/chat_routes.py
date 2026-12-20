import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import StreamingResponse
from loguru import logger

from app.api.app_context import get_app_context
from app.api.auth_deps import get_current_user
from app.api.route_utils import (
    ChatStreamForm,
    clamp_generation_params,
    parse_scope_tags,
    parse_selected_doc_paths,
    require_non_empty_text,
    require_valid_identifier,
)
from app.core.chains import Chains
from app.core.intent_classifier import classify_intent
from app.core.mode_registry import ModeContext, default_mode_registry
from app.core.skill_registry import default_skill_registry
from app.services.auth_service import AuthUser
from app.services.chat_attachment_service import ChatAttachmentError
from app.services.comparison_agent import ASPECTS, ComparisonAgent
from app.services.comparison_chat import detect_comparison_intent
from app.services.llm_settings_service import resolve_llm_for_profile
from app.services.reading_agent import ReadingAgent
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_cache import comparison_result_cache, reading_result_cache
from app.services.reading_chat import detect_reading_intent
from app.services.research_agent import UnifiedResearchAgent
from app.services.scope_resolver import resolve_mentioned_papers
from app.services.scope_selector import llm_select_papers

router = APIRouter()


def _build_chat_stream_form(
    message: str = Form(...),
    session_id: str = Form(...),
    max_length: int | None = Form(None),
    context_len: int | None = Form(None),
    temperature: float | None = Form(None),
    selected_doc_paths_json: str = Form("[]"),
    scope_tags_json: str = Form("[]"),
    scope_year_from: int | None = Form(None),
    scope_year_to: int | None = Form(None),
    scope_favorite_only: bool = Form(False),
    attachment_id: str | None = Form(None),
    kb_retrieval_enabled: bool = Form(True),
    deep_mode: bool = Form(False),
    compare_mode: bool = Form(False),
    comparison_aspects_json: str = Form("[]"),
    skill_id: str | None = Form(None),
    kb_source: str = Form("literature"),
    model_profile_id: str | None = Form(None),
    model_name: str | None = Form(None),
    thinking_enabled: bool | None = Form(None),
    reasoning_effort: str | None = Form(None),
    web_search_enabled: bool = Form(False),
) -> ChatStreamForm:
    return ChatStreamForm(
        message=message,
        session_id=session_id,
        max_length=max_length,
        context_len=context_len,
        temperature=temperature,
        selected_doc_paths_json=selected_doc_paths_json,
        scope_tags_json=scope_tags_json,
        scope_year_from=scope_year_from,
        scope_year_to=scope_year_to,
        scope_favorite_only=scope_favorite_only,
        attachment_id=attachment_id,
        kb_retrieval_enabled=kb_retrieval_enabled,
        deep_mode=deep_mode,
        compare_mode=compare_mode,
        comparison_aspects_json=comparison_aspects_json,
        skill_id=skill_id,
        kb_source=kb_source,
        model_profile_id=model_profile_id,
        model_name=model_name,
        thinking_enabled=thinking_enabled,
        reasoning_effort=reasoning_effort,
        web_search_enabled=web_search_enabled,
    )


class _ModelLlmOverrideProxy:
    """按单次请求覆盖 model.llm 与 model.chains，避免并发请求互相污染全局运行时。"""

    def __init__(self, base_model: Any, llm: Any) -> None:
        self._base = base_model
        self.llm = llm
        self.chains = Chains(llm)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def _raise_attachment_error(exc: ChatAttachmentError):
    raise HTTPException(status_code=exc.status_code, detail=str(exc))


@router.post("/api/chat/attachments")
def upload_chat_attachment(
    request: Request,
    file: UploadFile = File(...),
    user: AuthUser = Depends(get_current_user),
):
    """上传对话附件并解析为纯文本上下文，不写入知识库。"""
    context = get_app_context(request)
    service = context.chat_attachment_service
    try:
        data = file.file.read(service.max_file_size_bytes + 1)
        return service.create_from_bytes(
            file.filename or "attachment",
            data,
            owner_id=user.user_id,
        )
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    finally:
        file.file.close()


@router.delete("/api/chat/attachments/{attachment_id}")
def delete_chat_attachment(
    request: Request,
    attachment_id: str,
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    try:
        deleted = context.chat_attachment_service.delete(
            attachment_id, owner_id=user.user_id
        )
    except ChatAttachmentError as exc:
        _raise_attachment_error(exc)
    return {"ok": True, "deleted": bool(deleted)}


def _is_single_paper_pronoun_followup(message: str, session: dict[str, Any] | None) -> bool:
    """识别承接上一轮单篇文献的指代词追问（如“它相比标准 ResNet 有哪些提升”），避免误触发多文献对比。"""
    if not session:
        return False
    has_history = bool(session.get("messages")) or bool(
        ((session.get("meta") or {}).get("memory") or {}).get("active_papers")
    )
    if not has_history:
        return False
    text = str(message or "").strip()
    if not text:
        return False
    pronoun_starts = ("它", "该方法", "这篇论文", "这篇文章", "该论文", "该模型", "该框架")
    pronoun_compare_cues = ("它相比", "它与", "该方法相比", "这篇相比", "该模型相比", "该框架相比")
    return text.startswith(pronoun_starts) or any(cue in text for cue in pronoun_compare_cues)


@router.post("/api/chat/stream")
def chat_stream(
    request: Request,
    background_tasks: BackgroundTasks,
    form: ChatStreamForm = Depends(_build_chat_stream_form),
    user: AuthUser = Depends(get_current_user),
):
    context = get_app_context(request)
    limits = context.config.generation_limits

    message = require_non_empty_text(form.message, "message不能为空")
    session_id = require_valid_identifier(
        form.session_id,
        context.session_store.validate_session_id,
        "无效的会话ID",
    )
    with context.session_lock:
        if session_id in context.sessions and not context.session_store.is_owned_by(
            context.sessions[session_id], user.user_id
        ):
            raise HTTPException(status_code=404, detail="session not found")
    skill_spec = default_skill_registry.get(form.skill_id)
    effective_temp = (
        skill_spec.temperature_hint
        if form.temperature is None and skill_spec and skill_spec.temperature_hint is not None
        else form.temperature
    )
    max_length, context_len, temperature = clamp_generation_params(
        max_length=form.max_length,
        context_len=form.context_len,
        temperature=effective_temp,
        limits=limits,
    )
    active_skill_prompt = skill_spec.prompt if skill_spec else None
    selected_doc_paths = parse_selected_doc_paths(
        form.selected_doc_paths_json, context.corpus_service
    )
    scope_tags = parse_scope_tags(form.scope_tags_json)
    attachment_id = (form.attachment_id or "").strip() or None
    kb_retrieval_enabled = bool(form.kb_retrieval_enabled)
    attachment = None
    scope_doc_hashes = None
    if attachment_id:
        try:
            attachment = context.chat_attachment_service.get_public_info(
                attachment_id, owner_id=user.user_id
            )
        except ChatAttachmentError as exc:
            _raise_attachment_error(exc)
        # 附件模式与知识库检索互斥：即使前端残留了文档选择 / 标签 / 年份，也不参与检索。
        selected_doc_paths = []
        scope_tags = []
    elif not kb_retrieval_enabled:
        # 关闭知识库检索时完全忽略文档/标签/年份范围，避免任何检索入口被触发。
        selected_doc_paths = []
        scope_tags = []
        scope_doc_hashes = None
    elif scope_tags or form.scope_year_from or form.scope_year_to or form.scope_favorite_only:
        scope_doc_hashes = context.kb_service.resolve_scope_hashes(
            context.model,
            tags=scope_tags,
            year_from=form.scope_year_from,
            year_to=form.scope_year_to,
            favorite_only=form.scope_favorite_only,
        )

    kb_source = str(form.kb_source or "literature").strip().lower()
    if kb_source not in {"literature", "personal", "both"}:
        kb_source = "literature"

    deep_mode = bool(form.deep_mode) and kb_source != "personal"
    compare_mode = bool(form.compare_mode) and kb_source != "personal"
    compare_intent = detect_comparison_intent(message)
    reading_intent = detect_reading_intent(message)

    effective_model = context.model
    if effective_model is not None and (
        form.model_profile_id
        or form.model_name
        or form.thinking_enabled is not None
        or form.reasoning_effort
    ):
        try:
            override_llm, _ = resolve_llm_for_profile(
                context,
                form.model_profile_id,
                model_name=form.model_name,
                thinking_enabled=form.thinking_enabled,
                reasoning_effort=form.reasoning_effort,
            )
            if override_llm is not None and override_llm is not getattr(effective_model, "llm", None):
                effective_model = _ModelLlmOverrideProxy(effective_model, override_llm)
        except Exception as exc:
            logger.warning(f"切换请求模型 {form.model_profile_id}/{form.model_name} 失败，回退默认模型: {exc}")

    # LLM 意图分类（可选，失败回退规则）：覆盖规则漏判的场景
    # 例如"那几篇讲扩散模型的论文哪个好"没命中"对比/比较"硬词
    llm_intent_info = None
    llm = getattr(effective_model, "llm", None) if effective_model is not None else None
    if llm is not None and not attachment:
        llm_intent_info = classify_intent(
            llm,
            message,
            has_attachment=False,
            selected_count=len(selected_doc_paths),
            kb_retrieval_enabled=kb_retrieval_enabled,
            deep_mode=deep_mode,
            compare_mode=compare_mode,
        )
        if llm_intent_info is not None:
            llm_intent_val = llm_intent_info["intent"]
            if llm_intent_val == "comparison":
                compare_intent = True
            elif llm_intent_val == "reading":
                reading_intent = True
            # llm_intent 是 "kb_qa" 或 "direct" 时不覆盖已有的规则判定
            # （规则已经正确检测出对比/精读意图，LLM 说 kb_qa 是错的）

    llm_intent = llm_intent_info["intent"] if llm_intent_info else None
    with context.session_lock:
        current_session = context.sessions.get(session_id)
    if (
        not compare_mode
        and len(selected_doc_paths) < 2
        and _is_single_paper_pronoun_followup(message, current_session)
    ):
        compare_intent = False
        if llm_intent == "comparison":
            llm_intent = "kb_qa"

    compare_intent_effective = llm_intent == "comparison" or (
        llm_intent is None and compare_intent
    )

    # 用户表达了"对比"意图但没勾选（或只勾了 1 篇）文献：先从库里自动匹配候选，
    # 匹配到 2 篇及以上时先返回确认卡片，征得同意后再检索，避免死等手动勾选。
    if (
        not attachment
        and kb_retrieval_enabled
        and kb_source != "personal"
        and compare_intent_effective
        and len(selected_doc_paths) < 2
    ):
        suggestion = _resolve_scope_suggestion(context, message, selected_doc_paths)
        if suggestion is not None:
            return _scope_confirm_response(suggestion)

    resolved_mode = default_mode_registry.resolve(
        ModeContext(
            message=message,
            has_attachment=bool(attachment),
            kb_retrieval_enabled=kb_retrieval_enabled,
            selected_count=len(selected_doc_paths),
            deep_mode=deep_mode,
            compare_mode=compare_mode,
            compare_intent=compare_intent,
            reading_intent=reading_intent,
            llm_intent=llm_intent,
        )
    )
    comparison_target = None
    if resolved_mode.mode_id == "comparison" and effective_model is not None:
        llm = getattr(effective_model, "llm", None)
        retriever = getattr(effective_model, "hierarchical_retriever", None)
        doc_hashes: list[str] = []
        for path in selected_doc_paths:
            h = context.kb_service.doc_hash_for_path(path) or ""
            if h and h not in doc_hashes:
                doc_hashes.append(h)
        raw_aspects = parse_scope_tags(form.comparison_aspects_json)
        valid_aspects = [a.lower() for a in raw_aspects if a.lower() in ASPECTS] or None
        if len(doc_hashes) >= 2 and retriever is not None:

            def _comparison_target(
                _message: str = message,
                _hashes: list[str] = doc_hashes,
                _aspects: list[str] | None = valid_aspects,
                _llm=llm,
                _retriever=retriever,
                _use_cache: bool = not compare_mode,
            ):
                if _use_cache:
                    cached = comparison_result_cache.get(
                        _hashes, _aspects, _message, 2400, skill_id=form.skill_id or ""
                    )
                    if cached is not None:
                        yield {"type": "matrix", "data": cached}
                        yield {
                            "type": "done",
                            "synthesis_mode": cached.get("synthesis_mode") or "extractive",
                            "synthesis_markdown": cached.get("synthesis_markdown") or "",
                            "cached": True,
                        }
                        return
                agent = ComparisonAgent(_retriever, llm=_llm)
                matrix_snapshot = None
                for event in agent.stream_run(
                    _hashes,
                    aspects=_aspects,
                    question=_message,
                    max_chars_per_section=2400,
                    skill_prompt=active_skill_prompt,
                ):
                    if isinstance(event, dict) and event.get("type") == "matrix":
                        matrix_snapshot = dict(event.get("data") or {})
                    elif (
                        isinstance(event, dict)
                        and event.get("type") == "done"
                        and matrix_snapshot is not None
                    ):
                        final_snap = dict(matrix_snapshot)
                        final_snap["synthesis_mode"] = event.get("synthesis_mode") or "extractive"
                        final_snap["synthesis_markdown"] = event.get("synthesis_markdown") or ""
                        comparison_result_cache.put(
                            _hashes, _aspects, _message, 2400, final_snap, skill_id=form.skill_id or ""
                        )
                    yield event

            comparison_target = _comparison_target

    reading_target = None
    if resolved_mode.mode_id == "reading" and comparison_target is None and effective_model is not None:
        llm = getattr(effective_model, "llm", None)
        retriever = getattr(effective_model, "hierarchical_retriever", None)
        doc_hash = ""
        if len(selected_doc_paths) == 1:
            doc_hash = context.kb_service.doc_hash_for_path(selected_doc_paths[0]) or ""
        elif retriever is not None:
            # 未手动锁单篇时：优先让 LLM 从候选文献中语义选出目标论文，失败再回退规则匹配与会话焦点
            try:
                candidates = _build_paper_index(context, retriever)
            except Exception:
                candidates = []
            picked: list[dict[str, Any]] | None = None
            if llm is not None and candidates:
                picked = llm_select_papers(
                    llm,
                    message,
                    candidates[:_MAX_LLM_CANDIDATES],
                    max_picks=1,
                )
            if picked is None and candidates:
                picked = resolve_mentioned_papers(message, candidates, limit=1)
            if picked:
                first_pick = picked[0]
                doc_hash = str(first_pick.get("doc_hash") or "").strip().lower()
                if not doc_hash and first_pick.get("path"):
                    doc_hash = context.kb_service.doc_hash_for_path(first_pick["path"]) or ""
            if not doc_hash:
                with context.session_lock:
                    sess = context.sessions.get(session_id) or {}
                    active = ((sess.get("meta") or {}).get("memory") or {}).get("active_papers") or []
                    if len(active) == 1 and active[0].get("doc_hash"):
                        doc_hash = str(active[0]["doc_hash"]).strip().lower()

        if doc_hash and llm is not None and retriever is not None:

            def _reading_target(
                _message: str,
                _doc=doc_hash,
                _llm=llm,
                _retriever=retriever,
                on_progress: Callable[[str], None] | None = None,
            ):
                """自主精读；未完成时回退经典流水线并把原因带回给用户看。"""
                cached = reading_result_cache.get(
                    _doc, _message, "auto", skill_id=form.skill_id or ""
                )
                if cached is not None:
                    if on_progress:
                        on_progress("复用刚才这篇文献的精读结果")
                    return cached

                def _report(text: str) -> None:
                    if on_progress:
                        on_progress(text)

                try:
                    result = AgenticReadingAgent(_retriever, _llm, on_progress=_report).run(
                        _doc,
                        question=_message,
                        mode="auto",
                        skill_prompt=active_skill_prompt,
                    )
                    reading_result_cache.put(
                        _doc, _message, "auto", result, skill_id=form.skill_id or ""
                    )
                except (ValueError, KeyError) as exc:
                    raw_err = str(exc)
                    if raw_err.startswith("LLM_FATAL: "):
                        raise
                    logger.warning(f"自主精读未完成，回退经典精读流水线：{exc}")
                    _report("自主精读未完成，切换到快速精读")
                    result = ReadingAgent(_retriever, llm=_llm).run(
                        _doc, focus=_message, skill_prompt=active_skill_prompt
                    )
                    result["fallback_reason"] = raw_err[:200]
                return result

            reading_target = _reading_target

    scope_info = {
        "selected_doc_paths": selected_doc_paths,
        "tags": scope_tags,
        "year_from": form.scope_year_from,
        "year_to": form.scope_year_to,
        "favorite_only": bool(form.scope_favorite_only),
    }
    if attachment:
        scope_info["attachment"] = {
            "filename": attachment["filename"],
            "type_label": attachment["type_label"],
            "char_count": attachment["char_count"],
        }

    effective_mode_id = resolved_mode.mode_id
    research_target = None
    if (
        not attachment
        and kb_retrieval_enabled
        and not compare_mode
        and kb_source != "personal"
        and effective_model is not None
    ):
        r_llm = getattr(effective_model, "llm", None)
        r_retriever = getattr(effective_model, "hierarchical_retriever", None)
        list_fn = getattr(r_retriever, "list_paper_records", None)
        if r_llm is not None and callable(list_fn) and isinstance(list_fn(), list):
            selected_doc_hashes = [
                h
                for h in (context.kb_service.doc_hash_for_path(p) or "" for p in selected_doc_paths)
                if h
            ]

            def _research_target(
                _message: str,
                _memory_block: str = "",
                _skill_prompt: str | None = active_skill_prompt,
                _llm=r_llm,
                _retriever=r_retriever,
                _selected_hashes: list[str] = selected_doc_hashes,
                _allowed_hashes: set[str] | None = scope_doc_hashes,
                _kb_source: str = kb_source,
                _pkb=context.personal_kb_service,
                _uid: str = user.user_id,
                _web_search: bool = bool(form.web_search_enabled),
            ):
                agent = UnifiedResearchAgent(
                    retriever=_retriever,
                    llm=_llm,
                    personal_kb_service=_pkb if _kb_source == "both" else None,
                    allowed_doc_hashes=_allowed_hashes,
                    selected_doc_hashes=_selected_hashes,
                    kb_source=_kb_source,
                    user_id=_uid,
                    web_search_enabled=_web_search,
                )
                return agent.stream_run(
                    _message,
                    memory_block=_memory_block,
                    skill_prompt=_skill_prompt,
                )

            research_target = _research_target
            effective_mode_id = "research"

    if research_target is None:
        if kb_source == "personal" and not attachment and kb_retrieval_enabled:
            effective_mode_id = "personal_kb"
        elif (effective_mode_id == "comparison" and comparison_target is None) or (
            effective_mode_id == "reading" and reading_target is None
        ):
            effective_mode_id = "kb_qa"

    return StreamingResponse(
        context.chat_service.stream_events(
            model=effective_model,
            sessions=context.sessions,
            session_lock=context.session_lock,
            background_tasks=background_tasks,
            message=message,
            session_id=session_id,
            max_length=max_length,
            context_len=context_len,
            temperature=temperature,
            selected_doc_paths=selected_doc_paths,
            scope_doc_hashes=scope_doc_hashes,
            scope=scope_info if (not attachment and kb_retrieval_enabled) else None,
            attachment=attachment,
            attachment_service=context.chat_attachment_service,
            kb_retrieval_enabled=kb_retrieval_enabled,
            reading_target=reading_target,
            comparison_target=comparison_target,
            research_target=research_target,
            mode_id=effective_mode_id,
            deep_mode=deep_mode,
            routing_decision=llm_intent_info,
            skill_id=form.skill_id,
            kb_source=kb_source,
            personal_kb_service=context.personal_kb_service,
            user_id=user.user_id,
            session_rlock=context.session_locks.lock_for(session_id),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# LLM 语义决策最多看多少篇标题，避免库很大时 token 爆炸
_MAX_LLM_CANDIDATES = 120


def _build_paper_index(context: Any, retriever: Any) -> list[dict[str, Any]]:
    """把本地语料文件与已索引元数据拼成匹配用的文献列表（零 md5 计算）。"""
    meta_by_name: dict[str, dict[str, Any]] = {}
    try:
        records = retriever.list_paper_records()
    except Exception:
        records = []
    for record in records:
        meta = dict((record or {}).get("metadata") or {})
        name = os.path.basename(str(meta.get("file_name") or "")).strip().lower()
        if name:
            meta_by_name[name] = meta
    papers: list[dict[str, Any]] = []
    for item in context.corpus_service.list_local_corpus_items() or []:
        name = str(item.get("name") or "")
        meta = meta_by_name.get(name.lower(), {})
        papers.append(
            {
                "path": str(item.get("path") or ""),
                "doc_hash": str(meta.get("doc_hash") or "").strip().lower(),
                "title": str(meta.get("title") or meta.get("paper_title") or Path(name).stem),
                "file_name": name,
                "year": meta.get("year") or "",
            }
        )
    return papers


def _resolve_scope_suggestion(
    context: Any, message: str, selected_paths: list[str]
) -> dict[str, Any] | None:
    """规则粗召回 + LLM 语义决策，候选不足 2 篇返回 None 走正常问答。"""
    retriever = getattr(context.model, "hierarchical_retriever", None)
    if retriever is None:
        return None
    try:
        papers = _build_paper_index(context, retriever)
    except Exception as exc:  # noqa: BLE001 - 解析失败不阻塞正常问答
        logger.warning(f"自动解析文献范围失败：{exc}")
        return None
    if not papers:
        return None

    selected_set = {str(path) for path in selected_paths if path}
    # 1) 规则粗召回：放宽阈值多召回，交给 LLM 精选
    matched = resolve_mentioned_papers(
        message, papers, exclude_paths=selected_paths, limit=8, min_confidence=0.3
    )
    # 2) LLM 决策：规则召回不足 2 篇时，把全库标题也交给模型做语义选择
    llm = getattr(context.model, "llm", None)
    if llm is not None:
        pool = matched
        if len(matched) < 2:
            pool = [paper for paper in papers if paper.get("path") not in selected_set]
        if pool and len(pool) <= _MAX_LLM_CANDIDATES:
            picks = llm_select_papers(llm, message, pool)
            # 模型保守只选 1 篇时回退规则结果，避免把本可对比的范围缩没
            if picks and len(picks) >= 2:
                matched = picks

    selected_candidates = [
        {
            "path": item["path"],
            "doc_hash": item.get("doc_hash") or "",
            "title": item.get("title") or "",
            "file_name": item.get("file_name") or "",
            "year": item.get("year") or "",
            "confidence": 1.0,
            "matched_terms": ["已勾选"],
        }
        for item in papers
        if item.get("path") in selected_set
    ]
    candidates = selected_candidates + matched
    if len(candidates) < 2:
        return None
    return {
        "question": message,
        "candidates": candidates[:5],
        "reason": (
            "检测到多文献对比意图，但尚未勾选足够文献。"
            "已从文献库中为你匹配到以下论文，确认后将自动按此范围执行六维对比。"
        ),
        "suggested_mode": "comparison",
    }


def _scope_confirm_response(payload: dict[str, Any]) -> StreamingResponse:
    """返回只含确认卡片的 SSE 流；用户确认后前端带文献范围重新发起提问。"""
    query_id = uuid.uuid4().hex

    def _frames():
        start = {
            "type": "start",
            "query_id": query_id,
            "intent": "comparison",
            "mode_id": "comparison",
        }
        yield f"data: {json.dumps(start, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'scope_confirm', 'data': payload}, ensure_ascii=False)}\n\n"
        done = {
            "type": "done",
            "scope_pending": True,
            "intent": "comparison",
            "mode_id": "comparison",
        }
        yield f"data: {json.dumps(done, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        _frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
