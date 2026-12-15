import threading
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

from fastapi import Request

from app.api.app_config import ApiRuntimeConfig
from app.core.rag_runtime import RagRuntime
from app.services.auth_service import AuthService
from app.services.chat_attachment_service import ChatAttachmentService
from app.services.chat_service import ChatService
from app.services.corpus_service import CorpusService
from app.services.embedding_lifecycle_service import EmbeddingLifecycleService
from app.services.kb_service import KbService
from app.services.personal_kb_service import PersonalKbService
from app.services.session_store import SessionLockRegistry, SessionStore
from app.services.upload_job_manager import UploadJobManager


@dataclass
class AppContext:
    """应用共享上下文

    锁设计说明：
    - 使用 threading.Lock 而非 asyncio.Lock，因为当前路由均为同步函数 (def)
    - 同步路由在 uvicorn 线程池中执行，threading.Lock 是正确选择
    - lifespan 是 async 函数，但模型加载为一次性操作，with 同步锁不阻塞主事件循环
    - 如需全部切换为 async，需将路由改为 async def 并替换为 asyncio.Lock
    """

    config: ApiRuntimeConfig
    session_lock: threading.Lock
    session_locks: SessionLockRegistry
    rag_lock: threading.Lock
    session_store: SessionStore
    corpus_service: CorpusService
    chat_service: ChatService
    chat_attachment_service: ChatAttachmentService
    embedding_service: EmbeddingLifecycleService
    kb_service: KbService
    personal_kb_service: PersonalKbService
    sessions: MutableMapping[str, dict[str, Any]]
    upload_job_manager: UploadJobManager
    auth_service: AuthService
    model: RagRuntime | None = None


def build_app_context(config: ApiRuntimeConfig) -> AppContext:
    session_store = SessionStore(config.session_store_path)
    corpus_service = CorpusService(
        local_corpus_dir=config.local_corpus_dir,
        allowed_exts=config.allowed_exts,
        max_files_per_upload=config.max_files_per_upload,
        max_file_size_mb=config.max_file_size_mb,
    )
    kb_service = KbService(
        corpus_service=corpus_service,
        registry_path=config.data_dir / "kb" / "library.db",
    )
    personal_kb_service = PersonalKbService(config.data_dir / "personal_kb")
    chat_attachment_service = ChatAttachmentService(
        config.data_dir / "chat_uploads",
        max_file_size_mb=config.max_file_size_mb,
    )
    auth_service = AuthService(
        config.data_dir / "auth" / "users.db",
        default_invite_code=config.auth_invite_code,
    )
    return AppContext(
        config=config,
        session_lock=threading.Lock(),
        session_locks=SessionLockRegistry(),
        rag_lock=threading.Lock(),
        session_store=session_store,
        corpus_service=corpus_service,
        chat_service=ChatService(session_store),
        chat_attachment_service=chat_attachment_service,
        embedding_service=EmbeddingLifecycleService(corpus_service),
        kb_service=kb_service,
        personal_kb_service=personal_kb_service,
        sessions=session_store.create_cache(max_entries=128),
        upload_job_manager=UploadJobManager(),
        auth_service=auth_service,
    )


def get_app_context(request: Request) -> AppContext:
    return request.app.state.context
