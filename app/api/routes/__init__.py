from app.api.routes.agent_routes import router as agent_router
from app.api.routes.auth_routes import router as auth_router
from app.api.routes.chat_routes import router as chat_router
from app.api.routes.corpus_routes import router as corpus_router
from app.api.routes.embedding_routes import router as embedding_router
from app.api.routes.export_routes import router as export_router
from app.api.routes.kb_routes import router as kb_router
from app.api.routes.mcp_routes import router as mcp_router
from app.api.routes.online_search_routes import router as online_search_router
from app.api.routes.personal_kb_routes import router as personal_kb_router
from app.api.routes.session_routes import router as session_router
from app.api.routes.system_routes import router as system_router

__all__ = [
    "agent_router",
    "auth_router",
    "chat_router",
    "corpus_router",
    "embedding_router",
    "export_router",
    "kb_router",
    "mcp_router",
    "online_search_router",
    "personal_kb_router",
    "session_router",
    "system_router",
]
