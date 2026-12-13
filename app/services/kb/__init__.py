"""知识库子域统一出口（保留原模块路径向后兼容）。"""

from app.services.corpus_service import CorpusService
from app.services.kb_service import KbService
from app.services.personal_kb_service import PersonalKbService

__all__ = ["CorpusService", "KbService", "PersonalKbService"]
