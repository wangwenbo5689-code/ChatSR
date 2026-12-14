from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from loguru import logger

from app.core.rag_common import add_source_numbers
from app.services.rag_document_service import RagDocumentService

CHAT_ATTACHMENT_EXTS = (".pdf", ".docx", ".md", ".markdown", ".txt")
CHAT_ATTACHMENT_ID_RE = re.compile(r"^[a-f0-9]{32}$")
MAX_CHAT_ATTACHMENT_CHARS = 2_000_000
DEFAULT_ATTACHMENT_TTL_SECONDS = 48 * 60 * 60


class ChatAttachmentError(Exception):
    status_code = 400


class ChatAttachmentNotFound(ChatAttachmentError):
    status_code = 404


class ChatAttachmentTooLarge(ChatAttachmentError):
    status_code = 413


class ChatAttachmentUnsupported(ChatAttachmentError):
    status_code = 415


class ChatAttachmentService:
    """对话附件：解析上传文件，构造“只基于附件”的问答上下文。

    这条链路与知识库检索完全隔离：附件文本只写入独立的临时 JSON，
    不进入 corpus_embs / Chroma，也不会触发文献检索。
    """

    def __init__(
        self,
        storage_dir: str | Path,
        *,
        max_file_size_mb: int = 20,
        allowed_exts: Iterable[str] = CHAT_ATTACHMENT_EXTS,
        ttl_seconds: int = DEFAULT_ATTACHMENT_TTL_SECONDS,
    ):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size_bytes = max(1, int(max_file_size_mb)) * 1024 * 1024
        self.allowed_exts = {str(ext).lower() for ext in allowed_exts}
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._lock = threading.Lock()

    # --------------------------------------------------------
    # 上传与存储
    # --------------------------------------------------------
    def create_from_bytes(self, filename: str, data: bytes, *, owner_id: str = "") -> dict[str, Any]:
        display_name = self._safe_display_name(filename)
        ext = Path(display_name).suffix.lower()
        if ext not in self.allowed_exts:
            supported = " / ".join(sorted(self.allowed_exts))
            raise ChatAttachmentUnsupported(f"对话附件仅支持 {supported}")
        if len(data) > self.max_file_size_bytes:
            raise ChatAttachmentTooLarge(
                f"附件超过 {self.max_file_size_bytes // (1024 * 1024)} MB 限制"
            )
        if ext == ".pdf" and not data.startswith(b"%PDF-"):
            raise ChatAttachmentUnsupported("PDF 文件头无效，请确认文件未损坏")

        pages = self._extract_pages(display_name, ext, data)
        if not pages:
            raise ChatAttachmentError("未能从附件中提取到文本内容")

        char_count = sum(len(text) for _, text in pages)
        if char_count <= 0:
            raise ChatAttachmentError("未能从附件中提取到文本内容")
        if char_count > MAX_CHAT_ATTACHMENT_CHARS:
            raise ChatAttachmentTooLarge(
                f"附件文本过长（{char_count} 字符），请拆分后再上传"
            )

        attachment_id = uuid.uuid4().hex
        record = {
            "id": attachment_id,
            "owner_id": str(owner_id or ""),
            "filename": display_name,
            "ext": ext,
            "type_label": self._type_label(ext),
            "created_at": int(time.time() * 1000),
            "char_count": char_count,
            "page_count": len(pages),
            "pages": [{"page": page, "text": text} for page, text in pages],
        }
        self._write_record(record)
        self._cleanup_expired()
        logger.info(
            "chat_attachment_created",
            attachment_id=attachment_id,
            filename=display_name,
            char_count=char_count,
            page_count=len(pages),
        )
        return self._public_info(record)

    def get_public_info(self, attachment_id: str, *, owner_id: str | None = None) -> dict[str, Any]:
        return self._public_info(self._read_record(attachment_id, owner_id=owner_id))

    def delete(self, attachment_id: str, *, owner_id: str | None = None) -> bool:
        record = self._read_record(attachment_id, owner_id=owner_id)
        path = self._record_path(record["id"])
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError as exc:
            raise ChatAttachmentError(f"删除附件失败: {exc}") from exc

    def claim_unowned_attachments(self, owner_id: str) -> int:
        """首次初始化课题组管理员时，将单机模式下遗留的对话附件归属给首位管理员。"""
        owner = str(owner_id or "").strip()
        if not owner:
            return 0
        claimed = 0
        for path in self.storage_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            if str(record.get("owner_id") or ""):
                continue
            record["owner_id"] = owner
            self._write_record(record)
            claimed += 1
        return claimed

    def delete_user_attachments(self, owner_id: str) -> int:
        """删除某用户上传过的全部对话附件（账号删除时级联清理）。"""
        owner = str(owner_id or "").strip()
        if not owner:
            return 0
        removed = 0
        for path in self.storage_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            if str(record.get("owner_id") or "") != owner:
                continue
            try:
                if self.delete(str(record.get("id") or ""), owner_id=owner):
                    removed += 1
            except ChatAttachmentError as exc:
                logger.warning(f"failed to delete attachment for user {owner}: {exc}")
        return removed

    # --------------------------------------------------------
    # 附件上下文
    # --------------------------------------------------------
    def build_context(
        self,
        attachment_id: str,
        query: str,
        *,
        context_len: int = 10240,
        history_text: str = "",
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        record = self._read_record(attachment_id, owner_id=owner_id)
        pages = [
            (int(item.get("page") or 1), str(item.get("text") or ""))
            for item in record.get("pages") or []
            if str(item.get("text") or "").strip()
        ]
        chunks = self._chunk_pages(pages)
        if not chunks:
            raise ChatAttachmentError("附件没有可用于回答的文本内容")

        max_chars = max(2000, min(int(context_len or 10240) - 1500, 12000))
        selected = self._select_chunks(
            chunks,
            query=query,
            history_text=history_text,
            max_chars=max_chars,
        )
        reference_data = [
            {
                "text": chunk["text"],
                "metadata": {
                    "paper_title": f"附件：{record['filename']}",
                    "section_title": "上传文件",
                    "page": chunk["page"],
                },
            }
            for chunk in selected
        ]
        references = add_source_numbers(reference_data)
        context_str = "\n".join(references)
        return {
            "id": record["id"],
            "filename": record["filename"],
            "ext": record["ext"],
            "type_label": record["type_label"],
            "char_count": record["char_count"],
            "page_count": record["page_count"],
            "selected_chunk_count": len(selected),
            "selected_chars": len(context_str),
            "references": references,
            "context": context_str,
            "source_label": f"附件：{record['filename']}",
        }

    # --------------------------------------------------------
    # 解析
    # --------------------------------------------------------
    def _extract_pages(self, filename: str, ext: str, data: bytes) -> list[tuple[int, str]]:
        suffix = ext if ext != ".markdown" else ".md"
        temp_dir = self.storage_dir / ".tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"{uuid.uuid4().hex}{suffix}"
        try:
            temp_path.write_bytes(data)
            pages = RagDocumentService._extract_plain_pages(str(temp_path))
        except Exception as exc:
            raise ChatAttachmentError(f"附件解析失败: {exc}") from exc
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

        cleaned: list[tuple[int, str]] = []
        for page_no, text in pages:
            normalized = self._normalize_text(text)
            if normalized:
                cleaned.append((int(page_no or 1), normalized))
        return cleaned

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = str(text or "").replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    # --------------------------------------------------------
    # 分块与选择
    # --------------------------------------------------------
    @staticmethod
    def _chunk_pages(
        pages: list[tuple[int, str]],
        chunk_chars: int = 1400,
        overlap_chars: int = 180,
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for page, page_text in pages:
            text = page_text.strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                end = min(len(text), start + chunk_chars)
                piece = text[start:end].strip()
                if piece:
                    chunks.append({"page": page, "text": piece, "index": len(chunks)})
                if end >= len(text):
                    break
                start = max(start + 1, end - overlap_chars)
        return chunks

    def _select_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        query: str,
        history_text: str,
        max_chars: int,
    ) -> list[dict[str, Any]]:
        total_chars = sum(len(chunk["text"]) for chunk in chunks)
        if total_chars <= max_chars:
            return chunks

        query_terms = self._query_terms(
            query if len(str(query or "").strip()) >= 12 else f"{history_text[-500:]} {query}"
        )
        summary_like = bool(
            re.search(
                r"总结|概述|摘要|全文|主要(?:内容|贡献|工作)|讲了什么|梳理|对比|结构",
                query or "",
                flags=re.I,
            )
        )
        budget = max_chars
        selected_indexes: list[int] = []

        if not summary_like and query_terms:
            scored: list[tuple[int, int]] = []
            for index, chunk in enumerate(chunks):
                lowered = chunk["text"].lower()
                score = sum(lowered.count(term) for term in query_terms)
                if score > 0:
                    scored.append((score, index))
            scored.sort(key=lambda item: (-item[0], item[1]))

            # 先保留文首（标题/摘要），再按相关度补足。
            for index in range(min(2, len(chunks))):
                if self._append_chunk(chunks, index, selected_indexes, budget):
                    budget -= len(chunks[index]["text"])
            for _, index in scored:
                if budget <= 0:
                    break
                if index in selected_indexes:
                    continue
                if self._append_chunk(chunks, index, selected_indexes, budget):
                    budget -= len(chunks[index]["text"])

        if not selected_indexes:
            for index in range(len(chunks)):
                if budget <= 0:
                    break
                if self._append_chunk(chunks, index, selected_indexes, budget):
                    budget -= len(chunks[index]["text"])

        return [chunks[index] for index in sorted(selected_indexes)]

    @staticmethod
    def _append_chunk(
        chunks: list[dict[str, Any]], index: int, selected: list[int], budget: int
    ) -> bool:
        if index in selected or budget <= 0:
            return False
        if len(chunks[index]["text"]) > budget and selected:
            return False
        selected.append(index)
        return True

    @staticmethod
    def _query_terms(text: str) -> list[str]:
        text = str(text or "").lower()
        terms = set(re.findall(r"[a-z][a-z0-9_\-]{1,}", text))
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", text):
            for index in range(len(run) - 1):
                terms.add(run[index : index + 2])
        return sorted(terms)

    # --------------------------------------------------------
    # 记录读写
    # --------------------------------------------------------
    def _record_path(self, attachment_id: str) -> Path:
        return self.storage_dir / f"{attachment_id}.json"

    def _read_record(self, attachment_id: str, *, owner_id: str | None = None) -> dict[str, Any]:
        attachment_id = str(attachment_id or "").strip()
        if not CHAT_ATTACHMENT_ID_RE.match(attachment_id):
            raise ChatAttachmentNotFound("附件不存在或已过期")
        path = self._record_path(attachment_id)
        if not path.is_file():
            raise ChatAttachmentNotFound("附件不存在或已过期")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ChatAttachmentNotFound("附件记录损坏或已过期") from exc
        if not isinstance(record, dict) or record.get("id") != attachment_id:
            raise ChatAttachmentNotFound("附件不存在或已过期")
        if owner_id:
            rec_owner = str(record.get("owner_id") or "")
            if rec_owner and rec_owner != owner_id:
                raise ChatAttachmentNotFound("附件不存在或已过期")
        return record

    def _write_record(self, record: dict[str, Any]) -> None:
        path = self._record_path(record["id"])
        temp_path = path.with_suffix(".tmp")
        payload = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        try:
            temp_path.write_text(payload, encoding="utf-8")
            os.replace(temp_path, path)
        except OSError as exc:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise ChatAttachmentError(f"保存附件失败: {exc}") from exc

    def _cleanup_expired(self) -> None:
        now = time.time()
        with self._lock:
            for path in self.storage_dir.glob("*.json"):
                try:
                    if now - path.stat().st_mtime > self.ttl_seconds:
                        path.unlink(missing_ok=True)
                except OSError:
                    continue
            temp_dir = self.storage_dir / ".tmp"
            if temp_dir.is_dir():
                for path in temp_dir.glob("*"):
                    try:
                        if now - path.stat().st_mtime > 3600:
                            path.unlink(missing_ok=True)
                    except OSError:
                        continue

    def _public_info(self, record: dict[str, Any]) -> dict[str, Any]:
        preview = ""
        for item in record.get("pages") or []:
            preview = self._normalize_text(str(item.get("text") or ""))[:220]
            if preview:
                break
        return {
            "id": record["id"],
            "filename": record["filename"],
            "ext": record["ext"],
            "type_label": record["type_label"],
            "char_count": int(record.get("char_count") or 0),
            "page_count": int(record.get("page_count") or 0),
            "created_at": int(record.get("created_at") or 0),
            "preview": preview,
        }

    @staticmethod
    def _safe_display_name(filename: str) -> str:
        name = os.path.basename(str(filename or "").strip())
        name = "".join(char for char in name if char.isalnum() or char in "_- .")
        if not name or name in {".", ".."}:
            raise ChatAttachmentError("附件文件名无效")
        return name

    @staticmethod
    def _type_label(ext: str) -> str:
        if ext == ".markdown":
            return "MD"
        return ext.lstrip(".").upper()
