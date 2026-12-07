import json
import os
import re
from pathlib import Path
from typing import Any

from loguru import logger

from app.core.docling_academic_chunker import create_docling_academic_chunker
from app.core.document_title import extract_docling_title
from app.core.rag_common import (
    ACADEMIC_TOKENIZER_LOCAL_DIRNAME,
    ACADEMIC_TOKENIZER_MODEL_NAME,
    make_chunk_item,
)
from app.core.rag_defaults import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
)


class RagDocumentService:
    def __init__(self, rag):
        self.rag = rag

    def build_doc_chunks(self, doc_file: str, doc_hash: str) -> list[dict[str, Any]]:
        self.ensure_docling_academic_chunker()
        chunk_items: list[dict[str, Any]] = []
        try:
            chunk_items = self.build_chunks_from_docling(doc_file=doc_file, doc_hash=doc_hash)
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 - Docling 不可用时降级为纯文本解析
            logger.warning(
                f"Docling 解析失败，改用纯文本分块: {doc_file} -> {type(exc).__name__}: {exc}"
            )
        if not chunk_items:
            chunk_items = self.build_chunks_from_plain_text(doc_file=doc_file, doc_hash=doc_hash)
        logger.info(f"HybridChunker chunks extracted: {len(chunk_items)}")
        return chunk_items

    def _resolve_chunker_tokenizer_dir(self) -> tuple[str, str]:
        """优先选用本地 BGE-M3 分词器（8192 上限、中英精准分词），缺失时回退默认分词器。"""
        candidates: list[Path] = []
        for attr in ("embedding_local_fallback_path", "embedding_model_name"):
            raw = getattr(self.rag, attr, None)
            if isinstance(raw, (str, Path)) and str(raw).strip():
                candidates.append(Path(str(raw)))
        project_root = Path(__file__).resolve().parents[2]
        candidates.append(project_root / "models" / "bge-m3")
        for cand in candidates:
            if cand.is_dir() and (
                (cand / "tokenizer.json").is_file()
                or (cand / "sentencepiece.bpe.model").is_file()
                or (cand / "tokenizer_config.json").is_file()
            ):
                return str(cand), str(cand)
        return (
            ACADEMIC_TOKENIZER_MODEL_NAME,
            os.path.join(
                self.rag.save_corpus_emb_dir,
                "models",
                ACADEMIC_TOKENIZER_LOCAL_DIRNAME,
            ),
        )

    def ensure_docling_academic_chunker(self) -> None:
        if self.rag.docling_academic_chunker is not None or not self.rag.docling_extractor:
            return
        try:
            max_tokens = max(
                int(getattr(self.rag, "chunk_size", DEFAULT_CHUNK_SIZE) or DEFAULT_CHUNK_SIZE),
                MIN_CHUNK_SIZE,
            )
            overlap_tokens = max(
                int(
                    getattr(self.rag, "chunk_overlap", DEFAULT_CHUNK_OVERLAP)
                    or DEFAULT_CHUNK_OVERLAP
                ),
                0,
            )
            tokenizer_model, tokenizer_local_dir = self._resolve_chunker_tokenizer_dir()
            self.rag.docling_academic_chunker = create_docling_academic_chunker(
                {
                    "max_tokens": max_tokens,
                    "overlap_tokens": overlap_tokens,
                    "tokenizer_model": tokenizer_model,
                    "tokenizer_local_dir": tokenizer_local_dir,
                }
            )
            if self.rag.docling_academic_chunker:
                logger.info("Docling academic chunker enabled (lazy init)")
        except Exception as e:
            logger.warning(f"Lazy init DoclingAcademicChunker failed: {e}")
            self.rag.docling_academic_chunker = None

    def build_chunks_from_docling(
        self, doc_file: str, doc_hash: str
    ) -> list[dict[str, dict[str, object]]]:
        if not (self.rag.docling_academic_chunker and self.rag.docling_extractor):
            raise RuntimeError("Docling academic chunker is not initialized")

        doc = self.rag.docling_extractor.extract_document(doc_file)
        paper_title = extract_docling_title(doc)
        enhanced_chunks = self.rag.docling_academic_chunker.chunk_document(doc)
        items: list[dict[str, dict[str, object]]] = []
        for idx, (text, metadata) in enumerate(enhanced_chunks):
            clean_text = (text or "").strip()
            if not clean_text:
                continue
            chunk_meta = dict(metadata or {})
            chunk_meta.setdefault("doc_hash", doc_hash)
            chunk_meta.setdefault("doc_file", doc_file)
            chunk_meta.setdefault("chunk_index", idx)
            chunk_meta.setdefault("text_content", clean_text)
            if paper_title:
                chunk_meta.setdefault("paper_title", paper_title)
            items.append(make_chunk_item(text=clean_text, metadata=chunk_meta))
        if not items:
            raise RuntimeError(f"HybridChunker produced no chunks for {doc_file}")
        self._attach_picture_images(doc, doc_hash, items)
        return items

    def _attach_picture_images(self, doc: Any, doc_hash: str, items: list[dict[str, Any]]) -> int:
        """把 Docling 图片落盘，并按页码把图片信息挂到最接近的文本 chunk。

        图片只用于回答末尾展示，不进入 LLM 上下文；元数据里以 JSON 字符串保存，
        避免 Chroma 拒绝嵌套结构。
        """
        pictures = list(getattr(doc, "pictures", []) or [])
        if not pictures:
            return 0

        out_dir = (
            Path(getattr(self.rag, "save_corpus_emb_dir", "./corpus_embs")) / "figures" / doc_hash
        )
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning(f"创建图片目录失败: {out_dir} -> {exc}")
            return 0

        records: list[dict[str, Any]] = []
        for idx, picture in enumerate(pictures, start=1):
            page = self._picture_page(picture)
            if page is None:
                continue
            caption = ""
            try:
                caption = (picture.caption_text(doc) or "").strip()
            except Exception:  # noqa: BLE001 - 图注缺失不影响图片落盘
                caption = ""
            try:
                image = picture.get_image(doc)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"提取图片失败: {doc_hash} p{page} #{idx} -> {exc}")
                continue
            if image is None:
                continue
            width, height = image.size
            # 过滤装饰性细条、图标和空白块，只保留可阅读的图表/示意图
            if width < 80 or height < 60 or (height < 80 and width / max(height, 1) > 5):
                continue
            filename = f"p{page:03d}_{idx:02d}.png"
            try:
                image.save(out_dir / filename, format="PNG")
            except OSError as exc:
                logger.warning(f"保存图片失败: {out_dir / filename} -> {exc}")
                continue
            records.append(
                {
                    "url": f"/api/kb/figures/{doc_hash}/{filename}",
                    "page": page,
                    "caption": caption,
                }
            )

        if not records:
            return 0

        # 清理上一次索引遗留、本次不再保留的图片，避免旧文件残留被误访问
        keep_names = {Path(record["url"]).name for record in records}
        for stale in out_dir.glob("p*_*.png"):
            if stale.name not in keep_names:
                try:
                    stale.unlink()
                except OSError:
                    pass

        attached = 0
        attached_urls = set()
        for item in items:
            meta = item.setdefault("metadata", {})
            page = meta.get("page")
            matched = [record for record in records if record["page"] == page]
            if not matched and isinstance(page, int):
                nearest = min(records, key=lambda record: abs(record["page"] - page))
                if abs(nearest["page"] - page) <= 1:
                    matched = [nearest]
            if not matched:
                continue
            self._merge_images_into_meta(meta, matched)
            attached_urls.update(record["url"] for record in matched)
            attached += 1

        # 页码附近没有文本 chunk 的图片（如纯图页），挂到页码最接近的 chunk，避免图片成为孤儿
        for record in records:
            if record["url"] in attached_urls:
                continue
            page_items = [
                item for item in items if isinstance((item.get("metadata") or {}).get("page"), int)
            ]
            if not page_items:
                break
            target = min(
                page_items,
                key=lambda item: abs(item["metadata"]["page"] - record["page"]),
            )
            if abs(target["metadata"]["page"] - record["page"]) > 3:
                continue
            self._merge_images_into_meta(target["metadata"], [record])
            attached_urls.add(record["url"])
            attached += 1

        logger.info(
            f"Docling pictures saved: {len(records)} for {doc_hash}, chunks tagged: {attached}"
        )
        return len(records)

    @staticmethod
    def _merge_images_into_meta(meta: dict[str, Any], records: list[dict[str, Any]]) -> None:
        existing: list[dict[str, Any]] = []
        raw = meta.get("images")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    existing = [entry for entry in parsed if isinstance(entry, dict)]
            except json.JSONDecodeError:
                existing = []
        seen = {str(entry.get("url") or "") for entry in existing}
        for record in records:
            url = str(record.get("url") or "")
            if not url or url in seen:
                continue
            seen.add(url)
            existing.append(record)
        meta["images"] = json.dumps(existing, ensure_ascii=False)

    @staticmethod
    def _picture_page(picture: Any) -> int | None:
        for prov in getattr(picture, "prov", None) or []:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int):
                return page_no
        return None

    def build_chunks_from_plain_text(self, doc_file: str, doc_hash: str) -> list[dict[str, Any]]:
        """不依赖 Docling 的兜底分块：按页抽取纯文本后切块。"""
        pages = self._extract_plain_pages(doc_file)
        if not pages:
            raise RuntimeError(f"无法从源文件抽取文本: {doc_file}")

        chunk_chars = max(
            int(getattr(self.rag, "chunk_size", DEFAULT_CHUNK_SIZE) or DEFAULT_CHUNK_SIZE) * 2, 600
        )
        overlap_chars = max(
            int(getattr(self.rag, "chunk_overlap", DEFAULT_CHUNK_OVERLAP) or 0) * 2, 0
        )
        items: list[dict[str, Any]] = []
        for page_no, page_text in pages:
            for piece in self._split_text(page_text, chunk_chars, overlap_chars):
                meta = {
                    "section_title": "Document",
                    "section_hierarchy": "Document",
                    "page": page_no,
                    "source_type": "text",
                    "doc_hash": doc_hash,
                    "doc_file": doc_file,
                    "chunk_index": len(items),
                    "text_content": piece,
                }
                items.append(make_chunk_item(text=piece, metadata=meta))
        if not items:
            raise RuntimeError(f"纯文本分块未产生内容: {doc_file}")
        return items

    @staticmethod
    def _extract_plain_pages(doc_file: str) -> list[tuple[int, str]]:
        path = Path(doc_file)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(path))
            pages: list[tuple[int, str]] = []
            for index in range(len(pdf)):
                page = pdf[index]
                text = page.get_textpage().get_text_range() or ""
                page.close()
                pages.append((index + 1, text))
            pdf.close()
            return pages
        if suffix in (".txt", ".md"):
            return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
        if suffix == ".html":
            raw = path.read_text(encoding="utf-8", errors="ignore")
            text = re.sub(r"<script[\s\S]*?</script>", " ", raw, flags=re.I)
            text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
            text = re.sub(r"<[^>]+>", " ", text)
            return [(1, text)]
        if suffix == ".docx":
            import docx

            document = docx.Document(str(path))
            parts: list[str] = []
            blocks = (
                document.iter_inner_content()
                if hasattr(document, "iter_inner_content")
                else list(document.paragraphs) + list(document.tables)
            )
            for block in blocks:
                text = str(getattr(block, "text", "") or "").strip()
                if text:
                    parts.append(text)
                    continue
                rows = getattr(block, "rows", None)
                if not rows:
                    continue
                for row in rows:
                    cells = [str(getattr(cell, "text", "") or "").strip() for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
            return [(1, "\n".join(parts))]
        return []

    @staticmethod
    def _split_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
        normalized = re.sub(r"\s+\n", "\n", text or "").strip()
        if not normalized:
            return []
        chunks: list[str] = []
        step = max(chunk_chars - overlap_chars, 200)
        start = 0
        while start < len(normalized):
            piece = normalized[start : start + chunk_chars].strip()
            if piece:
                chunks.append(piece)
            if start + chunk_chars >= len(normalized):
                break
            start += step
        return chunks
