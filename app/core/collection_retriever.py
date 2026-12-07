"""集合级检索器：论文层与元素层的稠密/稀疏召回（BaseCollectionRetriever 及其子类）。

稀疏检索已升级为 SQLite FTS5 增量全文索引（见 app.core.fts_index），取代旧版全量内存
rank-bm25 + pickle 缓存；公共导入路径仍可从 hierarchical_retriever 取得。"""

import os
import re
from typing import Any

from loguru import logger

from app.core.fts_index import SqliteFtsIndex, default_tokenize
from app.core.hierarchical_types import RetrievalLevel, RetrievalResult
from app.core.rag_defaults import (
    DEFAULT_ELEMENT_RETRIEVER_TOP_K,
    DEFAULT_PAPER_RETRIEVER_TOP_K,
)
from app.core.section_filters import (
    is_noise_section_metadata,
)

# 保留常量导出名以兼容历史导入路径（v3 起已升级为 SQLite FTS5 增量全文索引）
BM25_CACHE_VERSION = 3


class BaseCollectionRetriever:
    """通用检索器 稠密检索 + 稀疏检索(BM25)"""

    level = ""
    collection_label = ""
    default_top_k = DEFAULT_PAPER_RETRIEVER_TOP_K

    def __init__(
        self,
        collection,
        embedding_fn,
        enable_sparse: bool = True,
        persist_directory: str | None = None,
        tokenizer: Any = None,
    ):
        self.collection = collection
        self.embedding_fn = embedding_fn
        self.enable_sparse = bool(enable_sparse)
        self.persist_directory = persist_directory
        self.tokenizer = tokenizer
        self.fts_index: SqliteFtsIndex | None = None
        self.bm25: Any = None  # 保留属性名以兼容外部探测，实际由 fts_index 驱动
        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.doc_metadatas: list[dict[str, Any]] = []
        if self.enable_sparse:
            self._build_bm25_index()

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        # 统一使用 default_tokenize，避免英文走 BPE/WordPiece 子词分词导致与中文/符号口径不一致
        return default_tokenize(text)

    @staticmethod
    def _detect_chinese_ratio(text: str) -> float:
        if not text:
            return 0.0
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
        total_chars = len(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]", text))
        if total_chars == 0:
            return 0.0
        return len(chinese_chars) / total_chars

    def _is_chinese_text(self, text: str, threshold: float = 0.3) -> bool:
        return self._detect_chinese_ratio(text) >= threshold

    def _metadata_at(self, idx: int) -> dict[str, Any]:
        if idx < len(self.doc_metadatas) and isinstance(self.doc_metadatas[idx], dict):
            return self.doc_metadatas[idx]
        return {}

    def _supports_structured_noise_filter(self) -> bool:
        metadatas = [
            meta
            for meta in self.doc_metadatas
            if isinstance(meta, dict) and meta.get("level") != RetrievalLevel.PAPER.value
        ]
        return bool(metadatas) and all("is_noise_section" in meta for meta in metadatas)

    def _non_noise_section_ids(self) -> list[str]:
        section_ids = {
            str(meta.get("section_id") or "").strip()
            for meta in self.doc_metadatas
            if isinstance(meta, dict)
            and meta.get("level") != RetrievalLevel.PAPER.value
            and not is_noise_section_metadata(meta)
        }
        return sorted(section_id for section_id in section_ids if section_id)

    def _where_clause_for_doc_hashes(
        self,
        allowed_doc_hashes: set[str] | None,
        exclude_noise_sections: bool = True,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if not allowed_doc_hashes:
            normalized_hashes = []
        else:
            normalized_hashes = sorted(
                {
                    str(doc_hash).strip().lower()
                    for doc_hash in allowed_doc_hashes
                    if isinstance(doc_hash, str) and str(doc_hash).strip()
                }
            )
        if normalized_hashes:
            clauses.append({"doc_hash": {"$in": normalized_hashes}})
        if exclude_noise_sections:
            if self._supports_structured_noise_filter():
                clauses.append({"is_noise_section": False})
            else:
                section_ids = self._non_noise_section_ids()
                if section_ids and len(section_ids) <= 500:
                    clauses.append({"section_id": {"$in": section_ids}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _extract_collection_documents(
        results: dict[str, Any],
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        raw_ids = results.get("ids") or []
        raw_docs = results.get("documents") or []
        raw_metas = results.get("metadatas") or []
        doc_ids: list[str] = []
        doc_texts: list[str] = []
        doc_metadatas: list[dict[str, Any]] = []
        for index, document in enumerate(raw_docs):
            if document is None:
                continue
            meta = raw_metas[index] if index < len(raw_metas) else {}
            meta_dict = dict(meta) if isinstance(meta, dict) else {}
            if is_noise_section_metadata(meta_dict):
                continue
            doc_ids.append(
                str(raw_ids[index])
                if index < len(raw_ids) and raw_ids[index] is not None
                else str(index)
            )
            doc_texts.append(str(document))
            doc_metadatas.append(meta_dict)
        return doc_ids, doc_texts, doc_metadatas

    def _fts_db_path(self) -> str | None:
        if not self.persist_directory:
            return None
        label = self.collection_label or "default"
        return os.path.join(self.persist_directory, f"fts_{label}.sqlite3")

    def _build_bm25_index(self):
        """使用 SQLite FTS5 按文档签名增量同步稀疏全文索引（无需全量重算或 pickle）。"""
        try:
            collection_results = self.collection.get()
            self.doc_ids, self.doc_texts, self.doc_metadatas = self._extract_collection_documents(
                collection_results or {}
            )
        except Exception as e:
            logger.warning(f"Failed to read {self.collection_label} collection for FTS5 index: {e}")
            return

        try:
            if self.fts_index is None:
                self.fts_index = SqliteFtsIndex(
                    db_path=self._fts_db_path(),
                    tokenizer=self._tokenize,
                )
            stats = self.fts_index.sync_from_collection(
                self.doc_ids, self.doc_texts, self.doc_metadatas
            )
            self.bm25 = self.fts_index if stats["total"] > 0 else None
            logger.info(
                f"Synced SQLite FTS5 index for {self.collection_label}: "
                f"total={stats['total']} changed={stats['added_or_updated']} deleted={stats['deleted']}"
            )
        except Exception as e:
            logger.warning(f"Failed to sync FTS5 index for {self.collection_label}: {e}")

    def upsert_sparse_documents(
        self,
        doc_ids: list[str],
        doc_texts: list[str],
        doc_metadatas: list[dict[str, Any]],
    ) -> None:
        """增量写入一批文档块到 FTS5 索引。"""
        if not self.enable_sparse or not doc_ids:
            return
        if self.fts_index is None:
            self.fts_index = SqliteFtsIndex(
                db_path=self._fts_db_path(),
                tokenizer=self._tokenize,
            )
        filtered_ids: list[str] = []
        filtered_texts: list[str] = []
        filtered_metas: list[dict[str, Any]] = []
        for idx, doc_id in enumerate(doc_ids):
            meta = dict(doc_metadatas[idx]) if idx < len(doc_metadatas) else {}
            if is_noise_section_metadata(meta):
                continue
            filtered_ids.append(str(doc_id))
            filtered_texts.append(str(doc_texts[idx]) if idx < len(doc_texts) else "")
            filtered_metas.append(meta)
        if filtered_ids:
            self.fts_index.upsert_documents(filtered_ids, filtered_texts, filtered_metas)
            self.bm25 = self.fts_index
            existing_pos = {doc_id: pos for pos, doc_id in enumerate(self.doc_ids)}
            for doc_id, text, meta in zip(filtered_ids, filtered_texts, filtered_metas, strict=False):
                pos = existing_pos.get(doc_id)
                if pos is not None:
                    self.doc_texts[pos] = text
                    self.doc_metadatas[pos] = meta
                else:
                    existing_pos[doc_id] = len(self.doc_ids)
                    self.doc_ids.append(doc_id)
                    self.doc_texts.append(text)
                    self.doc_metadatas.append(meta)

    def delete_sparse_by_doc_hash(self, doc_hash: str) -> None:
        """按论文 doc_hash 增量清理 FTS5 索引记录。"""
        if self.fts_index is not None and doc_hash:
            self.fts_index.delete_by_doc_hash(doc_hash)
            normalized = str(doc_hash).strip().lower()
            kept_ids: list[str] = []
            kept_texts: list[str] = []
            kept_metas: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(self.doc_ids):
                meta = self._metadata_at(idx)
                if str(meta.get("doc_hash") or "").strip().lower() == normalized:
                    continue
                kept_ids.append(doc_id)
                kept_texts.append(self.doc_texts[idx] if idx < len(self.doc_texts) else "")
                kept_metas.append(meta)
            self.doc_ids = kept_ids
            self.doc_texts = kept_texts
            self.doc_metadatas = kept_metas

    def _dense_search(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None = None,
    ) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        try:
            where_clause = self._where_clause_for_doc_hashes(allowed_doc_hashes)
            query_embedding = self.embedding_fn([query])
            try:
                query_results = self.collection.query(
                    query_embeddings=query_embedding,
                    n_results=topn,
                    where=where_clause,
                )
            except Exception as exc:
                if where_clause and self._supports_structured_noise_filter():
                    logger.warning(
                        f"{self.collection_label.capitalize()} dense pre-filter failed, retry without noise pre-filter: {exc}"
                    )
                    query_results = self.collection.query(
                        query_embeddings=query_embedding,
                        n_results=topn,
                        where=self._where_clause_for_doc_hashes(
                            allowed_doc_hashes,
                            exclude_noise_sections=False,
                        ),
                    )
                else:
                    raise
            ids = (query_results.get("ids") or [[]])[0]
            docs = (query_results.get("documents") or [[]])[0]
            metas = (query_results.get("metadatas") or [[]])[0]
            distances = (query_results.get("distances") or [[]])[0]
            allowed_hashes = None
            if allowed_doc_hashes:
                allowed_hashes = {
                    str(doc_hash).strip().lower()
                    for doc_hash in allowed_doc_hashes
                    if isinstance(doc_hash, str) and str(doc_hash).strip()
                }

            for doc_id, doc, meta, dist in zip(ids, docs, metas, distances, strict=False):
                if not doc:
                    continue
                if is_noise_section_metadata(meta or {}):
                    continue
                if allowed_hashes is not None:
                    meta_hash = str((meta or {}).get("doc_hash") or "").strip().lower()
                    if meta_hash not in allowed_hashes:
                        continue
                # 余弦距离越小越相似；dist == 0（完全匹配）必须得分最高，不能退化为 1.0。
                safe_dist = max(float(dist), 0.0) if dist is not None else 1.0
                score = 1.0 / (safe_dist + 1e-6)
                results.append(
                    RetrievalResult(
                        id=doc_id,
                        content=doc,
                        score=score,
                        level=self.level,
                        metadata=meta or {},
                    )
                )
        except Exception as e:
            logger.warning(f"{self.collection_label.capitalize()} dense search failed: {e}")
        return results

    def _sparse_search(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None = None,
    ) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        if not self.enable_sparse or self.fts_index is None:
            return results

        try:
            hits = self.fts_index.search(
                query,
                topn=max(int(topn) * 2, int(topn)),
                allowed_doc_hashes=allowed_doc_hashes,
            )
            for doc_id, content, score, meta in hits:
                if is_noise_section_metadata(meta):
                    continue
                results.append(
                    RetrievalResult(
                        id=doc_id,
                        content=content,
                        score=score,
                        level=self.level,
                        metadata=meta,
                    )
                )
                if len(results) >= topn:
                    break
        except Exception as e:
            logger.warning(f"{self.collection_label.capitalize()} sparse search failed: {e}")
        return results

    def retrieve(
        self,
        query: str,
        topn: int | None = None,
        allowed_doc_hashes: set[str] | None = None,
    ) -> tuple[list[RetrievalResult], list[RetrievalResult]]:
        resolved_topn = topn or self.default_top_k
        return (
            self._dense_search(query, resolved_topn, allowed_doc_hashes=allowed_doc_hashes),
            self._sparse_search(query, resolved_topn, allowed_doc_hashes=allowed_doc_hashes),
        )


class PaperRetriever(BaseCollectionRetriever):
    """论文层检索器 - 仅稠密检索（不构建 BM25）"""

    level = RetrievalLevel.PAPER.value
    collection_label = "paper"
    default_top_k = DEFAULT_PAPER_RETRIEVER_TOP_K

    def __init__(
        self,
        collection,
        embedding_fn,
        persist_directory: str | None = None,
        tokenizer: Any = None,
    ):
        super().__init__(
            collection,
            embedding_fn,
            enable_sparse=False,
            persist_directory=persist_directory,
            tokenizer=tokenizer,
        )


class ElementRetriever(BaseCollectionRetriever):
    """要素层检索器 - 支持稠密检索 + 稀疏检索(BM25)"""

    level = RetrievalLevel.ELEMENT.value
    collection_label = "element"
    default_top_k = DEFAULT_ELEMENT_RETRIEVER_TOP_K

    def __init__(
        self,
        collection,
        embedding_fn,
        persist_directory: str | None = None,
        tokenizer: Any = None,
    ):
        super().__init__(
            collection,
            embedding_fn,
            enable_sparse=True,
            persist_directory=persist_directory,
            tokenizer=tokenizer,
        )


