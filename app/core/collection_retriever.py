"""集合级检索器：论文层与元素层的稠密/稀疏召回（BaseCollectionRetriever 及其子类）。

从 hierarchical_retriever.py 拆出，公共导入路径仍可从原模块取得（原模块做了转发）。"""

import hashlib
import os
import pickle
import re
from typing import Any

from loguru import logger
from rank_bm25 import BM25Okapi

from app.core.hierarchical_types import RetrievalLevel, RetrievalResult
from app.core.rag_defaults import (
    DEFAULT_ELEMENT_RETRIEVER_TOP_K,
    DEFAULT_PAPER_RETRIEVER_TOP_K,
)
from app.core.section_filters import (
    is_noise_section_metadata,
)

BM25_CACHE_VERSION = 2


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
        self.bm25: Any = None
        self.doc_ids: list[str] = []
        self.doc_texts: list[str] = []
        self.doc_metadatas: list[dict[str, Any]] = []
        if self.enable_sparse:
            self._build_bm25_index()

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        if self._is_chinese_text(text):
            import jieba

            return list(jieba.cut(text))
        if self.tokenizer is not None:
            tokens = self.tokenizer.tokenize(text)
            return [t for t in tokens if t.strip()]
        return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9_]+", text.lower())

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
            section_ids = self._non_noise_section_ids()
            if section_ids:
                clauses.append({"section_id": {"$in": section_ids}})
            elif self._supports_structured_noise_filter():
                clauses.append({"is_noise_section": False})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _bm25_cache_signature(doc_ids: list[str], doc_texts: list[str]) -> str:
        digest = hashlib.sha256()
        for doc_id, text in zip(doc_ids, doc_texts, strict=False):
            digest.update(str(doc_id).encode("utf-8", errors="ignore"))
            digest.update(b"\0")
            digest.update(str(text).encode("utf-8", errors="ignore"))
            digest.update(b"\0")
        return digest.hexdigest()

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

    def _build_bm25_index(self):
        cache_path = None
        if self.persist_directory:
            cache_path = os.path.join(
                self.persist_directory, f"bm25_cache_{self.collection_label}.pkl"
            )

        try:
            collection_results = self.collection.get()
            self.doc_ids, self.doc_texts, self.doc_metadatas = self._extract_collection_documents(
                collection_results or {}
            )
            current_signature = self._bm25_cache_signature(self.doc_ids, self.doc_texts)
        except Exception as e:
            logger.warning(f"Failed to read {self.collection_label} collection for BM25 index: {e}")
            return

        # 尝试从磁盘加载缓存
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    cache_data = pickle.load(f)

                # 检查缓存有效性（通过文档总数对比）
                if (
                    cache_data.get("cache_version") == BM25_CACHE_VERSION
                    and cache_data.get("doc_signature") == current_signature
                    and len(cache_data.get("doc_ids", [])) == len(self.doc_ids)
                ):
                    self.bm25 = cache_data.get("bm25")
                    self.doc_ids = cache_data.get("doc_ids", [])
                    self.doc_texts = cache_data.get("doc_texts", [])
                    self.doc_metadatas = cache_data.get("doc_metadatas", [])
                    if self.bm25:
                        logger.info(
                            f"Loaded BM25 index from cache for {self.collection_label}: {len(self.doc_ids)} documents"
                        )
                        return
                else:
                    logger.info(f"BM25 cache for {self.collection_label} is stale, rebuilding...")
            except Exception as e:
                logger.warning(f"Failed to load BM25 cache for {self.collection_label}: {e}")

        # 重新构建索引
        try:
            if self.doc_texts:
                tokenized = [self._tokenize(text) for text in self.doc_texts]
                self.bm25 = BM25Okapi(tokenized)
                logger.info(
                    f"Built BM25 index for {self.collection_label} collection: {len(self.doc_texts)} documents"
                )

                # 保存到磁盘
                if cache_path:
                    try:
                        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                        with open(cache_path, "wb") as f:
                            pickle.dump(
                                {
                                    "cache_version": BM25_CACHE_VERSION,
                                    "doc_signature": current_signature,
                                    "bm25": self.bm25,
                                    "doc_ids": self.doc_ids,
                                    "doc_texts": self.doc_texts,
                                    "doc_metadatas": self.doc_metadatas,
                                },
                                f,
                            )
                        logger.info(f"Saved BM25 index to cache for {self.collection_label}")
                    except Exception as e:
                        logger.warning(
                            f"Failed to save BM25 cache for {self.collection_label}: {e}"
                        )
        except Exception as e:
            logger.warning(f"Failed to build BM25 index for {self.collection_label}s: {e}")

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
                score = 1.0 / (dist + 1e-8) if dist > 0 else 1.0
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
        if not self.enable_sparse:
            return results
        if not self.bm25 or not self.doc_texts:
            return results

        try:
            query_tokens = self._tokenize(query)
            if not query_tokens:
                return results

            # 直接复用构造时预建的 self.bm25 索引：rank_bm25 的 get_scores 会一次性
            # 返回全量文档（顺序与 self.doc_texts 一致）的得分，无需每查询都重新分词
            # 并重建 BM25Okapi —— 这是此前检索慢的主要 CPU 开销来源。
            all_scores = self.bm25.get_scores(query_tokens)

            allowed_hashes = None
            if allowed_doc_hashes:
                allowed_hashes = {
                    str(doc_hash).strip().lower()
                    for doc_hash in allowed_doc_hashes
                    if isinstance(doc_hash, str) and str(doc_hash).strip()
                }

            scored_indices: list[tuple[int, float]] = []
            for idx, raw_score in enumerate(all_scores):
                score = float(raw_score)
                if score <= 0:
                    continue
                meta = self._metadata_at(idx)
                if is_noise_section_metadata(meta):
                    continue
                if allowed_hashes is not None:
                    meta_hash = str(meta.get("doc_hash") or "").strip().lower()
                    if meta_hash not in allowed_hashes:
                        continue
                scored_indices.append((idx, score))

            scored_indices.sort(key=lambda item: item[1], reverse=True)
            for idx, score in scored_indices[:topn]:
                results.append(
                    RetrievalResult(
                        id=self.doc_ids[idx],
                        content=self.doc_texts[idx],
                        score=score,
                        level=self.level,
                        metadata=self._metadata_at(idx),
                    )
                )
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


