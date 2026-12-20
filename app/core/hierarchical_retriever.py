"""
分层检索器（HierarchicalChromaRetriever）：Chroma 集合的读写入口。

HybridRetriever 已拆到 hybrid_retriever.py，论文层/元素层集合检索器已拆到
collection_retriever.py；这里转发导出，旧导入路径保持可用。
"""

import os
import re
from typing import Any

from langchain_core.documents import Document
from loguru import logger

from app.core.collection_retriever import (
    BM25_CACHE_VERSION,
    BaseCollectionRetriever,
    ElementRetriever,
    PaperRetriever,
)
from app.core.db_utils import ChromaWriteGuard
from app.core.hierarchical_payload_builder import build_hierarchical_document_payloads
from app.core.hierarchical_types import FusedResult
from app.core.hybrid_retriever import RECOMMENDED_CONFIG, HybridRetriever
from app.core.rag_defaults import (
    DEFAULT_HYBRID_RETRIEVE_TOP_N,
    DEFAULT_RERANK_MODEL_NAME,
)
from app.core.section_filters import (
    is_gap_section_metadata,
    is_noise_section_metadata,
    is_survey_section_metadata,
    normalize_section_title,
)

__all__ = [
    "BM25_CACHE_VERSION",
    "BaseCollectionRetriever",
    "ElementRetriever",
    "HierarchicalChromaRetriever",
    "HybridRetriever",
    "PaperRetriever",
    "RECOMMENDED_CONFIG",
]


class HierarchicalChromaRetriever:
    """分层 Chroma 检索器。"""

    def __init__(
        self,
        persist_directory: str,
        embedding_model_name_or_path: str,
        device: str = "cpu",
        rerank_model_name_or_path: str = DEFAULT_RERANK_MODEL_NAME,
        embedding_config: dict[str, Any] | None = None,
        rerank_config: dict[str, Any] | None = None,
    ):
        self.persist_directory = persist_directory
        self.embedding_model_name_or_path = embedding_model_name_or_path
        self.device = device
        self.rerank_model_name_or_path = rerank_model_name_or_path
        self.embedding_config = dict(embedding_config or {})
        self.rerank_config = dict(rerank_config or {})
        self.retriever = self._create_retriever()
        self.langchain_embeddings = self.retriever.langchain_embeddings

    def _create_retriever(self) -> HybridRetriever:
        return HybridRetriever(
            persist_directory=self.persist_directory,
            embedding_model_name_or_path=self.embedding_model_name_or_path,
            device=self.device,
            rerank_model_name_or_path=self.rerank_model_name_or_path,
            embedding_config=getattr(self, "embedding_config", None),
            rerank_config=getattr(self, "rerank_config", None),
        )

    def get_embedding_status(self) -> dict[str, Any]:
        if hasattr(self.retriever, "get_embedding_status"):
            return self.retriever.get_embedding_status()
        return {}

    def refresh_indexes(self):
        self.retriever.refresh_indexes()

    @staticmethod
    def _normalize_collection_values(values):
        if values is None:
            return []
        if hasattr(values, "tolist"):
            return values.tolist()
        if isinstance(values, tuple):
            return list(values)
        return values

    def _iter_named_collections(self):
        return (
            ("paper", self.retriever.paper_collection),
            ("section", self.retriever.section_collection),
            ("element", self.retriever.element_collection),
        )

    def _replace_collection_contents(self, collection, data: dict[str, Any]):
        with ChromaWriteGuard():
            existing = collection.get()
            existing_ids = self._normalize_collection_values(existing.get("ids")) if existing else []
            if existing_ids:
                collection.delete(ids=existing_ids)
            ids = self._normalize_collection_values(data.get("ids"))
            docs = self._normalize_collection_values(data.get("documents"))
            metas = self._normalize_collection_values(data.get("metadatas"))
            embeddings = self._normalize_collection_values(data.get("embeddings"))
            if ids:
                resolved_embeddings = embeddings if embeddings else None
                collection.upsert(
                    ids=ids, documents=docs, metadatas=metas, embeddings=resolved_embeddings
                )

    def build_element_metadata_index(self) -> dict[str, dict[str, Any]]:
        results = self.retriever.element_collection.get(include=["metadatas"])
        ids = self._normalize_collection_values(results.get("ids"))
        metadatas = self._normalize_collection_values(results.get("metadatas"))
        return {
            str(record_id): dict(meta or {})
            for record_id, meta in zip(ids, metadatas, strict=False)
            if record_id is not None
        }

    def get_index_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for level, collection in self._iter_named_collections():
            result = collection.get()
            counts[level] = len(self._normalize_collection_values(result.get("ids")))
        return counts

    def list_paper_records(self) -> list[dict[str, Any]]:
        """列出论文层全部记录（供知识库管理使用）。"""
        return self._list_collection_records(self.retriever.paper_collection)

    def get_document_vector_counts(self) -> dict[str, dict[str, int]]:
        """按 doc_hash 汇总章节层与元素层的实际向量条数。

        供知识库一致性扫描使用：论文层声明了 section/chunk 数量，但实际
        章节或元素向量缺失时，可据此定位需要重建索引的文档。
        """
        counts: dict[str, dict[str, int]] = {"section": {}, "element": {}}
        for level, collection in self._iter_named_collections():
            if level not in counts:
                continue
            result = collection.get(include=["metadatas"])
            metadatas = self._normalize_collection_values(result.get("metadatas"))
            for meta in metadatas:
                doc_hash = str((meta or {}).get("doc_hash") or "").strip().lower()
                if not doc_hash:
                    continue
                counts[level][doc_hash] = counts[level].get(doc_hash, 0) + 1
        return counts

    def list_section_records(self, doc_hash: str) -> list[dict[str, Any]]:
        """列出指定文档在章节层的全部记录。"""
        resolved_hash = str(doc_hash or "").strip().lower()
        if not resolved_hash:
            return []
        return self._list_collection_records(
            self.retriever.section_collection,
            where={"doc_hash": resolved_hash},
        )

    def list_element_records(self, doc_hash: str) -> list[dict[str, Any]]:
        """列出指定文档在元素层的全部记录（含正文与元数据）。"""
        resolved_hash = str(doc_hash or "").strip().lower()
        if not resolved_hash:
            return []
        return self._list_collection_records(
            self.retriever.element_collection,
            where={"doc_hash": resolved_hash},
        )

    def export_document_chunks(self, doc_hash: str) -> list[dict[str, Any]]:
        """导出指定文档已入库的元素级分块，用于离线重建索引。

        Args:
            doc_hash: 文档哈希

        Returns:
            List[Dict[str, Any]]: 可直接回灌 index_document 的 chunk_items
        """
        resolved_hash = str(doc_hash or "").strip().lower()
        if not resolved_hash:
            return []
        for level, collection in self._iter_named_collections():
            if level != "element":
                continue
            records = self._list_collection_records(
                collection,
                where={"doc_hash": resolved_hash},
                include_documents=True,
            )
            items: list[dict[str, Any]] = []
            for record in records:
                meta = dict(record.get("metadata") or {})
                text = str(meta.get("text_content") or record.get("document") or "").strip()
                meta.pop("doc_hash", None)
                meta.pop("text_content", None)
                if not text:
                    continue
                items.append({"text": text, "metadata": meta})
            return items
        return []

    def delete_document_vectors(self, doc_hash: str) -> dict[str, int]:
        """删除指定文档在三级 collection 中的全部向量。

        Returns:
            Dict[str, int]: 各层级实际删除的向量条数
        """
        resolved_hash = str(doc_hash or "").strip().lower()
        if not resolved_hash:
            raise ValueError("doc_hash 不能为空")

        deleted: dict[str, int] = {}
        with ChromaWriteGuard():
            for level, collection in self._iter_named_collections():
                existing = collection.get(
                    where={"doc_hash": resolved_hash},
                    include=["metadatas"],
                )
                ids = self._normalize_collection_values(existing.get("ids")) if existing else []
                if ids:
                    collection.delete(ids=[str(record_id) for record_id in ids])
                deleted[level] = len(ids)
        self.refresh_indexes() if not self.retriever.delete_sparse_doc(resolved_hash) else None
        return deleted

    def _list_collection_records(
        self,
        collection,
        *,
        where: dict[str, Any] | None = None,
        include_documents: bool = True,
    ) -> list[dict[str, Any]]:
        """按条件读取 collection 记录，并统一为 {id, document, metadata} 结构。"""
        include = ["metadatas"]
        if include_documents:
            include.append("documents")
        query_kwargs: dict[str, Any] = {"include": include}
        if where is not None:
            query_kwargs["where"] = where
        result = collection.get(**query_kwargs)

        ids = self._normalize_collection_values(result.get("ids"))
        documents = (
            self._normalize_collection_values(result.get("documents")) if include_documents else []
        )
        metadatas = self._normalize_collection_values(result.get("metadatas"))

        records: list[dict[str, Any]] = []
        for index, record_id in enumerate(ids):
            records.append(
                {
                    "id": str(record_id),
                    "document": documents[index] if index < len(documents) else "",
                    "metadata": dict(metadatas[index] or {}) if index < len(metadatas) else {},
                }
            )
        return records

    def has_indexed_content(self) -> bool:
        return self.get_index_counts().get("element", 0) > 0

    @staticmethod
    def _normalized_directory(path: str) -> str:
        """统一目录比较口径，避免 Windows 大小写/相对路径导致误判。"""
        return os.path.normcase(os.path.abspath(str(path or "")))

    def save_persist_directory(self, persist_directory: str):
        if not persist_directory:
            return
        if self._normalized_directory(persist_directory) == self._normalized_directory(
            self.persist_directory
        ):
            self.refresh_indexes()
            return
        snapshot = {
            level: collection.get(include=["documents", "metadatas", "embeddings"])
            for level, collection in self._iter_named_collections()
        }
        self.switch_persist_directory(persist_directory)
        for level, collection in self._iter_named_collections():
            self._replace_collection_contents(collection, snapshot.get(level, {}))
        self.refresh_indexes()

    def load_persist_directory(self, persist_directory: str):
        if not persist_directory:
            return
        if self._normalized_directory(persist_directory) == self._normalized_directory(
            self.persist_directory
        ):
            # 启动时 active 目录通常就是构造时绑定的目录，此时跨实例
            # 重建 retriever 会重复加载 embedding/reranker/BM25。
            return
        self.switch_persist_directory(persist_directory)

    def switch_persist_directory(self, persist_directory: str):
        if not persist_directory:
            return
        if (
            self._normalized_directory(persist_directory)
            == self._normalized_directory(self.persist_directory)
            and getattr(self, "retriever", None) is not None
        ):
            return
        self.persist_directory = persist_directory
        self.retriever = self._create_retriever()
        self.langchain_embeddings = self.retriever.langchain_embeddings

    def index_document(self, doc_hash: str, doc_file: str, chunk_items, llm: Any = None):
        """索引文档到三级 ChromaDB collection。

        Args:
            doc_hash: 文档哈希
            doc_file: 文档文件路径
            chunk_items: 分块列表，支持 List[Dict] 或 List[Document]
            llm: 可选的生成模型；传入时会在索引阶段为每个章节 AI 判角色并固化到 metadata。
                 模型不可用时传 None，章节角色留给运行时 DocumentReader 走规则链兜底。
        """
        # 统一转换为 dict 格式（兼容 LangChain Document 和原始 dict）
        normalized_chunks = []
        for item in chunk_items:
            if isinstance(item, Document):
                normalized_chunks.append(
                    {
                        "text": item.page_content,
                        "metadata": dict(item.metadata),
                    }
                )
            elif isinstance(item, dict):
                normalized_chunks.append(item)
        # -------- AI 章节角色标注（可选） --------
        role_annotator = None
        if llm is not None:
            try:
                from app.core.section_role_annotator import annotate_section_roles

                def role_annotator_fn(metas, title):
                    return annotate_section_roles(llm, metas, title)

                role_annotator = role_annotator_fn
            except Exception:
                role_annotator = None

        payloads = build_hierarchical_document_payloads(
            doc_hash=doc_hash,
            doc_file=doc_file,
            chunk_items=normalized_chunks,
            section_role_annotator=role_annotator,
        )
        for level in ("paper", "element"):
            level_payload = payloads[level]
            if not level_payload["ids"]:
                continue
            target_collection = getattr(self.retriever, f"{level}_collection", None)
            self.retriever.upsert_collection(
                target_collection,
                ids=level_payload["ids"],
                documents=level_payload["documents"],
                metadatas=level_payload["metadatas"],
            )
        section_payload = payloads["section"]
        if section_payload["ids"]:
            if hasattr(self.retriever, "upsert_section_collection"):
                self.retriever.upsert_section_collection(
                    ids=section_payload["ids"],
                    documents=section_payload["documents"],
                    metadatas=section_payload["metadatas"],
                )
            else:
                self.retriever.upsert_collection(
                    self.retriever.section_collection,
                    ids=section_payload["ids"],
                    documents=section_payload["documents"],
                    metadatas=section_payload["metadatas"],
                )
        if not (
            hasattr(self.retriever, "upsert_sparse_payloads")
            and self.retriever.upsert_sparse_payloads(payloads)
        ):
            self.refresh_indexes()

    def retrieve(
        self,
        query: str,
        topn: int = DEFAULT_HYBRID_RETRIEVE_TOP_N,
        allowed_doc_hashes: set[str] | None = None,
        intent: str | None = None,
    ) -> dict[str, Any]:
        return self.retriever.retrieve(
            query, topn, allowed_doc_hashes=allowed_doc_hashes, intent=intent
        )

    def build_document_overview_context(self, doc_hash: str, query: str = "") -> dict[str, Any]:
        return self.retriever.build_document_overview_context(doc_hash=doc_hash, query=query)

    def retrieve_parent_candidates(
        self,
        query: str,
        topn: int = DEFAULT_HYBRID_RETRIEVE_TOP_N,
        allowed_doc_hashes: set[str] | None = None,
        intent: str | None = None,
        section_predicate: Any | None = None,
    ) -> list[FusedResult]:
        resolved_intent = (intent or "").strip().lower() if isinstance(intent, str) else ""
        return self.retriever.retrieve_parent_candidates(
            query=query,
            topn=topn,
            allowed_doc_hashes=allowed_doc_hashes,
            intent=resolved_intent,
            section_predicate=section_predicate,
        )

    def retrieve_child_candidates(
        self,
        query: str,
        topn: int = DEFAULT_HYBRID_RETRIEVE_TOP_N,
        allowed_doc_hashes: set[str] | None = None,
        intent: str | None = None,
        element_predicate: Any | None = None,
    ) -> list[FusedResult]:
        resolved_intent = (intent or "").strip().lower() if isinstance(intent, str) else ""
        return self.retriever.retrieve_child_candidates(
            query=query,
            topn=topn,
            allowed_doc_hashes=allowed_doc_hashes,
            intent=resolved_intent,
            element_predicate=element_predicate,
        )

    def build_context_from_parents(self, parents: list[FusedResult], query: str) -> dict[str, Any]:
        if not parents:
            return self.retriever._empty_response()
        return self.retriever.context_builder.build(parents, query=query)

    def build_context_from_fused_results(
        self, fused_results: list[FusedResult], query: str
    ) -> dict[str, Any]:
        if not fused_results:
            return self.retriever._empty_response()
        return self.retriever.context_builder.build(fused_results, query=query)

    # ------------------------------------------------------------------
    # 结构化综述 / 空白扫描：不走 top-k 相似度，直接按论文与章节骨架取证
    # ------------------------------------------------------------------
    @staticmethod
    def _paper_year(meta: dict[str, Any]) -> int | None:
        """从论文元数据的多种年份字段中取第一个合理年份。"""
        for key in ("year", "publish_year", "publication_year", "published_at", "date"):
            value = meta.get(key)
            if isinstance(value, (int, float)):
                year = int(value)
                if 1800 <= year <= 2100:
                    return year
                continue
            text = str(value or "").strip()
            match = re.search(r"(19|20)\d{2}", text)
            if match:
                return int(match.group(0))
        return None

    @classmethod
    def _section_priority(cls, meta: dict[str, Any], *, gap: bool) -> int:
        """按章节语义给综述/空白扫描排序，避免只按文件出现顺序截断。"""
        role = cls._section_role(meta, gap=gap)
        priorities = (
            {
                "limitation": 0,
                "future_work": 1,
                "impact": 2,
                "discussion": 3,
                "conclusion": 4,
            }
            if gap
            else {
                "introduction": 0,
                "related_work": 1,
                "background": 2,
                "conclusion": 3,
                "future_work": 4,
            }
        )
        return priorities.get(role, 9)

    def _scope_paper_records(
        self, allowed_doc_hashes: set[str] | None = None
    ) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        allowed = None
        if allowed_doc_hashes is not None:
            allowed = {str(value).strip().lower() for value in allowed_doc_hashes if value}
        records: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        for record in self.list_paper_records():
            meta = dict(record.get("metadata") or {})
            doc_hash = self.retriever._doc_hash_from_meta(meta)
            if not doc_hash:
                continue
            if allowed is not None and doc_hash not in allowed:
                continue
            records.append((doc_hash, meta, record))
        records.sort(
            key=lambda item: (
                self._paper_year(item[1]) or 10**6,
                str(item[1].get("title") or item[1].get("paper_title") or ""),
            )
        )
        return records

    def _sections_and_elements(
        self, doc_hash: str
    ) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
        sections = self.retriever._sort_section_records(self.list_section_records(doc_hash))
        elements = self._list_collection_records(
            self.retriever.element_collection,
            where={"doc_hash": doc_hash},
            include_documents=True,
        )
        by_section: dict[str, list[dict[str, Any]]] = {}
        for element in elements:
            meta = dict(element.get("metadata") or {})
            section_id = str(meta.get("section_id") or "").strip()
            if section_id:
                by_section.setdefault(section_id, []).append(element)
        return sections, by_section

    def _section_text(
        self,
        section: dict[str, Any],
        elements_by_section: dict[str, list[dict[str, Any]]] | None = None,
        *,
        limit: int,
    ) -> str:
        """优先用章节记录自带全文，避免综述/空白扫描为每篇论文重取全部元素。"""
        document = str(section.get("document") or "").strip()
        if document:
            return self.retriever._truncate_text(document, limit).strip()
        text = self.retriever._section_full_text(section, elements_by_section or {})
        return self.retriever._truncate_text(text, limit).strip()

    @staticmethod
    def _section_role(meta: dict[str, Any], *, gap: bool = False) -> str:
        normalized = normalize_section_title(meta.get("section_title"))
        if gap:
            if "future" in normalized or "未来" in normalized:
                return "future_work"
            if "limitation" in normalized or "局限" in normalized or "不足" in normalized:
                return "limitation"
            if (
                "broader impact" in normalized
                or "broader impacts" in normalized
                or "impact" in normalized
                or "影响" in normalized
                or "risk" in normalized
                or "风险" in normalized
            ):
                return "impact"
            if "conclusion" in normalized or "结论" in normalized:
                return "conclusion"
            return "discussion"
        if "intro" in normalized or "引言" in normalized:
            return "introduction"
        if "related" in normalized or "相关工作" in normalized:
            return "related_work"
        if "background" in normalized or "背景" in normalized:
            return "background"
        if "conclusion" in normalized or "结论" in normalized:
            return "conclusion"
        if "future" in normalized or "未来" in normalized:
            return "future_work"
        return "section"

    def _select_survey_sections(
        self,
        sections: list[dict[str, Any]],
        *,
        max_sections: int,
    ) -> list[dict[str, Any]]:
        candidates = [
            section
            for section in sections
            if not is_noise_section_metadata(section.get("metadata") or {})
        ]
        survey_sections = [
            section
            for section in candidates
            if is_survey_section_metadata(section.get("metadata") or {})
        ]
        survey_sections.sort(
            key=lambda section: (
                self._section_priority(section.get("metadata") or {}, gap=False),
                self.retriever._as_int((section.get("metadata") or {}).get("start_page"), 10**6),
                self.retriever._as_int(
                    (section.get("metadata") or {}).get("section_number"), 10**6
                ),
            )
        )
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for section in survey_sections:
            section_id = str(section.get("id") or "")
            if section_id in seen:
                continue
            seen.add(section_id)
            selected.append(section)
            if len(selected) >= max_sections:
                return selected

        for section in candidates:
            section_id = str(section.get("id") or "")
            if section_id in seen:
                continue
            seen.add(section_id)
            selected.append(section)
            if len(selected) >= max_sections:
                break
        return selected

    def _select_gap_sections(
        self,
        sections: list[dict[str, Any]],
        *,
        max_sections: int,
    ) -> list[dict[str, Any]]:
        candidates = [
            section
            for section in sections
            if not is_noise_section_metadata(section.get("metadata") or {})
            and is_gap_section_metadata(section.get("metadata") or {})
        ]
        candidates.sort(
            key=lambda section: (
                self._section_priority(section.get("metadata") or {}, gap=True),
                -self.retriever._as_int((section.get("metadata") or {}).get("chunk_count"), 0),
                self.retriever._as_int((section.get("metadata") or {}).get("start_page"), 10**6),
            )
        )
        return candidates[:max_sections]

    def build_survey_context(
        self,
        query: str = "",
        allowed_doc_hashes: set[str] | None = None,
        *,
        max_papers: int = 6,
        max_sections_per_paper: int = 2,
        max_chars: int = 1200,
    ) -> list[dict[str, Any]]:
        """综述/脉络：枚举论文层，按摘要 + 引言/相关工作/结论章节取证。"""
        references: list[dict[str, Any]] = []
        for doc_hash, paper_meta, _record in self._scope_paper_records(allowed_doc_hashes)[
            :max_papers
        ]:
            title = str(
                paper_meta.get("title") or paper_meta.get("paper_title") or doc_hash
            ).strip()
            year = self._paper_year(paper_meta)
            abstract = str(paper_meta.get("abstract") or "").strip()
            paper_common = {
                "doc_hash": doc_hash,
                "paper_id": paper_meta.get("paper_id", f"{doc_hash}_paper"),
                "paper_title": title,
                "title": title,
                "paper_authors": paper_meta.get("authors") or paper_meta.get("author") or "",
                "paper_venue": paper_meta.get("venue") or "",
                "paper_file_name": paper_meta.get("file_name") or "",
                "paper_page_count": paper_meta.get("page_count"),
                "paper_section_count": paper_meta.get("section_count"),
                "corpus_name": paper_meta.get("corpus_name") or "",
            }
            if abstract:
                references.append(
                    {
                        "text": f"【摘要】{self.retriever._truncate_text(abstract, max_chars)}",
                        "metadata": {
                            **paper_common,
                            "section_title": "Abstract",
                            "section_number": "0",
                            "page": 1,
                            "page_start": 1,
                            "page_end": 1,
                            "chunk_count": 1,
                            "year": year,
                            "source_type": "survey_paper",
                            "survey_role": "abstract",
                        },
                    }
                )

            sections = self.retriever._sort_section_records(self.list_section_records(doc_hash))
            selected = self._select_survey_sections(sections, max_sections=max_sections_per_paper)
            for section in selected:
                meta = dict(section.get("metadata") or {})
                text = self._section_text(section, limit=max_chars)
                if not text:
                    continue
                section_title = str(
                    meta.get("section_hierarchy") or meta.get("section_title") or "章节"
                ).strip()
                role = self._section_role(meta)
                references.append(
                    {
                        "text": f"【{role}】{text}",
                        "metadata": {
                            **paper_common,
                            "paper_id": meta.get("paper_id", paper_common["paper_id"]),
                            "section_title": section_title,
                            "section_hierarchy": meta.get("section_hierarchy", ""),
                            "section_number": meta.get("section_number", ""),
                            "page": meta.get("start_page"),
                            "page_start": meta.get("start_page"),
                            "page_end": meta.get("end_page"),
                            "chunk_count": meta.get("chunk_count"),
                            "year": year,
                            "source_type": "survey_paper",
                            "survey_role": role,
                        },
                    }
                )
        logger.info(
            f"survey_context query={query[:40]} papers={len({r['metadata']['doc_hash'] for r in references})} "
            f"references={len(references)}"
        )
        return references

    def build_gap_context(
        self,
        query: str = "",
        allowed_doc_hashes: set[str] | None = None,
        *,
        max_papers: int = 8,
        max_sections_per_paper: int = 2,
        max_chars: int = 1500,
    ) -> list[dict[str, Any]]:
        """空白分析：直接扫描每篇论文的局限 / 未来工作 / 讨论 / 结论章节。"""
        references: list[dict[str, Any]] = []
        for doc_hash, paper_meta, _record in self._scope_paper_records(allowed_doc_hashes)[
            :max_papers
        ]:
            title = str(
                paper_meta.get("title") or paper_meta.get("paper_title") or doc_hash
            ).strip()
            year = self._paper_year(paper_meta)
            paper_common = {
                "doc_hash": doc_hash,
                "paper_id": paper_meta.get("paper_id", f"{doc_hash}_paper"),
                "paper_title": title,
                "title": title,
                "paper_authors": paper_meta.get("authors") or paper_meta.get("author") or "",
                "paper_venue": paper_meta.get("venue") or "",
                "paper_file_name": paper_meta.get("file_name") or "",
                "paper_page_count": paper_meta.get("page_count"),
                "paper_section_count": paper_meta.get("section_count"),
                "corpus_name": paper_meta.get("corpus_name") or "",
            }
            sections = self.retriever._sort_section_records(self.list_section_records(doc_hash))
            selected = self._select_gap_sections(sections, max_sections=max_sections_per_paper)
            for section in selected:
                meta = dict(section.get("metadata") or {})
                text = self._section_text(section, limit=max_chars)
                if not text:
                    continue
                section_title = str(
                    meta.get("section_hierarchy") or meta.get("section_title") or "章节"
                ).strip()
                role = self._section_role(meta, gap=True)
                references.append(
                    {
                        "text": f"【{role}】{text}",
                        "metadata": {
                            **paper_common,
                            "paper_id": meta.get("paper_id", paper_common["paper_id"]),
                            "section_title": section_title,
                            "section_hierarchy": meta.get("section_hierarchy", ""),
                            "section_number": meta.get("section_number", ""),
                            "page": meta.get("start_page"),
                            "page_start": meta.get("start_page"),
                            "page_end": meta.get("end_page"),
                            "chunk_count": meta.get("chunk_count"),
                            "year": year,
                            "source_type": "gap_section",
                            "gap_role": role,
                        },
                    }
                )
        logger.info(
            f"gap_context query={query[:40]} papers={len({r['metadata']['doc_hash'] for r in references})} "
            f"references={len(references)}"
        )
        return references
