"""混合检索器（HybridRetriever）：多路并行召回 + RRF 融合 + 阈值过滤 + 重排聚合。

从 hierarchical_retriever.py 拆出，公共导入路径仍可从原模块取得（原模块做了转发）。"""


import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from loguru import logger

from app.core.chroma_similarity import (
    LangChainEmbeddings,
    ProjectEmbeddingFunction,
    create_embedding_function,
)
from app.core.collection_retriever import ElementRetriever, PaperRetriever
from app.core.hierarchical_context_builder import ContextBuilder
from app.core.hierarchical_ranking import ResultFuser, ResultReranker
from app.core.hierarchical_types import FusedResult, RetrievalLevel, RetrievalResult
from app.core.rag_defaults import (
    DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE,
    DEFAULT_HYBRID_RETRIEVE_TOP_N,
    DEFAULT_PARENT_RERANK_TOP_K,
    DEFAULT_RERANK_MODEL_NAME,
    default_hierarchical_retriever_config,
)
from app.core.section_filters import (
    is_method_section_metadata,
    is_noise_section_metadata,
    is_noise_section_title,
)

RECOMMENDED_CONFIG = default_hierarchical_retriever_config()


class HybridRetriever:
    """混合检索器。

    检索主链路：
    1) 稠密 + 稀疏召回并做 RRF 融合；
    2) 按 intent 做相对阈值过滤；
    3) 可选交叉编码重排（分数按排名位次融合）；
    4) element 层重排后固定保留前 20 个子块，聚合到父章节；
    5) 构建父章节结果并交给 ContextBuilder。

    意图分流（三类）：
    - document_overview: 文档级概述，直接走 paper 层；
    - general_overview: 一般性概述，走 section/element 链路；
    - fact_qa: 事实性问答，走 element 链路。
    """

    def __init__(
        self,
        persist_directory: str,
        embedding_model_name_or_path: str,
        device: str = "cpu",
        rerank_model_name_or_path: str = DEFAULT_RERANK_MODEL_NAME,
        config: dict[str, Any] | None = None,
        embedding_config: dict[str, Any] | None = None,
        rerank_config: dict[str, Any] | None = None,
    ):
        import chromadb
        from chromadb.config import Settings

        self.persist_directory = persist_directory
        self.embedding_model_name_or_path = embedding_model_name_or_path
        self.device = device
        self.embedding_config = dict(embedding_config or {})
        self.rerank_config = dict(rerank_config or {})
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        emb_provider = str(self.embedding_config.get("provider") or "local").strip().lower()
        if emb_provider == "local":
            # 保留直接构造 ProjectEmbeddingFunction，确保测试中对模块级符号的 patch 兼容。
            self.embedding_fn = ProjectEmbeddingFunction(
                model_name_or_path=embedding_model_name_or_path,
                device=device,
                max_length=self.embedding_config.get("max_length"),
                batch_size=int(self.embedding_config.get("batch_size") or 16),
                use_fp16=bool(self.embedding_config.get("use_fp16", True)),
            )
        else:
            self.embedding_fn = create_embedding_function(
                provider=emb_provider,
                model_name_or_path=embedding_model_name_or_path,
                device=device,
                api_base_url=self.embedding_config.get("api_base_url"),
                api_key=self.embedding_config.get("api_key"),
                api_timeout=int(self.embedding_config.get("api_timeout") or 60),
                batch_size=int(self.embedding_config.get("batch_size") or 16),
                use_fp16=bool(self.embedding_config.get("use_fp16", True)),
                max_length=self.embedding_config.get("max_length"),
                fallback_local_path=self.embedding_config.get("fallback_local_path"),
            )
        self.langchain_embeddings = LangChainEmbeddings(self.embedding_fn)

        def get_or_create(name: str):
            return self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

        self.paper_collection = get_or_create("paper_collection")
        self.section_collection = get_or_create("section_collection")
        self.element_collection = get_or_create("element_collection")

        self.config = RECOMMENDED_CONFIG.copy()
        if config:
            self.config.update(config)

        self.paper_retriever = None
        self.element_retriever = None
        self.result_fuser = ResultFuser(self.config)
        rerank_provider = str(self.rerank_config.get("provider") or "local").strip().lower()
        enable_rerank = self.config.get("enable_rerank", True) and rerank_provider not in {
            "none",
            "off",
            "disabled",
        }
        self.reranker = (
            ResultReranker(
                model_name_or_path=rerank_model_name_or_path,
                device=device,
                config=self.config,
                provider=rerank_provider,
                api_base_url=self.rerank_config.get("api_base_url"),
                api_key=self.rerank_config.get("api_key"),
                api_model=self.rerank_config.get("api_model"),
                api_timeout=int(self.rerank_config.get("api_timeout") or 30),
                batch_size=int(self.rerank_config.get("batch_size") or 8),
                use_fp16=bool(self.rerank_config.get("use_fp16", True)),
                fallback_local=bool(self.rerank_config.get("fallback_local", True)),
            )
            if enable_rerank
            else None
        )
        self.embedding_mismatch: dict[str, Any] | None = None
        self._last_embedding_dim: int | None = None
        self._check_index_fingerprint()
        self.refresh_indexes()

    def _fingerprint_path(self) -> Path:
        return Path(self.persist_directory) / "embedding_meta.json"

    def _current_embedding_meta(self, dimension: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": getattr(self.embedding_fn, "provider", "local"),
            "model": getattr(
                self.embedding_fn, "model_identifier", str(self.embedding_model_name_or_path)
            ),
            "updated_at": int(time.time() * 1000),
        }
        if dimension is not None and dimension > 0:
            payload["dimension"] = int(dimension)
        return payload

    def _load_index_fingerprint(self) -> dict[str, Any] | None:
        path = self._fingerprint_path()
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _save_index_fingerprint(self, dimension: int | None = None) -> None:
        path = self._fingerprint_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(self._current_embedding_meta(dimension), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning(f"保存索引 Embedding 指纹失败: {exc}")

    def _check_index_fingerprint(self) -> dict[str, Any] | None:
        """校验现有 Chroma 索引与当前 Embedding 模型是否匹配，防止静默混用不同向量空间。"""
        stored = self._load_index_fingerprint()
        if not stored:
            self.embedding_mismatch = None
            return None
        try:
            has_docs = self.paper_collection.count() > 0 or self.element_collection.count() > 0
        except Exception:
            has_docs = False
        if not has_docs:
            self.embedding_mismatch = None
            return None
        current = self._current_embedding_meta()
        stored_model = str(stored.get("model") or "").strip().lower()
        current_model = str(current.get("model") or "").strip().lower()
        if stored_model and current_model and stored_model != current_model:
            self.embedding_mismatch = {
                "stored_provider": stored.get("provider"),
                "stored_model": stored.get("model"),
                "stored_dimension": stored.get("dimension"),
                "current_provider": current.get("provider"),
                "current_model": current.get("model"),
            }
            logger.warning(
                f"索引 Embedding 模型不一致：磁盘索引由 {stored.get('model')} 构建，"
                f"当前运行模型为 {current.get('model')}。请切换回原模型，或更换 "
                "chroma_persist_directory / 在文献库执行重建索引。"
            )
            return self.embedding_mismatch
        self.embedding_mismatch = None
        return None

    def get_embedding_status(self) -> dict[str, Any]:
        stored = self._load_index_fingerprint()
        return {
            "provider": getattr(self.embedding_fn, "provider", "local"),
            "model": getattr(
                self.embedding_fn, "model_identifier", str(self.embedding_model_name_or_path)
            ),
            "rerank_provider": getattr(self.reranker, "provider", "none")
            if self.reranker is not None
            else "none",
            "rerank_model": (
                self.reranker.api_model
                if self.reranker is not None and self.reranker._is_api_provider()
                else (
                    Path(self.reranker.model_name_or_path).name
                    if self.reranker is not None
                    else ""
                )
            ),
            "index_fingerprint": stored,
            "mismatch": self.embedding_mismatch,
        }

    def _config_value(self, key: str, default: Any = None) -> Any:
        config = getattr(self, "config", {}) or {}
        if key in config:
            return config[key]
        if key in RECOMMENDED_CONFIG:
            return RECOMMENDED_CONFIG[key]
        return default

    def _config_int(self, key: str, default: int) -> int:
        try:
            return int(self._config_value(key, default))
        except (TypeError, ValueError):
            return int(default)

    def _config_float(self, key: str, default: float) -> float:
        try:
            return float(self._config_value(key, default))
        except (TypeError, ValueError):
            return float(default)

    def upsert_collection(
        self, collection, ids: list[str], documents: list[str], metadatas: list[dict[str, Any]]
    ):
        embeddings = self.embedding_fn(documents)
        try:
            collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                stored = self._load_index_fingerprint() or {}
                dim = len(embeddings[0]) if embeddings else "unknown"
                raise ValueError(
                    f"向量维度不匹配：当前 Embedding 模型 ({self._current_embedding_meta()['model']}，"
                    f"维度 {dim}) 与已有索引 ({stored.get('model') or '旧索引'}，"
                    f"维度 {stored.get('dimension') or '未知'}) 不一致。"
                    "请更换新的 chroma_persist_directory 或清空旧索引后重新建库。"
                ) from exc
            raise
        if embeddings and embeddings[0]:
            self._last_embedding_dim = len(embeddings[0])
            self._save_index_fingerprint(dimension=len(embeddings[0]))
            self.embedding_mismatch = None

    def _resolve_section_embedding_dim(self) -> int:
        if self._last_embedding_dim and self._last_embedding_dim > 0:
            return self._last_embedding_dim
        stored = self._load_index_fingerprint() or {}
        dim = stored.get("dimension")
        if isinstance(dim, int) and dim > 0:
            return dim
        try:
            if self.section_collection.count() > 0:
                peek = self.section_collection.get(limit=1, include=["embeddings"])
                embs = peek.get("embeddings") if isinstance(peek, dict) else None
                if embs and len(embs) > 0 and len(embs[0]) > 0:
                    return len(embs[0])
        except Exception:
            pass
        return 1

    def upsert_section_collection(
        self, ids: list[str], documents: list[str], metadatas: list[dict[str, Any]]
    ) -> None:
        """章节层仅用于按 section_id 主键回表，跳过冗余的 Embedding 推理。"""
        if not ids:
            return
        dim = self._resolve_section_embedding_dim()
        unit_vec = [1.0] + [0.0] * max(dim - 1, 0)
        embeddings = [list(unit_vec) for _ in ids]
        try:
            self.section_collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                try:
                    peek = self.section_collection.get(limit=1, include=["embeddings"])
                    embs = peek.get("embeddings") if isinstance(peek, dict) else None
                    if embs and len(embs) > 0 and len(embs[0]) > 0:
                        fixed_dim = len(embs[0])
                        fixed_vec = [1.0] + [0.0] * max(fixed_dim - 1, 0)
                        self.section_collection.upsert(
                            ids=ids,
                            documents=documents,
                            metadatas=metadatas,
                            embeddings=[list(fixed_vec) for _ in ids],
                        )
                        self._last_embedding_dim = fixed_dim
                        return
                except Exception:
                    pass
            self.upsert_collection(self.section_collection, ids, documents, metadatas)

    def upsert_sparse_payloads(self, payloads: dict[str, dict[str, Any]]) -> bool:
        """对已初始化的论文层/元素层 FTS5 索引做增量写入，避免全量扫库重建。"""
        if self.paper_retriever is None or self.element_retriever is None:
            return False
        paper_payload = payloads.get("paper") or {}
        if paper_payload.get("ids"):
            self.paper_retriever.upsert_sparse_documents(
                paper_payload["ids"],
                paper_payload["documents"],
                paper_payload["metadatas"],
            )
        element_payload = payloads.get("element") or {}
        if element_payload.get("ids"):
            self.element_retriever.upsert_sparse_documents(
                element_payload["ids"],
                element_payload["documents"],
                element_payload["metadatas"],
            )
        return True

    def delete_sparse_doc(self, doc_hash: str) -> bool:
        """按 doc_hash 增量清理论文层/元素层 FTS5 索引记录。"""
        if self.paper_retriever is None or self.element_retriever is None:
            return False
        self.paper_retriever.delete_sparse_by_doc_hash(doc_hash)
        self.element_retriever.delete_sparse_by_doc_hash(doc_hash)
        return True

    def refresh_indexes(self):
        for prev_attr in ("paper_retriever", "element_retriever"):
            prev = getattr(self, prev_attr, None)
            prev_fts = getattr(prev, "fts_index", None)
            if prev_fts is not None:
                prev_fts.close()
        tokenizer = getattr(self.embedding_fn, "tokenizer", None)
        self.paper_retriever = PaperRetriever(
            self.paper_collection, self.embedding_fn, self.persist_directory, tokenizer
        )
        self.element_retriever = ElementRetriever(
            self.element_collection, self.embedding_fn, self.persist_directory, tokenizer
        )
        self.context_builder = ContextBuilder(
            element_collection=self.element_collection,
        )

    @staticmethod
    def _normalize_intent(intent: str | None) -> str:
        """标准化意图文本。"""
        return (intent or "").strip().lower() if isinstance(intent, str) else ""

    @staticmethod
    def _empty_response() -> dict[str, Any]:
        return {
            "context": "",
            "citations": [],
            "blocks": [],
            "result_count": 0,
            "total_length": 0,
            "structured": [],
        }

    @staticmethod
    def _flatten_collection_values(values):
        if values is None:
            return []
        if hasattr(values, "tolist"):
            return values.tolist()
        if isinstance(values, tuple):
            return list(values)
        return values

    def _fetch_collection_records(self, collection, ids: list[str]) -> dict[str, dict[str, Any]]:
        record_ids = [record_id for record_id in dict.fromkeys(ids) if record_id]
        if not record_ids:
            return {}
        try:
            results = collection.get(ids=record_ids)
        except Exception as exc:
            logger.warning(f"Load parent records failed: {exc}")
            return {}

        result_ids = self._flatten_collection_values(results.get("ids"))
        documents = self._flatten_collection_values(results.get("documents"))
        metadatas = self._flatten_collection_values(results.get("metadatas"))
        payload = {}
        for index, record_id in enumerate(result_ids):
            payload[record_id] = {
                "document": documents[index] if index < len(documents) else "",
                "metadata": metadatas[index]
                if index < len(metadatas) and isinstance(metadatas[index], dict)
                else {},
            }
        return payload

    @staticmethod
    def _collection_get_with_optional_where(collection, where_clause: dict[str, Any] | None):
        if where_clause is None:
            return collection.get()
        return collection.get(where=where_clause)

    @staticmethod
    def _retrieve_with_optional_doc_filter(
        retriever, query: str, topn: int, allowed_doc_hashes: set[str] | None
    ):
        try:
            return retriever.retrieve(
                query,
                topn=topn,
                allowed_doc_hashes=allowed_doc_hashes,
            )
        except TypeError:
            try:
                return retriever.retrieve(query, topn=topn)
            except TypeError:
                return retriever.retrieve(query)

    @staticmethod
    def _normalize_allowed_doc_hashes(allowed_doc_hashes: set[str] | None) -> set[str] | None:
        if not allowed_doc_hashes:
            return None
        normalized = {
            str(doc_hash).strip().lower()
            for doc_hash in allowed_doc_hashes
            if isinstance(doc_hash, str) and str(doc_hash).strip()
        }
        return normalized or None

    @staticmethod
    def _doc_hash_from_meta(meta: Any) -> str:
        if not isinstance(meta, dict):
            return ""
        doc_hash = str(meta.get("doc_hash") or "").strip().lower()
        if doc_hash:
            return doc_hash
        paper_id = str(meta.get("paper_id") or "").strip().lower()
        if paper_id.endswith("_paper"):
            return paper_id[:-6]
        return ""

    @classmethod
    def _is_meta_allowed(cls, meta: dict[str, Any], allowed_doc_hashes: set[str] | None) -> bool:
        if not allowed_doc_hashes:
            return True
        return cls._doc_hash_from_meta(meta) in allowed_doc_hashes

    @staticmethod
    def _fusion_weights_for_intent(intent: str, level: str) -> tuple[float, float]:
        if intent == "fact_qa":
            if level == RetrievalLevel.PAPER.value:
                return 0.9, 1.15
            return 1.0, 1.2
        if intent == "general_overview" and level != RetrievalLevel.PAPER.value:
            return 1.2, 1.0
        if level == RetrievalLevel.PAPER.value:
            return 1.15, 0.95
        return 1.2, 0.9

    @staticmethod
    def _is_noise_section(section_title: str | None) -> bool:
        return is_noise_section_title(section_title)

    @staticmethod
    def _truncate_text(text: str, limit: int) -> str:
        cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        if len(cleaned) <= limit:
            return cleaned
        return cleaned[:limit].rstrip() + "..."

    @staticmethod
    def _as_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _collection_records_to_list(records) -> list[dict[str, Any]]:
        if not records:
            return []
        record_ids = HybridRetriever._flatten_collection_values(records.get("ids"))
        documents = HybridRetriever._flatten_collection_values(records.get("documents"))
        metadatas = HybridRetriever._flatten_collection_values(records.get("metadatas"))
        payload: list[dict[str, Any]] = []
        for index, record_id in enumerate(record_ids or []):
            payload.append(
                {
                    "id": record_id,
                    "document": documents[index] if index < len(documents) else "",
                    "metadata": metadatas[index]
                    if index < len(metadatas) and isinstance(metadatas[index], dict)
                    else {},
                }
            )
        return payload

    @staticmethod
    def _where_clause_for_doc_hashes(
        allowed_doc_hashes: set[str] | None,
    ) -> dict[str, Any] | None:
        normalized_hashes = HybridRetriever._normalize_allowed_doc_hashes(allowed_doc_hashes)
        if not normalized_hashes:
            return None
        return {"doc_hash": {"$in": sorted(normalized_hashes)}}

    def _collection_records_by_doc_hash(self, collection, doc_hash: str) -> list[dict[str, Any]]:
        normalized_hash = str(doc_hash or "").strip().lower()
        if not normalized_hash:
            return []
        where_clause = self._where_clause_for_doc_hashes({normalized_hash})
        try:
            records = self._collection_get_with_optional_where(collection, where_clause)
        except Exception as exc:
            logger.warning(f"Load records by doc_hash failed: {exc}")
            return []
        return [
            record
            for record in self._collection_records_to_list(records)
            if self._doc_hash_from_meta(record.get("metadata") or {}) == normalized_hash
        ]

    @staticmethod
    def _sort_section_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            records,
            key=lambda record: (
                HybridRetriever._as_int(
                    (record.get("metadata") or {}).get("section_number"), 10**6
                ),
                HybridRetriever._as_int((record.get("metadata") or {}).get("start_page"), 10**6),
                str((record.get("metadata") or {}).get("section_title") or ""),
            ),
        )

    @staticmethod
    def _sort_element_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(
            records,
            key=lambda record: (
                HybridRetriever._as_int((record.get("metadata") or {}).get("position"), 10**6),
                HybridRetriever._as_int((record.get("metadata") or {}).get("chunk_index"), 10**6),
            ),
        )

    def _section_representative_text(
        self,
        section_record: dict[str, Any],
        elements_by_section: dict[str, list[dict[str, Any]]],
        limit: int = 900,
    ) -> str:
        section_doc = str(section_record.get("document") or "").strip()
        if section_doc:
            return self._truncate_text(section_doc, limit)
        section_id = str(
            (section_record.get("metadata") or {}).get("section_id")
            or section_record.get("id")
            or ""
        )
        element_texts = [
            str(element.get("document") or "").strip()
            for element in self._sort_element_records(elements_by_section.get(section_id, []))
            if str(element.get("document") or "").strip()
        ]
        return self._truncate_text("\n".join(element_texts), limit)

    def _section_full_text(
        self,
        section_record: dict[str, Any],
        elements_by_section: dict[str, list[dict[str, Any]]],
    ) -> str:
        section_id = str(
            (section_record.get("metadata") or {}).get("section_id")
            or section_record.get("id")
            or ""
        ).strip()
        element_texts = [
            str(element.get("document") or "").strip()
            for element in self._sort_element_records(elements_by_section.get(section_id, []))
            if str(element.get("document") or "").strip()
        ]
        if element_texts:
            return "\n".join(element_texts)
        return str(section_record.get("document") or "").strip()

    def _render_document_overview_packet(
        self,
        paper_record: dict[str, Any],
        section_records: list[dict[str, Any]],
        elements_by_section: dict[str, list[dict[str, Any]]],
    ) -> str:
        paper_meta = dict(paper_record.get("metadata") or {})
        title = str(paper_meta.get("title") or paper_record.get("id") or "未知文档").strip()
        abstract = str(paper_meta.get("abstract") or "").strip()

        header_lines = [
            "【文档级概述资料包】",
            f"标题: {title}",
            f"文档ID: {paper_record.get('id', '')}",
            f"doc_hash: {paper_meta.get('doc_hash', '')}",
        ]
        if paper_meta.get("page_count"):
            header_lines.append(f"页数: {paper_meta.get('page_count')}")
        if paper_meta.get("chunk_count"):
            header_lines.append(f"正文块数: {paper_meta.get('chunk_count')}")
        if abstract:
            header_lines.extend(["", "【摘要】", self._truncate_text(abstract, 1200)])

        structure_lines = ["", "【章节结构】"]
        for index, section in enumerate(section_records, start=1):
            meta = dict(section.get("metadata") or {})
            title_text = str(
                meta.get("section_hierarchy")
                or meta.get("section_title")
                or section.get("id")
                or ""
            ).strip()
            start_page = meta.get("start_page", "?")
            end_page = meta.get("end_page", start_page)
            page_text = (
                f"第{start_page}页" if start_page == end_page else f"第{start_page}-{end_page}页"
            )
            structure_lines.append(
                f"{index}. {title_text}（{page_text}，{meta.get('chunk_count', 0)}块）"
            )

        section_content_lines = ["", "【各章节全部内容】"]
        for index, section in enumerate(section_records, start=1):
            meta = dict(section.get("metadata") or {})
            title_text = str(
                meta.get("section_hierarchy")
                or meta.get("section_title")
                or section.get("id")
                or ""
            ).strip()
            start_page = meta.get("start_page", "?")
            end_page = meta.get("end_page", start_page)
            page_text = (
                f"第{start_page}页" if start_page == end_page else f"第{start_page}-{end_page}页"
            )
            section_text = self._section_full_text(section, elements_by_section)
            if not section_text:
                continue
            section_content_lines.extend(
                [
                    "",
                    f"### {index}. {title_text}",
                    f"页码: {page_text}",
                    section_text,
                ]
            )

        return "\n".join(header_lines + structure_lines + section_content_lines).strip()

    def build_document_overview_context(self, doc_hash: str, query: str = "") -> dict[str, Any]:
        normalized_hash = str(doc_hash or "").strip().lower()
        if not normalized_hash:
            return self._empty_response()

        paper_records = self._collection_records_by_doc_hash(self.paper_collection, normalized_hash)
        if not paper_records:
            payload = self._empty_response()
            payload["context"] = "未找到选中文档的层级索引内容"
            return payload
        paper_record = paper_records[0]

        section_records = [
            record
            for record in self._collection_records_by_doc_hash(
                self.section_collection, normalized_hash
            )
            if (
                not is_noise_section_metadata(record.get("metadata"))
                and not is_method_section_metadata(record.get("metadata"))
            )
        ]
        section_records = self._sort_section_records(section_records)
        allowed_section_ids = {
            str((record.get("metadata") or {}).get("section_id") or record.get("id") or "").strip()
            for record in section_records
        }
        allowed_section_ids = {section_id for section_id in allowed_section_ids if section_id}

        element_records = [
            record
            for record in self._collection_records_by_doc_hash(
                self.element_collection, normalized_hash
            )
        ]
        elements_by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for element in element_records:
            section_id = str((element.get("metadata") or {}).get("section_id") or "").strip()
            if section_id in allowed_section_ids:
                elements_by_section[section_id].append(element)

        block = self._render_document_overview_packet(
            paper_record=paper_record,
            section_records=section_records,
            elements_by_section=elements_by_section,
        )
        paper_meta = dict(paper_record.get("metadata") or {})
        citation = {
            "type": "paper",
            "paper_id": paper_record.get("id", ""),
            "paper_title": paper_meta.get("title", "未知文献"),
            "title": paper_meta.get("title", "未知文献"),
            "section_title": "全文概述",
            "page": 1,
            "doc_hash": normalized_hash,
        }
        structured_sections = []
        for section in section_records:
            meta = dict(section.get("metadata") or {})
            structured_sections.append(
                {
                    "id": section.get("id", ""),
                    "title": meta.get("section_title", ""),
                    "hierarchy": meta.get("section_hierarchy", ""),
                    "start_page": meta.get("start_page", ""),
                    "end_page": meta.get("end_page", ""),
                    "chunk_count": meta.get("chunk_count", 0),
                }
            )
        context = ContextBuilder._assemble_final_context(
            query=query, context_parts=[block], citations=[citation]
        )
        return {
            "context": context,
            "citations": [citation],
            "blocks": [block],
            "result_count": 1,
            "total_length": len(block),
            "structured": [
                {
                    "level": "paper",
                    "id": paper_record.get("id", ""),
                    "title": paper_meta.get("title", ""),
                    "abstract": paper_meta.get("abstract", ""),
                    "doc_hash": normalized_hash,
                    "sections": structured_sections,
                    "elements": [],
                }
            ],
        }

    def _retrieve_parent_sections(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None = None,
        intent: str | None = None,
        section_predicate: Any | None = None,
    ) -> list[FusedResult]:
        """基于 element 命中构建父章节候选。

        topn 语义：控制召回深度（用于扩大 element 双路召回候选池），
        不等同于最终返回条数。
        """
        resolved_intent = self._normalize_intent(intent)
        if resolved_intent not in {"document_overview", "general_overview", "fact_qa"}:
            raise ValueError("意图分类失败：未提供有效intent")
        dense_weight, sparse_weight = self._fusion_weights_for_intent(
            resolved_intent, RetrievalLevel.ELEMENT.value
        )
        recall_depth = max(
            self._config_int("element_base_recall", DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE), int(topn)
        )
        element_dense, element_sparse = self._retrieve_with_optional_doc_filter(
            self.element_retriever,
            query,
            topn=recall_depth * 3,
            allowed_doc_hashes=allowed_doc_hashes,
        )
        child_hits = self.result_fuser._rrf_fuse(
            element_dense,
            element_sparse,
            level=RetrievalLevel.ELEMENT.value,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        if not child_hits:
            return []

        # 1) 子块排名百分比过滤：保留前40%
        high_quality_children = self._filter_children_by_rank_percent(child_hits)
        if not high_quality_children:
            return []

        parent_buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "child_score_sum": 0.0,
                "best_child_score": 0.0,
                "children": [],
                "paper_id": "",
            }
        )
        for child in high_quality_children:
            parent_id = child.metadata.get("parent_id") or child.metadata.get("section_id")
            if not parent_id:
                continue
            bucket = parent_buckets[parent_id]
            bucket["child_score_sum"] += child.score
            bucket["best_child_score"] = max(bucket["best_child_score"], child.score)
            bucket["children"].append(child)
            if not bucket["paper_id"]:
                bucket["paper_id"] = child.metadata.get("paper_id", "")

        if not parent_buckets:
            return []

        section_records = self._fetch_collection_records(
            self.section_collection, list(parent_buckets.keys())
        )
        paper_ids = []
        for parent_id, record in section_records.items():
            record_meta = record.get("metadata") or {}
            paper_id = (
                record_meta.get("paper_id")
                or record_meta.get("parent_id")
                or parent_buckets[parent_id]["paper_id"]
            )
            if paper_id:
                paper_ids.append(paper_id)
        paper_records = self._fetch_collection_records(self.paper_collection, paper_ids)

        fused_results = []
        for parent_id, bucket in parent_buckets.items():
            parent_record = section_records.get(parent_id)
            if not parent_record:
                continue
            parent_meta = dict(parent_record.get("metadata") or {})

            # 过滤噪声章节（References 等）
            section_title = parent_meta.get("section_title", "")
            if self._is_noise_section(section_title):
                continue
            if section_predicate is not None and not section_predicate(parent_meta):
                continue

            paper_id = (
                parent_meta.get("paper_id")
                or parent_meta.get("parent_id")
                or bucket.get("paper_id", "")
            )
            paper_meta = dict(paper_records.get(paper_id, {}).get("metadata") or {})
            if paper_meta:
                parent_meta.setdefault("title", paper_meta.get("title", ""))
                parent_meta.setdefault("authors", paper_meta.get("authors", ""))
                parent_meta.setdefault("venue", paper_meta.get("venue", ""))
                parent_meta.setdefault("year", paper_meta.get("year", ""))
            parent_meta["paper_id"] = paper_id or parent_meta.get("paper_id", "")
            parent_meta["matched_children"] = [
                {
                    "id": child.id,
                    "content": child.metadata.get("text_content") or child.content,
                    "page": child.metadata.get("page", 0),
                    "score": child.score,
                }
                for child in bucket["children"]
            ]
            parent_meta["matched_child_count"] = len(bucket["children"])
            parent_meta["retrieval_mode"] = "parent_child"
            parent_meta["child_score_sum"] = bucket["child_score_sum"]
            # 2) 父块融合分数 = 最高子块分数 + 0.3 * 子块平均分数
            parent_score, score_breakdown = self._compute_parent_fusion_score(
                bucket["children"],
                intent=resolved_intent,
            )
            section_score = parent_score
            parent_meta["parent_score_breakdown"] = score_breakdown
            fused_results.append(
                FusedResult(
                    result=RetrievalResult(
                        id=parent_id,
                        content=parent_record.get("document", ""),
                        score=section_score,
                        level="section",
                        metadata=parent_meta,
                    ),
                    fused_score=section_score,
                    source_scores={
                        "element_children": bucket["child_score_sum"],
                        "section": parent_score,
                        "best_child_score": score_breakdown["best_child_score"],
                        "avg_child_score": score_breakdown["avg_child_score"],
                    },
                )
            )

        if not fused_results:
            return []
        fused_results.sort(key=lambda item: item.fused_score, reverse=True)

        # 2) 父块初筛：保留 >= 最大融合分数 * 0.7
        before_ratio = self._config_float(
            "parent_prescreen_threshold", RECOMMENDED_CONFIG["parent_prescreen_threshold"]
        )
        max_parent_score = max(item.fused_score for item in fused_results)
        prefiltered_parents = [
            item for item in fused_results if item.fused_score >= max_parent_score * before_ratio
        ]
        if not prefiltered_parents:
            prefiltered_parents = fused_results[:1]

        # 3) 父块重排 + 阈值筛选
        reranked_parents = self._rerank_parent_candidates(
            query=query,
            parent_candidates=prefiltered_parents,
            intent=resolved_intent,
        )
        if not reranked_parents:
            return []
        if resolved_intent == "general_overview":
            after_ratio = self._config_float("parent_rerank_threshold_overview", 0.78)
        elif resolved_intent == "fact_qa":
            after_ratio = self._config_float("parent_rerank_threshold", 0.7)
        top_rerank_score = max(item.fused_score for item in reranked_parents)
        final_parents = [
            item for item in reranked_parents if item.fused_score >= top_rerank_score * after_ratio
        ]
        return final_parents or reranked_parents[:1]

    def _retrieve_child_candidates_for_fact(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None = None,
        element_predicate: Any | None = None,
    ) -> list[FusedResult]:
        dense_weight, sparse_weight = self._fusion_weights_for_intent(
            "fact_qa", RetrievalLevel.ELEMENT.value
        )
        recall_depth = max(
            self._config_int("element_base_recall", DEFAULT_ELEMENT_CANDIDATE_POOL_SIZE), int(topn)
        )
        element_dense, element_sparse = self._retrieve_with_optional_doc_filter(
            self.element_retriever,
            query,
            topn=recall_depth * 3,
            allowed_doc_hashes=allowed_doc_hashes,
        )
        child_hits = self.result_fuser._rrf_fuse(
            element_dense,
            element_sparse,
            level=RetrievalLevel.ELEMENT.value,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        if not child_hits:
            return []

        # 先让 reranker 看完整候选池，避免过早按 RRF 排名丢掉语义更准的子块。
        candidate_children = [
            child
            for child in child_hits
            if not self._is_noise_section((child.metadata or {}).get("section_title", ""))
            and (element_predicate is None or element_predicate(child.metadata or {}))
        ]
        if not candidate_children:
            return []

        child_candidates: list[FusedResult] = [
            FusedResult(
                result=RetrievalResult(
                    id=child.id,
                    content=child.content,
                    score=float(child.score),
                    level=child.level,
                    metadata=child.metadata,
                ),
                fused_score=float(child.score),
                source_scores={"element_rrf": float(child.score)},
            )
            for child in candidate_children
        ]
        if not child_candidates:
            return []

        # 2) 子块重排后阈值筛选：>= top * 0.7
        if self.reranker:
            try:
                child_candidates = self._call_reranker(
                    query=query,
                    results=child_candidates,
                    top_k=None,
                    original_score_weight=self._config_float("fact_original_weight", 0.5),
                    rerank_score_weight=self._config_float("fact_rerank_weight", 0.5),
                )
            except Exception as exc:
                logger.warning(f"子块重排失败，使用融合排序: {exc}")
        child_candidates = sorted(
            child_candidates, key=lambda item: float(item.fused_score), reverse=True
        )
        if not child_candidates:
            return []
        rank_keep_ratio = self._config_float(
            "child_rank_percentile_keep", RECOMMENDED_CONFIG["child_rank_percentile_keep"]
        )
        rank_keep_ratio = min(max(rank_keep_ratio, 0.05), 1.0)
        rank_keep_count = max(1, int(math.ceil(len(child_candidates) * rank_keep_ratio)))
        child_candidates = child_candidates[:rank_keep_count]
        keep_ratio = self._config_float("child_rerank_threshold", 0.7)
        top_score = float(child_candidates[0].fused_score)
        filtered = [
            item for item in child_candidates if float(item.fused_score) >= top_score * keep_ratio
        ]
        return filtered or child_candidates[:1]

    def _filter_children_by_rank_percent(
        self, child_hits: list[RetrievalResult]
    ) -> list[RetrievalResult]:
        if not child_hits:
            return []
        keep_ratio = self._config_float(
            "child_rank_percentile_keep", RECOMMENDED_CONFIG["child_rank_percentile_keep"]
        )
        keep_ratio = min(max(keep_ratio, 0.05), 1.0)
        ranked = sorted(child_hits, key=lambda item: item.score, reverse=True)
        keep_count = max(1, int(math.ceil(len(ranked) * keep_ratio)))
        return ranked[:keep_count]

    def _select_high_quality_children(
        self,
        query: str,
        child_hits: list[RetrievalResult],
        intent: str | None = None,
    ) -> list[RetrievalResult]:
        if not child_hits:
            return []
        fused_children = [
            FusedResult(
                result=child,
                fused_score=float(child.score),
                source_scores={"element": float(child.score)},
            )
            for child in sorted(child_hits, key=lambda item: item.score, reverse=True)
        ]
        if hasattr(self, "_rerank_results"):
            reranked = self._rerank_results(query, fused_children, top_k=None, intent=intent)
        elif self.reranker:
            reranked = self._call_reranker(query=query, results=fused_children, top_k=None)
        else:
            reranked = fused_children
        return [item.result for item in reranked[:15]]

    @staticmethod
    def _is_document_summary_query(query: str) -> bool:
        text = (query or "").strip().lower()
        if not text:
            return False
        explicit_markers = ("整篇", "全文", "全篇", "整份", "主要贡献", "总体概述")
        local_markers = ("第", "页", "章节", "方法设计", "结果部分", "摘要里")
        if any(marker in text for marker in local_markers):
            return False
        return any(marker in text for marker in explicit_markers)

    def _compute_parent_section_score(
        self,
        children: list[RetrievalResult],
        intent: str | None = None,
    ) -> tuple[float, dict[str, float]]:
        if not children:
            return 0.0, {
                "best_child_score": 0.0,
                "avg_child_score": 0.0,
                "support_bonus": 0.0,
                "count_bonus": 0.0,
            }
        resolved_intent = self._normalize_intent(intent)
        child_scores = [max(float(child.score), 0.0) for child in children]
        best_child_score = max(child_scores)
        avg_child_score = sum(child_scores) / len(child_scores)
        support_weight = self._config_float("support_bonus_weight", 0.3)
        count_weight = self._config_float("child_count_bonus_weight", 0.15)
        if resolved_intent == "fact_qa":
            support_weight = self._config_float("support_bonus_weight_fact", support_weight)
            count_weight = self._config_float("child_count_bonus_weight_fact", count_weight)
        elif resolved_intent == "general_overview":
            support_weight = self._config_float("support_bonus_weight_overview", support_weight)
            count_weight = self._config_float("child_count_bonus_weight_overview", count_weight)
        support_bonus = support_weight * avg_child_score
        count_bonus = count_weight * max(len(child_scores) - 1, 0)
        parent_score = best_child_score + support_bonus + count_bonus
        return parent_score, {
            "best_child_score": best_child_score,
            "avg_child_score": avg_child_score,
            "support_bonus": support_bonus,
            "count_bonus": count_bonus,
        }

    def _compute_parent_fusion_score(
        self,
        children: list[RetrievalResult],
        intent: str | None = None,
    ) -> tuple[float, dict[str, float]]:
        return self._compute_parent_section_score(children, intent=intent)

    def _rerank_parent_candidates(
        self,
        query: str,
        parent_candidates: list[FusedResult],
        intent: str | None,
    ) -> list[FusedResult]:
        if not parent_candidates:
            return []
        if not self.reranker:
            return sorted(parent_candidates, key=lambda item: item.fused_score, reverse=True)

        resolved_intent = (intent or "").strip().lower() if isinstance(intent, str) else ""
        if resolved_intent == "fact_qa":
            original_weight = self._config_float("fact_original_weight", 0.5)
            model_weight = self._config_float("fact_rerank_weight", 0.5)
        else:
            original_weight = self._config_float("overview_original_weight", 0.3)
            model_weight = self._config_float("overview_rerank_weight", 0.7)
        try:
            reranked = self._call_reranker(
                query=query,
                results=parent_candidates,
                top_k=None,
                original_score_weight=original_weight,
                rerank_score_weight=model_weight,
            )
        except Exception as exc:
            logger.warning(f"父块重排失败，使用原排序: {exc}")
            reranked = parent_candidates
        reranked.sort(key=lambda item: item.fused_score, reverse=True)
        return reranked

    def _call_reranker(
        self,
        *,
        query: str,
        results: list[FusedResult],
        top_k: int | None,
        original_score_weight: float = 0.3,
        rerank_score_weight: float = 0.7,
    ) -> list[FusedResult]:
        if not self.reranker:
            return results[:top_k] if top_k else results
        try:
            return self.reranker.rerank(
                query=query,
                results=results,
                top_k=top_k,
                original_score_weight=original_score_weight,
                rerank_score_weight=rerank_score_weight,
            )
        except TypeError:
            return self.reranker.rerank(query, results, top_k=top_k)

    def retrieve_parent_candidates(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None,
        intent: str,
        section_predicate: Any | None = None,
    ) -> list[FusedResult]:
        resolved_intent = self._normalize_intent(intent)
        if resolved_intent == "document_overview":
            raise ValueError(
                "document_overview must use build_document_overview_context with exactly one doc_hash"
            )
        return self._retrieve_parent_sections(
            query=query,
            topn=topn,
            allowed_doc_hashes=allowed_doc_hashes,
            intent=resolved_intent,
            section_predicate=section_predicate,
        )

    def retrieve_child_candidates(
        self,
        query: str,
        topn: int,
        allowed_doc_hashes: set[str] | None,
        intent: str,
        element_predicate: Any | None = None,
    ) -> list[FusedResult]:
        resolved_intent = self._normalize_intent(intent)
        if resolved_intent != "fact_qa":
            return []
        return self._retrieve_child_candidates_for_fact(
            query=query,
            topn=topn,
            allowed_doc_hashes=allowed_doc_hashes,
            element_predicate=element_predicate,
        )

    def retrieve(
        self,
        query: str,
        topn: int = DEFAULT_HYBRID_RETRIEVE_TOP_N,
        allowed_doc_hashes: set[str] | None = None,
        intent: str | None = None,
    ) -> dict[str, Any]:
        """统一检索入口。

        topn 语义：召回阶段的候选深度；最终输出数量由 parent_rerank_top_k 控制。
        """
        allowed_doc_hashes = self._normalize_allowed_doc_hashes(allowed_doc_hashes)
        parent_rerank_top_k = max(
            self._config_int("parent_rerank_top_k", DEFAULT_PARENT_RERANK_TOP_K), 1
        )
        resolved_intent = self._normalize_intent(intent)
        if resolved_intent not in {"document_overview", "general_overview", "fact_qa"}:
            raise ValueError("意图分类失败：未提供有效intent")

        if resolved_intent == "document_overview":
            if not allowed_doc_hashes or len(allowed_doc_hashes) != 1:
                raise ValueError("document_overview requires exactly one selected doc_hash")
            doc_hash = next(iter(allowed_doc_hashes))
            payload = self.build_document_overview_context(doc_hash=doc_hash, query=query)
            logger.info(f"Hybrid retrieve resolved by selected document: {doc_hash}")
            return payload

        if resolved_intent == "fact_qa":
            child_candidates = self.retrieve_child_candidates(
                query=query,
                topn=topn,
                allowed_doc_hashes=allowed_doc_hashes,
                intent=resolved_intent,
            )
            if child_candidates:
                child_candidates = sorted(
                    child_candidates, key=lambda item: float(item.fused_score), reverse=True
                )
                keep_ratio = self._config_float("dynamic_score_threshold", 0.7)
                min_keep = self._config_int("dynamic_min_keep_fact", 1)
                max_keep = self._config_int("dynamic_max_keep_fact", 6)
                top_score = float(child_candidates[0].fused_score)
                selected = [
                    item
                    for item in child_candidates
                    if float(item.fused_score) >= top_score * keep_ratio
                ]
                if len(selected) < min_keep:
                    selected = child_candidates[: min(min_keep, len(child_candidates))]
                if len(selected) > max_keep:
                    selected = selected[:max_keep]
                logger.info(f"Hybrid retrieve resolved at child-element level: {len(selected)}")
                return self.context_builder.build(selected, query=query)
            return self._empty_response()

        parent_section_results = self.retrieve_parent_candidates(
            query=query,
            topn=topn,
            allowed_doc_hashes=allowed_doc_hashes,
            intent=resolved_intent,
        )
        if parent_section_results:
            parent_section_results.sort(key=lambda item: item.fused_score, reverse=True)
            parent_section_results = parent_section_results[:parent_rerank_top_k]
            logger.info(
                f"Hybrid retrieve resolved at parent-section level: {len(parent_section_results)}"
            )
            return self.context_builder.build(parent_section_results, query=query)
        return self._empty_response()


