"""科研文献知识库管理服务的回归测试（不依赖真实向量模型）。"""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api.routes.kb_routes import router as kb_router
from app.services.corpus_service import CorpusService
from app.services.kb_service import KbService


class _FakeRetriever:
    """模拟 HierarchicalChromaRetriever 的知识库管理接口。"""

    def __init__(self, papers, sections=None, elements=None):
        self._papers = [dict(item) for item in papers]
        self._sections = [dict(item) for item in (sections or [])]
        self._element_counts = elements or {}
        self.deleted = []
        self.indexed = []

    def list_paper_records(self):
        return [dict(item) for item in self._papers]

    def list_section_records(self, doc_hash):
        return [
            dict(item)
            for item in self._sections
            if (item.get("metadata") or {}).get("doc_hash") == doc_hash
        ]

    def list_element_records(self, doc_hash):
        return [
            {
                "id": f"{doc_hash}_element_{index}",
                "metadata": {"doc_hash": doc_hash, "element_type": "text"},
            }
            for index in range(int(self._element_counts.get(doc_hash, 0)))
        ]

    def get_document_vector_counts(self):
        section_counts = {}
        for item in self._sections:
            doc_hash = (item.get("metadata") or {}).get("doc_hash")
            if doc_hash:
                section_counts[doc_hash] = section_counts.get(doc_hash, 0) + 1
        return {
            "section": section_counts,
            "element": {key: int(value) for key, value in self._element_counts.items()},
        }

    def delete_document_vectors(self, doc_hash):
        before = len(self._papers)
        self._papers = [
            item
            for item in self._papers
            if (item.get("metadata") or {}).get("doc_hash") != doc_hash
        ]
        deleted_sections = len(
            [
                item
                for item in self._sections
                if (item.get("metadata") or {}).get("doc_hash") == doc_hash
            ]
        )
        self._sections = [
            item
            for item in self._sections
            if (item.get("metadata") or {}).get("doc_hash") != doc_hash
        ]
        deleted_elements = int(self._element_counts.pop(doc_hash, 0))
        self.deleted.append(doc_hash)
        return {
            "paper": before - len(self._papers),
            "section": deleted_sections,
            "element": deleted_elements,
        }

    def get_index_counts(self):
        return {
            "paper": len(self._papers),
            "section": len(self._sections),
            "element": sum(int(value) for value in self._element_counts.values()),
        }

    def export_document_chunks(self, doc_hash):
        return [
            {
                "text": f"{doc_hash} 的已入库片段",
                "metadata": {"section_title": "Introduction", "page": 1},
            }
        ]

    def index_document(self, doc_hash, doc_file, chunk_items, llm=None):
        self.indexed.append(
            {"doc_hash": doc_hash, "doc_file": doc_file, "chunks": len(list(chunk_items))}
        )
        self._papers = [
            item
            for item in self._papers
            if (item.get("metadata") or {}).get("doc_hash") != doc_hash
        ]
        self._papers.append(_paper_record(doc_hash, Path(doc_file).name))

    def build_element_metadata_index(self):
        return {}


class _FakeDocumentService:
    """模拟 RagDocumentService：返回可直接写入索引的分块。"""

    def build_doc_chunks(self, doc_file, doc_hash):
        return [
            {
                "text": f"{Path(doc_file).name} 的第 {index} 段",
                "metadata": {
                    "section_title": "Document",
                    "page": index,
                    "source_type": "text",
                    "doc_hash": doc_hash,
                    "doc_file": doc_file,
                    "chunk_index": index,
                    "text_content": f"{Path(doc_file).name} 的第 {index} 段",
                },
            }
            for index in (1, 2)
        ]


class _FakeLLM:
    """返回固定标签 JSON 的生成模型替身。"""

    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=json.dumps(self.items, ensure_ascii=False))


class _FakeModel:
    """模拟 RagRuntime：只暴露知识库管理需要的最小接口。"""

    def __init__(self, retriever, chroma_dir, corpus_files=None, llm=None):
        self.hierarchical_retriever = retriever
        self.chroma_persist_directory = str(chroma_dir)
        self.corpus_files = list(corpus_files or [])
        self.chunk_metadata = {}
        self.added_corpus = []
        self._document_service = _FakeDocumentService()
        self.rag = SimpleNamespace(llm=llm, _document_service=self._document_service)

    def add_corpus(self, files, persist_files=True):
        self.added_corpus.append(list(files))


def _paper_record(doc_hash, file_name, sections=3, chunks=12, title=None, abstract=None):
    paper_title = title or file_name.rsplit(".", 1)[0]
    return {
        "id": f"{doc_hash}_paper",
        "document": f"{paper_title} overview",
        "metadata": {
            "level": "paper",
            "paper_id": f"{doc_hash}_paper",
            "title": paper_title,
            "file_name": file_name,
            "doc_hash": doc_hash,
            "section_count": sections,
            "chunk_count": chunks,
            "page_count": 9,
            "abstract": abstract
            if abstract is not None
            else f"{paper_title} 的摘要，讨论注意力机制与检索增强。",
        },
    }


def _section_record(doc_hash, index, title, chunks=4):
    return {
        "id": f"{doc_hash}_sec_{index}",
        "document": title,
        "metadata": {
            "level": "section",
            "section_id": f"{doc_hash}_sec_{index}",
            "paper_id": f"{doc_hash}_paper",
            "doc_hash": doc_hash,
            "section_title": title,
            "section_hierarchy": title,
            "section_number": str(index + 1),
            "start_page": index + 1,
            "end_page": index + 1,
            "chunk_count": chunks,
            "is_noise_section": False,
        },
    }


class KbServiceTests(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory(prefix="chatsr_kb_test_")
        root = Path(self._temp_dir.name)
        self.corpus_dir = root / "local_corpus"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = root / "kb" / "library.json"
        self.chroma_dir = root / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.corpus_service = CorpusService(
            local_corpus_dir=self.corpus_dir,
            allowed_exts=(".pdf",),
        )

        self._write_corpus_file("Attention Is All You Need.pdf", content=b"%PDF-1.4 attention")
        self._write_corpus_file("BERT.pdf", content=b"%PDF-1.4 bert")
        # 论文层 doc_hash 与语料文件 MD5 一致，才能与磁盘语料正确对齐
        self.doc_a_hash = self.corpus_service.md5_file(
            str(self.corpus_dir / "Attention Is All You Need.pdf")
        )
        self.doc_b_hash = self.corpus_service.md5_file(str(self.corpus_dir / "BERT.pdf"))

        retriever = _FakeRetriever(
            papers=[_paper_record(self.doc_a_hash, "Attention Is All You Need.pdf")],
            sections=[
                _section_record(self.doc_a_hash, 1, "Scaled Dot-Product Attention"),
                _section_record(self.doc_a_hash, 0, "Introduction"),
            ],
            elements={self.doc_a_hash: 12},
        )
        self.model = _FakeModel(
            retriever,
            self.chroma_dir,
            corpus_files=[str(self.corpus_dir / "Attention Is All You Need.pdf")],
        )
        self.kb_service = KbService(
            corpus_service=self.corpus_service,
            registry_path=self.registry_path,
        )

    def tearDown(self):
        self._temp_dir.cleanup()

    def _write_corpus_file(self, name, content=b"%PDF-1.4 test"):
        path = self.corpus_dir / name
        path.write_bytes(content)
        return path

    # ---------------- 列表与筛选 ----------------
    def test_list_documents_merges_indexed_and_pending_files(self):
        result = self.kb_service.list_documents(self.model)

        self.assertEqual(result["total"], 2)
        statuses = sorted(item["status"] for item in result["items"])
        self.assertEqual(statuses, ["indexed", "pending"])

        indexed = [item for item in result["items"] if item["status"] == "indexed"][0]
        self.assertEqual(indexed["title"], "Attention Is All You Need")
        self.assertEqual(indexed["section_count"], 3)
        self.assertEqual(indexed["chunk_count"], 12)

        pending = [item for item in result["items"] if item["status"] == "pending"][0]
        self.assertEqual(pending["title"], "BERT")
        self.assertEqual(pending["chunk_count"], 0)

    def test_list_documents_filters_by_status_and_keyword(self):
        pending_only = self.kb_service.list_documents(self.model, status="pending")
        self.assertEqual([item["title"] for item in pending_only["items"]], ["BERT"])

        keyword_hit = self.kb_service.list_documents(self.model, keyword="注意力机制")
        self.assertEqual(keyword_hit["total"], 1)
        self.assertEqual(keyword_hit["items"][0]["status"], "indexed")

        keyword_miss = self.kb_service.list_documents(self.model, keyword="不存在的关键词")
        self.assertEqual(keyword_miss["total"], 0)

    def test_list_documents_rejects_unknown_status(self):
        with self.assertRaises(HTTPException) as ctx:
            self.kb_service.list_documents(self.model, status="unknown")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_pagination_and_sorting(self):
        result = self.kb_service.list_documents(self.model, page=2, page_size=1, sort="title")
        self.assertEqual(result["page"], 2)
        self.assertEqual(result["page_size"], 1)
        self.assertEqual(result["total"], 2)
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(result["items"][0]["title"], "BERT")

    # ---------------- 元数据维护 ----------------
    def test_update_metadata_persists_across_service_instance(self):
        response = self.kb_service.update_document(
            self.model,
            self.doc_a_hash,
            {
                "title": "Attention Is All You Need (Vaswani, 2017)",
                "authors": "Vaswani et al.",
                "year": 2017,
                "venue": "NeurIPS",
                "tags": ["注意力机制", "注意力机制", " Transformer "],
                "note": "分层检索的基线论文",
                "favorite": True,
            },
        )

        self.assertEqual(response["metadata"]["tags"], ["注意力机制", "Transformer"])
        self.assertTrue(self.kb_service.db_path.is_file())

        reloaded = KbService(
            corpus_service=self.corpus_service,
            registry_path=self.registry_path,
        )
        detail = reloaded.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["year"], 2017)
        self.assertEqual(detail["authors"], "Vaswani et al.")
        self.assertTrue(detail["favorite"])
        self.assertEqual(len(detail["sections"]), 2)
        self.assertEqual(detail["sections"][0]["section_title"], "Introduction")

    def test_update_rejects_invalid_year_and_unknown_document(self):
        with self.assertRaises(HTTPException) as ctx:
            self.kb_service.update_document(self.model, self.doc_a_hash, {"year": 1200})
        self.assertEqual(ctx.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx:
            self.kb_service.update_document(self.model, self.doc_b_hash, {"note": "x"})
        self.assertEqual(ctx.exception.status_code, 404)

    def test_tag_filter_uses_registry_tags(self):
        self.kb_service.update_document(
            self.model, self.doc_a_hash, {"tags": ["注意力机制", "Transformer"]}
        )
        result = self.kb_service.list_documents(self.model, tag="transformer")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["doc_id"], self.doc_a_hash)

        tags = self.kb_service.list_tags()
        self.assertEqual(tags["count"], 2)

    # ---------------- 删除与重建 ----------------
    def test_delete_document_removes_vectors_and_metadata(self):
        self.kb_service.update_document(self.model, self.doc_a_hash, {"tags": ["to-delete"]})

        result = self.kb_service.delete_document(
            self.model, __import__("threading").Lock(), self.doc_a_hash
        )

        self.assertEqual(result["deleted_vectors"]["paper"], 1)
        self.assertEqual(result["deleted_vectors"]["element"], 12)
        self.assertFalse(result["deleted_file"])
        self.assertEqual(self.model.corpus_files, [])

        with self.assertRaises(HTTPException) as ctx:
            self.kb_service.get_document(self.model, self.doc_a_hash)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_delete_document_with_file_only_inside_corpus_dir(self):
        result = self.kb_service.delete_document(
            self.model,
            __import__("threading").Lock(),
            self.doc_a_hash,
            delete_file=True,
        )
        self.assertTrue(result["deleted_file"])
        self.assertFalse((self.corpus_dir / "Attention Is All You Need.pdf").exists())

    def test_reindex_document_rebuilds_from_source_file(self):
        # 强制走“已索引文献 + 模型不可用”分支，验证复用已入库分块（reembed）
        with patch.object(KbService, "_docling_models_ready", return_value=False):
            result = self.kb_service.reindex_document(
                self.model,
                __import__("threading").Lock(),
                self.doc_a_hash,
            )
        self.assertEqual(result["previous_doc_id"], self.doc_a_hash)
        self.assertEqual(result["mode"], "reembed")
        self.assertEqual(len(self.model.hierarchical_retriever.indexed), 1)
        self.assertTrue(
            self.model.hierarchical_retriever.indexed[0]["doc_file"].endswith(
                "Attention Is All You Need.pdf"
            )
        )

    def test_reindex_restores_document_whose_index_was_cleared(self):
        # 模拟“重建失败清空索引”后的状态：论文层已无该记录
        self.model.hierarchical_retriever.delete_document_vectors(self.doc_a_hash)
        self.assertEqual(self.model.hierarchical_retriever.get_index_counts()["paper"], 0)

        result = self.kb_service.reindex_document(
            self.model,
            __import__("threading").Lock(),
            self.doc_a_hash,
        )
        self.assertEqual(result["mode"], "parse")
        self.assertEqual(result["doc_id"], self.doc_a_hash)
        self.assertEqual(self.model.hierarchical_retriever.get_index_counts()["paper"], 1)

    def test_index_pending_only_indexes_unindexed_files(self):
        result = self.kb_service.index_pending(self.model, __import__("threading").Lock())
        self.assertEqual(result["requested"], 1)
        self.assertTrue(self.model.added_corpus[0][0].endswith("BERT.pdf"))

    def test_index_report_detects_pending_broken_and_orphan_vectors(self):
        orphan_hash = "f" * 32
        self.model.hierarchical_retriever._sections.append(
            _section_record(orphan_hash, 0, "Orphan Section")
        )
        self.model.hierarchical_retriever._element_counts[orphan_hash] = 4

        report = self.kb_service.index_report(self.model)
        self.assertEqual(report["checked"]["papers"], 1)
        self.assertEqual(report["counts"]["pending"], 1)
        self.assertEqual(report["counts"]["broken"], 1)
        self.assertEqual(report["counts"]["orphan_vectors"], 1)
        self.assertEqual(report["report"]["pending"][0]["file_name"], "BERT.pdf")
        self.assertEqual(report["report"]["orphan_vectors"][0]["doc_id"], orphan_hash)

    def test_repair_index_indexes_pending_and_removes_orphan_vectors(self):
        orphan_hash = "e" * 32
        self.model.hierarchical_retriever._sections.append(
            _section_record(orphan_hash, 0, "Orphan Section")
        )
        self.model.hierarchical_retriever._element_counts[orphan_hash] = 3

        with patch.object(KbService, "_docling_models_ready", return_value=False):
            result = self.kb_service.repair_index(
                self.model,
                __import__("threading").Lock(),
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["indexed_pending"], 1)
        self.assertGreaterEqual(result["reindexed"], 1)
        self.assertEqual(result["removed_orphan_vector_docs"], 1)
        self.assertTrue(any(action["action"] == "reindex" for action in result["actions"]))
        self.assertTrue(
            any(action["action"] == "delete_orphan_vectors" for action in result["actions"])
        )
        self.assertNotIn(orphan_hash, self.model.hierarchical_retriever._element_counts)
        self.assertTrue(
            any(path.endswith("BERT.pdf") for call in self.model.added_corpus for path in call)
        )

    def test_dedupe_enrich_merges_metadata_and_removes_stale_duplicate_index(self):
        duplicate_hash = "a" * 32
        self.model.hierarchical_retriever._papers.append(
            _paper_record(
                duplicate_hash,
                "Attention Is All You Need.pdf",
                sections=1,
                chunks=6,
            )
        )
        self.kb_service.update_document(
            self.model,
            duplicate_hash,
            {
                "authors": "Vaswani et al.",
                "year": 2017,
                "venue": "NeurIPS",
                "tags": ["Transformer"],
                "note": "重复条目上的备注",
            },
        )
        self.kb_service.update_document(
            self.model,
            self.doc_a_hash,
            {"tags": ["注意力机制"]},
        )

        result = self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
        )

        self.assertEqual(result["duplicate_groups"], 1)
        self.assertEqual(result["duplicates_removed"], 1)
        self.assertEqual(result["before_total"], 3)
        self.assertEqual(result["after_total"], 2)
        detail = self.kb_service.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["authors"], "Vaswani et al.")
        self.assertEqual(detail["year"], 2017)
        self.assertEqual(detail["venue"], "NeurIPS")
        self.assertIn("Transformer", detail["tags"])
        self.assertEqual(detail["page_count"], 9)

    def test_enrich_backfills_title_and_index_metadata(self):
        self.model.hierarchical_retriever._papers[0]["metadata"]["title"] = (
            "Attention Is All You Need (Index Title)"
        )
        self.kb_service.update_document(
            self.model,
            self.doc_a_hash,
            {"title": "Attention Is All You Need.pdf"},
        )
        with self.kb_service._lock:
            self.kb_service._registry["documents"][self.doc_a_hash]["title_source"] = "filename"
            self.kb_service._save_registry_locked()

        result = self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )
        self.assertGreaterEqual(result["enriched_documents"], 1)
        detail = self.kb_service.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["title"], "Attention Is All You Need (Index Title)")
        self.assertEqual(detail["page_count"], 9)
        self.assertTrue(detail["has_abstract"])

    def test_enrich_generates_llm_tags_and_skips_when_metadata_unchanged(self):
        self.kb_service.list_documents(self.model)
        self.model.rag.llm = _FakeLLM(
            [
                {
                    "doc_id": self.doc_a_hash,
                    "tags": ["Transformer", "机器翻译", "自注意力"],
                }
            ]
        )

        result = self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )
        self.assertEqual(result["tags_generated"], 1)
        detail = self.kb_service.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["tags"], ["Transformer", "机器翻译", "自注意力"])

        self.model.rag.llm.calls.clear()
        second = self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )
        self.assertEqual(second["tags_generated"], 0)
        self.assertEqual(len(self.model.rag.llm.calls), 0)

    def test_enrich_regenerates_llm_tags_after_metadata_change(self):
        self.model.rag.llm = _FakeLLM(
            [{"doc_id": self.doc_a_hash, "tags": ["Transformer", "机器翻译"]}]
        )
        self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )

        self.model.rag.llm.items = [
            {"doc_id": self.doc_a_hash, "tags": ["Transformer", "注意力机制", "NLP"]}
        ]
        self.kb_service.update_document(
            self.model,
            self.doc_a_hash,
            {"authors": "Vaswani et al."},
        )
        result = self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )
        self.assertEqual(result["tags_generated"], 1)
        detail = self.kb_service.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["tags"], ["Transformer", "注意力机制", "NLP"])

    def test_manual_tags_are_not_overwritten_by_llm(self):
        self.kb_service.update_document(
            self.model,
            self.doc_a_hash,
            {"tags": ["人工标签"]},
        )
        self.model.rag.llm = _FakeLLM(
            [{"doc_id": self.doc_a_hash, "tags": ["自动标签"]}]
        )

        self.kb_service.dedupe_and_enrich(
            self.model,
            __import__("threading").Lock(),
            delete_duplicates=False,
        )
        detail = self.kb_service.get_document(self.model, self.doc_a_hash)["document"]
        self.assertEqual(detail["tags"], ["人工标签"])
        self.assertEqual(len(self.model.rag.llm.calls), 0)

    # ---------------- 概览与导出 ----------------
    def test_overview_reports_index_scale_and_pending(self):
        overview = self.kb_service.overview(self.model)
        self.assertEqual(overview["papers"], 1)
        self.assertEqual(overview["sections"], 2)
        self.assertEqual(overview["elements"], 12)
        self.assertEqual(overview["pending_documents"], 1)
        self.assertEqual(overview["missing_documents"], 0)

    def test_export_csv_contains_bom_and_headers(self):
        content, media_type, filename = self.kb_service.export_payload(self.model, "csv")
        self.assertTrue(content.startswith("\ufeff"))
        self.assertIn("文档哈希", content)
        self.assertIn("Attention Is All You Need", content)
        self.assertTrue(filename.endswith(".csv"))
        self.assertIn("text/csv", media_type)

    def test_export_json_is_valid_json(self):
        content, media_type, _filename = self.kb_service.export_payload(self.model, "json")
        payload = json.loads(content)
        self.assertEqual(payload["count"], 2)
        self.assertIn("application/json", media_type)


class KbRoutesTests(unittest.TestCase):
    """验证知识库 REST 路由的 HTTP 契约（不加载真实模型）。"""

    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory(prefix="chatsr_kb_api_test_")
        root = Path(self._temp_dir.name)
        corpus_dir = root / "local_corpus"
        corpus_dir.mkdir(parents=True, exist_ok=True)
        (corpus_dir / "Attention Is All You Need.pdf").write_bytes(b"%PDF-1.4 attention")

        corpus_service = CorpusService(local_corpus_dir=corpus_dir, allowed_exts=(".pdf",))
        doc_hash = corpus_service.md5_file(str(corpus_dir / "Attention Is All You Need.pdf"))
        retriever = _FakeRetriever(
            papers=[_paper_record(doc_hash, "Attention Is All You Need.pdf")],
            sections=[_section_record(doc_hash, 0, "Introduction")],
            elements={doc_hash: 5},
        )
        model = _FakeModel(retriever, root / "chroma")
        kb_service = KbService(
            corpus_service=corpus_service,
            registry_path=root / "kb" / "library.json",
        )

        app = FastAPI()
        app.include_router(kb_router)
        app.state.context = SimpleNamespace(
            kb_service=kb_service,
            model=model,
            rag_lock=threading.Lock(),
        )
        self.doc_hash = doc_hash
        self.client = TestClient(app)

    def tearDown(self):
        self._temp_dir.cleanup()

    def test_list_and_detail_endpoints(self):
        response = self.client.get("/api/kb/documents")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total"], 1)
        self.assertEqual(payload["items"][0]["status"], "indexed")

        detail = self.client.get(f"/api/kb/documents/{self.doc_hash}")
        self.assertEqual(detail.status_code, 200)
        document = detail.json()["document"]
        self.assertEqual(len(document["sections"]), 1)
        self.assertEqual(document["sections"][0]["section_title"], "Introduction")

    def test_patch_endpoint_validates_and_persists(self):
        response = self.client.patch(
            f"/api/kb/documents/{self.doc_hash}",
            json={"year": 2017, "tags": ["注意力机制"], "favorite": True},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["metadata"]["year"], 2017)

        invalid = self.client.patch(
            f"/api/kb/documents/{self.doc_hash}",
            json={"year": 9999},
        )
        self.assertEqual(invalid.status_code, 400)

    def test_export_endpoint_returns_csv_attachment(self):
        response = self.client.get("/api/kb/export?format=csv")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/csv", response.headers["content-type"])
        self.assertIn("attachment", response.headers["content-disposition"])
        self.assertIn("Attention Is All You Need", response.text)

    def test_delete_endpoint_removes_document(self):
        response = self.client.delete(f"/api/kb/documents/{self.doc_hash}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["deleted_vectors"]["paper"], 1)

        missing = self.client.get(f"/api/kb/documents/{self.doc_hash}")
        self.assertEqual(missing.status_code, 404)

    def test_overview_and_tags_endpoints(self):
        overview = self.client.get("/api/kb/overview").json()
        self.assertEqual(overview["papers"], 1)
        self.assertEqual(overview["elements"], 5)
        tags = self.client.get("/api/kb/tags").json()
        self.assertEqual(tags["count"], 0)

    def test_index_report_and_maintenance_endpoints(self):
        report = self.client.get("/api/kb/index-report")
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.json()["checked"]["papers"], 1)

        repair = self.client.post("/api/kb/repair-index?dry_run=true")
        self.assertEqual(repair.status_code, 200)
        self.assertTrue(repair.json()["dry_run"])

        dedupe = self.client.post("/api/kb/dedupe-enrich")
        self.assertEqual(dedupe.status_code, 200)
        self.assertTrue(dedupe.json()["ok"])

    def test_invalid_doc_id_is_rejected(self):
        response = self.client.get("/api/kb/documents/not-a-hash")
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
