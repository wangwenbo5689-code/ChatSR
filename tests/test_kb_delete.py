"""文献库本地删除与批量删除回归测试。"""

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from app.services.corpus_service import CorpusService
from app.services.kb_service import KbService


class _FakeRetriever:
    def __init__(self, papers):
        self._papers = [dict(item) for item in papers]
        self.deleted = []

    def list_paper_records(self):
        return [dict(item) for item in self._papers]

    def get_document_vector_counts(self):
        return {"section": {}, "element": {}}

    def get_index_counts(self):
        return {"paper": len(self._papers), "section": 0, "element": 0}

    def build_element_metadata_index(self):
        return []

    def delete_document_vectors(self, doc_hash):
        before = len(self._papers)
        self._papers = [
            item
            for item in self._papers
            if (item.get("metadata") or {}).get("doc_hash") != doc_hash
        ]
        self.deleted.append(doc_hash)
        return {"paper": before - len(self._papers), "section": 0, "element": 0}


class KbDeleteTests(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory(prefix="chatsr_kb_del_")
        root = Path(self._temp_dir.name)
        self.corpus_dir = root / "local_corpus"
        self.corpus_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = root / "kb" / "library.json"

        self.corpus_service = CorpusService(
            local_corpus_dir=self.corpus_dir,
            allowed_exts=(".pdf",),
        )
        self.indexed_path = self.corpus_dir / "PaperA.pdf"
        self.indexed_path.write_bytes(b"%PDF-1.4 paper-a")
        self.pending_path = self.corpus_dir / "PaperB.pdf"
        self.pending_path.write_bytes(b"%PDF-1.4 paper-b")

        self.kb_service = KbService(
            corpus_service=self.corpus_service,
            registry_path=self.registry_path,
        )
        self.indexed_hash = self.kb_service._doc_hash_for_file(self.indexed_path)
        self.pending_hash = self.kb_service._doc_hash_for_file(self.pending_path)

        self.retriever = _FakeRetriever(
            [
                {
                    "id": f"{self.indexed_hash}_paper",
                    "metadata": {
                        "doc_hash": self.indexed_hash,
                        "source": str(self.indexed_path),
                        "title": "Paper A",
                    },
                }
            ]
        )
        self.model = SimpleNamespace(
            hierarchical_retriever=self.retriever,
            chroma_persist_directory=str(root / "chroma"),
            corpus_files=[str(self.indexed_path), str(self.pending_path)],
        )
        self.rag_lock = threading.Lock()
        self.kb_service.update_document(self.model, self.indexed_hash, {"title": "Paper A Custom"})

    def tearDown(self):
        self._temp_dir.cleanup()

    def test_delete_indexed_document_with_local_file(self):
        res = self.kb_service.delete_document(
            self.model,
            self.rag_lock,
            self.indexed_hash,
            delete_file=True,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["deleted_file"])
        self.assertTrue(res["removed_metadata"])
        self.assertFalse(self.indexed_path.exists())
        self.assertIn(self.indexed_hash, self.retriever.deleted)
        self.assertEqual(self.model.corpus_files, [str(self.pending_path)])

    def test_delete_indexed_document_preserves_local_file_when_false(self):
        res = self.kb_service.delete_document(
            self.model,
            self.rag_lock,
            self.indexed_hash,
            delete_file=False,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["deleted_file"])
        self.assertTrue(self.indexed_path.exists())
        self.assertIn(self.indexed_hash, self.retriever.deleted)

    def test_delete_pending_local_file_without_vectors(self):
        res = self.kb_service.delete_document(
            self.model,
            self.rag_lock,
            self.pending_hash,
            delete_file=True,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["deleted_file"])
        self.assertEqual(res["file_name"], "PaperB.pdf")
        self.assertFalse(self.pending_path.exists())
        self.assertNotIn(self.pending_hash, self.retriever.deleted)

    def test_batch_delete_mixed_indexed_and_pending_documents(self):
        res = self.kb_service.batch_delete_documents(
            self.model,
            self.rag_lock,
            [self.indexed_hash, self.pending_hash, "0" * 32],
            delete_file=True,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["deleted_count"], 2)
        self.assertEqual(res["deleted_file_count"], 2)
        self.assertEqual(set(res["deleted_ids"]), {self.indexed_hash, self.pending_hash})
        self.assertEqual(len(res["failed"]), 1)
        self.assertFalse(self.indexed_path.exists())
        self.assertFalse(self.pending_path.exists())

    def test_delete_unknown_document_raises_404(self):
        with self.assertRaises(HTTPException) as ctx:
            self.kb_service.delete_document(self.model, self.rag_lock, "0" * 32)
        self.assertEqual(ctx.exception.status_code, 404)
