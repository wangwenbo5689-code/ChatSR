import json
import threading
import time
import unittest
from types import SimpleNamespace

from app.core.chroma_similarity import ApiEmbeddingFunction
from app.services.comparison_agent import ComparisonAgent
from app.services.embedding_lifecycle_service import EmbeddingLifecycleService


class _Fake400Error(Exception):
    def __init__(self, msg="400 Bad Request"):
        super().__init__(msg)
        self.response = SimpleNamespace(status_code=400)


class ApiEmbeddingResilienceTests(unittest.TestCase):
    def test_bisects_batch_and_truncates_single_item_on_400(self):
        emb = ApiEmbeddingFunction(
            model_name="BAAI/bge-m3",
            api_base_url="https://api.siliconflow.cn/v1",
            api_key="sk-test",
            batch_size=4,
            max_input_chars=6000,
        )
        calls: list[list[int]] = []

        def fake_post(texts: list[str]) -> list[list[float]]:
            lengths = [len(t) for t in texts]
            calls.append(lengths)
            # 模拟：单条超过 2500 字符时返回 400
            if any(length > 2500 for length in lengths):
                raise _Fake400Error()
            return [[1.0, 0.0] for _ in texts]

        emb._post_batch = fake_post  # type: ignore[method-assign]
        vectors = emb(["short text", "A" * 5000, "another short"])
        self.assertEqual(len(vectors), 3)
        # 确认触发了二分拆批和 2000 字符截断重试，且没有抛异常
        self.assertTrue(any(2000 in batch for batch in calls))


class AsyncBootstrapTests(unittest.TestCase):
    def test_background_bootstrap_indexes_per_file_and_reports_progress(self):
        added: list[list[str]] = []

        class _FakeCorpusService:
            def list_local_corpus_files(self):
                return ["/tmp/p1.pdf", "/tmp/p2.pdf"]

        class _FakeRetriever:
            def get_index_counts(self):
                return {"element": len(added) * 10}

        class _FakeModel:
            chroma_persist_directory = "/tmp/nonexistent_dir_xyz"
            hierarchical_retriever = _FakeRetriever()
            corpus_files = []

            def add_corpus(self, files):
                added.append(list(files))
                time.sleep(0.02)

        svc = EmbeddingLifecycleService(_FakeCorpusService())
        lock = threading.Lock()
        svc.bootstrap_local_corpus(_FakeModel(), lock, background=True)

        # 启动后应立即返回，后台线程完成全部 2 篇入库
        deadline = time.time() + 3.0
        while time.time() < deadline and svc.get_bootstrap_status()["state"] == "running":
            time.sleep(0.02)

        status = svc.get_bootstrap_status()
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["total_files"], 2)
        self.assertEqual(status["processed_files"], 2)
        self.assertEqual(status["failed_files"], 0)
        self.assertEqual(added, [["/tmp/p1.pdf"], ["/tmp/p2.pdf"]])


class ComparisonStreamAndBboxTests(unittest.TestCase):
    def _make_retriever(self):
        bbox_a = json.dumps([{"page": 2, "l": 100.0, "t": 680.0, "r": 490.0, "b": 620.0}])
        bbox_b = json.dumps([{"page": 3, "l": 110.0, "t": 640.0, "r": 480.0, "b": 590.0}])

        papers = [
            {"metadata": {"doc_hash": "a" * 32, "title": "Paper Alpha", "year": 2023}},
            {"metadata": {"doc_hash": "b" * 32, "title": "Paper Beta", "year": 2024}},
        ]
        sections = {
            "a" * 32: [
                {
                    "id": "sec-a1",
                    "document": "Our method introduces sparse routing for faster training.",
                    "metadata": {
                        "section_id": "sec-a1",
                        "section_title": "3 Method",
                        "section_number": "3",
                        "start_page": 2,
                        "end_page": 2,
                    },
                }
            ],
            "b" * 32: [
                {
                    "id": "sec-b1",
                    "document": "Our approach uses dense reflection tokens to improve faithfulness.",
                    "metadata": {
                        "section_id": "sec-b1",
                        "section_title": "3 Method",
                        "section_number": "3",
                        "start_page": 3,
                        "end_page": 3,
                    },
                }
            ],
        }
        elements = {
            "a" * 32: [
                {
                    "id": "el-a1",
                    "document": "Our method introduces sparse routing for faster training.",
                    "metadata": {
                        "element_id": "el-a1",
                        "section_id": "sec-a1",
                        "section_title": "3 Method",
                        "element_type": "text",
                        "page": 2,
                        "bboxes": bbox_a,
                    },
                }
            ],
            "b" * 32: [
                {
                    "id": "el-b1",
                    "document": "Our approach uses dense reflection tokens to improve faithfulness.",
                    "metadata": {
                        "element_id": "el-b1",
                        "section_id": "sec-b1",
                        "section_title": "3 Method",
                        "element_type": "text",
                        "page": 3,
                        "bboxes": bbox_b,
                    },
                }
            ],
        }

        class _FakeRetriever:
            def list_paper_records(self):
                return papers

            def list_section_records(self, doc_hash):
                return sections.get(doc_hash, [])

            def list_element_records(self, doc_hash):
                return elements.get(doc_hash, [])

        return _FakeRetriever()

    def test_stream_run_emits_matrix_with_bboxes_then_streams_deltas(self):
        class _StreamingLlm:
            def stream(self, _messages):
                yield SimpleNamespace(content="## 横向对比\n\n")
                yield SimpleNamespace(content="- Paper Alpha 采用稀疏路由，Paper Beta 采用反思令牌。")

        agent = ComparisonAgent(self._make_retriever(), llm=_StreamingLlm())
        events = list(agent.stream_run(["a" * 32, "b" * 32], aspects=["method"]))

        self.assertEqual(events[0]["type"], "matrix")
        matrix = events[0]["data"]
        method_row = matrix["rows"][0]
        ev0 = method_row["cells"][0]["evidence"][0]
        self.assertEqual(ev0["doc_hash"], "a" * 32)
        self.assertEqual(ev0["page_start"], 2)
        self.assertEqual(len(ev0["bboxes"]), 1)
        self.assertEqual(ev0["bboxes"][0]["page"], 2)

        deltas = [e["content"] for e in events if e["type"] == "delta"]
        self.assertGreaterEqual(len(deltas), 2)
        self.assertIn("稀疏路由", "".join(deltas))

        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(events[-1]["synthesis_mode"], "llm")


if __name__ == "__main__":
    unittest.main()
