import copy
import unittest

from app.api.routes.agent_routes import agent_aspects
from app.services.comparison_agent import ASPECTS, ComparisonAgent
from tests._agent_fixtures import DOC_A, DOC_B, DOC_C, FakeRetriever, build_documents


class ComparisonAgentTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        self.agent = ComparisonAgent(self.retriever)

    def test_matrix_marks_supported_and_not_reported_cells(self):
        result = self.agent.run([DOC_A, DOC_B, DOC_C])

        self.assertEqual(result["agent"], "comparison")
        self.assertEqual(len(result["documents"]), 3)
        self.assertEqual(result["aspects"], list(ASPECTS.keys()))
        self.assertEqual(result["status"], "partial")

        rows = {row["aspect"]: row for row in result["rows"]}
        data_cells = {cell["doc_hash"]: cell for cell in rows["data"]["cells"]}
        self.assertEqual(data_cells[DOC_A]["status"], "supported")
        self.assertIn("84.6", data_cells[DOC_A]["summary"])
        self.assertEqual(data_cells[DOC_B]["status"], "supported")
        self.assertIn("CNN/DailyMail", data_cells[DOC_B]["summary"])
        self.assertEqual(data_cells[DOC_C]["status"], "not_reported")
        self.assertTrue(
            any(
                item["aspect"] == "data" and item["doc_hash"] == DOC_C
                for item in result["missing_cells"]
            )
        )

        method_cells = {cell["doc_hash"]: cell for cell in rows["method"]["cells"]}
        for doc_hash in (DOC_A, DOC_B, DOC_C):
            self.assertEqual(method_cells[doc_hash]["status"], "supported")
            self.assertTrue(method_cells[doc_hash]["citations"])

        self.assertEqual(result["coverage"]["not_reported"], len(result["missing_cells"]))
        self.assertIn("多文献对比矩阵", result["synthesis_markdown"])
        self.assertIn("未报告", result["synthesis_markdown"])
        self.assertIn("以上只使用索引章节/表格中的原文片段", result["synthesis_markdown"])

    def test_conflict_cell_uses_opposite_direction_evidence(self):
        docs = copy.deepcopy(build_documents())
        experiment = next(
            section
            for section in docs[DOC_A]["sections"]
            if section["metadata"]["section_id"] == "s_exp"
        )
        experiment["document"] = (
            "We evaluate on Cora. We report accuracy. "
            "GraphMamba outperforms GCN on Cora. "
            "GraphMamba achieves lower accuracy on the long-tail split and fails."
        )

        result = ComparisonAgent(FakeRetriever(docs)).run([DOC_A, DOC_B], aspects=["result"])

        cells = {cell["doc_hash"]: cell for cell in result["rows"][0]["cells"]}
        self.assertEqual(cells[DOC_A]["status"], "conflict")
        self.assertEqual(cells[DOC_A]["confidence"], 1.0)
        self.assertTrue(any(item["doc_hash"] == DOC_A for item in result["conflict_cells"]))
        self.assertIn("相反表述", result["synthesis_markdown"])
        self.assertNotIn(DOC_A, result["supported_aspects"])

    def test_cross_document_conflict_is_reported_at_aspect_level(self):
        result = self.agent.run([DOC_A, DOC_B], aspects=["result"])

        row = result["rows"][0]
        self.assertEqual(row["status"], "conflict")
        self.assertTrue(row["conflict"])
        self.assertEqual(len(result["conflict_aspects"]), 1)
        self.assertEqual(result["conflict_aspects"][0]["aspect"], "result")
        self.assertNotIn("result", result["supported_aspects"])
        self.assertIn("## 跨文献冲突", result["synthesis_markdown"])
        self.assertIn("正向", result["synthesis_markdown"])

    def test_question_reorders_default_aspects_and_is_rendered(self):
        result = self.agent.run([DOC_A, DOC_B], question="数据集和指标上有什么差异")

        self.assertEqual(result["question_focus_aspects"][:2], ["data", "metric"])
        self.assertEqual(result["aspects"][:2], ["data", "metric"])
        self.assertIn("本次关注：数据集和指标上有什么差异", result["synthesis_markdown"])

    def test_status_is_insufficient_when_no_aspect_has_evidence(self):
        docs = copy.deepcopy(build_documents())
        doc_d = copy.deepcopy(docs[DOC_C])
        doc_d["paper"]["metadata"]["doc_hash"] = "d" * 32
        doc_d["paper"]["metadata"]["paper_id"] = f"{'d' * 32}_paper"
        for section in doc_d["sections"]:
            section["metadata"]["doc_hash"] = "d" * 32
            section["metadata"]["paper_id"] = f"{'d' * 32}_paper"
        docs["d" * 32] = doc_d

        result = ComparisonAgent(FakeRetriever(docs)).run([DOC_C, "d" * 32], aspects=["data"])

        self.assertEqual(result["rows"][0]["status"], "insufficient")
        self.assertEqual(result["status"], "insufficient")

    def test_selected_aspects_are_preserved(self):
        result = self.agent.run(
            [DOC_A, DOC_B],
            aspects=["problem", "limitation", "problem"],
        )

        self.assertEqual(result["aspects"], ["problem", "limitation"])
        self.assertEqual([row["aspect"] for row in result["rows"]], ["problem", "limitation"])
        self.assertIn("研究问题", result["synthesis_markdown"])

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.agent.run([DOC_A])
        with self.assertRaises(ValueError):
            self.agent.run([DOC_A, DOC_B], aspects=["unknown"])
        with self.assertRaises(ValueError):
            self.agent.run(["not-a-hash", DOC_B])

    def test_aspect_endpoint_metadata(self):
        payload = agent_aspects()

        self.assertEqual(
            [item["key"] for item in payload["aspects"]],
            ["problem", "method", "data", "metric", "result", "limitation"],
        )
        self.assertEqual(payload["aspects"][0]["label"], "研究问题")

    def test_lower_is_better_metric_not_flagged_as_conflict(self):
        docs = copy.deepcopy(build_documents())
        experiment = next(
            section
            for section in docs[DOC_A]["sections"]
            if section["metadata"]["section_id"] == "s_exp"
        )
        experiment["document"] = (
            "We evaluate on CIFAR-10. "
            "Our diffusion model outperforms GAN baselines. "
            "It achieves lower FID (3.17) and lower perplexity across benchmarks."
        )
        result = ComparisonAgent(FakeRetriever(docs)).run([DOC_A, DOC_B], aspects=["result"])
        cells = {cell["doc_hash"]: cell for cell in result["rows"][0]["cells"]}
        self.assertEqual(cells[DOC_A]["status"], "supported")

    def test_llm_synthesis_enhances_supported_cells_without_fabricating_missing(self):
        import json
        from types import SimpleNamespace

        class _FakeLlm:
            def invoke(self, _messages):
                return SimpleNamespace(
                    content=json.dumps(
                        {
                            "cell_summaries": {
                                "data": {
                                    DOC_A: "在 Cora/Citeseer/PubMed 引文网络上评测。",
                                    DOC_C: "不应该写入未报告单元格",
                                }
                            },
                            "synthesis_markdown": "## 横向对比结论\nGraphMamba 聚焦图数据，TextRank++ 聚焦摘要。",
                        },
                        ensure_ascii=False,
                    )
                )

        result = ComparisonAgent(self.retriever, llm=_FakeLlm()).run(
            [DOC_A, DOC_C], aspects=["data"], question="数据集差异"
        )
        self.assertEqual(result["synthesis_mode"], "llm")
        self.assertIn("横向对比结论", result["synthesis_markdown"])
        cells = {cell["doc_hash"]: cell for cell in result["rows"][0]["cells"]}
        self.assertEqual(cells[DOC_A]["summary"], "在 Cora/Citeseer/PubMed 引文网络上评测。")
        self.assertEqual(cells[DOC_C]["status"], "not_reported")
        self.assertEqual(cells[DOC_C]["summary"], "")


if __name__ == "__main__":
    unittest.main()
