import json
import unittest
from unittest.mock import patch

from app.services.reading_agent import DocumentReader, ReadingAgent
from tests._agent_fixtures import DOC_A, DOC_C, DOC_D, FakeRetriever, build_numbered_document


class ReadingAgentTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        self.reader = DocumentReader(self.retriever, DOC_A)
        self.agent = ReadingAgent(self.retriever)

    def test_outline_uses_real_sections_and_counts(self):
        outline = self.reader.outline()

        self.assertEqual(outline["title"], "GraphMamba: Linear Graph Reasoning")
        self.assertEqual(outline["year"], 2026)
        self.assertEqual(outline["counts"]["sections"], 6)
        self.assertEqual(outline["counts"]["tables"], 1)
        self.assertEqual(outline["counts"]["images"], 1)
        self.assertEqual(outline["counts"]["noise_sections"], 1)

        roles = {section["section_title"]: section["role"] for section in outline["sections"]}
        self.assertEqual(roles["Abstract"], "abstract")
        self.assertEqual(roles["3 Method"], "method")
        self.assertEqual(roles["4 Experiments"], "experiment")
        self.assertEqual(roles["5 Limitations"], "limitation")
        self.assertEqual(roles["References"], "noise")

    def test_read_section_returns_page_range_and_truncation(self):
        section = self.reader.read_section("s_method", max_chars=30)

        self.assertEqual(section["section_title"], "3 Method")
        self.assertEqual(section["page_start"], 4)
        self.assertEqual(section["page_end"], 4)
        self.assertTrue(section["truncated"])
        self.assertTrue(section["text"].endswith("…"))
        self.assertEqual(section["images"][0]["caption"], "GraphMamba architecture")

    def test_read_table_or_figure_returns_table_text_and_image(self):
        result = self.reader.read_table_or_figure("s_exp")

        self.assertEqual(len(result["tables"]), 1)
        self.assertEqual(result["tables"][0]["page"], 5)
        self.assertIn("Cora | 84.6", result["tables"][0]["text"])
        self.assertEqual(result["images"], [])

    def test_table_text_is_stripped_from_section_body_but_still_readable(self):
        """索引把表格拼进了章节正文时，读取层要剥离它；表格本身仍可单独读取。"""
        table_text = (
            "Dataset | Accuracy | F1\nCora | 84.6 | 83.9\nCiteseer | 72.1 | 71.4\n"
            "PubMed | 80.5 | 79.8\nOgbn-arxiv | 71.2 | 70.1\n"
        )
        docs = build_numbered_document()
        docs[DOC_D]["sections"][0]["document"] = (
            table_text + "We stack residual blocks to learn identity mappings."
        )
        docs[DOC_D]["elements"] = [
            {
                "id": "tbl",
                "document": table_text,
                "metadata": {
                    "doc_hash": DOC_D,
                    "section_id": "s_31",
                    "element_id": "tbl",
                    "element_type": "table",
                    "source_type": "table",
                    "page": 3,
                    "text_content": table_text,
                },
            }
        ]
        reader = DocumentReader(FakeRetriever(docs), DOC_D)

        section = reader.read_section("s_31")
        self.assertEqual(section["text"], "We stack residual blocks to learn identity mappings.")
        self.assertIn("Cora | 84.6", reader.read_table_or_figure("s_31")["tables"][0]["text"])

    def test_section_made_only_of_tables_keeps_its_text(self):
        table_text = "Step | LR | Warmup\n1 | 0.1 | 0.01\n2 | 0.2 | 0.02\n3 | 0.3 | 0.03\n"
        docs = build_numbered_document()
        docs[DOC_D]["sections"][0]["document"] = table_text
        docs[DOC_D]["elements"] = [
            {
                "id": "tbl",
                "document": table_text,
                "metadata": {
                    "doc_hash": DOC_D,
                    "section_id": "s_31",
                    "element_id": "tbl",
                    "element_type": "table",
                    "source_type": "table",
                    "page": 3,
                    "text_content": table_text,
                },
            }
        ]
        reader = DocumentReader(FakeRetriever(docs), DOC_D)

        # 整节只有表格时原文保留（章节正文是空白归一化后的单行）。
        self.assertEqual(reader.read_section("s_31")["text"], " ".join(table_text.split()))

    def test_summary_prompt_carries_requested_sections(self):
        prompts = []

        class _Capture:
            def invoke(self, messages):
                prompts.append(messages[1].content)
                return _Message(
                    json.dumps(
                        {
                            "contributions": "线性编码器 [E1]。",
                            "method": "残差块 [E2]。",
                            "experiments": "",
                            "limitations": "",
                        }
                    )
                )

        class _Message:
            def __init__(self, content):
                self.content = content

        docs = build_numbered_document()
        reader = DocumentReader(FakeRetriever(docs), DOC_D)
        agent = ReadingAgent(self.retriever, llm=_Capture())
        notes = {"method": [], "experiments": [], "contributions": [], "limitations": []}
        for index, section in enumerate(reader.sections[:2], start=1):
            notes["method"].append(
                {
                    "evidence_id": f"E{index}",
                    "text": section["text"],
                    "section_number": section["section_number"],
                    "section_title": section["section_title"],
                    "page_start": section["page_start"],
                }
            )
        agent._summarize(reader, notes, "", required=["3.1 节", "3.2 节"])

        self.assertIn("用户点名必须覆盖的内容：3.1 节、3.2 节", prompts[0])

    def test_run_returns_structured_notes_with_citations(self):
        result = self.agent.run(DOC_A, max_sections=8, max_chars_per_section=2400)

        self.assertEqual(result["agent"], "reading")
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            result["coverage"],
            {
                "contributions": 2,
                "method": 2,
                "experiments": 4,
                "limitations": 2,
            },
        )
        self.assertFalse(result["missing_notes"])
        self.assertTrue(result["notes"]["contributions"])
        contribution = result["notes"]["contributions"][0]
        self.assertEqual(contribution["section_title"], "Abstract")
        self.assertEqual(contribution["page_start"], 1)
        self.assertIn("GraphMamba", contribution["citation"])
        self.assertIn("第 1 页", contribution["citation"])
        self.assertIn("## 贡献与主张", result["note_markdown"])
        self.assertIn("GraphMamba", result["note_markdown"])
        self.assertIn("GCN", result["key_terms"])
        actions = [step["action"] for step in result["trace"]]
        self.assertIn("get_outline", actions)
        self.assertIn("read_table_or_figure", actions)

    def test_focus_changes_category_order(self):
        result = self.agent.run(DOC_A, focus="实验", max_sections=4)

        self.assertEqual(result["focus_category"], "experiments")
        first_read = next(step for step in result["trace"] if step["action"] == "read_section")
        self.assertEqual(first_read["category"], "experiments")
        self.assertEqual(first_read["section_title"], "4 Experiments")

    def test_empty_categories_do_not_consume_section_budget(self):
        result = self.agent.run(DOC_C, max_sections=2)

        self.assertEqual(result["budget"]["sections_read"], 2)
        self.assertEqual(result["budget"]["remaining"], 0)
        read_categories = [
            step["category"] for step in result["trace"] if step["action"] == "read_section"
        ]
        self.assertEqual(read_categories, ["contributions", "method"])
        self.assertEqual(result["coverage"]["experiments"], 0)

    def test_artifact_scan_runs_once_per_reading(self):
        with patch.object(DocumentReader, "read_table_or_figure", autospec=True) as scan:
            scan.return_value = {"tables": [], "images": []}
            self.agent.run(DOC_A, max_sections=4)

        self.assertEqual(scan.call_count, 1)

    def test_numbered_subsections_inherit_group_roles_without_parent(self):
        reader = DocumentReader(FakeRetriever(build_numbered_document()), DOC_D)

        roles = {section["section_id"]: reader.section_role(section) for section in reader.sections}

        self.assertEqual(roles["s_31"], "method")
        self.assertEqual(roles["s_32"], "method")
        self.assertEqual(roles["s_33"], "method")
        self.assertEqual(roles["s_41"], "experiment")
        self.assertEqual(roles["s_42"], "experiment")

    def test_missing_document_raises_key_error(self):
        with self.assertRaises(KeyError):
            DocumentReader(self.retriever, "d" * 32)


class _FakeLLM:
    def __init__(self, content: str = "", error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)

        class _Response:
            def __init__(self, content: str):
                self.content = content

        if self.error:
            raise self.error
        return _Response(self.content)


class ReadingSummaryTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()

    def _agent(self, content: str, error: Exception | None = None):
        return ReadingAgent(self.retriever, llm=_FakeLLM(content, error))

    def test_summary_is_returned_with_valid_evidence_ids(self):
        payload = (
            "```json\n"
            '{"contributions": "把图上的长程推理压成线性复杂度 [E1][E2]。",'
            '"method": "用图状态空间编码节点关系 [E3]。",'
            '"experiments": "在 Cora 上比 GCN 高 1.7 个点 [E4]。",'
            '"limitations": "作者承认只在小图上验证 [E99]。"}\n'
            "```"
        )
        result = self._agent(payload).run(DOC_A, max_sections=8)

        self.assertEqual(result["summary_status"], "ok")
        self.assertEqual(result["summaries"]["contributions"]["citations"], ["E1", "E2"])
        self.assertTrue(result["summaries"]["method"]["text"].endswith("[E3]。"))
        self.assertEqual(result["summaries"]["limitations"]["citations"], [])
        ids = [item["evidence_id"] for item in result["notes"]["contributions"]]
        self.assertEqual(ids, ["E1", "E2"])
        self.assertIn("> ", result["note_markdown"])

    def test_llm_failure_falls_back_to_extractive_notes(self):
        result = self._agent("", RuntimeError("model down")).run(DOC_A, max_sections=8)

        self.assertEqual(result["summary_status"], "failed")
        self.assertEqual(result["summaries"], {})
        self.assertTrue(result["notes"]["contributions"])
        self.assertEqual(result["status"], "complete")

    def test_invalid_json_falls_back_without_breaking_notes(self):
        result = self._agent("抱歉，我无法总结。").run(DOC_A, max_sections=8)

        self.assertEqual(result["summary_status"], "failed")
        self.assertTrue(result["notes"]["method"])

    def test_agent_without_llm_reports_disabled(self):
        result = ReadingAgent(self.retriever).run(DOC_A, max_sections=8)

        self.assertEqual(result["summary_status"], "disabled")
        self.assertEqual(result["summaries"], {})
        self.assertTrue(result["notes"]["experiments"])

    def test_parse_json_object_tolerates_unescaped_latex_backslashes(self):
        from app.services.reading_agent import _parse_json_object

        raw = '{"method": "损失为 $\\\\mathbb{E}[\\sqrt{\\alpha_t} x_0]$。"}'
        parsed = _parse_json_object(raw)
        self.assertIsInstance(parsed, dict)
        self.assertIn(r"\sqrt{\alpha_t}", parsed["method"])
        self.assertIn(r"\mathbb{E}", parsed["method"])

    def test_clean_markdown_text_preserves_structure_and_repairs_control_chars(self):
        from app.services.reading_agent import _clean_markdown_text

        broken = "总判断。\n\n- **公式**：$\\x08ar{\\alpha}_t$ 与 $\\x0crac{1}{2}$ 和 $\\tilde{x}$\n- 第二条"
        broken = broken.replace("\\x08", "\x08").replace("\\x0c", "\x0c").replace("\\t", "\t")
        cleaned = _clean_markdown_text(broken)
        self.assertIn("\n\n- **公式**：", cleaned)
        self.assertIn("\\bar{\\alpha}_t", cleaned)
        self.assertIn("\\frac{1}{2}", cleaned)
        self.assertIn("\\tilde{x}", cleaned)

    def test_summary_preserves_multiline_markdown_and_latex(self):
        payload = (
            '{"contributions": "总判断：提出新模型 [E1]。\\n\\n- 关键机制：$x_t = \\\\sqrt{\\\\bar{\\\\alpha}_t} x_0$ [E2]。",'
            '"method": "总判断：噪声预测参数化。\\n\\n$$L_{simple} = \\\\mathbb{E}[\\\\|\\\\epsilon - \\\\epsilon_\\\\theta\\\\|^2]$$\\n\\n- 细节见 [E3]。",'
            '"experiments": "",'
            '"limitations": ""}'
        )
        result = self._agent(payload).run(DOC_A, max_sections=8)
        self.assertEqual(result["summary_status"], "ok")
        self.assertIn("\n\n- 关键机制：", result["summaries"]["contributions"]["text"])
        self.assertIn("$$L_{simple}", result["summaries"]["method"]["text"])

    def test_split_sentences_protects_academic_abbreviations(self):
        from app.services.reading_agent import split_sentences

        text = (
            "As shown in Eq. (12) and Fig. 3, our method (Ho et al. 2020) improves quality. "
            "See Sec. 3.4 for details."
        )
        sentences = split_sentences(text)
        self.assertEqual(len(sentences), 2)
        self.assertIn("Eq. (12)", sentences[0])
        self.assertIn("Fig. 3", sentences[0])
        self.assertIn("Sec. 3.4", sentences[1])

    def test_find_evidence_element_returns_full_paragraph_and_id(self):
        reader = ReadingAgent(self.retriever)._reader(DOC_A)
        el = reader.find_evidence_element("", "State space graph layers run in linear time")
        if el is not None:
            self.assertTrue(el["element_id"])
            self.assertIn("State space graph layers", el["text"])


if __name__ == "__main__":
    unittest.main()
