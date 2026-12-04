"""针对启动/问答链优化的回归测试。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.core.hierarchical_retriever import HierarchicalChromaRetriever
from app.core.rag_prompts import PROMPT_TEMPLATE_RAW
from app.core.rag_query_expander import RagQueryExpander
from app.core.session_memory import build_scope_reference_hint
from app.services.rag_generation_service import RagGenerationService


class PromptTemplateTests(unittest.TestCase):
    def test_answer_template_formats_with_named_fields(self):
        rendered = PROMPT_TEMPLATE_RAW.format(
            context_str="CTX", memory_block="MEM", query_str="Q"
        )
        self.assertIn("CTX", rendered)
        self.assertIn("$...$", rendered)
        self.assertIn("$$...$$", rendered)


class QueryPlanTests(unittest.TestCase):
    def test_plan_payload_parses_intent_and_queries(self):
        expander = RagQueryExpander.__new__(RagQueryExpander)
        payload = expander._parse_plan_payload(
            '```json\n{"intent":"fact_qa","queries":["attention mechanism","scaled attention"]}\n```',
            "缩放注意力是什么",
            enabled=True,
        )
        self.assertEqual(payload["intent"], "fact_qa")
        self.assertEqual(payload["queries"], ["attention mechanism", "scaled attention"])

    def test_scope_hint_marks_single_paper_when_selected(self):
        hint = build_scope_reference_hint(
            "这篇论文的多头注意力是怎么计算的？",
            ["E:\\corpus\\Attention Is All You Need.pdf"],
        )
        self.assertIn("单篇《Attention Is All You Need》", hint)
        self.assertIn("应指该篇", hint)

    def test_scope_hint_marks_ambiguous_scope_for_multiple_papers(self):
        hint = build_scope_reference_hint(
            "这篇论文的多头注意力是怎么计算的？",
            ["E:\\corpus\\A.pdf", "E:\\corpus\\B.pdf"],
        )
        self.assertIn("2 篇文献", hint)
        self.assertIn("没有唯一指代", hint)
        self.assertIn("不要默认指向", hint)

    def test_scope_hint_is_empty_without_deictic_reference(self):
        self.assertEqual(build_scope_reference_hint("多头注意力是怎么计算的？", ["A.pdf"]), "")

    def test_document_overview_forces_original_query(self):
        expander = RagQueryExpander.__new__(RagQueryExpander)
        payload = expander._parse_plan_payload(
            '{"intent":"document_overview","queries":["irrelevant"]}',
            "总结这篇论文",
            enabled=True,
        )
        self.assertEqual(payload["intent"], "document_overview")
        self.assertEqual(payload["queries"], ["总结这篇论文"])

    def test_disabled_expansion_keeps_original_query(self):
        expander = RagQueryExpander.__new__(RagQueryExpander)
        payload = expander._parse_plan_payload(
            '{"intent":"general_overview","queries":["english variant"]}',
            "概述这个方法",
            enabled=False,
        )
        self.assertEqual(payload["queries"], ["概述这个方法"])


class RetrieverDirectoryTests(unittest.TestCase):
    def test_same_directory_does_not_rebuild_retriever(self):
        retriever = HierarchicalChromaRetriever.__new__(HierarchicalChromaRetriever)
        retriever.persist_directory = "/tmp/chroma"
        retriever.retriever = object()
        retriever._create_retriever = MagicMock(return_value=object())

        retriever.switch_persist_directory("/tmp/chroma")

        retriever._create_retriever.assert_not_called()

    def test_different_directory_rebuilds_retriever(self):
        retriever = HierarchicalChromaRetriever.__new__(HierarchicalChromaRetriever)
        retriever.persist_directory = "/tmp/chroma-a"
        retriever.retriever = object()
        retriever._create_retriever = MagicMock(
            return_value=SimpleNamespace(langchain_embeddings=object())
        )
        retriever.langchain_embeddings = object()

        retriever.switch_persist_directory("/tmp/chroma-b")

        retriever._create_retriever.assert_called_once()


class CitationSelectionTests(unittest.TestCase):
    def test_explicit_markers_skip_attribution_model(self):
        attribution = MagicMock()
        rag = SimpleNamespace(chains=SimpleNamespace(reference_attribution=attribution))
        service = RagGenerationService(rag)
        references = [
            '[1] (来源: Paper A - Intro (第 1 页))\n"background"',
            '[2] (来源: Paper B - Method (第 2 页))\n"evidence"',
        ]

        selected, resolution = service._resolve_citation_selection("方法见 [2]。", references)

        self.assertEqual(resolution, "marker")
        self.assertEqual(len(selected), 1)
        self.assertIn("Paper B", selected[0])
        attribution.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
