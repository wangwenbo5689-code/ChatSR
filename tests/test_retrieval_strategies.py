"""检索策略注册表、证据契约与定向重检测试。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.core.evidence_contract import build_evidence_report
from app.core.hierarchical_retriever import HierarchicalChromaRetriever, HybridRetriever
from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.qa_graph import QaOrchestrator
from app.core.retrieval_strategies import (
    get_strategy,
    score_strategies,
    select_strategy,
    select_strategy_with_scores,
    validate_strategy_registry,
)
from app.core.section_filters import is_method_section_metadata, is_noise_section_metadata
from app.services.rag_retrieval_service import RagRetrievalService


class StrategySelectionTests(unittest.TestCase):
    def test_document_overview_is_forced_by_intent(self):
        strategy = select_strategy("随便问一句", "document_overview")
        self.assertEqual(strategy.strategy_id, "document_overview")

    def test_multi_document_comparison_wins(self):
        strategy = select_strategy(
            "对比 ResNet 和 Transformer 的实验结果",
            "fact_qa",
            selected_count=2,
            allowed_doc_count=2,
        )
        self.assertEqual(strategy.strategy_id, "cross_paper_comparison")

    def test_single_document_comparison_falls_back_to_fact(self):
        strategy = select_strategy(
            "对比这篇论文里的两个结论",
            "fact_qa",
            selected_count=1,
            allowed_doc_count=1,
        )
        self.assertEqual(strategy.strategy_id, "fact_lookup")

    def test_method_query_selects_method_strategy(self):
        strategy = select_strategy("这个模型的注意力机制怎么实现", "fact_qa")
        self.assertEqual(strategy.strategy_id, "method_mechanism")

    def test_experiment_query_selects_experiment_strategy(self):
        strategy = select_strategy("实验用了哪些数据集，BLEU 是多少", "fact_qa")
        self.assertEqual(strategy.strategy_id, "experiment_results")

    def test_survey_query_selects_survey_strategy(self):
        strategy = select_strategy("综述一下 RAG 的发展脉络", "general_overview")
        self.assertEqual(strategy.strategy_id, "survey_lineage")

    def test_gap_query_selects_gap_strategy(self):
        strategy = select_strategy("这篇论文还有哪些研究空白", "fact_qa")
        self.assertEqual(strategy.strategy_id, "gap_analysis")

    def test_follow_up_uses_history(self):
        strategy = select_strategy("它还有哪些不足", "fact_qa", has_history=True)
        self.assertEqual(strategy.strategy_id, "follow_up")

    def test_attachment_is_forced(self):
        strategy = select_strategy("总结一下", "fact_qa", has_attachment=True)
        self.assertEqual(strategy.strategy_id, "attachment")

    def test_experiment_and_method_terms_are_weighted(self):
        strategy = select_strategy("实验方法和实验结果是什么", "fact_qa")
        self.assertEqual(strategy.strategy_id, "experiment_results")

    def test_follow_up_does_not_hijack_topic_question(self):
        strategy = select_strategy(
            "这个方法的注意力机制是什么", "fact_qa", has_history=True
        )
        self.assertEqual(strategy.strategy_id, "method_mechanism")

    def test_elliptical_follow_up_uses_history(self):
        strategy = select_strategy("它还有哪些不足", "fact_qa", has_history=True)
        self.assertEqual(strategy.strategy_id, "follow_up")

    def test_follow_up_without_history_is_not_selected(self):
        strategy = select_strategy("它还有哪些不足", "fact_qa", has_history=False)
        self.assertEqual(strategy.strategy_id, "gap_analysis")

    def test_weak_development_word_does_not_trigger_survey(self):
        strategy = select_strategy("请介绍发展现状", "general_overview")
        self.assertEqual(strategy.strategy_id, "general_overview")

    def test_strategy_scores_explain_selection(self):
        strategy, scores = select_strategy_with_scores(
            "实验方法和结果", "fact_qa"
        )
        self.assertEqual(strategy.strategy_id, "experiment_results")
        self.assertGreater(scores["experiment_results"], scores["method_mechanism"])
        self.assertEqual(
            score_strategies("实验方法和结果", has_history=False)["experiment_results"],
            scores["experiment_results"],
        )

    def test_unknown_requested_strategy_is_ignored(self):
        strategy = select_strategy("普通问题", "fact_qa", requested_strategy="invented")
        self.assertEqual(strategy.strategy_id, "fact_lookup")

    def test_registry_is_internally_consistent(self):
        self.assertEqual(validate_strategy_registry(), [])

    def test_get_strategy_falls_back(self):
        self.assertEqual(get_strategy("missing").strategy_id, "fact_lookup")


class EvidenceContractTests(unittest.TestCase):
    def test_unknown_string_reference_stays_usable_without_retry(self):
        report = build_evidence_report(["[1] ref"], "experiment_results")
        self.assertTrue(report.usable)
        self.assertTrue(report.unknown_support)
        self.assertEqual(report.next_strategy, "")

    def test_weak_method_reference_is_missing_experiment_slots(self):
        report = build_evidence_report(
            [
                {
                    "text": "We propose a new module in this section.",
                    "metadata": {"doc_hash": "a", "section_title": "Method"},
                }
            ],
            "experiment_results",
        )
        self.assertFalse(report.usable)
        self.assertIn("dataset", report.missing_slots)
        self.assertIn("metric", report.missing_slots)
        self.assertEqual(report.next_strategy, "fact_lookup")

    def test_table_reference_supports_experiment_slots(self):
        report = build_evidence_report(
            [
                {
                    "text": "Table 2: BLEU 28.4, baseline 25.1.",
                    "metadata": {
                        "doc_hash": "a",
                        "section_title": "Experiments",
                        "element_type": "table",
                        "page": 5,
                    },
                }
            ],
            "experiment_results",
        )
        self.assertTrue(report.usable)
        self.assertEqual(report.missing_slots, [])

    def test_lineage_and_gap_slots_read_structural_metadata(self):
        lineage = build_evidence_report(
            [
                {
                    "text": "This paper builds on prior work.",
                    "metadata": {
                        "doc_hash": "a",
                        "section_title": "Introduction",
                        "year": 2017,
                        "survey_role": "introduction",
                    },
                },
                {
                    "text": "A later paper extends the idea.",
                    "metadata": {
                        "doc_hash": "b",
                        "section_title": "Conclusion",
                        "year": 2020,
                        "survey_role": "conclusion",
                    },
                },
            ],
            "survey_lineage",
            expected_doc_count=2,
        )
        self.assertTrue(lineage.usable)
        self.assertNotIn("lineage", lineage.missing_slots)

        gap = build_evidence_report(
            [
                {
                    "text": "The current setup still struggles with long documents.",
                    "metadata": {
                        "doc_hash": "a",
                        "section_title": "Limitations",
                        "gap_role": "limitation",
                    },
                }
            ],
            "gap_analysis",
        )
        self.assertTrue(gap.usable)
        self.assertNotIn("gap", gap.missing_slots)

    def test_comparison_needs_two_documents(self):
        one_doc = build_evidence_report(
            [{"text": "method A", "metadata": {"doc_hash": "a", "section_title": "Method"}}],
            "cross_paper_comparison",
            expected_doc_count=2,
        )
        self.assertFalse(one_doc.usable)
        self.assertIn("per_paper", one_doc.missing_slots)

        two_docs = build_evidence_report(
            [
                {
                    "text": "method A",
                    "metadata": {
                        "doc_hash": "a",
                        "section_title": "Method",
                        "comparison_aspect": "method",
                    },
                },
                {
                    "text": "method B",
                    "metadata": {
                        "doc_hash": "b",
                        "section_title": "Method",
                        "comparison_aspect": "method",
                    },
                },
            ],
            "cross_paper_comparison",
            expected_doc_count=2,
        )
        self.assertIn("aspect", two_docs.missing_slots)

        multi_aspect = build_evidence_report(
            [
                {
                    "text": "method A",
                    "metadata": {
                        "doc_hash": "a",
                        "section_title": "Method",
                        "comparison_aspect": "method",
                    },
                },
                {
                    "text": "Table 1: 28.4 BLEU",
                    "metadata": {
                        "doc_hash": "b",
                        "section_title": "Results",
                        "comparison_aspect": "result",
                    },
                },
            ],
            "cross_paper_comparison",
            expected_doc_count=2,
        )
        self.assertTrue(multi_aspect.usable)


class MetadataUsageTests(unittest.TestCase):
    def test_explicit_noise_flag_overrides_section_title(self):
        meta = {"section_title": "Methods", "is_noise_section": True}
        self.assertTrue(is_noise_section_metadata(meta))
        self.assertFalse(is_method_section_metadata(meta))

    def test_paper_year_reads_multiple_metadata_shapes(self):
        self.assertEqual(
            HierarchicalChromaRetriever._paper_year({"year": 2017}), 2017
        )
        self.assertEqual(
            HierarchicalChromaRetriever._paper_year(
                {"published_at": "Published: 2020-12"}
            ),
            2020,
        )
        self.assertIsNone(HierarchicalChromaRetriever._paper_year({}))

    def test_gap_selection_prefers_limitation_over_conclusion(self):
        selector = object.__new__(HierarchicalChromaRetriever)
        selector.retriever = SimpleNamespace(_as_int=HybridRetriever._as_int)
        sections = [
            {
                "id": "conclusion",
                "metadata": {
                    "section_title": "8 Conclusion",
                    "chunk_count": 1,
                    "start_page": 12,
                },
            },
            {
                "id": "limitations",
                "metadata": {
                    "section_title": "5 Limitations",
                    "chunk_count": 5,
                    "start_page": 9,
                },
            },
            {
                "id": "future",
                "metadata": {
                    "section_title": "6 Future Work",
                    "chunk_count": 4,
                    "start_page": 10,
                },
            },
        ]
        selected = selector._select_gap_sections(sections, max_sections=2)
        self.assertEqual([item["id"] for item in selected], ["limitations", "future"])

    def test_survey_selection_prefers_intro_and_related_work(self):
        selector = object.__new__(HierarchicalChromaRetriever)
        selector.retriever = SimpleNamespace(_as_int=HybridRetriever._as_int)
        sections = [
            {
                "id": "background",
                "metadata": {"section_title": "2 Background", "start_page": 2},
            },
            {
                "id": "intro",
                "metadata": {"section_title": "1 Introduction", "start_page": 1},
            },
            {
                "id": "related",
                "metadata": {"section_title": "3 Related Work", "start_page": 3},
            },
        ]
        selected = selector._select_survey_sections(sections, max_sections=2)
        self.assertEqual([item["id"] for item in selected], ["intro", "related"])

    def test_comparison_annotation_keeps_document_title(self):
        annotated = RagRetrievalService._annotate_comparison_reference(
            {"text": "evidence", "metadata": {"paper_title": "Attention"}},
            "method",
            "a",
        )
        self.assertEqual(annotated["metadata"]["comparison_aspect"], "method")
        self.assertEqual(annotated["metadata"]["comparison_doc_title"], "Attention")


class _FakeRag:
    def __init__(self):
        self.retrieval_strategy = {}
        self.query_expander = SimpleNamespace(classify_intent=lambda query: "fact_qa")
        self.hierarchical_retriever = SimpleNamespace()


class StrategyOrchestratorTests(unittest.TestCase):
    def _build_service(self):
        service = RagRetrievalService(_FakeRag())
        service.build_expanded_queries = MagicMock(return_value=["expanded-en"])
        return service

    def test_weak_evidence_switches_strategy_once(self):
        service = self._build_service()
        calls = []

        weak = [
            {
                "text": "We propose a new module.",
                "metadata": {"doc_hash": "a", "section_title": "Method"},
            }
        ]
        strong = [
            {
                "text": "Table 2: BLEU 28.4, baseline 25.1.",
                "metadata": {
                    "doc_hash": "a",
                    "section_title": "Experiments",
                    "element_type": "table",
                },
            }
        ]

        def fake_pipeline(queries, allowed):
            calls.append(list(queries))
            return weak if len(calls) == 1 else strong

        service.run_experiment_results_pipeline = fake_pipeline
        service.run_fact_qa_pipeline = fake_pipeline
        orchestrator = QaOrchestrator(service)

        result = orchestrator.run(query="实验结果和指标是什么", intent="fact_qa")

        self.assertEqual(result["strategy_id"], "fact_lookup")
        self.assertTrue(result["evidence_sufficient"])
        self.assertEqual(result["retries"], 1)
        self.assertEqual(len(calls), 2)

    def test_no_evidence_keeps_original_strategy_and_abstains(self):
        service = self._build_service()
        service.run_fact_qa_pipeline = MagicMock(return_value=[])
        orchestrator = QaOrchestrator(service)

        result = orchestrator.run(query="普通事实问题", intent="fact_qa")

        self.assertTrue(result["abstained"])
        self.assertEqual(result["abstain_reason"], "no_evidence")
        self.assertEqual(result["retries"], 1)
        self.assertEqual(service.run_fact_qa_pipeline.call_count, 2)


class StrategyDispatchTests(unittest.TestCase):
    @staticmethod
    def _fused(element_id: str, text: str, metadata: dict) -> FusedResult:
        return FusedResult(
            result=RetrievalResult(
                id=element_id,
                content=text,
                score=1.0,
                level="element",
                metadata=metadata,
            ),
            fused_score=1.0,
            source_scores={"element_rrf": 1.0},
        )

    def test_registry_pipelines_are_distinct(self):
        expected = {
            "document_overview": "document_overview",
            "general_overview": "general_overview",
            "fact_lookup": "fact_qa",
            "method_mechanism": "method_mechanism",
            "experiment_results": "experiment_results",
            "cross_paper_comparison": "per_document_fact",
            "survey_lineage": "survey_lineage",
            "gap_analysis": "gap_analysis",
            "follow_up": "follow_up",
        }
        for strategy_id, pipeline in expected.items():
            self.assertEqual(get_strategy(strategy_id).pipeline, pipeline)

    def test_method_pipeline_filters_to_method_elements(self):
        rag = _FakeRag()

        def child_candidates(
            query, topn, allowed_doc_hashes, intent, element_predicate=None
        ):
            candidates = [
                self._fused(
                    "m1",
                    "Method module details.",
                    {"doc_hash": "a", "section_title": "Method", "element_type": "text"},
                ),
                self._fused(
                    "r1",
                    "Table 2: BLEU 28.4",
                    {"doc_hash": "a", "section_title": "Results", "element_type": "table"},
                ),
            ]
            if element_predicate is None:
                return candidates
            return [item for item in candidates if element_predicate(item.result.metadata)]

        def build_context(results, query):
            return {
                "blocks": [item.result.content for item in results],
                "citations": [item.result.metadata for item in results],
            }

        rag.hierarchical_retriever = SimpleNamespace(
            retrieve_child_candidates=child_candidates,
            build_context_from_fused_results=build_context,
        )
        service = RagRetrievalService(rag)

        result = service.run_method_mechanism_pipeline(["method"], {"a"})

        self.assertEqual([item["text"] for item in result], ["Method module details."])

    def test_experiment_pipeline_keeps_table_elements(self):
        rag = _FakeRag()

        def child_candidates(
            query, topn, allowed_doc_hashes, intent, element_predicate=None
        ):
            candidates = [
                self._fused(
                    "m1",
                    "Method prose.",
                    {"doc_hash": "a", "section_title": "Method", "element_type": "text"},
                ),
                self._fused(
                    "t1",
                    "Table 2: BLEU 28.4",
                    {"doc_hash": "a", "section_title": "Results", "element_type": "table"},
                ),
            ]
            return [item for item in candidates if element_predicate(item.result.metadata)]

        def build_context(results, query):
            return {
                "blocks": [item.result.content for item in results],
                "citations": [item.result.metadata for item in results],
            }

        rag.hierarchical_retriever = SimpleNamespace(
            retrieve_child_candidates=child_candidates,
            build_context_from_fused_results=build_context,
        )
        service = RagRetrievalService(rag)

        result = service.run_experiment_results_pipeline(["results"], {"a"})

        self.assertEqual([item["text"] for item in result], ["Table 2: BLEU 28.4"])
        self.assertEqual(result[0]["metadata"]["element_type"], "table")

    def test_survey_and_gap_use_structural_scans(self):
        rag = _FakeRag()
        calls = []
        rag.hierarchical_retriever = SimpleNamespace(
            build_survey_context=lambda query, allowed_doc_hashes: calls.append("survey")
            or [{"text": "survey ref", "metadata": {"doc_hash": "a", "year": 2024}}],
            build_gap_context=lambda query, allowed_doc_hashes: calls.append("gap")
            or [{"text": "gap ref", "metadata": {"doc_hash": "a", "gap_role": "limitation"}}],
        )
        service = RagRetrievalService(rag)

        survey = service.run_survey_lineage_pipeline("lineage", ["q"], {"a"})
        gap = service.run_gap_analysis_pipeline("gap", ["q"], {"a"})

        self.assertEqual(calls, ["survey", "gap"])
        self.assertEqual(survey[0]["text"], "survey ref")
        self.assertEqual(gap[0]["metadata"]["gap_role"], "limitation")

    def test_follow_up_pipeline_merges_previous_question(self):
        service = RagRetrievalService(_FakeRag())
        calls = []

        def fake_pipeline(queries, allowed):
            calls.append(list(queries))
            return [{"text": "ref", "metadata": {"doc_hash": "a"}}]

        service.run_fact_qa_pipeline = fake_pipeline
        result = service.run_follow_up_pipeline(
            "它的局限是什么",
            ["它的局限是什么"],
            {"a"},
            history=[("这篇论文的方法是什么", "回答")],
        )

        self.assertEqual(result[0]["text"], "ref")
        self.assertIn("这篇论文的方法是什么", calls[0][0])
        self.assertIn("追问", calls[0][0])

    def test_comparison_runs_per_document_and_dedupes(self):
        rag = _FakeRag()
        rag.hierarchical_retriever = SimpleNamespace(
            list_paper_records=lambda: [
                {"metadata": {"doc_hash": "a"}},
                {"metadata": {"doc_hash": "b"}},
                {"metadata": {"doc_hash": "a"}},
            ]
        )
        service = RagRetrievalService(rag)

        def fake_pipeline(queries, allowed):
            doc_hash = next(iter(allowed))
            return [{"text": f"ref-{doc_hash}", "metadata": {"doc_hash": doc_hash}}]

        service.run_fact_qa_pipeline = fake_pipeline
        result = service.run_strategy_pipeline(
            strategy_id="cross_paper_comparison",
            query="对比两篇论文",
            expanded_queries=["compare"],
            allowed_doc_hashes=None,
        )

        self.assertEqual(len(result), 12)
        self.assertEqual(
            {(item["metadata"]["comparison_aspect"], item["metadata"]["comparison_doc_hash"]) for item in result},
            {
                (aspect, doc_hash)
                for doc_hash in ("a", "b")
                for aspect in ("problem", "method", "data", "metric", "result", "limitation")
            },
        )
        self.assertEqual([item["text"] for item in result[:2]], ["ref-a", "ref-a"])

    def test_strategy_hints_only_enrich_first_query(self):
        service = RagRetrievalService(_FakeRag())
        result = service.enrich_strategy_queries(
            ["first query", "second query"], "experiment_results"
        )
        self.assertIn("dataset", result[0])
        self.assertEqual(result[1], "second query")


if __name__ == "__main__":
    unittest.main()
