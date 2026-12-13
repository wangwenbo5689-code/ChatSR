"""针对 4 项 RAG 路由/拒答/延迟修复、按需 OCR、SQLite FTS5、SQLite 元数据迁移与纯 Python 状态机的回归测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.core.docling_extractor import pdf_needs_ocr
from app.core.fts_index import SqliteFtsIndex
from app.core.hierarchical_ranking import _prune_rerank_noise
from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.qa_graph import QaOrchestrator
from app.core.retrieval_strategies import select_strategy
from app.services.kb_store import KbMetadataStore
from app.services.rag_retrieval_service import RagRetrievalService


def _mk_fused(item_id: str, score: float) -> FusedResult:
    return FusedResult(
        result=RetrievalResult(
            id=item_id,
            content=f"content for {item_id}",
            score=score,
            level="element",
            metadata={"doc_hash": "d" * 32},
        ),
        fused_score=score,
        source_scores={"element": score},
    )


class RetrievalRoutingAndAbstainBugfixTests(unittest.TestCase):
    def test_bug1_single_paper_concept_difference_does_not_trigger_cross_paper_comparison(self):
        # 全库检索（selected_count=0, allowed_doc_count=None）下单篇概念对比不得误判为跨论文对比
        strategy = select_strategy(
            "GPT-3 的参数规模以及 zero-shot、one-shot、few-shot 评估有何区别？",
            "fact_qa",
            selected_count=0,
            allowed_doc_count=None,
        )
        self.assertEqual(strategy.strategy_id, "fact_lookup")

    def test_bug1_explicit_multi_paper_cue_or_multi_selection_triggers_cross_paper_comparison(self):
        by_cue = select_strategy(
            "对比这两篇论文在方法设计上的差异",
            "fact_qa",
            selected_count=0,
            allowed_doc_count=None,
        )
        self.assertEqual(by_cue.strategy_id, "cross_paper_comparison")

        by_selection = select_strategy(
            "对比架构和性能区别",
            "fact_qa",
            selected_count=2,
            allowed_doc_count=2,
        )
        self.assertEqual(by_selection.strategy_id, "cross_paper_comparison")

    def test_bug2_specific_survey_paper_question_uses_semantic_lookup(self):
        strategy = select_strategy(
            "RAG 综述把大语言模型的检索增强生成划分成了哪三个主要演进范式？",
            "fact_qa",
        )
        self.assertEqual(strategy.strategy_id, "fact_lookup")

        # 而跨库综述/脉络梳理仍走 survey_lineage
        lineage = select_strategy("综述一下扩散模型的发展脉络", "general_overview")
        self.assertEqual(lineage.strategy_id, "survey_lineage")

    def test_bug3_api_rerank_below_hard_floor_returns_empty_for_clean_abstain(self):
        ranked = [
            (_mk_fused("junk1", 10.0), 0.004),
            (_mk_fused("junk2", 9.0), 0.002),
            (_mk_fused("junk3", 8.0), 0.001),
        ]
        pruned = _prune_rerank_noise(ranked, is_probability=True, min_keep=2)
        self.assertEqual(pruned, [])

        # 只要最高相关性 >= 0.05 且不含未命中专名冲突，就保留正常候选
        relevant = [
            (_mk_fused("ok1", 10.0), 0.08),
            (_mk_fused("ok2", 9.0), 0.03),
        ]
        self.assertEqual(
            [item.result.id for item in _prune_rerank_noise(relevant, is_probability=True)],
            ["ok1", "ok2"],
        )

        # 灰区（0.05~0.35）且核心实体（AlphaFold/RMSD）在头部候选完全未命中 -> 干净拒答
        gray_ungrounded = [
            (_mk_fused("unrelated1", 10.0), 0.19),
            (_mk_fused("unrelated2", 9.0), 0.11),
        ]
        self.assertEqual(
            _prune_rerank_noise(
                gray_ungrounded,
                is_probability=True,
                query="AlphaFold 3 预测蛋白质复合物的 RMSD 误差是多少？",
            ),
            [],
        )

        # 低分但实体命中区（0.015~0.05）：跨语种/概述问法命中论文标题或核心专名时保留证据
        soft_grounded = [
            (_mk_fused("ddpm1", 10.0), 0.04),
            (_mk_fused("ddpm2", 9.0), 0.02),
        ]
        soft_grounded[0][0].result.content = "Denoising Diffusion Probabilistic Models (DDPM) training objective"
        self.assertEqual(
            [
                item.result.id
                for item in _prune_rerank_noise(
                    soft_grounded,
                    is_probability=True,
                    query="Denoising Diffusion Probabilistic Models 的核心方法是什么？",
                )
            ],
            ["ddpm1", "ddpm2"],
        )
        # 同一分数段但实体未命中，或低于 0.015 极低分，仍干净拒答
        self.assertEqual(
            _prune_rerank_noise(
                soft_grounded,
                is_probability=True,
                query="AlphaFold 3 的核心方法是什么？",
            ),
            [],
        )
        ultra_low = [(_mk_fused("u1", 10.0), 0.005)]
        ultra_low[0][0].result.content = "DDPM"
        self.assertEqual(
            _prune_rerank_noise(ultra_low, is_probability=True, query="DDPM"),
            [],
        )

        # 灰区候选正文仅为公式/片段，但 file_path/doc_title 命中查询中的论文名时应保留
        meta_grounded = [(_mk_fused("meta1", 10.0), 0.11)]
        meta_grounded[0][0].result.content = "L_simple(theta) = E_{t,x0,eps}[||eps - eps_theta||^2]"
        meta_grounded[0][0].result.metadata = {
            "file_path": "/corpus/Denoising Diffusion Probabilistic Models.pdf"
        }
        self.assertEqual(
            [
                item.result.id
                for item in _prune_rerank_noise(
                    meta_grounded,
                    is_probability=True,
                    query="Denoising Diffusion Probabilistic Models 的训练目标是什么？",
                )
            ],
            ["meta1"],
        )

    def test_method_mechanism_pipeline_falls_back_to_fact_qa_when_method_sections_empty(self):
        service = RagRetrievalService(MagicMock())
        service._run_filtered_pipeline = MagicMock(side_effect=[[], []])
        service.run_fact_qa_pipeline = MagicMock(return_value=[{"text": "fallback"}])

        result = service.run_method_mechanism_pipeline(["DDPM method"], None)

        self.assertEqual(result, [{"text": "fallback"}])
        self.assertEqual(service._run_filtered_pipeline.call_count, 2)
        service.run_fact_qa_pipeline.assert_called_once_with(["DDPM method"], None)

    def test_parallel_query_map_preserves_order(self):
        queries = ["q1", "q2", "q3"]
        results = RagRetrievalService._map_queries_parallel(
            queries,
            lambda q: [_mk_fused(q, 1.0)] if q != "q2" else [],
        )
        self.assertEqual([[item.result.id for item in group] for group in results], [["q1"], ["q3"]])


class SmartOnDemandOcrTests(unittest.TestCase):
    def test_non_pdf_does_not_need_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "note.txt"
            txt.write_text("hello", encoding="utf-8")
            self.assertFalse(pdf_needs_ocr(txt))

    def test_native_text_vs_scanned_pdf_detection(self):
        class _FakeTextPage:
            def __init__(self, text: str):
                self._text = text

            def get_text_range(self):
                return self._text

            def close(self):
                pass

        class _FakePage:
            def __init__(self, text: str):
                self._text = text

            def get_textpage(self):
                return _FakeTextPage(self._text)

            def close(self):
                pass

        class _FakeDoc:
            def __init__(self, texts: list[str]):
                self._pages = [_FakePage(t) for t in texts]

            def __len__(self):
                return len(self._pages)

            def __getitem__(self, idx):
                return self._pages[idx]

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4")

            native_pdf = _FakeDoc(["Attention is all you need " * 20] * 3)
            with patch("pypdfium2.PdfDocument", return_value=native_pdf):
                self.assertFalse(pdf_needs_ocr(pdf))

            scanned_pdf = _FakeDoc(["", "   ", ""])
            with patch("pypdfium2.PdfDocument", return_value=scanned_pdf):
                self.assertTrue(pdf_needs_ocr(pdf))


class SqliteFts5AndKbStoreTests(unittest.TestCase):
    def test_fts5_incremental_upsert_search_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fts_element.sqlite3"
            index = SqliteFtsIndex(db_path)
            try:
                index.upsert_documents(
                    ["e1", "e2", "e3"],
                    [
                        "DDPM simplified training objective predicts Gaussian noise epsilon.",
                        "Transformer scaled dot-product attention divides by sqrt(d_k).",
                        "深度残差网络通过跳跃连接解决网络退化问题。",
                    ],
                    [
                        {"doc_hash": "hash_ddpm", "section_title": "3.4"},
                        {"doc_hash": "hash_attn", "section_title": "3.2.1"},
                        {"doc_hash": "hash_resnet", "section_title": "Introduction"},
                    ],
                )
                self.assertEqual(index.count(), 3)

                en_hits = index.search("simplified training objective epsilon", topn=3)
                self.assertTrue(en_hits)
                self.assertEqual(en_hits[0][0], "e1")

                zh_hits = index.search("跳跃连接 退化问题", topn=3)
                self.assertTrue(zh_hits)
                self.assertEqual(zh_hits[0][0], "e3")

                scoped = index.search("attention noise", topn=5, allowed_doc_hashes={"hash_attn"})
                self.assertEqual([row[0] for row in scoped], ["e2"])

                # 增量同步：无变更时 0 写入
                stats = index.sync_from_collection(
                    ["e1", "e2", "e3"],
                    [
                        "DDPM simplified training objective predicts Gaussian noise epsilon.",
                        "Transformer scaled dot-product attention divides by sqrt(d_k).",
                        "深度残差网络通过跳跃连接解决网络退化问题。",
                    ],
                    [
                        {"doc_hash": "hash_ddpm", "section_title": "3.4"},
                        {"doc_hash": "hash_attn", "section_title": "3.2.1"},
                        {"doc_hash": "hash_resnet", "section_title": "Introduction"},
                    ],
                )
                self.assertEqual(stats["added_or_updated"], 0)
                self.assertEqual(stats["deleted"], 0)

                # 按 doc_hash 增量删除
                deleted = index.delete_by_doc_hash("hash_ddpm")
                self.assertEqual(deleted, 1)
                self.assertEqual(index.count(), 2)
                self.assertEqual(index.search("epsilon", topn=3), [])
            finally:
                index.close()

    def test_kb_sqlite_store_migrates_legacy_library_json_and_persists_acid(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy_json = Path(tmp) / "library.json"
            db_path = Path(tmp) / "library.db"
            legacy_json.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "updated_at": 123456,
                        "documents": {
                            "doc_a": {
                                "doc_hash": "doc_a",
                                "title": "Attention Is All You Need",
                                "year": 2017,
                                "tags": ["Transformer"],
                                "favorite": True,
                            }
                        },
                        "hash_cache": {"attention.pdf|100|1": "doc_a"},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            store = KbMetadataStore(db_path, legacy_json_path=legacy_json)
            loaded = store.load_all()
            self.assertEqual(loaded["documents"]["doc_a"]["year"], 2017)
            self.assertEqual(loaded["hash_cache"]["attention.pdf|100|1"], "doc_a")

            loaded["documents"]["doc_b"] = {"doc_hash": "doc_b", "title": "DDPM", "year": 2020}
            store.save_snapshot(loaded["documents"], loaded["hash_cache"])

            reloaded = KbMetadataStore(db_path, legacy_json_path=legacy_json).load_all()
            self.assertIn("doc_b", reloaded["documents"])
            self.assertEqual(reloaded["documents"]["doc_b"]["year"], 2020)

    def test_pure_python_qa_orchestrator_runs_without_langgraph(self):
        fake_rag = SimpleNamespace(
            retrieval_strategy={},
            query_expander=SimpleNamespace(classify_intent=lambda _q: "fact_qa"),
            hierarchical_retriever=SimpleNamespace(),
        )
        service = RagRetrievalService(fake_rag)
        service.build_expanded_queries = MagicMock(return_value=["expanded-query"])
        service.run_fact_qa_pipeline = MagicMock(return_value=[])

        orch = QaOrchestrator(service)
        self.assertTrue(orch.available)
        out = orch.run(query="AlphaFold 3 RMSD", intent="fact_qa")
        self.assertIsNotNone(out)
        self.assertTrue(out["abstained"])
        self.assertEqual(out["abstain_reason"], "no_evidence")
        self.assertEqual(out["retries"], 1)


if __name__ == "__main__":
    unittest.main()
