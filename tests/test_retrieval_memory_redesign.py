import json
import unittest

from app.core.cross_ref_hydrator import extract_cross_references, hydrate_cross_references
from app.core.followup_suggestions import build_followup_suggestions
from app.core.hierarchical_context_builder import ContextBuilder
from app.core.hierarchical_ranking import _prune_rerank_noise, _query_element_multiplier
from app.core.hierarchical_types import FusedResult, RetrievalResult
from app.core.rag_prompts import PROMPT_TEMPLATE_RAW
from app.core.session_memory import (
    build_scope_reference_hint,
    build_session_memory_block,
    empty_session_memory,
    update_session_memory,
)


class CrossRefHydratorTests(unittest.TestCase):
    def test_extracts_equations_tables_algorithms_and_ignores_years(self):
        text = (
            "Ho et al. (2020) show that the simplified objective (14) discards "
            "the weighting in (12). See Algorithm 1, Table 2, and Section 3.2; "
            "中文表述如 简化目标（14）丢弃了式（12）。"
        )
        refs = extract_cross_references(text)
        self.assertIn(("equation", "14"), refs)
        self.assertIn(("equation", "12"), refs)
        self.assertIn(("algorithm", "1"), refs)
        self.assertIn(("table", "2"), refs)
        self.assertIn(("section", "3.2"), refs)
        self.assertNotIn(("equation", "2020"), refs)

    def test_hydrates_missing_equations_across_different_sections(self):
        doc_hash = "d" * 32
        bbox_eq12 = json.dumps([{"page": 4, "l": 100.0, "t": 500.0, "r": 500.0, "b": 460.0}])
        bbox_eq14 = json.dumps([{"page": 5, "l": 100.0, "t": 620.0, "r": 500.0, "b": 580.0}])

        class _FakeRetriever:
            def list_element_records(self, wanted_hash):
                if wanted_hash != doc_hash:
                    return []
                return [
                    {
                        "id": "el_hit",
                        "document": (
                            "We found it beneficial to train on the simplified objective (14), "
                            "which discards the weighting in (12)."
                        ),
                        "metadata": {
                            "element_id": "el_hit",
                            "doc_hash": doc_hash,
                            "title": "DDPM",
                            "section_id": "sec_3_4",
                            "section_title": "3.4 Simplified training objective",
                            "page": 5,
                            "element_type": "text",
                        },
                    },
                    {
                        "id": "el_eq12",
                        "document": (
                            "L_{t-1} - C = E_{x_0, eps}[ (beta_t^2 / (2 sigma_t^2 alpha_t (1 - bar_alpha_t))) "
                            "||eps - eps_theta(x_t, t)||^2 ] (12)"
                        ),
                        "metadata": {
                            "element_id": "el_eq12",
                            "doc_hash": doc_hash,
                            "title": "DDPM",
                            "section_id": "sec_3_2",
                            "section_title": "3.2 Reverse process and L_{1:T-1}",
                            "page": 4,
                            "element_type": "equation",
                            "bboxes": bbox_eq12,
                        },
                    },
                    {
                        "id": "el_eq14",
                        "document": (
                            "L_simple(theta) = E_{t, x_0, eps}[ ||eps - eps_theta(sqrt(bar_alpha_t) x_0 "
                            "+ sqrt(1 - bar_alpha_t) eps, t)||^2 ] (14)"
                        ),
                        "metadata": {
                            "element_id": "el_eq14",
                            "doc_hash": doc_hash,
                            "title": "DDPM",
                            "section_id": "sec_3_4",
                            "section_title": "3.4 Simplified training objective",
                            "page": 5,
                            "element_type": "equation",
                            "bboxes": bbox_eq14,
                        },
                    },
                ]

        initial_refs = [
            {
                "text": (
                    "We found it beneficial to train on the simplified objective (14), "
                    "which discards the weighting in (12)."
                ),
                "metadata": {
                    "element_id": "el_hit",
                    "doc_hash": doc_hash,
                    "paper_title": "DDPM",
                    "section_title": "3.4 Simplified training objective",
                    "page": 5,
                },
            }
        ]
        extras = hydrate_cross_references(initial_refs, _FakeRetriever(), max_extra=3)
        self.assertEqual(len(extras), 2)
        joined = "\n".join(item["text"] for item in extras)
        self.assertIn("L_simple", joined)
        self.assertIn("beta_t^2", joined)
        self.assertEqual(extras[0]["metadata"]["bboxes"][0]["page"], 5)


class ContextDeduplicationTests(unittest.TestCase):
    def test_adjacent_elements_do_not_duplicate_extended_neighbors(self):
        neighbors = {
            "documents": [
                "Shared neighbor paragraph alpha describing variance schedule.",
                "Hit element one text.",
                "Hit element two text.",
            ],
            "metadatas": [
                {"position": 1, "text_content": "Shared neighbor paragraph alpha describing variance schedule."},
                {"position": 2, "text_content": "Hit element one text."},
                {"position": 3, "text_content": "Hit element two text."},
            ],
        }

        class _FakeCollection:
            def get(self, where=None, include=None):
                return neighbors

        builder = ContextBuilder(element_collection=_FakeCollection(), max_context_length=10000)
        r1 = FusedResult(
            result=RetrievalResult(
                id="e2",
                content="Hit element one text.",
                score=1.0,
                level="element",
                metadata={"section_id": "s1", "position": 2, "text_content": "Hit element one text."},
            ),
            fused_score=1.0,
            source_scores={},
        )
        r2 = FusedResult(
            result=RetrievalResult(
                id="e3",
                content="Hit element two text.",
                score=0.9,
                level="element",
                metadata={"section_id": "s1", "position": 3, "text_content": "Hit element two text."},
            ),
            fused_score=0.9,
            source_scores={},
        )
        built = builder.build([r1, r2], query="variance schedule")
        self.assertEqual(
            built["context"].count("Shared neighbor paragraph alpha describing variance schedule."),
            1,
        )


class PromptAndSessionMemoryTests(unittest.TestCase):
    def test_prompt_forbids_inline_citations_and_dangling_equation_numbers(self):
        self.assertIn("回答正文不要带任何引用编号", PROMPT_TEMPLATE_RAW)
        self.assertIn("严禁悬空指代", PROMPT_TEMPLATE_RAW)
        self.assertIn("简化目标(14)", PROMPT_TEMPLATE_RAW)

    def test_memory_tracks_active_paper_distills_summary_and_resolves_followup(self):
        mem = empty_session_memory()
        mem = update_session_memory(
            mem,
            question="DDPM 的简化损失函数是什么？",
            answer=(
                "## 一、核心结论\n\n"
                "DDPM 的简化训练目标 $L_{\\text{simple}}$ 直接预测加入的高斯噪声均方误差，"
                "丢弃了原始变分下界中随时间步变化的加权系数。[1]\n\n"
                "回答引用内容：\n[1] DDPM - 3.4（第 5 页）"
            ),
            sources=[
                {
                    "doc_hash": "d" * 32,
                    "doc_title": "Denoising Diffusion Probabilistic Models",
                    "section_title": "3.4",
                    "page": 5,
                }
            ],
        )

        self.assertEqual(len(mem["active_papers"]), 1)
        self.assertEqual(
            mem["active_papers"][0]["title"], "Denoising Diffusion Probabilistic Models"
        )
        # 提炼摘要应去掉 Markdown 标题与 [1] 编号，直接保留核心语义
        summary = mem["answered_points"][0]["summary"]
        self.assertNotIn("##", summary)
        self.assertNotIn("[1]", summary)
        self.assertIn("均方误差", summary)

        block = build_session_memory_block(mem)
        self.assertIn("均方误差", block)

        # 全库模式下追问“这篇论文/它”，应自然承接上一轮单篇聚焦文献
        hint = build_scope_reference_hint("那它的采样速度慢怎么解决？", [], memory=mem)
        self.assertIn("Denoising Diffusion Probabilistic Models", hint)

        # 切换到新论文时，主题和焦点文献应同步演进
        mem2 = update_session_memory(
            mem,
            question="Transformer 的缩放点积注意力为什么要除以根号 dk？",
            answer="除以 $\\sqrt{d_k}$ 是为了避免点积过大导致 softmax 梯度消失。",
            sources=[
                {
                    "doc_hash": "a" * 32,
                    "doc_title": "Attention Is All You Need",
                    "section_title": "3.2.1",
                    "page": 4,
                }
            ],
        )
        self.assertEqual(mem2["active_papers"][0]["title"], "Attention Is All You Need")
        self.assertIn("缩放点积注意力", mem2["topic"])


class RerankNoiseAndFollowupTests(unittest.TestCase):
    def test_prunes_very_low_relevance_tail_chunks_when_head_is_strong(self):
        def _mk(rid: str, score: float, el_type: str = "text", content: str = "body"):
            return FusedResult(
                result=RetrievalResult(
                    id=rid,
                    content=content,
                    score=score,
                    level="element",
                    metadata={"element_type": el_type},
                ),
                fused_score=score,
                source_scores={},
            )

        ranked = [
            (_mk("good1", 10.0), 0.92),
            (_mk("good2", 9.0), 0.75),
            (_mk("ok3", 8.0), 0.25),
            (_mk("noise4", 7.0), 0.002),
        ]
        pruned = _prune_rerank_noise(ranked, is_probability=True, min_keep=2)
        self.assertEqual([item.result.id for item in pruned], ["good1", "good2", "ok3"])

        eq_item = _mk("eq1", 1.0, el_type="equation", content="$$L_{simple}$$")
        self.assertGreater(_query_element_multiplier("DDPM 的简化损失公式是什么？", eq_item), 1.0)
        tbl_item = _mk("tbl1", 1.0, el_type="table", content="| Model | BLEU |")
        self.assertGreater(_query_element_multiplier("WMT 2014 表格里的 BLEU 分数是多少？", tbl_item), 1.0)

    def test_followup_suggestions_are_contextual_and_skip_abstain(self):
        sources = [
            {
                "doc_title": "Denoising Diffusion Probabilistic Models",
                "section_title": "3.4 Simplified training objective",
                "page": 5,
            }
        ]
        items = build_followup_suggestions(
            "DDPM 的简化损失函数公式是什么？",
            "DDPM 的简化目标直接预测高斯噪声均方误差。",
            sources,
            abstained=False,
        )
        self.assertGreaterEqual(len(items), 2)
        self.assertTrue(any("实验" in q or "局限" in q for q in items))
        self.assertEqual(
            build_followup_suggestions("问题", "拒答", sources, abstained=True),
            [],
        )


if __name__ == "__main__":
    unittest.main()
