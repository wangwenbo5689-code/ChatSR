"""工具循环精读 Agent 的协议、引文校验与预算行为测试。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.reading_agent import DocumentReader, split_sentences
from app.services.reading_agent_agentic import AgenticReadingAgent, _ReadingSession
from app.services.reading_agent_gates import _section_label, requested_targets
from tests._agent_fixtures import DOC_A, DOC_D, FakeRetriever, build_numbered_document


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if not self.responses:
            return _Response("{}")
        return _Response(self.responses.pop(0))


class _Response:
    def __init__(self, content):
        self.content = content


def _json(payload):
    return json.dumps(payload, ensure_ascii=False)


SUMMARY_PAYLOAD = _json(
    {
        "contributions": "提出线性时间的图编码器 [E1]。",
        "method": "用选择性状态空间编码器加图感知门控 [E2]。",
        "experiments": "Cora 上 84.6 准确率，优于 GCN [E3]。",
        "limitations": "",
    }
)


class AgenticReadingTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()

    def test_model_decides_tools_and_quotes_are_verified(self):
        llm = ScriptedLLM(
            [
                _json({"tool": "list_sections", "args": {}, "why": "先看有哪些章节"}),
                _json(
                    {
                        "tool": "read_section",
                        "args": {"section_id": "s_method"},
                        "why": "方法模块需要读 3 Method",
                    }
                ),
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "method",
                                    "claim": "用选择性状态空间编码器与图感知门控",
                                    "quotes": [
                                        {
                                            "section_id": "s_method",
                                            "text": "We use a selective state-space encoder "
                                            "with a graph-aware gating module.",
                                        }
                                    ],
                                },
                                {
                                    "category": "experiments",
                                    "claim": "Cora 上 84.6，优于 GCN",
                                    "quotes": [
                                        {
                                            "section_id": "s_exp",
                                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                                            "which outperforms GCN.",
                                        }
                                    ],
                                },
                            ],
                            "missing": ["contributions", "limitations"],
                            "review": "贡献与局限未单独取证",
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=3).run(DOC_A)

        self.assertEqual(result["engine"], "agent")
        self.assertEqual(len(result["notes"]["method"]), 1)
        self.assertEqual(result["notes"]["method"][0]["evidence_id"], "E1")
        self.assertEqual(
            result["notes"]["method"][0]["claim"], "用选择性状态空间编码器与图感知门控"
        )
        self.assertEqual(result["evidence_count"], 2)
        self.assertEqual(result["summary_status"], "ok")
        tools = [step for step in result["trace"] if step["action"] == "tool"]
        self.assertEqual([step["tool"] for step in tools], ["list_sections", "read_section"])
        verify = next(step for step in result["trace"] if step["action"] == "verify_quotes")
        self.assertEqual(verify["verified"], 2)
        self.assertEqual(verify["unverified"], 0)
        self.assertGreater(result["budget"]["sections_read"], 0)

    def test_fabricated_quote_raises_so_route_can_fall_back(self):
        llm = ScriptedLLM(
            [
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "method",
                                    "claim": "用了 Transformer 与 MoE",
                                    "quotes": [
                                        {
                                            "section_id": "s_method",
                                            "text": "We use a transformer with mixture-of-experts routing.",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        with self.assertRaises(ValueError):
            AgenticReadingAgent(self.retriever, llm, max_steps=3).run(DOC_A)

    def test_quote_from_other_section_is_relocated_and_marked(self):
        llm = ScriptedLLM(
            [
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "experiments",
                                    "claim": "Cora 84.6",
                                    "quotes": [
                                        {
                                            "section_id": "s_method",
                                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                                            "which outperforms GCN.",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=1).run(DOC_A)

        note = result["notes"]["experiments"][0]
        self.assertEqual(note["section_id"], "s_exp")
        verify = next(step for step in result["trace"] if step["action"] == "verify_quotes")
        self.assertEqual(verify["corrected"], 1)

    def test_repeated_tool_call_gets_cached_hint(self):
        llm = ScriptedLLM(
            [
                _json({"tool": "read_section", "args": {"section_id": "s_intro"}}),
                _json({"tool": "read_section", "args": {"section_id": "s_intro"}}),
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "contributions",
                                    "claim": "线性图编码器",
                                    "quotes": [
                                        {
                                            "section_id": "s_intro",
                                            "text": "Our contribution is a linear-time graph encoder.",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=3).run(DOC_A)

        tools = [step for step in result["trace"] if step["action"] == "tool"]
        self.assertTrue(tools[1]["repeated"])
        self.assertEqual(result["notes"]["contributions"][0]["section_id"], "s_intro")

    def test_table_quote_is_verified_from_element_text(self):
        llm = ScriptedLLM(
            [
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "experiments",
                                    "claim": "Cora 准确率 84.6",
                                    "quotes": [
                                        {
                                            "section_id": "s_exp",
                                            "text": "Dataset | Accuracy Cora | 84.6",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=1).run(DOC_A)

        note = result["notes"]["experiments"][0]
        self.assertEqual(note["element_type"], "table")
        self.assertEqual(note["page_start"], 5)
        self.assertEqual(result["evidence_count"], 1)

    def test_invalid_json_counts_as_invalid_step(self):
        llm = ScriptedLLM(
            [
                "我先看看章节。",
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "method",
                                    "claim": "状态空间编码器",
                                    "quotes": [
                                        {
                                            "section_id": "s_method",
                                            "text": "We use a selective state-space encoder "
                                            "with a graph-aware gating module.",
                                        }
                                    ],
                                }
                            ]
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=2).run(DOC_A)

        invalid = [step for step in result["trace"] if step["action"] == "invalid_output"]
        self.assertEqual(len(invalid), 1)
        self.assertEqual(result["evidence_count"], 1)

    def test_state_card_contains_section_digest_and_ref_gap(self):
        reader = DocumentReader(self.retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        session.question = "重点看方法"
        session.read_section("s_method")
        session.ref_index["eq"]["12"] = {"s_exp"}
        session.refs_seen["eq"].add("12")
        card = session.state_card(
            question=session.question,
            steps_left=4,
            doc_meta={
                "title": reader.title,
                "year": reader.year,
                "section_count": 5,
                "chunk_count": 10,
                "table_count": 1,
                "image_count": 1,
            },
        )
        self.assertIn("已读章节速览", card)
        self.assertIn("selective state-space encoder", card)
        self.assertIn("Eq.12", card)
        self.assertIn("未读", card)

    def test_final_claim_with_unread_equation_is_rejected(self):
        reader = DocumentReader(self.retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        session.ref_index["eq"]["12"] = {"s_method"}
        session.ledger["s_exp"] = 200
        payload = {
            "notes": [
                {
                    "category": "experiments",
                    "claim": "Cora 84.6，对应 Eq. (12) 的训练目标",
                    "quotes": [
                        {
                            "section_id": "s_exp",
                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                            "which outperforms GCN.",
                        }
                    ],
                }
            ]
        }
        kind, feedback = AgenticReadingAgent._final_feedback(payload, reader, session)
        self.assertEqual(kind, "ref")
        self.assertIn("Eq. (12)", feedback)
        self.assertIn("尚未读", feedback)

    def test_unlocatable_quote_for_requested_section_reports_quote_not_missing(self):
        """引文提交了但定位失败时，理由必须是“引文对不上”，不能说成“没引用”。"""
        reader = DocumentReader(FakeRetriever(build_numbered_document()), DOC_D)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        session.ledger["s_32"] = 200
        session.question = "重点讲 3.2 的 shortcut"
        payload = {
            "notes": [
                {
                    "category": "method",
                    "claim": "shortcut 做恒等映射",
                    "quotes": [{"section_id": "s_32", "text": "gating is adaptive for nodes"}],
                },
                {
                    "category": "experiments",
                    "claim": "整体是深度残差网络",
                    "quotes": [
                        {
                            "section_id": "s_33",
                            "text": "We use a deep residual network architecture.",
                        }
                    ],
                },
            ]
        }
        kind, feedback = AgenticReadingAgent._final_feedback(payload, reader, session)
        self.assertEqual(kind, "quote")
        self.assertIn("定位不到", feedback)
        self.assertIn("gating is adaptive", feedback)
        self.assertIn("不需要重读", feedback)

    def test_soft_gate_is_coverage_when_quotes_are_few(self):
        reader = DocumentReader(self.retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        payload = {
            "notes": [
                {
                    "category": "experiments",
                    "claim": "Cora 84.6",
                    "quotes": [
                        {
                            "section_id": "s_exp",
                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                            "which outperforms GCN.",
                        }
                    ],
                }
            ]
        }
        kind, _ = AgenticReadingAgent._final_feedback(payload, reader, session)
        self.assertEqual(kind, "coverage")

    def test_gate_kinds_classify_hard_and_soft(self):
        reader = DocumentReader(self.retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        kind, feedback = AgenticReadingAgent._final_feedback({"notes": "x"}, reader, session)
        self.assertEqual(kind, "protocol")
        self.assertIn("notes 必须是数组", feedback)

    def test_short_document_uses_full_text_mode(self):
        llm = ScriptedLLM(
            [
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "method",
                                    "claim": "选择性状态空间编码器与图感知门控",
                                    "quotes": [
                                        {
                                            "section_id": "s_method",
                                            "text": "We use a selective state-space encoder "
                                            "with a graph-aware gating module.",
                                        }
                                    ],
                                },
                                {
                                    "category": "experiments",
                                    "claim": "Cora 84.6，优于 GCN",
                                    "quotes": [
                                        {
                                            "section_id": "s_exp",
                                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                                            "which outperforms GCN.",
                                        }
                                    ],
                                },
                            ],
                            "missing": ["contributions", "limitations"],
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=3).run(DOC_A, mode="auto")
        self.assertEqual(result["mode"], "full")
        self.assertEqual(result["trace"][0]["action"], "full_text")
        self.assertEqual(result["evidence_count"], 2)


class RecordingLLM(ScriptedLLM):
    def __init__(self, responses):
        super().__init__(responses)
        self.cards = []

    def invoke(self, messages):
        self.cards.append(messages[-1].content)
        return super().invoke(messages)


FINAL_TWO_QUOTES = _json(
    {
        "final": {
            "notes": [
                {
                    "category": "method",
                    "claim": "选择性状态空间编码器与图感知门控",
                    "quotes": [
                        {
                            "section_id": "s_method",
                            "text": "We use a selective state-space encoder "
                            "with a graph-aware gating module.",
                        }
                    ],
                },
                {
                    "category": "experiments",
                    "claim": "Cora 84.6，优于 GCN",
                    "quotes": [
                        {
                            "section_id": "s_exp",
                            "text": "GraphMamba achieves 84.6 accuracy on Cora, "
                            "which outperforms GCN.",
                        }
                    ],
                },
            ],
            "missing": ["contributions", "limitations"],
        }
    }
)


class MultiToolTurnTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()

    def test_one_turn_executes_every_call_and_counts_as_one_step(self):
        llm = ScriptedLLM(
            [
                _json(
                    {
                        "tools": [
                            {"tool": "list_sections", "args": {}, "why": "看结构"},
                            {
                                "tool": "read_section",
                                "args": {"section_id": "s_method"},
                                "why": "读方法",
                            },
                            {
                                "tool": "read_section",
                                "args": {"section_id": "s_exp"},
                                "why": "读实验",
                            },
                        ],
                        "why": "结构与两个核心章节一起读",
                    }
                ),
                FINAL_TWO_QUOTES,
                SUMMARY_PAYLOAD,
            ]
        )
        progress = []
        result = AgenticReadingAgent(
            self.retriever, llm, max_steps=2, on_progress=progress.append
        ).run(DOC_A, mode="tool")

        tools = [step for step in result["trace"] if step["action"] == "tool"]
        self.assertEqual(
            [step["tool"] for step in tools], ["list_sections", "read_section", "read_section"]
        )
        self.assertEqual({step["step"] for step in tools}, {1})
        self.assertEqual(result["budget"]["steps"], 2)
        self.assertEqual(result["evidence_count"], 2)
        self.assertTrue(any(text.startswith("正在精读") for text in progress))

    def test_parse_calls_keeps_legacy_shape_and_caps_batch(self):
        legacy = AgenticReadingAgent._parse_calls({"tool": "search", "args": {"keyword": "loss"}})
        self.assertEqual([call["tool"] for call in legacy], ["search"])
        self.assertEqual(legacy[0]["args"], {"keyword": "loss"})

        batch = {"tools": [{"tool": "search", "args": {}} for _ in range(10)]}
        self.assertEqual(len(AgenticReadingAgent._parse_calls(batch)), 4)
        unknown = AgenticReadingAgent._parse_calls({"nonsense": True})
        self.assertEqual(unknown, [{"tool": "", "args": {}, "why": ""}])


class SkeletonPrefillTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()

    def test_skeleton_sections_are_read_before_the_first_model_turn(self):
        llm = RecordingLLM([FINAL_TWO_QUOTES, SUMMARY_PAYLOAD])
        result = AgenticReadingAgent(self.retriever, llm, max_steps=1).run(DOC_A, mode="tool")

        prefill = next(step for step in result["trace"] if step["action"] == "prefill")
        self.assertEqual(prefill["sections"], ["s_abstract", "s_intro"])
        first_card = llm.cards[0]
        self.assertIn("0 Abstract", first_card)
        self.assertIn("1 Introduction", first_card)
        self.assertIn("We propose GraphMamba", first_card)
        self.assertEqual(result["budget"]["steps"], 1)

    def test_full_text_mode_skips_prefill(self):
        llm = ScriptedLLM([FINAL_TWO_QUOTES, SUMMARY_PAYLOAD])
        result = AgenticReadingAgent(self.retriever, llm, max_steps=1).run(DOC_A, mode="auto")
        self.assertEqual(result["mode"], "full")
        self.assertNotIn("prefill", [step["action"] for step in result["trace"]])


class AppendixTargetTests(unittest.TestCase):
    """附录标题常只有 “A.1 …” 而不含 appendix 一词，要按结构识别。"""

    @staticmethod
    def _reader(titles):
        sections = [
            {
                "section_id": f"s_{index}",
                "section_title": title,
                "section_number": str(index + 1),
                "is_noise_section": False,
            }
            for index, title in enumerate(titles)
        ]
        return SimpleNamespace(sections=sections)

    def test_letter_labels_after_last_numbered_section_are_appendix(self):
        reader = self._reader(
            [
                "Paper",
                "1 Introduction",
                "6 Conclusion",
                "A.1 Illustration",
                "A.2 Procedure",
                "B Details",
            ]
        )
        targets = requested_targets("讲清 3.1 和附录 A 的推导", reader)
        appendix = next(group for group in targets if group["kind"] == "appendix")
        self.assertEqual([s["section_id"] for s in appendix["sections"]], ["s_3", "s_4", "s_5"])

    def test_letter_title_without_numbered_sections_is_not_appendix(self):
        reader = self._reader(["Paper", "I. INTRODUCTION", "II. OVERVIEW", "V. AUGMENTATION"])
        self.assertEqual(requested_targets("讲清附录", reader), [])

    def test_label_keeps_letter_sub_numbers_and_strips_roman_dot(self):
        label = lambda title: _section_label({"section_title": title, "section_number": "9"})  # noqa: E731
        self.assertEqual(label("A.2 Pre-training Procedure"), "A.2")
        self.assertEqual(label("III. RETRIEVAL"), "III")
        self.assertEqual(label("3.1. Residual Learning"), "3.1")
        self.assertEqual(label("Attention Is All You Need"), "9")


class ShortIdTests(unittest.TestCase):
    """模型只用短编号 s1…/t1… 和摘录引用号 s3#1；落盘仍是完整 id。"""

    def setUp(self):
        self.retriever = FakeRetriever()

    def test_alias_ids_and_quote_refs_resolve_to_full_ids(self):
        llm = ScriptedLLM(
            [
                _json({"tools": [{"tool": "read_section", "args": {"section_id": "s3"}}]}),
                _json(
                    {
                        "final": {
                            "notes": [
                                {
                                    "category": "method",
                                    "claim": "选择性状态空间编码器",
                                    "quotes": ["s3#1"],
                                },
                                {
                                    "category": "method",
                                    "claim": "训练目标",
                                    "quotes": [{"q": "s3#2"}],
                                },
                                {
                                    "category": "experiments",
                                    "claim": "Cora 84.6",
                                    "quotes": [
                                        {
                                            "section_id": "s4",
                                            "text": "GraphMamba achieves 84.6 accuracy on Cora, which outperforms GCN.",
                                        }
                                    ],
                                },
                            ],
                            "missing": [],
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        result = AgenticReadingAgent(self.retriever, llm, max_steps=2).run(DOC_A, mode="tool")
        reader = DocumentReader(self.retriever, DOC_A)
        section_text = {s["section_id"]: s["text"] for s in reader.sections}
        method = [
            note
            for values in result["notes"].values()
            for note in values
            if note["section_id"] == "s_method"
        ]
        self.assertEqual(len(method), 2)
        for note in method:
            self.assertIn(note["text"], section_text["s_method"])
        self.assertEqual(result["notes"]["experiments"][0]["section_id"], "s_exp")
        self.assertEqual(result["evidence_count"], 3)

    def test_card_and_tools_show_short_ids(self):
        reader = DocumentReader(self.retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        listing = session.list_sections()
        self.assertIn("- s3 | 3 3 Method", listing)
        self.assertNotIn("s_method", listing)
        result = session.read_section("s3")
        self.assertTrue(result.startswith("[s3 3"))
        self.assertIn("s_method", session.ledger)
        self.assertIn(
            "[s3#1]",
            session.state_card(
                question="",
                steps_left=3,
                doc_meta={
                    "title": "T",
                    "section_count": 4,
                    "chunk_count": 4,
                    "table_count": 0,
                    "image_count": 0,
                },
            ),
        )
        self.assertIsNone(session.resolve_quote_ref("s99#1"))


class ReadingMemoryTests(unittest.TestCase):
    """同一文献换问题再问：带入此前抽到的摘录，点名小节仍要求读正文。"""

    def setUp(self):
        import app.services.reading_agent_agentic as module
        from app.services.reading_cache import ReadingMemoryCache

        self.module = module
        self._original = module.reading_memory_cache
        module.reading_memory_cache = ReadingMemoryCache()
        self.cache = module.reading_memory_cache
        self.retriever = FakeRetriever()

    def tearDown(self):
        self.module.reading_memory_cache = self._original

    DOC_META = {
        "title": "GraphMamba",
        "year": "2024",
        "section_count": 5,
        "chunk_count": 10,
        "table_count": 1,
        "image_count": 0,
    }

    def test_seed_brings_quotes_but_not_pointed_sections(self):
        reader = DocumentReader(self.retriever, DOC_A)
        first = _ReadingSession(reader, char_budget=30000, max_steps=5)
        first.read_section("s3")
        first.read_section("s4")
        self.cache.put(DOC_A, first)

        follow = _ReadingSession(reader, char_budget=30000, max_steps=5)
        seeded = follow.seed_memory(self.cache.get(DOC_A))
        self.assertEqual(seeded, ["s3", "s4"])
        self.assertTrue(follow.is_read("s_method"))
        self.assertNotIn("s_method", follow.ledger)
        self.assertIsNotNone(follow.resolve_quote_ref("s3#1"))
        self.assertIn(
            "[s3#1]", follow.state_card(question="", steps_left=3, doc_meta=self.DOC_META)
        )

        numbered = FakeRetriever(build_numbered_document())
        reader_d = DocumentReader(numbered, DOC_D)
        first_d = _ReadingSession(reader_d, char_budget=30000, max_steps=5)
        for section in reader_d.sections:
            first_d.read_section(section["section_id"])
        self.cache.put(DOC_D, first_d)
        pointed = _ReadingSession(reader_d, char_budget=30000, max_steps=5)
        pointed.question = "重点讲 3.2 的 shortcut"
        seeded = pointed.seed_memory(self.cache.get(DOC_D))
        # 点名式追问只带摘要/引言/结论；这篇没有这三节，于是什么都不带。
        self.assertEqual(seeded, [])
        self.assertFalse(pointed.is_read("s_32"))
        self.assertIsNone(pointed.resolve_quote_ref("s2#1"))

    def test_follow_up_cites_inherited_quotes_without_rereading(self):
        reader = DocumentReader(self.retriever, DOC_A)
        by_title = {
            key: next(s for s in reader.sections if key in s["section_title"].lower())
            for key in ("introduction", "method", "experiment", "limitation")
        }
        notes = []
        for category, key in (
            ("contributions", "introduction"),
            ("method", "method"),
            ("experiments", "experiment"),
            ("limitations", "limitation"),
        ):
            section = by_title[key]
            sentence = next(unit for unit in split_sentences(section["text"]) if len(unit) >= 12)
            quotes = [{"section_id": section["section_id"], "text": sentence}]
            if category == "contributions":
                method_sentence = next(
                    unit for unit in split_sentences(by_title["method"]["text"]) if len(unit) >= 12
                )
                quotes.append(
                    {"section_id": by_title["method"]["section_id"], "text": method_sentence}
                )
            notes.append({"category": category, "claim": f"{category} 要点", "quotes": quotes})
        first_llm = ScriptedLLM(
            [
                _json(
                    {
                        "tools": [
                            {"tool": "read_section", "args": {"section_id": f"s{index}"}}
                            for index in (2, 3, 4, 5)
                        ]
                    }
                ),
                _json({"final": {"notes": notes, "missing": []}}),
                SUMMARY_PAYLOAD,
            ]
        )
        first = AgenticReadingAgent(self.retriever, first_llm, max_steps=3).run(DOC_A, mode="tool")
        self.assertGreaterEqual(first["evidence_count"], 4)

        follow_llm = ScriptedLLM(
            [
                _json(
                    {
                        "final": {
                            "notes": [
                                {"category": "method", "claim": "门控", "quotes": ["s3#1"]},
                                {"category": "method", "claim": "目标", "quotes": ["s3#2"]},
                                {
                                    "category": "experiments",
                                    "claim": "数据集",
                                    "quotes": ["s4#1"],
                                },
                            ],
                            "missing": ["contributions", "limitations"],
                        }
                    }
                ),
                SUMMARY_PAYLOAD,
            ]
        )
        second = AgenticReadingAgent(self.retriever, follow_llm, max_steps=3).run(
            DOC_A, mode="tool"
        )
        self.assertIn("memory_seed", [item["action"] for item in second["trace"]])
        self.assertEqual(second["budget"]["steps"], 1)
        self.assertEqual(second["sections_read"], [])
        method_id = by_title["method"]["section_id"]
        self.assertEqual(second["notes"]["method"][0]["section_id"], method_id)
        self.assertEqual(
            second["notes"]["method"][0]["text"],
            self.cache.get(DOC_A)["evidence_bank"][method_id][0],
        )

    def test_disabled_memory_reads_from_scratch(self):
        first = _ReadingSession(
            DocumentReader(self.retriever, DOC_A), char_budget=30000, max_steps=5
        )
        first.read_section("s3")
        self.cache.put(DOC_A, first)
        llm = ScriptedLLM([FINAL_TWO_QUOTES, SUMMARY_PAYLOAD])
        result = AgenticReadingAgent(self.retriever, llm, max_steps=1, reuse_memory=False).run(
            DOC_A, mode="tool"
        )
        self.assertNotIn("memory_seed", [item["action"] for item in result["trace"]])


class MisattributedQuoteTests(unittest.TestCase):
    """引文真实存在但不来自声称的章节：不能算作用户点名的小节已取证。"""

    def test_quote_from_other_section_does_not_count_for_requested_target(self):
        reader = DocumentReader(FakeRetriever(build_numbered_document()), DOC_D)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        session.ledger["s_31"] = 200
        session.question = "重点讲 3.1 的 residual"
        payload = {
            "notes": [
                {
                    "category": "method",
                    "claim": "残差块",
                    "quotes": [
                        {
                            "section_id": "s_31",
                            "text": "Shortcut connections perform identity mapping.",
                        }
                    ],
                },
                {
                    "category": "experiments",
                    "claim": "ImageNet",
                    "quotes": [
                        {"section_id": "s_41", "text": "We evaluate top-1 accuracy on ImageNet."},
                        {"section_id": "s_42", "text": "We report error rates on CIFAR-10."},
                    ],
                },
            ],
            "missing": ["contributions", "limitations"],
        }
        kind, feedback = AgenticReadingAgent._final_feedback(payload, reader, session)
        self.assertEqual(kind, "requested")
        self.assertIn("3.1", feedback)


class EmptyModuleGateTests(unittest.TestCase):
    """没有 limitation 标题章节时，空模块也必须补证据或在 missing 里声明。"""

    def _check(self, missing, method_claim="门控"):
        retriever = FakeRetriever()
        reader = DocumentReader(retriever, DOC_A)
        session = _ReadingSession(reader, char_budget=30000, max_steps=5)
        for section in reader.sections:
            session.ledger[section["section_id"]] = len(section["text"])
        sentence = "We use a selective state-space encoder with a graph-aware gating module."
        payload = {
            "notes": [
                {
                    "category": "contributions",
                    "claim": "编码器",
                    "quotes": [{"section_id": "s_method", "text": sentence}],
                },
                {
                    "category": "method",
                    "claim": method_claim,
                    "quotes": [{"section_id": "s_method", "text": sentence}],
                },
                {
                    "category": "experiments",
                    "claim": "Cora 84.6",
                    "quotes": [
                        {
                            "section_id": "s_exp",
                            "text": "GraphMamba achieves 84.6 accuracy on Cora, which outperforms GCN.",
                        }
                    ],
                },
            ],
            "missing": missing,
        }
        return AgenticReadingAgent._final_feedback(payload, reader, session)

    def test_undeclared_empty_module_is_rejected(self):
        kind, feedback = self._check([])
        self.assertEqual(kind, "coverage")
        self.assertIn("局限", feedback)
        self.assertIn("missing", feedback)

    def test_declared_empty_module_passes(self):
        kind, feedback = self._check(["limitations"])
        self.assertEqual((kind, feedback), ("", ""))

    def test_limitation_claim_filed_under_other_module_is_rejected(self):
        kind, feedback = self._check(["limitations"], method_claim="更强的解码器作者留作未来工作")
        self.assertEqual(kind, "coverage")
        self.assertIn("limitations", feedback)
        self.assertIn("留作未来工作", feedback)


class RetryTests(unittest.TestCase):
    def test_single_llm_failure_retries_same_step(self):
        class FlakyLLM(ScriptedLLM):
            def __init__(self, responses):
                super().__init__(responses)
                self.failed = False

            def invoke(self, messages):
                if not self.failed:
                    self.failed = True
                    raise RuntimeError("Connection reset")
                return super().invoke(messages)

        llm = FlakyLLM([FINAL_TWO_QUOTES, SUMMARY_PAYLOAD])
        with patch("app.services.reading_agent_agentic.time.sleep"):
            result = AgenticReadingAgent(FakeRetriever(), llm, max_steps=1).run(DOC_A, mode="tool")
        self.assertEqual(result["evidence_count"], 2)
        self.assertEqual(result["budget"]["steps"], 1)

    def test_fatal_402_error_raises_clear_llm_fatal_message(self):
        class BalanceErrorLLM:
            def invoke(self, messages):
                raise RuntimeError(
                    "Error code: 402 - {'error': {'message': 'Insufficient Balance', 'code': 'insufficient_balance_error'}}"
                )

        with self.assertRaises(ValueError) as ctx:
            AgenticReadingAgent(FakeRetriever(), BalanceErrorLLM(), max_steps=3).run(
                DOC_A, mode="tool"
            )
        msg = str(ctx.exception)
        self.assertTrue(msg.startswith("LLM_FATAL:"))
        self.assertIn("402", msg)
        self.assertIn("余额不足", msg)


if __name__ == "__main__":
    unittest.main()
