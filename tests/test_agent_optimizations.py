"""精读 Agent 与对比 Agent 优化项回归测试。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.comparison_agent import ComparisonAgent
from app.services.reading_agent import DocumentReader
from app.services.reading_agent_agentic import AgenticReadingAgent
from app.services.reading_agent_session import _ReadingSession


class _DummyRetriever:
    def __init__(self, docs_by_hash):
        self._docs = docs_by_hash

    def list_paper_records(self):
        return [
            {
                "id": f"{doc_hash}_paper",
                "metadata": {
                    "doc_hash": doc_hash,
                    "title": info["title"],
                    "source": f"{info['title']}.pdf",
                    "year": info.get("year"),
                },
            }
            for doc_hash, info in self._docs.items()
        ]

    def list_section_records(self, doc_hash):
        return self._docs[doc_hash]["sections"]

    def list_element_records(self, doc_hash):
        return self._docs[doc_hash]["elements"]


class _ScriptedLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if not self._responses:
            raise RuntimeError("No more scripted responses")
        return SimpleNamespace(content=self._responses.pop(0), tool_calls=[])


class AgentOptimizationsTests(unittest.TestCase):
    def _build_reader(self, doc_hash: str = "a" * 32):
        long_prefix = "Background context sentence. " * 90  # > 2500 chars
        deep_sentence = "The key ablation latency is 12.4 ms on NVIDIA A100."
        sections = [
            {
                "id": "sec1",
                "document": f"{long_prefix}{deep_sentence} Trailing remark.",
                "metadata": {
                    "doc_hash": doc_hash,
                    "section_id": "sec1",
                    "section_number": "3",
                    "section_title": "3 Method & Ablation",
                    "page_start": 4,
                    "page_end": 5,
                },
            },
            {
                "id": "sec2",
                "document": "Experiments confirm consistent throughput gains across benchmarks.",
                "metadata": {
                    "doc_hash": doc_hash,
                    "section_id": "sec2",
                    "section_number": "4",
                    "section_title": "4 Experiments",
                    "page_start": 6,
                    "page_end": 6,
                },
            },
        ]
        elements = [
            {
                "id": "el1",
                "document": deep_sentence,
                "metadata": {
                    "doc_hash": doc_hash,
                    "section_id": "sec1",
                    "element_type": "text",
                    "page": 4,
                },
            },
            {
                "id": "tbl1",
                "document": "| Variant | Ablation Latency (ms) |\n| --- | --- |\n| Ours | 12.4 |",
                "metadata": {
                    "doc_hash": doc_hash,
                    "section_id": "sec1",
                    "section_type": "table",
                    "element_type": "table",
                    "page": 5,
                },
            },
        ]
        retriever = _DummyRetriever(
            {
                doc_hash: {
                    "title": "LatencyNet",
                    "year": 2026,
                    "sections": sections,
                    "elements": elements,
                }
            }
        )
        return DocumentReader(retriever, doc_hash), retriever

    def test_search_and_read_centers_window_around_deep_hit(self):
        reader, _ = self._build_reader()
        session = _ReadingSession(reader, char_budget=20000, max_steps=6)
        out = session.search_and_read("ablation latency", max_sections=1, limit=1400)
        self.assertIn("12.4 ms", out)
        self.assertNotIn("本次 0-", out)

    def test_agentic_uses_focus_for_ranking_and_nudges_on_repeat_loops(self):
        reader, retriever = self._build_reader()
        final_json = json.dumps(
            {
                "final": {
                    "summary": "LatencyNet achieves 12.4 ms ablation latency on NVIDIA A100.",
                    "missing": ["contributions", "limitations"],
                    "notes": [
                        {
                            "category": "method",
                            "title": "Architecture",
                            "detail": "Uses background context sentence.",
                            "quotes": [
                                {
                                    "section_id": "sec1",
                                    "text": "Background context sentence.",
                                }
                            ],
                        },
                        {
                            "category": "experiments",
                            "title": "Ablation Latency",
                            "detail": "Ablation latency is 12.4 ms.",
                            "quotes": [
                                {
                                    "section_id": "sec1",
                                    "text": "The key ablation latency is 12.4 ms on NVIDIA A100.",
                                }
                            ],
                        },
                        {
                            "category": "experiments",
                            "title": "Throughput",
                            "detail": "Consistent throughput gains across benchmarks.",
                            "quotes": [
                                {
                                    "section_id": "sec2",
                                    "text": "Experiments confirm consistent throughput gains across benchmarks.",
                                }
                            ],
                        },
                    ],
                }
            },
            ensure_ascii=False,
        )
        read_s2 = json.dumps(
            {"tool": "read_section", "args": {"section_id": "s2", "offset": 0, "limit": 600}},
            ensure_ascii=False,
        )
        repeat_call = json.dumps(
            {"tool": "read_section", "args": {"section_id": "s1", "offset": 2400, "limit": 600}},
            ensure_ascii=False,
        )
        llm = _ScriptedLLM([read_s2, repeat_call, repeat_call, repeat_call, final_json])
        agent = AgenticReadingAgent(retriever, llm=llm, max_steps=6)

        seen_questions = []
        orig_bootstrap = _ReadingSession.bootstrap_prompt
        orig_delta = _ReadingSession.prepare_step_delta

        def spy_bootstrap(self_sess, *, question="", doc_meta=None):
            seen_questions.append(("bootstrap", question))
            return orig_bootstrap(self_sess, question=question, doc_meta=doc_meta)

        def spy_delta(self_sess, *, question="", steps_left=1):
            seen_questions.append(("delta", question))
            return orig_delta(self_sess, question=question, steps_left=steps_left)

        with (
            patch.object(_ReadingSession, "bootstrap_prompt", spy_bootstrap),
            patch.object(_ReadingSession, "prepare_step_delta", spy_delta),
        ):
            res = agent.run(
                "a" * 32,
                focus="What is the ablation latency on A100?",
            )

        self.assertTrue(res["notes"])
        self.assertTrue(res.get("summary_markdown") or res.get("trace"))
        self.assertTrue(all("ablation latency" in q for _, q in seen_questions))
        # 第 4 轮（第 2 次重复调用）后追加的 delta 应包含强制收束提示
        self.assertTrue(
            any("[强制收束]" in str(getattr(msg, "content", "")) for call in llm.calls for msg in call)
        )

    def test_comparison_agent_flattened_pool_and_custom_table_gap_fill(self):
        hash_a = "a" * 32
        hash_b = "b" * 32
        docs = {
            hash_a: {
                "title": "PaperA",
                "year": 2025,
                "sections": [
                    {
                        "id": "sa1",
                        "document": "Our ablation study evaluates component drop.",
                        "metadata": {
                            "doc_hash": hash_a,
                            "section_id": "sa1",
                            "section_number": "4",
                            "section_title": "4 Experiments",
                            "page_start": 5,
                            "page_end": 5,
                        },
                    }
                ],
                "elements": [
                    {
                        "id": "ea1",
                        "document": "Our ablation study evaluates component drop.",
                        "metadata": {
                            "doc_hash": hash_a,
                            "section_id": "sa1",
                            "element_type": "text",
                            "page": 5,
                        },
                    },
                    {
                        "id": "ta1",
                        "document": "| Variant | Ablation Score |\n| --- | --- |\n| Full | 91.2 |",
                        "metadata": {
                            "doc_hash": hash_a,
                            "section_id": "sa1",
                            "section_type": "table",
                            "element_type": "table",
                            "page": 5,
                        },
                    },
                ],
            },
            hash_b: {
                "title": "PaperB",
                "year": 2026,
                "sections": [
                    {
                        "id": "sb1",
                        "document": "We present a new baseline model.",
                        "metadata": {
                            "doc_hash": hash_b,
                            "section_id": "sb1",
                            "section_number": "3",
                            "section_title": "3 Method",
                            "page_start": 3,
                            "page_end": 3,
                        },
                    }
                ],
                "elements": [
                    {
                        "id": "eb1",
                        "document": "We present a new baseline model.",
                        "metadata": {
                            "doc_hash": hash_b,
                            "section_id": "sb1",
                            "element_type": "text",
                            "page": 3,
                        },
                    }
                ],
            },
        }
        retriever = _DummyRetriever(docs)
        agent = ComparisonAgent(retriever, llm=None)
        result = agent.run([hash_a, hash_b], question="对比两篇论文的消融实验（ablation）表现")
        ablation_rows = [r for r in result["rows"] if "ablation" in r["aspect"] or "消融" in r["label"]]
        self.assertTrue(ablation_rows)
        paper_a_cell = next(c for c in ablation_rows[0]["cells"] if c["doc_hash"] == hash_a)
        self.assertEqual(paper_a_cell["status"], "supported")
        self.assertTrue(any(ev["kind"] == "table" for ev in paper_a_cell["evidence"]))
