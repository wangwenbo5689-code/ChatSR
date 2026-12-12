"""知识库检索开关与“仅凭会话记忆作答”分支的回归测试。"""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import BackgroundTasks

from app.core.rag import Rag
from app.core.rag_query_expander import RagQueryExpander
from app.services.chat_service import ChatService
from app.services.rag_generation_service import RagGenerationService
from app.services.session_store import SessionStore


class _RecordingExpander:
    def __init__(self, *, gate=None):
        self.plan_calls = 0
        self.gate_calls = 0
        self._gate = gate

    def should_use_kb(self, query, **kwargs):
        self.gate_calls += 1
        return True if self._gate is None else self._gate

    def plan_query(self, query, **kwargs):
        self.plan_calls += 1
        return {"intent": "fact_qa", "queries": ["expanded query"]}

    def classify_intent(self, query):
        return "fact_qa"


class _RecordingModel:
    def __init__(self, *, gate=None):
        self.query_expander = _RecordingExpander(gate=gate)
        self.query_expansion = True
        self.last_kwargs = None

    def predict_stream(self, *args, **kwargs):
        self.last_kwargs = kwargs
        yield "答案"
        yield {
            "history": [],
            "history_summary": "",
            "abstained": False,
            "sources": [],
            "images": [],
        }

    def compress_history_if_needed(self, history, summary):
        return history, summary


class KbRetrievalToggleTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory(prefix="chatsr_kb_toggle_test_")
        self.store = SessionStore(str(Path(self._temp.name) / "sessions.sqlite"))
        self.chat_service = ChatService(self.store)
        self.sessions = {}

    def tearDown(self):
        self._temp.cleanup()

    def _run(self, model, *, enabled: bool):
        return list(
            self.chat_service.stream_events(
                model=model,
                sessions=self.sessions,
                session_lock=threading.Lock(),
                background_tasks=BackgroundTasks(),
                message="问题",
                session_id="s1",
                max_length=256,
                context_len=2048,
                temperature=0.3,
                kb_retrieval_enabled=enabled,
            )
        )

    def _done_event(self, events):
        return json.loads(
            [raw for raw in events if '"type": "done"' in raw][0].removeprefix("data: ").strip()
        )

    def test_disabled_switch_skips_planning_and_retrieval(self):
        model = _RecordingModel()
        events = self._run(model, enabled=False)

        self.assertEqual(model.query_expander.plan_calls, 0)
        self.assertEqual(model.query_expander.gate_calls, 0)
        self.assertTrue(model.last_kwargs["direct_answer"])
        self.assertEqual(model.last_kwargs["selected_doc_paths"], [])
        self.assertIsNone(model.last_kwargs["scope_doc_hashes"])
        done = self._done_event(events)
        self.assertEqual(done["retrieval_mode"], "direct")

    def test_enabled_switch_uses_gate_and_can_answer_directly(self):
        model = _RecordingModel(gate=False)
        events = self._run(model, enabled=True)

        self.assertEqual(model.query_expander.gate_calls, 1)
        self.assertEqual(model.query_expander.plan_calls, 0)
        self.assertTrue(model.last_kwargs["direct_answer"])
        done = self._done_event(events)
        self.assertEqual(done["retrieval_mode"], "direct")

    def test_enabled_switch_retrieves_when_gate_allows(self):
        model = _RecordingModel(gate=True)
        events = self._run(model, enabled=True)

        self.assertEqual(model.query_expander.gate_calls, 1)
        self.assertEqual(model.query_expander.plan_calls, 1)
        self.assertFalse(model.last_kwargs["direct_answer"])
        self.assertEqual(model.last_kwargs["intent"], "fact_qa")
        self.assertEqual(model.last_kwargs["sub_queries"], ["expanded query"])
        done = self._done_event(events)
        self.assertEqual(done["retrieval_mode"], "kb")


class DirectGenerationTests(unittest.TestCase):
    def test_direct_answer_does_not_call_retrieval_or_append_sources(self):
        rag = Rag.__new__(Rag)
        rag.enable_history = True
        rag._retrieval_service = MagicMock()
        gen = RagGenerationService(rag)
        gen.stream_generate_answer = MagicMock(return_value=iter(["直接", "回答"]))

        chunks = list(
            gen.predict_stream(
                "问题",
                history=[],
                history_summary="",
                memory_block="【会话记忆】研究主题：测试",
                direct_answer=True,
            )
        )

        self.assertEqual(chunks[:2], ["直接", "回答"])
        self.assertEqual(chunks[-1]["retrieval_mode"], "direct")
        self.assertEqual(chunks[-1]["sources"], [])
        rag._retrieval_service.build_prompt_and_references.assert_not_called()
        kwargs = gen.stream_generate_answer.call_args.kwargs
        self.assertIn("没有调用知识库检索", kwargs["system_prompt"])
        self.assertNotIn("【会话记忆】", kwargs["system_prompt"])
        self.assertIn("【会话记忆】研究主题：测试", kwargs["history"][-1][0])
        self.assertTrue(kwargs["history"][-1][0].endswith("问题：\n问题"))


class RetrievalGateTests(unittest.TestCase):
    def _expander(self, raw):
        return RagQueryExpander(SimpleNamespace(generate_text=MagicMock(return_value=raw)))

    def test_gate_returns_false_when_memory_is_enough(self):
        expander = self._expander('{"use_kb": false, "reason": "记忆已有结论"}')
        self.assertFalse(
            expander.should_use_kb(
                "刚才那三个优点再说一遍",
                memory_block="已确认结论：三个优点",
                history=[["问题", "答案"]],
            )
        )

    def test_gate_defaults_to_true_for_malformed_output(self):
        expander = self._expander("not json")
        self.assertTrue(
            expander.should_use_kb(
                "这篇论文的 BLEU 是多少",
                memory_block="已确认结论：三个优点",
                history=[["问题", "答案"]],
            )
        )

    def test_gate_skips_llm_when_no_memory_or_history(self):
        expander = self._expander('{"use_kb": false}')
        self.assertTrue(expander.should_use_kb("第一个问题", memory_block="", history=[]))
        expander.chains.generate_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
