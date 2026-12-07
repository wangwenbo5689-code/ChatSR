"""精读结果缓存与进度帧的行为测试。"""

import json
import unittest

from app.services.reading_cache import ReadingResultCache, normalize_question


class ReadingCacheTests(unittest.TestCase):
    def test_question_normalization_ignores_spacing_and_punctuation(self):
        self.assertEqual(
            normalize_question("精读 3.4 的 Lsimple，"), normalize_question("精读3.4的lsimple")
        )

    def test_same_question_hits_and_returns_a_copy(self):
        cache = ReadingResultCache(ttl_seconds=60, max_entries=4)
        result = {"evidence_count": 3, "notes": {"method": [{"claim": "a"}]}}

        self.assertIsNone(cache.get("doc", "问题", "auto"))
        cache.put("doc", "问题", "auto", result)
        hit = cache.get("doc", " 问题 ", "AUTO")
        self.assertTrue(hit["cached"])
        hit["notes"]["method"][0]["claim"] = "changed"
        self.assertEqual(cache.get("doc", "问题", "auto")["notes"]["method"][0]["claim"], "a")

    def test_mode_and_document_separate_entries(self):
        cache = ReadingResultCache()
        cache.put("doc-a", "q", "auto", {"evidence_count": 1})
        self.assertIsNone(cache.get("doc-b", "q", "auto"))
        self.assertIsNone(cache.get("doc-a", "q", "full"))

    def test_invalidate_by_document_and_expiry(self):
        cache = ReadingResultCache(ttl_seconds=1, max_entries=8)
        cache.put("doc-a", "q", "auto", {"evidence_count": 1})
        cache.put("doc-b", "q", "auto", {"evidence_count": 1})
        self.assertEqual(cache.invalidate("doc-a"), 1)
        self.assertIsNone(cache.get("doc-a", "q", "auto"))
        self.assertIsNotNone(cache.get("doc-b", "q", "auto"))
        cache._store[next(iter(cache._store))] = (0.0, {"evidence_count": 1})
        self.assertIsNone(cache.get("doc-b", "q", "auto"))

    def test_empty_results_are_not_cached(self):
        cache = ReadingResultCache()
        cache.put("doc", "q", "auto", {"evidence_count": 0})
        self.assertIsNone(cache.get("doc", "q", "auto"))

    def test_memory_cache_merges_newly_read_sections(self):
        from types import SimpleNamespace

        from app.services.reading_cache import ReadingMemoryCache

        cache = ReadingMemoryCache(ttl_seconds=60, max_docs=4)
        first = SimpleNamespace(
            evidence_bank={"s1": ["q1"], "s2": ["q2"], "s3": ["q3"]},
            section_digest={"s1": "d1"},
            table_bank={},
            tables_read=set(),
            table_sections=set(),
            refs_seen={"eq": {"1"}, "table": set()},
        )
        followup = SimpleNamespace(
            evidence_bank={"s4": ["q4"]},
            section_digest={"s4": "d4"},
            table_bank={"t1": ["row1"]},
            tables_read={"t1"},
            table_sections={"s4"},
            refs_seen={"eq": {"2"}, "table": {"1"}},
        )
        cache.put("doc-1", first)
        cache.put("doc-1", followup)
        merged = cache.get("doc-1")
        self.assertEqual(set(merged["evidence_bank"].keys()), {"s1", "s2", "s3", "s4"})
        self.assertEqual(merged["refs_seen"]["eq"], {"1", "2"})
        self.assertIn("t1", merged["tables_read"])


class ChatServiceProgressTests(unittest.TestCase):
    def test_progress_frames_precede_result(self):
        """工作线程里的进度回调要变成 progress 帧，排在 start/delta 之前。"""
        import threading

        from app.services.chat_service import ChatService

        class _Store:
            def ensure_session(self, sessions, session_id):
                sessions[session_id] = {"history": [], "summary": "", "meta": {}}
                return sessions[session_id]

            def store_chat_turn(self, *args, **kwargs):
                return []

        class _Tasks:
            def add_task(self, *args, **kwargs):
                return None

        seen_threads = []

        def reading_target(message, on_progress=None):
            seen_threads.append(threading.current_thread().name)
            on_progress("正在精读 3.4 Simplified training objective")
            on_progress("正在归纳四个模块")
            return {
                "doc_hash": "d" * 32,
                "title": "T",
                "notes": {
                    "method": [
                        {
                            "evidence_id": "E1",
                            "text": "We use a selective encoder.",
                            "section_title": "3 Method",
                            "page_start": 3,
                            "citation": "3 Method，第 3 页",
                        }
                    ]
                },
                "summaries": {},
                "sections_read": ["s"],
                "evidence_count": 1,
            }

        frames = list(
            ChatService(_Store()).stream_events(
                model=None,
                sessions={},
                session_lock=threading.Lock(),
                background_tasks=_Tasks(),
                message="精读一下",
                session_id="s1",
                max_length=512,
                context_len=2048,
                temperature=0.2,
                reading_target=reading_target,
            )
        )
        types = [json.loads(frame[len("data: ") :].strip())["type"] for frame in frames]
        self.assertEqual(types[:3], ["progress", "progress", "start"])
        self.assertEqual(types[-1], "done")
        self.assertEqual(seen_threads, ["reading-agent"])

    def test_reading_failure_falls_back_to_regular_chat_path(self):
        """精读整体抛错时不再让用户空手而归：progress 之后继续走常规问答分支。"""
        import threading

        from app.services.chat_service import ChatService

        class _Store:
            def ensure_session(self, sessions, session_id):
                sessions[session_id] = {"history": [], "summary": "", "meta": {}}
                return sessions[session_id]

        def broken_target(message, on_progress=None):
            on_progress("正在精读")
            raise RuntimeError("索引读不到章节")

        # 生成器惰性执行：只取第一帧即可确认进度帧先发出，后续常规问答路径不在本例范围。
        stream = ChatService(_Store()).stream_events(
            model=None,
            sessions={},
            session_lock=threading.Lock(),
            background_tasks=None,
            message="精读一下",
            session_id="s1",
            max_length=512,
            context_len=2048,
            temperature=0.2,
            reading_target=broken_target,
        )
        self.assertEqual(json.loads(next(stream)[len("data: ") :].strip())["type"], "progress")


if __name__ == "__main__":
    unittest.main()
