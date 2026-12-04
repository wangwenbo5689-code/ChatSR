"""对话附件链路测试：临时解析、上下文构造、删除，以及附件模式短路检索。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.services.chat_attachment_service import (
    ChatAttachmentService,
    ChatAttachmentTooLarge,
    ChatAttachmentUnsupported,
)
from app.services.rag_retrieval_service import RagRetrievalService


class ChatAttachmentServiceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.service = ChatAttachmentService(self._tmp.name, max_file_size_mb=2)

    def tearDown(self):
        self._tmp.cleanup()

    def test_markdown_upload_and_context(self):
        info = self.service.create_from_bytes(
            "notes.md",
            "# 实验\n\n本研究的核心是跨模态检索。\n\n结论：召回率提升 3.2%。".encode(),
        )
        self.assertEqual(info["filename"], "notes.md")
        self.assertEqual(info["type_label"], "MD")
        self.assertEqual(info["page_count"], 1)
        self.assertGreater(info["char_count"], 0)
        self.assertTrue(Path(self._tmp.name, f"{info['id']}.json").is_file())

        context = self.service.build_context(info["id"], "召回率提升了多少")
        self.assertIn("跨模态检索", context["context"])
        self.assertIn("附件：notes.md", context["context"])
        self.assertEqual(context["selected_chunk_count"] >= 1, True)
        self.assertEqual(context["references"][0].startswith("[1] "), True)

        self.assertTrue(self.service.delete(info["id"]))
        self.assertFalse(Path(self._tmp.name, f"{info['id']}.json").exists())

    def test_txt_upload_and_page_chunking(self):
        text = ("第一段讲方法。\n" * 200) + ("第二段讲结论。" * 200)
        info = self.service.create_from_bytes("long.txt", text.encode("utf-8"))
        context = self.service.build_context(info["id"], "结论是什么", context_len=4096)
        self.assertGreater(context["selected_chunk_count"], 1)
        self.assertIn("附件：long.txt", context["references"][0])

    def test_docx_reads_paragraphs_and_tables(self):
        import docx

        path = Path(self._tmp.name, "paper.docx")
        document = docx.Document()
        document.add_heading("方法", level=1)
        document.add_paragraph("使用双塔编码器做对比学习。")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "指标"
        table.cell(0, 1).text = "数值"
        table.cell(1, 0).text = "Recall@10"
        table.cell(1, 1).text = "0.93"
        document.save(str(path))

        info = self.service.create_from_bytes("paper.docx", path.read_bytes())
        self.assertEqual(info["type_label"], "DOCX")
        context = self.service.build_context(info["id"], "Recall@10 是多少")
        self.assertIn("双塔编码器", context["context"])
        self.assertIn("0.93", context["context"])

    def test_rejects_unsupported_and_invalid_pdf(self):
        with self.assertRaises(ChatAttachmentUnsupported):
            self.service.create_from_bytes("old.doc", b"binary")
        with self.assertRaises(ChatAttachmentUnsupported):
            self.service.create_from_bytes("broken.pdf", b"not a pdf")

    def test_rejects_oversized_file(self):
        service = ChatAttachmentService(self._tmp.name, max_file_size_mb=1)
        with self.assertRaises(ChatAttachmentTooLarge):
            service.create_from_bytes("big.txt", b"a" * (1024 * 1024 + 1))

    def test_chunk_selection_stays_within_budget_for_summary(self):
        text = "摘要与背景。" * 2800
        info = self.service.create_from_bytes("summary.txt", text.encode("utf-8"))
        context = self.service.build_context(info["id"], "总结全文", context_len=4096)
        self.assertLessEqual(context["selected_chars"], 12000)
        self.assertGreaterEqual(context["selected_chunk_count"], 1)


class AttachmentRetrievalShortCircuitTest(unittest.TestCase):
    def test_attachment_context_skips_knowledge_base(self):
        rag = SimpleNamespace(
            prompt_template="背景:\n{context_str}\n问题:{query_str}\n记忆:{memory_block}",
            retrieval_strategy={},
        )
        service = RagRetrievalService(rag)
        prompt, references, images = service.build_prompt_and_references(
            query="这篇附件讲了什么",
            context_len=4096,
            attachment_context={
                "references": ["[1] 这是附件中的唯一证据。"],
                "context": "[1] 这是附件中的唯一证据。",
            },
        )
        self.assertIn("这是附件中的唯一证据", prompt)
        self.assertEqual(references, ["[1] 这是附件中的唯一证据。"])
        self.assertEqual(images, [])


if __name__ == "__main__":
    unittest.main()
