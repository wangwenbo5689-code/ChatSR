"""Markdown 与 Word (.docx) 导出服务及接口测试。"""

import io
import unittest
import zipfile
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.export_routes import router as export_router
from app.services.export_service import (
    markdown_to_docx_bytes,
    normalize_markdown_for_pandoc,
    session_to_markdown,
)


class ExportServiceTests(unittest.TestCase):
    def test_normalize_markdown_preserves_code_fences(self):
        src = (
            "行内公式 \\(E = mc^2\\) 与块级公式：\n"
            "\\[\n\\sum_{i=1}^n x_i\n\\]\n"
            "```python\n"
            "expr = r'\\(not_math\\)'\n"
            "```\n"
        )
        out = normalize_markdown_for_pandoc(src)
        self.assertIn("$E = mc^2$", out)
        self.assertIn("$$\n\\sum_{i=1}^n x_i\n$$", out)
        self.assertIn("expr = r'\\(not_math\\)'", out)

    def test_markdown_to_docx_bytes_renders_omml_math_and_tables(self):
        md = (
            "## 实验对比\n\n"
            "损失函数定义为 \\(L = \\alpha + \\beta\\)，总和为：\n\n"
            "\\[\n\\sum_{i=1}^n x_i^2\n\\]\n\n"
            "| 模型 | 得分 |\n"
            "| --- | --- |\n"
            "| ChatSR | 95.2 |\n"
        )
        data = markdown_to_docx_bytes(md, title="测试报告")
        self.assertTrue(data.startswith(b"PK"))
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
            self.assertIn("测试报告", xml)
            self.assertIn("ChatSR", xml)
            self.assertIn("m:oMath", xml)

    def test_session_to_markdown_formats_turns_and_sources(self):
        md = session_to_markdown(
            {
                "title": "论文精读会话",
                "updated_at": 1730000000000,
                "messages": [
                    {"role": "user", "content": "核心贡献是什么？"},
                    {
                        "role": "assistant",
                        "content": "提出了分层检索框架。",
                        "sources": [
                            {
                                "index": 1,
                                "doc_title": "Attention Is All You Need",
                                "section_title": "3 Model Architecture",
                                "page": 3,
                            }
                        ],
                    },
                ],
            }
        )
        self.assertIn("# 论文精读会话", md)
        self.assertIn("## 问题 1", md)
        self.assertIn("### 回答", md)
        self.assertIn("#### 引用来源", md)
        self.assertIn("Attention Is All You Need", md)


class ExportRoutesTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(export_router)

        class _FakeSessionStore:
            def get_session(self, session_id: str):
                if session_id != "sess-1":
                    return None
                return {
                    "id": "sess-1",
                    "title": "科研对话导出",
                    "messages": [
                        {"role": "user", "content": "公式是什么？"},
                        {"role": "assistant", "content": "公式为 $E=mc^2$。"},
                    ],
                }

        app.state.context = SimpleNamespace(session_store=_FakeSessionStore())
        self.client = TestClient(app)

    def test_export_document_md_and_docx(self):
        res_md = self.client.post(
            "/api/export/document",
            json={"markdown": "正文内容", "format": "md", "title": "测试导出"},
        )
        self.assertEqual(res_md.status_code, 200)
        self.assertIn("text/markdown", res_md.headers["content-type"])
        self.assertIn("# 测试导出", res_md.text)

        res_docx = self.client.post(
            "/api/export/document",
            json={"markdown": "## 小节\n\n公式 $a^2+b^2=c^2$", "format": "docx", "title": "测试导出"},
        )
        self.assertEqual(res_docx.status_code, 200)
        self.assertIn("wordprocessingml.document", res_docx.headers["content-type"])
        self.assertTrue(res_docx.content.startswith(b"PK"))

    def test_export_session_md_and_docx(self):
        res_md = self.client.get("/api/sessions/sess-1/export?format=md")
        self.assertEqual(res_md.status_code, 200)
        self.assertIn("# 科研对话导出", res_md.text)

        res_docx = self.client.get("/api/sessions/sess-1/export?format=docx")
        self.assertEqual(res_docx.status_code, 200)
        self.assertTrue(res_docx.content.startswith(b"PK"))

        res_404 = self.client.get("/api/sessions/missing/export?format=md")
        self.assertEqual(res_404.status_code, 404)
