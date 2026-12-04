"""PDF 首屏作者/年份/会议抽取的规则回归测试。"""

import unittest

from app.core.document_metadata import extract_metadata_from_lines


class DocumentMetadataTests(unittest.TestCase):
    def test_extracts_authors_and_conference_year(self):
        lines = [
            "Attention Is All You Need",
            "Ashish Vaswani∗",
            "Google Brain",
            "avaswani@google.com",
            "Noam Shazeer∗",
            "Google Brain",
            "noam@google.com",
            "Abstract",
            "The dominant sequence transduction models are based on complex recurrent",
            "31st Conference on Neural Information Processing Systems (NIPS 2017).",
            "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023",
        ]
        metadata = extract_metadata_from_lines(lines, "Attention Is All You Need")

        self.assertEqual(metadata["authors"], "Ashish Vaswani, Noam Shazeer")
        self.assertEqual(metadata["year"], 2017)
        self.assertEqual(metadata["venue"], "NeurIPS")
        self.assertEqual(metadata["metadata_source"], "pdf_first_page")

    def test_extracts_multiple_authors_on_one_line(self):
        lines = [
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            "Jacob Devlin Ming-Wei Chang Kenton Lee Kristina Toutanova",
            "Google AI Language",
            "Abstract",
            "We introduce a new language representation model called BERT",
            "arXiv:1810.04805v2 [cs.CL] 24 May 2019",
        ]
        metadata = extract_metadata_from_lines(
            lines,
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        )

        self.assertEqual(
            metadata["authors"],
            "Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova",
        )
        self.assertEqual(metadata["year"], 2019)
        self.assertEqual(metadata["venue"], "arXiv")

    def test_ignores_affiliation_line_and_extracts_team_author(self):
        lines = [
            "ATTENTION RESIDUALS",
            "Attention Residuals",
            "TECHNICAL REPORT OF ATTENTION RESIDUALS",
            "Kimi Team",
            "https://github.com/MoonshotAI/Attention-Residuals",
            "ABSTRACT",
            "Residual connections with PreNorm are standard in modern LLMs",
            "arXiv:2603.15031v1 [cs.CL] 16 Mar 2026",
        ]
        metadata = extract_metadata_from_lines(lines, "Attention Residuals")

        self.assertEqual(metadata["authors"], "Kimi Team")
        self.assertEqual(metadata["year"], 2026)
        self.assertEqual(metadata["venue"], "arXiv")

    def test_handles_generic_affiliation_without_fake_author(self):
        lines = [
            "SELF-RAG: Learning to Retrieve, Generate, and Critique",
            "Akari Asai†",
            ", Hannaneh Hajishirzi†§",
            "†University of Washington",
            "IBM Research AI",
            "{akari,hannaneh}@cs.washington.edu",
            "ABSTRACT",
            "Despite their remarkable capabilities, large language models",
            "arXiv:2310.11511v1 [cs.CL] 17 Oct 2023",
        ]
        metadata = extract_metadata_from_lines(
            lines, "SELF-RAG: Learning to Retrieve, Generate, and Critique"
        )

        self.assertEqual(metadata["authors"], "Akari Asai, Hannaneh Hajishirzi")
        self.assertEqual(metadata["year"], 2023)
        self.assertEqual(metadata["venue"], "arXiv")


if __name__ == "__main__":
    unittest.main()
