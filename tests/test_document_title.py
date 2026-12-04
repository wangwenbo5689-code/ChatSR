from types import SimpleNamespace

from app.core.document_title import (
    _normalize_title,
    _title_from_lines,
    extract_docling_title,
    extract_document_title,
)


def test_title_from_lines_joins_multiline_title():
    lines = [
        "Published as a conference paper at ICLR 2023",
        "REAC T: SYNERGIZING REASONING AND ACTING IN",
        "LANGUAGE MODELS",
        "Shunyu Yao∗*,1, Jeffrey Zhao2, Dian Yu2",
        "ABSTRACT",
    ]

    assert _title_from_lines(lines) == (
        "REAC T: SYNERGIZING REASONING AND ACTING IN LANGUAGE MODELS"
    )


def test_title_from_lines_skips_permission_note_and_author_block():
    lines = [
        "Provided proper attribution is provided, Google hereby grants permission to",
        "reproduce the tables and figures in this paper solely for use in journalistic or",
        "scholarly works.",
        "Attention Is All You Need",
        "Ashish Vaswani∗",
        "Google Brain",
    ]

    assert _title_from_lines(lines) == "Attention Is All You Need"


def test_title_from_lines_skips_technical_report_subtitle():
    lines = ["ATTENTION RESIDUALS", "TECHNICAL REPORT OF ATTENTION RESIDUALS", "Kimi Team"]

    assert _title_from_lines(lines) == "ATTENTION RESIDUALS"


def test_normalize_title_title_cases_all_caps_and_keeps_acronyms():
    assert _normalize_title("SELF-RAG: LEARNING TO RETRIEVE, GENERATE, AND CRITIQUE") == (
        "SELF-RAG: Learning to Retrieve, Generate, and Critique"
    )
    assert _normalize_title("Attention Is All You Need") == "Attention Is All You Need"
    assert _normalize_title("REACT: SYNERGIZING REASONING AND ACTING") == (
        "ReAct: Synergizing Reasoning and Acting"
    )


def test_extract_document_title_returns_empty_for_unsupported_file(tmp_path):
    sample = tmp_path / "notes.txt"
    sample.write_text("A title that should not be used", encoding="utf-8")

    assert extract_document_title(sample) == ""


def _docling_item(label: str, text: str, page: int = 1):
    return SimpleNamespace(label=label, text=text, prov=[SimpleNamespace(page_no=page)])


def test_extract_docling_title_uses_title_label():
    doc = SimpleNamespace(
        texts=[
            _docling_item("page_header", "arXiv:1706.03762v7 [cs.CL]"),
            _docling_item("title", "Attention Is All You Need"),
        ]
    )

    assert extract_docling_title(doc) == "Attention Is All You Need"


def test_extract_docling_title_filters_document_heading():
    doc = SimpleNamespace(
        texts=[
            _docling_item("section_header", "Document"),
            _docling_item("section_header", "Attention Is All You Need"),
            _docling_item("section_header", "1 Introduction", page=2),
        ]
    )

    assert extract_docling_title(doc) == "Attention Is All You Need"


def test_extract_docling_title_stops_at_author_and_numbered_heading():
    attention_residuals = SimpleNamespace(
        texts=[
            _docling_item("section_header", "ATTENTION RESIDUALS"),
            _docling_item("section_header", "Kimi Team"),
        ]
    )
    attention_residuals_ocr = SimpleNamespace(
        texts=[
            _docling_item("section_header", "ATTENTION RESIDUALS K"),
            _docling_item("section_header", "Kimi Team"),
        ]
    )
    bert = SimpleNamespace(
        texts=[
            _docling_item(
                "section_header",
                "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            ),
            _docling_item("section_header", "1 Introduction", page=2),
        ]
    )

    assert extract_docling_title(attention_residuals) == "Attention Residuals"
    assert extract_docling_title(attention_residuals_ocr) == "Attention Residuals"
    assert extract_docling_title(bert) == (
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    )

