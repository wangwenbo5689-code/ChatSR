from app.services.reading_chat import build_reading_answer, chunk_markdown, detect_reading_intent


def test_detect_reading_intent_matches_single_paper_phrasing():
    assert detect_reading_intent("请精读这篇论文")
    assert detect_reading_intent("帮我通读一下这篇文章，逐节总结")
    assert not detect_reading_intent("Transformer 的多头注意力是怎么计算的？")
    assert not detect_reading_intent("对比这两篇论文的方法差异")


def test_build_reading_answer_maps_marks_and_citations():
    result = {
        "title": "Attention Is All You Need",
        "notes": {
            "contributions": [
                {
                    "evidence_id": "E1",
                    "claim": "提出 Transformer",
                    "text": "quote one",
                    "citation": "Attention - 7 Conclusion（第 10 页）",
                    "section_title": "7 Conclusion",
                    "page_start": 10,
                },
                {
                    "evidence_id": "E2",
                    "claim": "训练更快",
                    "text": "quote two",
                    "citation": "Attention - 7 Conclusion（第 10 页）",
                    "section_title": "7 Conclusion",
                    "page_start": 10,
                },
            ],
            "method": [],
            "experiments": [],
            "limitations": [],
        },
        "summaries": {
            "contributions": {"text": "提出 Transformer [E1]；训练更快 [E2]。", "citations": ["E1", "E2"]},
        },
        "review": "这条 review 不应出现在回答正文里",
        "images": [{"url": "/api/kb/figures/a.png", "caption": "Figure 1", "page": 3}],
    }
    markdown, sources, images = build_reading_answer(result)

    assert "### 贡献与主张" in markdown
    assert "[1]" in markdown and "[2]" in markdown
    assert "[E1]" not in markdown and "[E2]" not in markdown
    assert "review 不应出现" not in markdown
    assert "回答引用内容：" in markdown
    assert "[1] Attention - 7 Conclusion（第 10 页）" in markdown
    assert "本轮精读未取得该模块的可核验引文。" in markdown
    assert [source["index"] for source in sources] == [1, 2]
    assert sources[0]["page"] == 10
    assert sources[0]["element_type"] == "text"
    assert images == [
        {"url": "/api/kb/figures/a.png", "caption": "Figure 1", "page": 3, "doc_title": "Attention Is All You Need"}
    ]


def test_build_reading_answer_falls_back_to_evidence_pointer():
    result = {
        "title": "Paper",
        "notes": {
            "contributions": [
                {
                    "evidence_id": "E1",
                    "text": "quote",
                    "citation": "Paper - 1 Intro（第 1 页）",
                    "section_title": "1 Intro",
                    "page_start": 1,
                }
            ],
            "method": [],
            "experiments": [],
            "limitations": [],
        },
        "summaries": {},
    }
    markdown, sources, _ = build_reading_answer(result)
    assert "模型判定该模块证据不足以归纳，原文见 [1]。" in markdown
    assert len(sources) == 1


def test_chunk_markdown_keeps_text_order():
    chunks = chunk_markdown("第一段\n\n第二段\n\n第三段", size=12)
    assert "".join(chunks) == "第一段\n\n第二段\n\n第三段"
    assert len(chunks) >= 2
