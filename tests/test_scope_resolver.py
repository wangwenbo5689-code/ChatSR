"""文献范围自动解析回归测试：标题/缩写/关键词/中文片段与排除规则。"""

from __future__ import annotations

from app.services.scope_resolver import resolve_mentioned_papers

PAPERS = [
    {
        "path": "/corpus/denoising-diffusion-probabilistic-models.pdf",
        "doc_hash": "h1",
        "title": "Denoising Diffusion Probabilistic Models",
        "file_name": "denoising-diffusion-probabilistic-models.pdf",
        "year": "2020",
    },
    {
        "path": "/corpus/score-based-generative-modeling.pdf",
        "doc_hash": "h2",
        "title": "Score-Based Generative Modeling through Stochastic Differential Equations",
        "file_name": "score-based-generative-modeling.pdf",
        "year": "2021",
    },
    {
        "path": "/corpus/graph-neural-networks.pdf",
        "doc_hash": "h3",
        "title": "Graph Neural Networks for Protein Function Prediction",
        "file_name": "graph-neural-networks.pdf",
        "year": "2022",
    },
]


def test_full_title_mention_matches_with_high_confidence():
    result = resolve_mentioned_papers(
        "请对比 Denoising Diffusion Probabilistic Models 和 Score-Based Generative Modeling 的差异",
        PAPERS,
    )
    assert [item["doc_hash"] for item in result][:2] == ["h1", "h2"]
    assert result[0]["confidence"] >= 0.8


def test_acronym_and_keyword_overlap_match():
    result = resolve_mentioned_papers("对比 DDPM 和 score-based 方法", PAPERS)
    hashes = {item["doc_hash"] for item in result}
    assert "h1" in hashes
    assert "h2" in hashes


def test_unrelated_question_returns_empty():
    assert resolve_mentioned_papers("今天天气怎么样", PAPERS) == []


def test_exclude_paths_skips_selected():
    result = resolve_mentioned_papers(
        "对比 Denoising Diffusion Probabilistic Models 和 Score-Based Generative Modeling",
        PAPERS,
        exclude_paths=["/corpus/denoising-diffusion-probabilistic-models.pdf"],
    )
    assert "/corpus/denoising-diffusion-probabilistic-models.pdf" not in {
        item["path"] for item in result
    }


def test_cjk_bigram_matches_partial_title():
    papers = [
        {
            "path": "/corpus/a.pdf",
            "doc_hash": "hz",
            "title": "基于深度学习的扩散模型综述",
            "file_name": "a.pdf",
            "year": "2023",
        }
    ]
    result = resolve_mentioned_papers("帮我看看扩散模型综述那篇", papers)
    assert result and result[0]["doc_hash"] == "hz"


def test_candidates_sorted_by_confidence():
    result = resolve_mentioned_papers(
        "Denoising Diffusion Probabilistic Models 和 score",
        PAPERS,
    )
    confidences = [item["confidence"] for item in result]
    assert confidences == sorted(confidences, reverse=True)
