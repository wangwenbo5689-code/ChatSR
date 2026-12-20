from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.auth_deps import get_current_user
from app.api.routes import online_search_routes
from app.api.routes.online_search_routes import router as online_search_router
from app.services import online_paper_search
from app.services.auth_service import AuthUser
from app.services.online_paper_search import (
    OnlinePaperSearchError,
    download_online_paper_pdf,
    search_online_papers,
)
from app.services.research_agent import UnifiedResearchAgent


def test_search_online_papers_parses_and_deduplicates_all_sources(monkeypatch):
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models...</summary>
    <author><name>Ashish Vaswani</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" type="application/pdf" />
  </entry>
</feed>"""

    openalex_json = json.dumps(
        {
            "results": [
                {
                    "id": "https://openalex.org/W1",
                    "display_name": "Attention Is All You Need",
                    "publication_year": 2017,
                    "cited_by_count": 120000,
                    "doi": "https://doi.org/10.5555/3295222.3295349",
                    "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
                    "primary_location": {
                        "landing_page_url": "https://proceedings.neurips.cc/",
                        "source": {"display_name": "NeurIPS"},
                    },
                    "abstract_inverted_index": {"Transformer": [0], "architecture": [1]},
                }
            ]
        }
    ).encode("utf-8")

    crossref_json = json.dumps(
        {
            "message": {
                "items": [
                    {
                        "title": ["Self-RAG: Learning to Retrieve, Generate, and Critique"],
                        "DOI": "10.48550/arXiv.2310.11511",
                        "URL": "https://doi.org/10.48550/arXiv.2310.11511",
                        "published-online": {"date-parts": [[2023, 10]]},
                        "author": [{"given": "Akari", "family": "Asai"}],
                        "container-title": ["ICLR"],
                        "is-referenced-by-count": 850,
                    }
                ]
            }
        }
    ).encode("utf-8")

    def _fake_get(url: str, **_kw):
        if "export.arxiv.org" in url:
            return arxiv_xml
        if "api.openalex.org" in url:
            return openalex_json
        if "api.crossref.org" in url:
            return crossref_json
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(online_paper_search, "_http_get_bytes", _fake_get)

    res = search_online_papers("attention self-rag", limit=8)
    assert res["total"] == 2
    assert set(res["sources_used"]) == {"arxiv", "openalex", "crossref"}

    by_title = {item["title"]: item for item in res["items"]}
    attn = by_title["Attention Is All You Need"]
    # arXiv 的 PDF 链接与 OpenAlex 的被引数/会议合并去重
    assert attn["pdf_url"] == "https://arxiv.org/pdf/1706.03762v7"
    assert attn["citation_count"] == 120000
    assert attn["venue"] == "NeurIPS"
    assert "Self-RAG: Learning to Retrieve, Generate, and Critique" in by_title


def test_download_online_paper_pdf_blocks_ssrf_and_checks_magic_bytes(monkeypatch):
    with pytest.raises(OnlinePaperSearchError):
        download_online_paper_pdf("http://127.0.0.1:8000/secret.pdf")
    with pytest.raises(OnlinePaperSearchError):
        download_online_paper_pdf("http://169.254.169.254/latest/meta-data/")

    monkeypatch.setattr(online_paper_search, "_http_get_bytes", lambda *_a, **_kw: b"<html>not pdf</html>")
    with pytest.raises(OnlinePaperSearchError):
        download_online_paper_pdf("https://arxiv.org/pdf/2401.00001.pdf", title="Fake")

    monkeypatch.setattr(online_paper_search, "_http_get_bytes", lambda *_a, **_kw: b"%PDF-1.7\n...")
    raw, filename = download_online_paper_pdf(
        "https://arxiv.org/pdf/2401.00001.pdf",
        title="AlphaFold 3: Diffusion Architecture",
    )
    assert raw.startswith(b"%PDF-1.7")
    assert filename == "AlphaFold_3_Diffusion_Architecture.pdf"


def test_research_agent_online_search_tool_and_route(monkeypatch):
    def _fake_search(q, **_kw):
        return {
            "query": q,
            "total": 1,
            "sources_used": ["arxiv"],
            "items": [
                {
                    "id": "arxiv:2405.00001",
                    "title": "AlphaFold 3 Online Paper",
                    "authors": "John Jumper",
                    "year": 2024,
                    "venue": "Nature",
                    "abstract": "Uses a diffusion module over atom coordinates.",
                    "doi": "10.1038/example",
                    "arxiv_id": "2405.00001",
                    "url": "https://arxiv.org/abs/2405.00001",
                    "pdf_url": "https://arxiv.org/pdf/2405.00001.pdf",
                    "citation_count": 500,
                    "source": "arxiv",
                }
            ],
        }

    monkeypatch.setattr(online_paper_search, "search_online_papers", _fake_search)
    monkeypatch.setattr(online_search_routes, "search_online_papers", _fake_search)

    class _EmptyRetriever:
        def get_paper_catalog(self):
            return []

    agent_disabled = UnifiedResearchAgent(_EmptyRetriever(), llm=None, web_search_enabled=False)
    msg_disabled, _ = agent_disabled._tool_search_online_papers({"query": "AlphaFold 3"})
    assert "未开启" in msg_disabled

    agent = UnifiedResearchAgent(_EmptyRetriever(), llm=None, web_search_enabled=True)
    text, label = agent._tool_search_online_papers({"query": "AlphaFold 3"})
    assert "AlphaFold 3 Online Paper" in text
    assert "E1 " in text
    assert "命中 1 篇" in label
    assert len(agent._evidences) == 1

    app = FastAPI()
    app.include_router(online_search_router)
    app.dependency_overrides[get_current_user] = lambda: AuthUser(
        user_id="u1", username="tester", display_name="Tester", role="admin"
    )
    client = TestClient(app)
    resp = client.get("/api/online/search", params={"q": "AlphaFold 3"})
    assert resp.status_code == 200
    assert resp.json()["total"] == 1


def test_arxiv_and_query_builder_and_relevance_noise_filtering():
    assert online_paper_search._build_arxiv_search_query("AlphaFold 3 diffusion") == (
        "all:AlphaFold AND all:3 AND all:diffusion"
    )
    ranked = online_paper_search._dedup_and_rank_papers(
        "AlphaFold 3 diffusion",
        [
            {
                "id": "noise",
                "title": "Two-dimensional magnetic interactions in LaFeAsO",
                "abstract": "Superconductivity study",
                "pdf_url": "https://arxiv.org/pdf/1301.0001.pdf",
                "citation_count": 999,
            },
            {
                "id": "hit",
                "title": "Accurate structure prediction with AlphaFold 3",
                "abstract": "Diffusion architecture for biomolecular interactions.",
                "pdf_url": "https://arxiv.org/pdf/2405.00001.pdf",
                "citation_count": 50,
            },
        ],
        limit=5,
    )
    assert len(ranked) == 1
    assert ranked[0]["id"] == "hit"
