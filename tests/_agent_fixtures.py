"""P2 Agent 测试使用的伪造索引记录。"""

from __future__ import annotations

import json
from typing import Any

DOC_A = "a" * 32
DOC_B = "b" * 32
DOC_C = "c" * 32
DOC_D = "d" * 32


def _section(
    doc_hash: str,
    section_id: str,
    title: str,
    number: str,
    text: str,
    *,
    page_start: int,
    page_end: int,
    noise: bool = False,
    images: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": f"{doc_hash}_{section_id}",
        "document": text,
        "metadata": {
            "doc_hash": doc_hash,
            "paper_id": f"{doc_hash}_paper",
            "paper_title": "GraphMamba" if doc_hash == DOC_A else "TextRank++",
            "section_id": section_id,
            "section_title": title,
            "section_hierarchy": title,
            "section_number": number,
            "start_page": page_start,
            "end_page": page_end,
            "chunk_count": 2,
            "is_noise_section": noise,
            "images": json.dumps(images or [], ensure_ascii=False),
        },
    }


def _element(
    doc_hash: str,
    section_id: str,
    element_id: str,
    element_type: str,
    text: str,
    page: int,
) -> dict[str, Any]:
    return {
        "id": f"{doc_hash}_{element_id}",
        "document": text,
        "metadata": {
            "doc_hash": doc_hash,
            "paper_id": f"{doc_hash}_paper",
            "section_id": section_id,
            "element_id": element_id,
            "element_type": element_type,
            "source_type": element_type,
            "page": page,
            "text_content": text,
            "images": "[]",
        },
    }


def build_documents() -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}

    docs[DOC_A] = {
        "paper": {
            "id": f"{DOC_A}_paper",
            "document": "GraphMamba",
            "metadata": {
                "doc_hash": DOC_A,
                "paper_id": f"{DOC_A}_paper",
                "title": "GraphMamba: Linear Graph Reasoning",
                "year": 2026,
            },
        },
        "sections": [
            _section(
                DOC_A,
                "s_abstract",
                "Abstract",
                "0",
                "We propose GraphMamba, a lightweight graph reasoning model for citation networks. "
                "The problem is that existing methods cannot scale to large graphs. "
                "GraphMamba improves accuracy by 4.2 points on Cora.",
                page_start=1,
                page_end=1,
            ),
            _section(
                DOC_A,
                "s_intro",
                "1 Introduction",
                "1",
                "The task is node classification on citation graphs. "
                "However, existing methods are limited by quadratic attention. "
                "Our contribution is a linear-time graph encoder.",
                page_start=2,
                page_end=2,
            ),
            _section(
                DOC_A,
                "s_method",
                "3 Method",
                "3",
                "We use a selective state-space encoder with a graph-aware gating module. "
                "The training objective combines cross-entropy and contrastive loss.",
                page_start=4,
                page_end=4,
                images=[
                    {
                        "url": "/api/kb/figures/aaaa/p1_1.png",
                        "caption": "GraphMamba architecture",
                        "page": 4,
                    }
                ],
            ),
            _section(
                DOC_A,
                "s_exp",
                "4 Experiments",
                "4",
                "We evaluate on Cora, Citeseer and PubMed datasets. "
                "We report accuracy and F1. "
                "GraphMamba achieves 84.6 accuracy on Cora, which outperforms GCN.",
                page_start=5,
                page_end=6,
            ),
            _section(
                DOC_A,
                "s_limit",
                "5 Limitations",
                "5",
                "Our method is only evaluated on citation networks. "
                "Future work will test molecular graphs.",
                page_start=7,
                page_end=7,
            ),
            _section(
                DOC_A,
                "s_refs",
                "References",
                "6",
                "References and bibliography.",
                page_start=8,
                page_end=8,
                noise=True,
            ),
        ],
        "elements": [
            _element(
                DOC_A,
                "s_exp",
                "e_table",
                "table",
                "Dataset | Accuracy\nCora | 84.6\nCiteseer | 72.1",
                page=5,
            ),
            _element(
                DOC_A,
                "s_method",
                "e_text",
                "text",
                "The graph-aware gating module is described in this section.",
                page=4,
            ),
        ],
    }

    docs[DOC_B] = {
        "paper": {
            "id": f"{DOC_B}_paper",
            "document": "TextRank++",
            "metadata": {
                "doc_hash": DOC_B,
                "paper_id": f"{DOC_B}_paper",
                "title": "TextRank++ for Long Summaries",
                "year": 2025,
            },
        },
        "sections": [
            _section(
                DOC_B,
                "s_abstract",
                "Abstract",
                "0",
                "We present TextRank++, an unsupervised summarization method. "
                "The problem is long-document summarization with limited labels.",
                page_start=1,
                page_end=1,
            ),
            _section(
                DOC_B,
                "s_method",
                "2 Method",
                "2",
                "We use sentence graphs and centrality ranking. Training is not required.",
                page_start=3,
                page_end=3,
            ),
            _section(
                DOC_B,
                "s_exp",
                "3 Experiments",
                "3",
                "We evaluate on CNN/DailyMail and XSum. "
                "We report ROUGE-1 and ROUGE-L. "
                "TextRank++ achieves 41.2 ROUGE-1 on CNN/DailyMail, "
                "which is worse than supervised baselines.",
                page_start=4,
                page_end=5,
            ),
            _section(
                DOC_B,
                "s_limit",
                "4 Limitations",
                "4",
                "A limitation is that it cannot capture abstractive paraphrases. "
                "Future work should combine it with a small language model.",
                page_start=6,
                page_end=6,
            ),
        ],
        "elements": [],
    }

    docs[DOC_C] = {
        "paper": {
            "id": f"{DOC_C}_paper",
            "document": "GraphMamba",
            "metadata": {
                "doc_hash": DOC_C,
                "paper_id": f"{DOC_C}_paper",
                "title": "GraphMamba Short Report",
                "year": 2024,
            },
        },
        "sections": [
            _section(
                DOC_C,
                "s_abstract",
                "Abstract",
                "0",
                "We study graph reasoning for citation networks. "
                "The problem is scalable inference on large graphs.",
                page_start=1,
                page_end=1,
            ),
            _section(
                DOC_C,
                "s_method",
                "2 Method",
                "2",
                "We use a linear message-passing layer for the graph encoder.",
                page_start=2,
                page_end=2,
            ),
        ],
        "elements": [],
    }
    return docs


def build_numbered_document() -> dict[str, dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    docs[DOC_D] = {
        "paper": {
            "id": f"{DOC_D}_paper",
            "document": "Numbered Paper",
            "metadata": {
                "doc_hash": DOC_D,
                "paper_id": f"{DOC_D}_paper",
                "title": "Numbered Paper",
                "year": 2024,
            },
        },
        "sections": [
            _section(
                DOC_D,
                "s_31",
                "3.1. Residual Learning",
                "4",
                "We stack residual blocks to learn identity mappings.",
                page_start=3,
                page_end=3,
            ),
            _section(
                DOC_D,
                "s_32",
                "3.2. Identity Mapping by Shortcuts",
                "5",
                "Shortcut connections perform identity mapping.",
                page_start=3,
                page_end=4,
            ),
            _section(
                DOC_D,
                "s_33",
                "3.3. Network Architectures",
                "6",
                "We use a deep residual network architecture.",
                page_start=4,
                page_end=4,
            ),
            _section(
                DOC_D,
                "s_41",
                "4.1. ImageNet Classification",
                "8",
                "We evaluate top-1 accuracy on ImageNet.",
                page_start=5,
                page_end=6,
            ),
            _section(
                DOC_D,
                "s_42",
                "4.2. CIFAR-10 and Analysis",
                "9",
                "We report error rates on CIFAR-10.",
                page_start=6,
                page_end=7,
            ),
        ],
        "elements": [],
    }
    return docs


class FakeRetriever:
    def __init__(self, docs: dict[str, dict[str, Any]] | None = None):
        self.docs = docs or build_documents()

    def list_paper_records(self):
        return [doc["paper"] for doc in self.docs.values()]

    def list_section_records(self, doc_hash: str):
        doc = self.docs.get(doc_hash)
        return list(doc["sections"]) if doc else []

    def list_element_records(self, doc_hash: str):
        doc = self.docs.get(doc_hash)
        return list(doc["elements"]) if doc else []
