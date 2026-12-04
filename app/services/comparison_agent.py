"""对比 Agent：把多篇论文的章节证据填成可核验的对比矩阵。

矩阵不是让模型自由发挥，而是逐篇、逐维度读取真实章节与表格：

1. 每篇论文定位摘要/引言、Method、Experiments/Results、Limitations/Discussion；
2. 按维度关键词抽取原文句子或表格片段；
3. 每个单元格标记 `supported / not_reported / conflict`；
4. 汇总可比结论、缺失维度和冲突点，并保留章节、页码和原文。

检测不到证据的维度保持“未报告”，不会用同一切面或模型常识填充。
"""

from __future__ import annotations

from typing import Any

from app.services.reading_agent import (
    DocumentReader,
    _citation,
    extract_snippets,
    normalize_doc_hash,
)

ASPECTS: dict[str, dict[str, Any]] = {
    "problem": {
        "label": "研究问题",
        "roles": ("abstract", "introduction"),
        "keywords": (
            "problem",
            "challenge",
            "task",
            "motivation",
            "aim",
            "问题",
            "挑战",
            "任务",
            "动机",
            "目标",
        ),
    },
    "method": {
        "label": "方法",
        "roles": ("method",),
        "keywords": (
            "method",
            "approach",
            "architecture",
            "algorithm",
            "training",
            "we use",
            "we adopt",
            "方法",
            "架构",
            "算法",
            "训练",
        ),
    },
    "data": {
        "label": "数据",
        "roles": ("experiment",),
        "keywords": (
            "dataset",
            "benchmark",
            "corpus",
            "data set",
            "re:\\b(?:cifar|cora|citeseer|pubmed|cnn|dailymail|xsum|hotpotqa|fever|imagenet|coco|glue|squad|mnist|wikitext|bookcorpus|arxiv|sst|wmt)\\b",
            "数据集",
            "基准",
            "语料",
        ),
        "exclude": (
            "flip",
            "dropout",
            "preprocess",
            "augmentation",
            "learning rate",
            "label",
            "trajectory",
        ),
    },
    "metric": {
        "label": "指标",
        "roles": ("experiment",),
        "keywords": (
            "metric",
            "measure",
            "accuracy",
            "bleu",
            "rouge",
            "inception score",
            "psnr",
            "ssim",
            "re:\\b(?:fid|f1|auc|wer|cer|em|bleu|rouge|psnr|ssim|accuracy|precision|recall)\\b",
            "指标",
            "度量",
            "准确率",
        ),
    },
    "result": {
        "label": "结果",
        "roles": ("experiment", "abstract", "conclusion"),
        "role_priority": ("experiment", "conclusion", "abstract"),
        "keywords": (
            "result",
            "performance",
            "outperform",
            "improve",
            "achieve",
            "score",
            "结果",
            "性能",
            "提升",
            "优于",
            "达到",
        ),
    },
    "limitation": {
        "label": "局限",
        "roles": ("limitation", "discussion", "conclusion"),
        "keywords": (
            "limitation",
            "future work",
            "however",
            "cannot",
            "only",
            "局限",
            "未来",
            "不足",
        ),
    },
}

_DIRECTIONAL_ASPECTS = {"result"}
_POSITIVE_MARKERS = (
    "outperform",
    "improve",
    "increase",
    "higher",
    "better",
    "surpass",
    "优于",
    "提升",
    "提高",
    "超过",
)
_NEGATIVE_MARKERS = (
    "underperform",
    "worse",
    "decrease",
    "lower",
    "fail",
    "cannot",
    "不如",
    "下降",
    "低于",
    "失败",
)


def _has_conflict(evidence: list[dict[str, Any]]) -> bool:
    """只在不同证据句出现相反方向时才标记冲突，避免单词表误判。"""
    if len(evidence) < 2:
        return False
    polarities = []
    for item in evidence:
        text = str(item.get("text") or "").lower()
        positive = any(marker in text for marker in _POSITIVE_MARKERS)
        negative = any(marker in text for marker in _NEGATIVE_MARKERS)
        if positive and not negative:
            polarities.append(1)
        elif negative and not positive:
            polarities.append(-1)
    return bool(polarities) and min(polarities) < 0 < max(polarities)


def _evidence_polarity(evidence: list[dict[str, Any]]) -> int:
    """返回证据的整体方向：正向 1、负向 -1、混合或中性 0。"""
    positive = False
    negative = False
    for item in evidence:
        text = str(item.get("text") or "").lower()
        positive = positive or any(marker in text for marker in _POSITIVE_MARKERS)
        negative = negative or any(marker in text for marker in _NEGATIVE_MARKERS)
    if positive and not negative:
        return 1
    if negative and not positive:
        return -1
    return 0


def _cell_summary(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return ""
    parts = [str(item.get("text") or "").strip() for item in evidence[:2] if item.get("text")]
    text = "；".join(parts)
    if len(text) > 260:
        text = text[:260].rstrip() + "…"
    return text


class ComparisonAgent:
    def __init__(self, retriever: Any):
        self.retriever = retriever

    def _reader(self, doc_id: str) -> DocumentReader:
        return DocumentReader(self.retriever, doc_id)

    @staticmethod
    def _ordered_sections(reader: DocumentReader, rule: dict[str, Any]) -> list[dict[str, Any]]:
        """按维度期望的章节角色排序，避免摘要先占满证据位。"""
        priority = rule.get("role_priority") or rule["roles"]
        sections: list[dict[str, Any]] = []
        seen: set[str] = set()
        for role in priority:
            for section in reader.sections:
                section_id = section["section_id"]
                if section_id in seen or reader.section_role(section) != role:
                    continue
                seen.add(section_id)
                sections.append(section)
        return sections

    @staticmethod
    def _question_aspect_order(question: str) -> list[str]:
        """按问题中直接出现的维度词排序；没命中时保持默认维度顺序。"""
        text = str(question or "").lower()
        scored: list[tuple[int, int, str]] = []
        for index, (key, rule) in enumerate(ASPECTS.items()):
            score = 0
            if str(rule.get("label") or "").lower() in text:
                score += 3
            for keyword in rule.get("keywords", ()):
                keyword = str(keyword)
                if keyword.startswith("re:"):
                    continue
                if keyword.lower() in text:
                    score += 1
            scored.append((score, -index, key))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [key for score, _, key in scored if score > 0]

    @staticmethod
    def _table_evidence(
        reader: DocumentReader,
        aspect: str,
    ) -> list[dict[str, Any]]:
        tables = reader.read_table_or_figure(max_items=4)["tables"]
        evidence: list[dict[str, Any]] = []
        if aspect not in {"data", "metric", "result"}:
            return evidence
        for table in tables:
            section = reader.find_section(table["section_id"]) or {
                "section_id": table["section_id"],
                "section_title": table["section_title"],
                "section_number": "",
                "page_start": table["page"],
                "page_end": table["page"],
            }
            if reader.section_role(section) != "experiment":
                continue
            snippets = extract_snippets(
                table["text"],
                ASPECTS[aspect]["keywords"],
                limit=1,
                fallback_first=1,
                exclude_keywords=ASPECTS[aspect].get("exclude", ()),
            )
            for snippet in snippets:
                evidence.append(
                    {
                        "text": snippet["text"],
                        "matched_terms": list(snippet.get("matched") or []),
                        "section_id": section["section_id"],
                        "section_title": section["section_title"],
                        "section_number": section["section_number"],
                        "page_start": section["page_start"],
                        "page_end": section["page_end"],
                        "citation": _citation(
                            reader.title,
                            section["section_title"],
                            section["page_start"],
                            section["page_end"],
                        ),
                        "kind": "table",
                    }
                )
        return evidence

    def _extract_aspect(
        self,
        reader: DocumentReader,
        aspect: str,
        *,
        max_chars_per_section: int,
    ) -> dict[str, Any]:
        rule = ASPECTS[aspect]
        evidence: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for section in self._ordered_sections(reader, rule):
            snippets = extract_snippets(
                section["text"][:max_chars_per_section],
                rule["keywords"],
                limit=2,
                fallback_first=1 if aspect in {"problem", "method"} else 0,
                exclude_keywords=rule.get("exclude", ()),
            )
            for snippet in snippets:
                key = (str(snippet.get("text") or ""), section["section_id"])
                if key in seen:
                    continue
                seen.add(key)
                evidence.append(
                    {
                        "text": snippet["text"],
                        "matched_terms": list(snippet.get("matched") or []),
                        "section_id": section["section_id"],
                        "section_title": section["section_title"],
                        "section_number": section["section_number"],
                        "page_start": section["page_start"],
                        "page_end": section["page_end"],
                        "citation": _citation(
                            reader.title,
                            section["section_title"],
                            section["page_start"],
                            section["page_end"],
                        ),
                        "kind": "text",
                    }
                )
            if len(evidence) >= 2:
                break

        if len(evidence) < 2:
            for item in self._table_evidence(reader, aspect):
                key = (str(item.get("text") or ""), item["section_id"])
                if key in seen:
                    continue
                seen.add(key)
                evidence.append(item)

        evidence = evidence[:3]
        status = (
            "not_reported"
            if not evidence
            else "conflict"
            if _has_conflict(evidence)
            else "supported"
        )
        return {
            "status": status,
            "summary": _cell_summary(evidence),
            "evidence": evidence,
            "evidence_count": len(evidence),
            "polarity": _evidence_polarity(evidence),
            "citations": list(dict.fromkeys(item["citation"] for item in evidence)),
            "confidence": round(min(1.0, len(evidence) / 2), 2),
        }

    @staticmethod
    def _row_conflict(
        aspect: str,
        cells: list[dict[str, Any]],
        documents: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """跨文献冲突：同一维度上不同文献给出相反方向的结果。"""
        if aspect not in _DIRECTIONAL_ASPECTS:
            return None
        positive = [cell for cell in cells if cell.get("polarity") == 1]
        negative = [cell for cell in cells if cell.get("polarity") == -1]
        if not positive or not negative:
            return None
        titles = {document["doc_hash"]: document["title"] for document in documents}
        return {
            "aspect": aspect,
            "label": ASPECTS[aspect]["label"],
            "positive_docs": [
                {"doc_hash": cell["doc_hash"], "title": titles.get(cell["doc_hash"], "")}
                for cell in positive
            ],
            "negative_docs": [
                {"doc_hash": cell["doc_hash"], "title": titles.get(cell["doc_hash"], "")}
                for cell in negative
            ],
            "reason": f"{len(positive)} 篇给出正向结果，{len(negative)} 篇给出负向结果。",
        }

    def run(
        self,
        doc_ids: list[str],
        *,
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
    ) -> dict[str, Any]:
        hashes: list[str] = []
        for value in doc_ids or []:
            hash_value = normalize_doc_hash(value)
            if hash_value not in hashes:
                hashes.append(hash_value)
        if len(hashes) < 2:
            raise ValueError("对比至少需要两篇不同文献")
        if len(hashes) > 5:
            raise ValueError("单次对比最多支持 5 篇文献")

        selected_aspects = [str(item).strip().lower() for item in (aspects or [])]
        explicitly_selected = bool(selected_aspects)
        if selected_aspects:
            invalid = [item for item in selected_aspects if item not in ASPECTS]
            if invalid:
                raise ValueError(f"未知对比维度：{', '.join(invalid)}")
            selected_aspects = list(dict.fromkeys(selected_aspects))
        else:
            selected_aspects = list(ASPECTS.keys())

        question_focus = self._question_aspect_order(question)
        if not explicitly_selected and question_focus:
            selected_aspects = question_focus + [
                aspect for aspect in selected_aspects if aspect not in question_focus
            ]

        readers = [self._reader(doc_id) for doc_id in hashes]
        documents = [
            {
                "doc_hash": reader.doc_hash,
                "title": reader.title,
                "year": reader.year,
                "section_count": len(reader.sections),
                "element_count": len(reader.elements),
            }
            for reader in readers
        ]
        rows: list[dict[str, Any]] = []
        counts = {"supported": 0, "not_reported": 0, "conflict": 0}
        for aspect in selected_aspects:
            cells = []
            for reader in readers:
                cell = self._extract_aspect(
                    reader,
                    aspect,
                    max_chars_per_section=max_chars_per_section,
                )
                counts[cell["status"]] += 1
                cells.append({"doc_hash": reader.doc_hash, **cell})
            row_conflict = self._row_conflict(aspect, cells, documents)
            supported_count = sum(1 for cell in cells if cell["status"] == "supported")
            row_status = (
                "conflict"
                if row_conflict
                else "supported"
                if supported_count >= 2
                else "partial"
                if supported_count == 1
                else "insufficient"
            )
            rows.append(
                {
                    "aspect": aspect,
                    "label": ASPECTS[aspect]["label"],
                    "status": row_status,
                    "supported_docs": supported_count,
                    "conflict": row_conflict,
                    "cells": cells,
                }
            )

        supported_rows = [row for row in rows if row["status"] == "supported"]
        missing_cells = [
            {"aspect": row["aspect"], "doc_hash": cell["doc_hash"], "title": reader.title}
            for row in rows
            for cell, reader in zip(row["cells"], readers, strict=False)
            if cell["status"] == "not_reported"
        ]
        conflict_cells = [
            {"aspect": row["aspect"], "doc_hash": cell["doc_hash"], "title": reader.title}
            for row in rows
            for cell, reader in zip(row["cells"], readers, strict=False)
            if cell["status"] == "conflict"
        ]
        conflict_aspects = [row["conflict"] for row in rows if row["conflict"]]

        markdown = self._markdown(
            documents,
            rows,
            supported_rows,
            missing_cells,
            conflict_cells,
            conflict_aspects,
            question=question,
        )
        total_cells = len(rows) * len(readers)
        has_evidence = any(cell["status"] != "not_reported" for row in rows for cell in row["cells"])
        return {
            "agent": "comparison",
            "question": question,
            "question_focus_aspects": question_focus,
            "documents": documents,
            "aspects": selected_aspects,
            "rows": rows,
            "coverage": counts,
            "coverage_ratio": round(counts["supported"] / total_cells, 2) if total_cells else 0.0,
            "evidence_count": sum(cell["evidence_count"] for row in rows for cell in row["cells"]),
            "supported_aspects": [row["aspect"] for row in supported_rows],
            "missing_cells": missing_cells,
            "conflict_cells": conflict_cells,
            "conflict_aspects": conflict_aspects,
            "synthesis_markdown": markdown,
            "status": (
                "insufficient" if not has_evidence else "partial" if missing_cells or conflict_cells or conflict_aspects else "complete"
            ),
        }

    @staticmethod
    def _markdown(
        documents: list[dict[str, Any]],
        rows: list[dict[str, Any]],
        supported_rows: list[dict[str, Any]],
        missing_cells: list[dict[str, Any]],
        conflict_cells: list[dict[str, Any]],
        conflict_aspects: list[dict[str, Any]],
        *,
        question: str = "",
    ) -> str:
        lines = ["# 多文献对比矩阵", ""]
        if question:
            lines.extend([f"> 本次关注：{question}", ""])
        lines.append("## 文献")
        for document in documents:
            year = f"（{document['year']}）" if document.get("year") else ""
            lines.append(f"- {document['title']}{year}")
        lines.append("")
        lines.append("## 可比结论")
        if not supported_rows:
            lines.append("- 没有任一维度在至少两篇文献中都找到直接证据。")
        for row in supported_rows:
            cells = [cell for cell in row["cells"] if cell["status"] == "supported"]
            parts = []
            for cell in cells:
                title = next(
                    item["title"] for item in documents if item["doc_hash"] == cell["doc_hash"]
                )
                parts.append(f"{title}：{cell['summary']}")
            lines.append(f"- {row['label']}：" + "；".join(parts))
        lines.append("")
        lines.append("## 未报告")
        if not missing_cells:
            lines.append("- 无")
        else:
            for item in missing_cells:
                lines.append(f"- {item['title']} 未报告 {ASPECTS[item['aspect']]['label']}。")
        lines.append("")
        lines.append("## 跨文献冲突")
        if not conflict_aspects:
            lines.append("- 未检测到不同文献之间的方向性冲突。")
        else:
            for item in conflict_aspects:
                positive = "、".join(doc["title"] for doc in item["positive_docs"])
                negative = "、".join(doc["title"] for doc in item["negative_docs"])
                lines.append(f"- {item['label']}：{positive} 为正向，{negative} 为负向。")
        lines.append("")
        lines.append("## 冲突")
        if not conflict_cells:
            lines.append("- 未检测到方向相反的原文证据。")
        else:
            for item in conflict_cells:
                lines.append(
                    f"- {item['title']} 在 {ASPECTS[item['aspect']]['label']} 上存在相反表述。"
                )
        lines.append("")
        lines.append(
            "> 以上只使用索引章节/表格中的原文片段；未报告不等于该文献没有做，只表示当前索引未检索到直接证据。"
        )
        return "\n".join(lines).strip()
