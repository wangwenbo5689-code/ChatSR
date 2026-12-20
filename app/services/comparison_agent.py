"""对比 Agent：把多篇论文的章节证据填成可核验的对比矩阵。

矩阵不是让模型自由发挥，而是逐篇、逐维度读取真实章节与表格：

1. 每篇论文定位摘要/引言、Method、Experiments/Results、Limitations/Discussion；
2. 按维度关键词抽取原文句子或表格片段；
3. 每个单元格标记 `supported / not_reported / conflict`；
4. 汇总可比结论、缺失维度和冲突点，并保留章节、页码和原文。

检测不到证据的维度保持“未报告”，不会用同一切面或模型常识填充。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.llm_factory import bind_llm_temperature, is_fatal_llm_error
from app.core.skill_registry import append_skill_prompt
from app.services.comparison_agent_agentic import AgenticComparisonAgent
from app.services.reading_agent import (
    DocumentReader,
    _citation,
    _clean_text,
    _message_text,
    _parse_json_object,
    extract_snippets,
    normalize_doc_hash,
)

COMPARISON_LLM_SYSTEM_PROMPT = """你是严谨的科研文献横向对比助手。你会收到多篇论文在若干对比维度下已核验的原文证据，以及关键实验表格的完整 Markdown。

硬性纪律：
1. 只能依据给定的原文证据与表格归纳，严禁使用外部记忆补全未给出的数值、数据集或结论；
2. 证据中标记为 not_reported 的单元格绝对不要编造摘要；
3. 保留具体模型名、数据集、指标名称与原始数值，区分“越低越优”（如 FID/PPL/Error/Latency）与“越高越优”（如 BLEU/Accuracy）；严禁出现未解释的裸编号（如“式(12)”“表2”“[1]”）；
4. 区分“不同数据集/设置下的互补表现”与“同一机制/设定下的真实学术矛盾”，明确写出各自适用边界；
5. 使用简洁专业的简体中文输出一个合法 JSON 对象，不要 Markdown 代码块、不要多余说明：
{
  "cell_summaries": {
    "<aspect_key>": {
      "<doc_hash>": "1-2句中文要点（不超过120字，保留关键术语与数值）"
    }
  },
  "synthesis_markdown": "## 横向对比结论\\n...（先给一张简洁的 Markdown 对比总表，再按维度分点横向比较核心差异、优势边界、互补性与真实矛盾，给出明确论文名）"
}"""

COMPARISON_STREAM_SYSTEM_PROMPT = """你是严谨的科研文献横向对比助手。你会收到多篇论文在若干对比维度下已核验的原文证据，以及关键实验表格的完整 Markdown。

硬性纪律：
1. 只能依据给定的原文证据与表格归纳，严禁使用外部记忆补全未给出的数值、数据集或结论；
2. 证据中标记为 not_reported 的单元格必须明确说明“该文献在当前索引中未报告”，绝不编造；
3. 保留具体模型名、数据集、指标名称与原始数值，区分“越低越优”（如 FID/PPL/Error/Latency）与“越高越优”（如 BLEU/Accuracy）；严禁出现未解释的裸编号（如“式(12)”“表2”“[1]”），涉及公式或表格直接写出含义或数字；
4. 区分“不同数据集/设置下的互补表现”与“同一机制/设定下的真实学术矛盾”，明确写出各自适用边界；
5. 直接使用清晰专业的简体中文 Markdown 输出横向对比结论：先给出一张紧凑的 Markdown 横向总览表，再按维度分点比较核心差异、优势边界、互补性与冲突点（并点明论文标题），不要包裹在 JSON 或代码块中。"""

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


_LOWER_IS_BETTER_RE = re.compile(
    r"\b(?:lower|reduce[ds]?|reduc(?:ing|tion)|decrease[ds]?|smaller|less|drop(?:s|ped)?|minimiz(?:e|es|ed|ing))\b"
    r"[^.;\n]{0,40}"
    r"\b(?:fid|perplexity|ppl|error|loss|wer|cer|mse|mae|rmse|nll|bpd|bits/dim|latency|cost|memory|flops|variance|hallucination)\b"
    r"|(?:降低|减少|更低|下降)[^。；\n]{0,16}(?:误差|损失|困惑度|延迟|开销|显存|幻觉|fid|perplexity|error|loss|wer|cer)",
    re.IGNORECASE,
)


def _sentence_polarity(text: str) -> int:
    """判定单条结果证据的极性，区分“越低越优”指标（如 lower FID / lower error）。"""
    lowered = str(text or "").lower()
    positive = any(marker in lowered for marker in _POSITIVE_MARKERS)
    negative = any(marker in lowered for marker in _NEGATIVE_MARKERS)
    if _LOWER_IS_BETTER_RE.search(lowered):
        positive = True
        # 如果负向词仅仅来自 lower/decrease 这类“指标越低越好”的修饰，不视为负向结果。
        strict_negative = (
            "underperform",
            "worse",
            "fail",
            "cannot",
            "不如",
            "低于",
            "失败",
        )
        negative = any(marker in lowered for marker in strict_negative)
    if positive and not negative:
        return 1
    if negative and not positive:
        return -1
    return 0


def _has_conflict(evidence: list[dict[str, Any]]) -> bool:
    """只在不同证据句出现相反方向时才标记冲突，避免单词表误判。"""
    if len(evidence) < 2:
        return False
    polarities = [
        polarity
        for item in evidence
        if (polarity := _sentence_polarity(str(item.get("text") or ""))) != 0
    ]
    return bool(polarities) and min(polarities) < 0 < max(polarities)


def _evidence_polarity(evidence: list[dict[str, Any]]) -> int:
    """返回证据的整体方向：正向 1、负向 -1、混合或中性 0。"""
    polarities = {
        polarity
        for item in evidence
        if (polarity := _sentence_polarity(str(item.get("text") or ""))) != 0
    }
    if polarities == {1}:
        return 1
    if polarities == {-1}:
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


_CUSTOM_ASPECT_RULES: tuple[dict[str, Any], ...] = (
    {
        "aspect": "custom_efficiency",
        "label": "复杂度与效率",
        "triggers": ("复杂度", "显存", "延迟", "速度", "算力", "开销", "效率", "complexity", "latency", "memory", "flops", "throughput", "speed"),
        "keywords": ("complexity", "o(n", "flops", "latency", "memory", "vram", "throughput", "runtime", "inference time", "parameter", "复杂度", "显存", "延迟", "吞吐", "开销"),
    },
    {
        "aspect": "custom_ablation",
        "label": "消融实验",
        "triggers": ("消融", "ablation", "组件贡献"),
        "keywords": ("ablation", "w/o", "without", "variant", "component", "消融"),
    },
    {
        "aspect": "custom_generalization",
        "label": "泛化性与鲁棒性",
        "triggers": ("泛化", "迁移", "鲁棒", "零样本", "跨域", "generalization", "robust", "zero-shot", "transfer"),
        "keywords": ("generaliz", "zero-shot", "out-of-distribution", "ood", "robust", "transfer", "cross-domain", "泛化", "鲁棒", "迁移"),
    },
)


class ComparisonAgent:
    def __init__(self, retriever: Any, llm: Any = None):
        self.retriever = retriever
        self.llm = llm

    def _bound_llm(self):
        """对比综合统一使用低温（0.1），保证跨表数字与引用准确。"""
        return bind_llm_temperature(self.llm, 0.1)

    @staticmethod
    def _detect_custom_aspects(question: str) -> list[dict[str, Any]]:
        """当用户提问涉及默认 6 维之外的维度（如复杂度/消融/泛化）时，动态追加自定义维度。"""
        lowered = str(question or "").lower()
        if not lowered:
            return []
        matched: list[dict[str, Any]] = []
        for rule in _CUSTOM_ASPECT_RULES:
            if any(tok in lowered for tok in rule["triggers"]):
                matched.append(rule)
            if len(matched) >= 2:
                break
        return matched

    @staticmethod
    def _collect_full_tables(readers: list[DocumentReader]) -> dict[str, list[dict[str, Any]]]:
        """收集每篇文献的关键实验表格完整 Markdown（最多 2 张表、每张不超过 1200 字）。"""
        doc_tables: dict[str, list[dict[str, Any]]] = {}
        for reader in readers:
            items = reader.read_table_or_figure(max_items=6).get("tables") or []
            picked: list[dict[str, Any]] = []
            for table in items:
                text = str(table.get("text") or "").strip()
                if not text:
                    continue
                picked.append(
                    {
                        "section_title": table.get("section_title") or "",
                        "page": table.get("page") or "?",
                        "text": text[:1200],
                    }
                )
                if len(picked) >= 2:
                    break
            if picked:
                doc_tables[reader.doc_hash] = picked
        return doc_tables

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
    def _question_bonus_keywords(question: str) -> tuple[str, ...]:
        """从用户对比提问中提取中英文特征词，用于给维度内相关原文句加权排序。"""
        text = str(question or "").strip().lower()
        if not text:
            return ()
        terms: list[str] = []
        seen: set[str] = set()
        for token in re.findall(r"[a-z0-9][a-z0-9_.-]{2,}|[\u4e00-\u9fff]{2,}", text):
            if token in {"什么", "哪些", "如何", "怎么", "对比", "比较", "差异", "区别", "论文", "文献"}:
                continue
            if token not in seen:
                seen.add(token)
                terms.append(token)
            if len(terms) >= 8:
                break
        return tuple(terms)

    @staticmethod
    def _table_evidence(
        reader: DocumentReader,
        aspect: str,
        *,
        boost_keywords: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        tables = reader.read_table_or_figure(max_items=6)["tables"]
        evidence: list[dict[str, Any]] = []
        allowed_roles = {
            "method": {"method"},
            "data": {"experiment"},
            "metric": {"experiment"},
            "result": {"experiment"},
        }.get(aspect)
        if not allowed_roles:
            return evidence
        for table in tables:
            section = reader.find_section(table["section_id"]) or {
                "section_id": table["section_id"],
                "section_title": table["section_title"],
                "section_number": "",
                "page_start": table["page"],
                "page_end": table["page"],
            }
            if reader.section_role(section) not in allowed_roles:
                continue
            snippets = extract_snippets(
                table["text"],
                ASPECTS[aspect]["keywords"],
                limit=1,
                fallback_first=1 if aspect != "method" else 0,
                exclude_keywords=ASPECTS[aspect].get("exclude", ()),
                boost_keywords=boost_keywords,
            )
            for snippet in snippets:
                table_page = table.get("page") or section["page_start"]
                evidence.append(
                    {
                        "doc_hash": reader.doc_hash,
                        "text": snippet["text"],
                        "matched_terms": list(snippet.get("matched") or []),
                        "section_id": section["section_id"],
                        "section_title": section["section_title"],
                        "section_number": section["section_number"],
                        "page_start": table_page,
                        "page_end": table_page or section["page_end"],
                        "citation": _citation(
                            reader.title,
                            section["section_title"],
                            table_page or 0,
                            table_page or section["page_end"] or 0,
                        ),
                        "kind": "table",
                        "bboxes": list(table.get("bboxes") or []),
                    }
                )
        return evidence

    @staticmethod
    def _build_text_evidence(
        reader: DocumentReader,
        section: dict[str, Any],
        snippet: dict[str, Any],
    ) -> dict[str, Any]:
        loc_page, loc_bboxes = reader.find_evidence_location(
            section["section_id"], snippet["text"]
        )
        page_start = loc_page or section["page_start"]
        page_end = loc_page or section["page_end"]
        return {
            "doc_hash": reader.doc_hash,
            "text": snippet["text"],
            "matched_terms": list(snippet.get("matched") or []),
            "section_id": section["section_id"],
            "section_title": section["section_title"],
            "section_number": section["section_number"],
            "page_start": page_start,
            "page_end": page_end,
            "citation": _citation(
                reader.title,
                section["section_title"],
                page_start or 0,
                page_end or 0,
            ),
            "kind": "text",
            "bboxes": loc_bboxes,
        }

    def _extract_aspect(
        self,
        reader: DocumentReader,
        aspect: str,
        *,
        max_chars_per_section: int,
        boost_keywords: tuple[str, ...] = (),
        custom_rule: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rule = custom_rule or ASPECTS[aspect]
        evidence: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        if custom_rule is None:
            for section in self._ordered_sections(reader, rule):
                snippets = extract_snippets(
                    section["text"][:max_chars_per_section],
                    rule["keywords"],
                    limit=2,
                    fallback_first=1 if aspect in {"problem", "method"} else 0,
                    exclude_keywords=rule.get("exclude", ()),
                    boost_keywords=boost_keywords,
                )
                for snippet in snippets:
                    key = (str(snippet.get("text") or ""), section["section_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    evidence.append(self._build_text_evidence(reader, section, snippet))
                if len(evidence) >= 2:
                    break

            if len(evidence) < 2:
                for item in self._table_evidence(reader, aspect, boost_keywords=boost_keywords):
                    key = (str(item.get("text") or ""), item["section_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    evidence.append(item)

        # 缺口补读：若常规章节角色未命中或为自定义维度，扫描全篇非噪声章节与全部表格（不盲取首句）
        if not evidence:
            for section in reader.sections:
                if section.get("is_noise_section"):
                    continue
                snippets = extract_snippets(
                    section["text"][:max_chars_per_section],
                    rule["keywords"],
                    limit=2,
                    fallback_first=0,
                    exclude_keywords=rule.get("exclude", ()),
                    boost_keywords=boost_keywords,
                )
                for snippet in snippets:
                    key = (str(snippet.get("text") or ""), section["section_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    evidence.append(self._build_text_evidence(reader, section, snippet))
                if len(evidence) >= 2:
                    break

        if len(evidence) < 2:
            for table in reader.read_table_or_figure(max_items=6).get("tables") or []:
                snippets = extract_snippets(
                    table["text"],
                    rule["keywords"],
                    limit=1,
                    fallback_first=0,
                    exclude_keywords=rule.get("exclude", ()),
                    boost_keywords=boost_keywords,
                )
                for snippet in snippets:
                    key = (str(snippet.get("text") or ""), table["section_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    table_page = table.get("page") or 0
                    evidence.append(
                        {
                            "doc_hash": reader.doc_hash,
                            "text": snippet["text"],
                            "matched_terms": list(snippet.get("matched") or []),
                            "section_id": table["section_id"],
                            "section_title": table["section_title"],
                            "section_number": "",
                            "page_start": table_page,
                            "page_end": table_page,
                            "citation": _citation(
                                reader.title,
                                table["section_title"],
                                table_page,
                                table_page,
                            ),
                            "kind": "table",
                            "bboxes": list(table.get("bboxes") or []),
                        }
                    )
                if len(evidence) >= 2:
                    break

        # 若字面/表格仍无命中且检索器支持单篇向量检索，用语义检索补捞跨语言/同义词证据
        if not evidence:
            retrieve_fn = getattr(reader.retriever, "retrieve_child_candidates", None)
            if callable(retrieve_fn):
                semantic_query = " ".join(
                    [str(rule.get("label") or aspect), *list(boost_keywords)[:4]]
                ).strip()
                try:
                    hits = retrieve_fn(
                        semantic_query,
                        topn=2,
                        allowed_doc_hashes={reader.doc_hash},
                    )
                except Exception:
                    hits = []
                for hit in hits or []:
                    hit_text = _clean_text(getattr(hit, "text", "") or "")
                    if not hit_text:
                        continue
                    meta = getattr(hit, "metadata", None) or {}
                    sec_id = str(meta.get("section_id") or "")
                    sec_title = str(meta.get("section_title") or "")
                    page = meta.get("page") or meta.get("page_start") or 0
                    evidence.append(
                        {
                            "doc_hash": reader.doc_hash,
                            "text": hit_text[:400],
                            "matched_terms": ["semantic"],
                            "section_id": sec_id,
                            "section_title": sec_title,
                            "section_number": "",
                            "page_start": page,
                            "page_end": page,
                            "citation": _citation(reader.title, sec_title, page or 0, page or 0),
                            "kind": "table" if "table" in str(meta.get("element_type") or "") else "text",
                            "bboxes": [],
                        }
                    )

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

    def _extract_matrix(
        self,
        doc_ids: list[str],
        *,
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
    ) -> tuple[dict[str, Any], bool]:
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

        custom_rules: dict[str, dict[str, Any]] = {}
        if not explicitly_selected and question:
            for crule in self._detect_custom_aspects(question):
                custom_rules[crule["aspect"]] = crule
                if crule["aspect"] not in selected_aspects:
                    selected_aspects.insert(0, crule["aspect"])
        aspect_labels = {k: v["label"] for k, v in ASPECTS.items()}
        for k, crule in custom_rules.items():
            aspect_labels[k] = crule["label"]

        if len(hashes) > 1:
            with ThreadPoolExecutor(max_workers=min(len(hashes), 5)) as pool:
                readers = list(pool.map(self._reader, hashes))
        else:
            readers = [self._reader(doc_id) for doc_id in hashes]
        boost_keywords = self._question_bonus_keywords(question)
        doc_tables = self._collect_full_tables(readers)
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
        def _extract_for_reader(args: tuple[DocumentReader, str]) -> tuple[str, str, dict[str, Any]]:
            rdr, asp = args
            return rdr.doc_hash, asp, self._extract_aspect(
                rdr,
                asp,
                max_chars_per_section=max_chars_per_section,
                boost_keywords=boost_keywords,
                custom_rule=custom_rules.get(asp),
            )

        tasks = [(r, aspect) for aspect in selected_aspects for r in readers]
        if len(tasks) > 1:
            workers = min(8, max(2, len(readers) * 2))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flat_results = list(pool.map(_extract_for_reader, tasks))
        else:
            flat_results = [_extract_for_reader(t) for t in tasks]

        by_aspect: dict[str, dict[str, dict[str, Any]]] = {asp: {} for asp in selected_aspects}
        for doc_hash, asp, cell in flat_results:
            by_aspect[asp][doc_hash] = cell

        for aspect in selected_aspects:
            extracted = [(r.doc_hash, by_aspect[aspect][r.doc_hash]) for r in readers]
            cells = []
            for doc_hash, cell in extracted:
                counts[cell["status"]] += 1
                cells.append({"doc_hash": doc_hash, **cell})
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
                    "label": aspect_labels.get(aspect, aspect),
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

        extractive_markdown = self._markdown(
            documents,
            rows,
            supported_rows,
            missing_cells,
            conflict_cells,
            conflict_aspects,
            question=question,
            aspect_labels=aspect_labels,
        )
        total_cells = len(rows) * len(readers)
        has_evidence = any(
            cell["status"] != "not_reported" for row in rows for cell in row["cells"]
        )
        base_result = {
            "agent": "comparison",
            "synthesis_mode": "extractive",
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
            "synthesis_markdown": extractive_markdown,
            "status": (
                "insufficient"
                if not has_evidence
                else "partial"
                if missing_cells or conflict_cells or conflict_aspects
                else "complete"
            ),
        }
        return base_result, has_evidence, doc_tables

    @staticmethod
    def _build_evidence_prompt(
        documents: list[dict[str, Any]],
        rows: list[dict[str, Any]],
        *,
        question: str = "",
        doc_tables: dict[str, list[dict[str, Any]]] | None = None,
    ) -> str:
        doc_titles = {doc["doc_hash"]: doc["title"] for doc in documents}
        blocks = ["# 待对比文献"]
        for doc in documents:
            year = f"（{doc['year']}）" if doc.get("year") else ""
            blocks.append(f"- {doc['doc_hash']} | {doc['title']}{year}")
        if question:
            blocks.append(f"\n用户关注问题：{question}")

        for row in rows:
            blocks.append(f"\n## 维度：{row['label']} ({row['aspect']})")
            for cell in row["cells"]:
                doc_hash = cell["doc_hash"]
                title = doc_titles.get(doc_hash, doc_hash)
                if cell["status"] == "not_reported":
                    blocks.append(f"- {doc_hash} ({title}): not_reported")
                    continue
                snippets = [
                    f"{item.get('text', '')[:320]}（{item.get('section_title', '')} p.{item.get('page_start', '?')}）"
                    for item in (cell.get("evidence") or [])[:3]
                ]
                blocks.append(
                    f"- {doc_hash} ({title}) [{cell['status']}]: " + " | ".join(snippets)
                )
        if doc_tables:
            blocks.append("\n# 完整实验表格补充（用于精确核对数值与消融）")
            for doc in documents:
                tables = doc_tables.get(doc["doc_hash"]) or []
                for idx, tbl in enumerate(tables, 1):
                    blocks.append(
                        f"## {doc['title']} · 表{idx}（{tbl['section_title']} p.{tbl['page']}）\n{tbl['text']}"
                    )
        return "\n".join(blocks)

    def run(
        self,
        doc_ids: list[str],
        *,
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
        skill_prompt: str | None = None,
        use_agentic: bool = True,
    ) -> dict[str, Any]:
        # --- 优先走 AgenticComparisonAgent（LLM 自主工具循环）---
        if use_agentic and self.llm is not None:
            try:
                agentic = AgenticComparisonAgent(self.retriever, self.llm)
                agentic_result = agentic.run(doc_ids, question=question)
                # Agentic 成功时，仍然生成一个矩阵作为补充视图
                base_result, has_evidence, doc_tables = self._extract_matrix(
                    doc_ids, aspects=aspects, question=question,
                    max_chars_per_section=max_chars_per_section,
                )
                agentic_result["matrix"] = base_result
                agentic_result["skill_prompt"] = skill_prompt
                return agentic_result
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"AgenticComparisonAgent 失败，回退确定性矩阵：{exc}")

        # --- 回退路径：确定性矩阵 + LLM 综合（现有逻辑不变）---
        result, has_evidence, doc_tables = self._extract_matrix(
            doc_ids,
            aspects=aspects,
            question=question,
            max_chars_per_section=max_chars_per_section,
        )
        if self.llm is not None and has_evidence:
            llm_markdown = self._synthesize_with_llm(
                result["documents"],
                result["rows"],
                question=question,
                doc_tables=doc_tables,
                skill_prompt=skill_prompt,
            )
            if llm_markdown:
                result["synthesis_markdown"] = llm_markdown
                result["synthesis_mode"] = "llm"
        return result

    @staticmethod
    def _build_boundary_footer(
        missing_cells: list[dict[str, Any]],
        aspect_labels: dict[str, str] | None = None,
    ) -> str:
        """在 LLM 综合结论末尾追加可核验的未报告维度边界，防止遗漏或幻觉。"""
        base = "\n\n---\n以上对比结论严格基于已索引章节与表格中的原文证据归纳，未报告维度已显式标注。"
        if not missing_cells:
            return base
        labels = aspect_labels or {k: v["label"] for k, v in ASPECTS.items()}
        by_doc: dict[str, list[str]] = {}
        for item in missing_cells:
            title = str(item.get("title") or item.get("doc_hash") or "").strip()
            asp_label = labels.get(str(item.get("aspect") or ""), str(item.get("aspect") or ""))
            if title and asp_label:
                by_doc.setdefault(title, []).append(asp_label)
        notes = [f"{title} 未报告 {'、'.join(dict.fromkeys(asps))}" for title, asps in list(by_doc.items())[:4]]
        if not notes:
            return base
        return base + f"\n\n> 未报告维度核验边界：{'；'.join(notes)}。"

    def stream_run(
        self,
        doc_ids: list[str],
        *,
        aspects: list[str] | None = None,
        question: str = "",
        max_chars_per_section: int = 2400,
        skill_prompt: str | None = None,
        use_agentic: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """流式对比：优先 LLM 自主工具循环（Agentic），失败回退确定性矩阵 + LLM 综合。"""
        # --- 优先尝试 AgenticComparisonAgent ---
        agentic_succeeded = False
        agentic_result: dict[str, Any] | None = None
        if use_agentic and self.llm is not None:
            try:
                agentic = AgenticComparisonAgent(self.retriever, self.llm)
                agentic_result = agentic.run(doc_ids, question=question)
                agentic_succeeded = True
            except Exception as exc:  # noqa: BLE001
                if is_fatal_llm_error(exc):
                    raise
                logger.warning(f"AgenticComparisonAgent 失败，回退矩阵流式：{exc}")

        # --- 确定性矩阵仍然生成（秒级补充视图，永远可用）---
        base_result, has_evidence, doc_tables = self._extract_matrix(
            doc_ids,
            aspects=aspects,
            question=question,
            max_chars_per_section=max_chars_per_section,
        )
        extractive_markdown = base_result["synthesis_markdown"]
        use_llm = self.llm is not None and has_evidence

        matrix_payload = dict(base_result)
        if agentic_succeeded:
            # Agentic 成功：矩阵里不填 synthesis_markdown（主分析来自 agentic_result）
            matrix_payload["synthesis_markdown"] = ""
            matrix_payload["synthesis_mode"] = "agentic"
        elif use_llm:
            matrix_payload["synthesis_markdown"] = ""
            matrix_payload["synthesis_mode"] = "llm"
        yield {"type": "matrix", "data": matrix_payload}

        # --- Agentic 成功：输出完整 agentic_result ---
        if agentic_succeeded and agentic_result is not None:
            yield {"type": "agentic_result", "data": agentic_result}
            yield {
                "type": "done",
                "synthesis_mode": "agentic",
                "synthesis_markdown": agentic_result.get("analysis_markdown") or "",
                "agentic_result": agentic_result,
            }
            return

        # --- 回退：现有 LLM 综合流式逻辑（完全不变）---
        if not use_llm:
            yield {
                "type": "done",
                "synthesis_mode": "extractive",
                "synthesis_markdown": extractive_markdown,
            }
            return

        prompt_text = self._build_evidence_prompt(
            base_result["documents"], base_result["rows"], question=question, doc_tables=doc_tables
        )
        sys_prompt = append_skill_prompt(COMPARISON_STREAM_SYSTEM_PROMPT, skill_prompt)
        messages = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=prompt_text),
        ]
        llm_client = self._bound_llm() or self.llm
        chunks: list[str] = []
        try:
            if hasattr(llm_client, "stream"):
                for part in llm_client.stream(messages):
                    piece = _message_text(part)
                    if piece:
                        chunks.append(piece)
                        yield {"type": "delta", "content": piece}
            else:
                response = llm_client.invoke(messages)
                piece = _message_text(response)
                if piece:
                    chunks.append(piece)
                    yield {"type": "delta", "content": piece}
        except Exception as exc:  # noqa: BLE001
            if is_fatal_llm_error(exc):
                raise
            logger.warning(f"对比 Agent 流式综合失败，回退确定性抽取模式：{exc}")
            chunks.clear()

        full_text = "".join(chunks).strip()
        if not full_text:
            yield {
                "type": "done",
                "synthesis_mode": "extractive",
                "synthesis_markdown": extractive_markdown,
            }
            return

        footer = self._build_boundary_footer(base_result.get("missing_cells") or [])
        yield {"type": "delta", "content": footer}
        yield {
            "type": "done",
            "synthesis_mode": "llm",
            "synthesis_markdown": full_text + footer,
        }

    def _synthesize_with_llm(
        self,
        documents: list[dict[str, Any]],
        rows: list[dict[str, Any]],
        *,
        question: str = "",
        doc_tables: dict[str, list[dict[str, Any]]] | None = None,
        skill_prompt: str | None = None,
    ) -> str:
        """基于已抽取的真实原文证据与表格调用 LLM 生成中文单元格要点与横向深度综合结论；失败时静默回退抽取式。"""
        prompt_text = self._build_evidence_prompt(
            documents, rows, question=question, doc_tables=doc_tables
        )
        llm_client = self._bound_llm() or self.llm
        sys_prompt = append_skill_prompt(COMPARISON_LLM_SYSTEM_PROMPT, skill_prompt)
        try:
            response = llm_client.invoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=prompt_text),
                ]
            )
            data = _parse_json_object(_message_text(response))
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"对比 Agent LLM 综合失败，回退确定性抽取模式：{exc}")
            return ""
        if not isinstance(data, dict):
            return ""

        cell_summaries = data.get("cell_summaries")
        if isinstance(cell_summaries, dict):
            for row in rows:
                aspect_map = cell_summaries.get(row["aspect"])
                if not isinstance(aspect_map, dict):
                    continue
                for cell in row["cells"]:
                    # 绝不给 not_reported 单元格填充模型生成的摘要
                    if cell["status"] == "not_reported":
                        continue
                    summary_text = _clean_text(aspect_map.get(cell["doc_hash"]))[:260]
                    if summary_text:
                        cell["summary"] = summary_text

        synthesis = str(data.get("synthesis_markdown") or "").strip()
        if not synthesis:
            return ""
        header = ["# 多文献深度对比", ""]
        if question:
            header.extend([f"> 本次关注：{question}", ""])
        footer = self._build_boundary_footer(
            [
                {"aspect": row["aspect"], "doc_hash": cell["doc_hash"], "title": doc["title"]}
                for row in rows
                for cell, doc in zip(row["cells"], documents, strict=False)
                if cell["status"] == "not_reported"
            ]
        )
        return "\n".join(header) + synthesis + footer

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
        aspect_labels: dict[str, str] | None = None,
    ) -> str:
        labels = aspect_labels or {k: v["label"] for k, v in ASPECTS.items()}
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
                lines.append(
                    f"- {item['title']} 未报告 {labels.get(item['aspect'], item['aspect'])}。"
                )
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
                    f"- {item['title']} 在 {labels.get(item['aspect'], item['aspect'])} 上存在相反表述。"
                )
        lines.append("")
        lines.append(
            "> 以上只使用索引章节/表格中的原文片段；未报告不等于该文献没有做，只表示当前索引未检索到直接证据。"
        )
        return "\n".join(lines).strip()
