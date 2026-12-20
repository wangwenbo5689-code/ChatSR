"""精读 Agent：基于真实章节/元素索引做结构化精读。

它不伪造“阅读过程”，每一步都来自向量库中的章节与元素记录：

1. 读取论文 outline（章节、页码、片段数、表格/图片数量）；
2. 略读摘要/引言/结论，抽取贡献与局限；
3. 定向精读 Method / Experiments，抽取方法步骤、数据集、指标与结果；
4. 读取表格与章节内嵌图片；
5. 输出带章节、页码、原文片段的精读笔记，并保留每一步 trace。

没有证据的类别会明确标为“未报告”，而不是用模型常识补齐。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.core.section_filters import normalize_section_title
from app.core.skill_registry import append_skill_prompt

MAX_SECTION_CHARS = 4000
MAX_SECTION_FOR_RUN = 2400
MAX_EVIDENCE_PER_CATEGORY = 4
MAX_EVIDENCE_TEXT = 1000
MAX_KEY_TERMS = 12
MAX_SUMMARY_CHARS = 3600

SUMMARY_SYSTEM_PROMPT = (
    "你是科研文献精读助手。只能使用用户给出的证据句做归纳，"
    "禁止引入证据之外的常识、数字、结论或作者意图推测。\n"
    "按模块写清晰的中文 Markdown 归纳，每个模块 3-6 条要点，不要同义重复：\n"
    "- 先用 1 句给出该模块的总判断，随后换行用 `- ` 无序列表逐条展开依据（关键术语或小节名可用 `**加粗**`），禁止把整段所有要点挤在同一个段落里；\n"
    "- 方法要写清关键组件、计算方式或公式含义；实验要写清数据集、指标、对比对象与具体数字；\n"
    "- 局限要写清作者承认的限制、适用边界或未来计划；贡献要写清与前人工作的差异。\n"
    "- 所有数学公式、符号、上下标、概率分布与矩阵维度必须使用标准 LaTeX：行内公式写成 `$...$`，关键独立公式单独成段写成 `$$...$$`；"
    "禁止使用纯文本或 Unicode 伪公式（如 `x0~q(x0)`、`∇θ||ε - εθ(...)||²`）。\n"
    "证据里出现的数字、模型名、数据集名、组件名要保留，不要用“效果更好”“有一定提升”这类空话概括。\n"
    "严禁留下未解释的悬空编号（如“式(12)”“简化目标(14)”“表2”），涉及公式或表格时直接写明表达式/含义或具体数值。\n"
    "每句末尾必须标注所依据的证据编号（如 [E2]），无证据支撑的句子不要写；"
    "若某模块证据不足以支撑归纳，该字段输出空字符串。\n"
    "只输出一个 JSON 对象，键为 contributions / method / experiments / limitations，"
    "值为中文 Markdown 字符串（JSON 字符串内的反斜杠需双写为 `\\\\`，如 `\\\\alpha`、`\\\\frac`、`\\\\sqrt`，换行写为 `\\n`），"
    "不要输出 JSON 以外的任何内容。"
)


def _clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


_LATEX_T_COMMANDS = re.compile(r"\t(ext|ilde|au|heta|imes|o\b|op|riangle)")
_MATH_SPAN_RE = re.compile(r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$")


def _repair_latex_control_chars(text: str) -> str:
    """修复模型在 JSON 中未双写反斜杠导致的控制字符损坏（\\b/\\f/\\t）。"""
    repaired = text.replace("\x08", "\\b").replace("\x0c", "\\f")
    return _MATH_SPAN_RE.sub(
        lambda m: _LATEX_T_COMMANDS.sub(r"\\t\1", m.group(0)),
        repaired,
    )


def _clean_markdown_text(value: Any) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _repair_latex_control_chars(text)
    lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", normalized)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _page(value: Any, default: int = 1) -> int:
    try:
        return max(1, int(float(value)))
    except (TypeError, ValueError):
        return default


def _section_number_order(value: Any) -> int:
    match = re.match(r"\s*(\d+)", str(value or ""))
    return int(match.group(1)) if match else 10**6


def normalize_doc_hash(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{32}", text):
        raise ValueError("doc_id 必须是 32 位十六进制文档哈希")
    return text


def _record_doc_hash(meta: dict[str, Any]) -> str:
    value = str(meta.get("doc_hash") or "").strip().lower()
    if value:
        return value
    paper_id = str(meta.get("paper_id") or "").strip().lower()
    if paper_id.endswith("_paper"):
        return paper_id[: -len("_paper")]
    return paper_id


def parse_images(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
    else:
        parsed = value
    if not isinstance(parsed, list):
        return []
    images: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url:
            continue
        images.append(
            {
                "url": url,
                "caption": str(item.get("caption") or item.get("title") or "").strip(),
                "page": _page(item.get("page")),
            }
        )
    return images


def parse_bboxes(raw: Any) -> list[dict[str, Any]]:
    """解析 Chroma metadata 中存储的 Docling PDF 坐标框列表。"""
    parsed = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    boxes: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            page = int(item.get("page") or 0)
            left = float(item["l"])
            top = float(item["t"])
            right = float(item["r"])
            bottom = float(item["b"])
        except (KeyError, TypeError, ValueError):
            continue
        if page <= 0:
            continue
        box: dict[str, Any] = {"page": page, "l": left, "t": top, "r": right, "b": bottom}
        if item.get("coord_origin"):
            box["coord_origin"] = str(item["coord_origin"])
        boxes.append(box)
    return boxes


_ABBREV_DOT_RE = re.compile(
    r"\b(Eqs?|Figs?|Secs?|Tab|Alg|App|Refs?|No|Vol|Ch|Dr|Prof|vs|cf|etc|i\.e|e\.g|et\s+al)\.(?=\s)",
    re.IGNORECASE,
)
_SENTENCE_DOT_PLACEHOLDER = "\u2060"


def split_sentences(text: str) -> list[str]:
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    protected = _ABBREV_DOT_RE.sub(lambda m: m.group(1) + _SENTENCE_DOT_PLACEHOLDER, normalized)
    parts = re.split(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+(?=[A-Z0-9\u4e00-\u9fff])|\n+", protected)
    sentences: list[str] = []
    for part in parts:
        sentence = _clean_text(part.replace(_SENTENCE_DOT_PLACEHOLDER, "."))
        if len(sentence) < 12:
            continue
        if len(sentence) > MAX_EVIDENCE_TEXT:
            sentence = sentence[:MAX_EVIDENCE_TEXT].rstrip() + "…"
        if sentence not in sentences:
            sentences.append(sentence)
    return sentences


def extract_snippets(
    text: str,
    keywords: Iterable[str],
    *,
    limit: int = MAX_EVIDENCE_PER_CATEGORY,
    fallback_first: int = 0,
    exclude_keywords: Iterable[str] = (),
    boost_keywords: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """从章节原文抽取与关键词最相关的句子，保留原句，不做改写。

    ``boost_keywords`` 仅用于对已命中维度的候选句做问题相关性加权，不会在零命中时强行制造证据。
    """
    sentences = split_sentences(text)
    keyword_list = [str(item).lower() for item in keywords if str(item).strip()]
    exclude_list = [str(item).lower() for item in exclude_keywords if str(item).strip()]
    boost_list = [str(item).lower() for item in boost_keywords if str(item).strip()]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, sentence in enumerate(sentences):
        lower = sentence.lower()
        if any(keyword in lower for keyword in exclude_list):
            continue
        matched = []
        score = 0
        for keyword in keyword_list:
            if keyword.startswith("re:"):
                if re.search(keyword[3:], lower, re.IGNORECASE):
                    matched.append(keyword[3:])
                    score += 2
            elif keyword in lower:
                matched.append(keyword)
                score += 2 if len(keyword) >= 4 else 1
        if not matched:
            continue
        for bonus in boost_list:
            if bonus in lower:
                score += 2
        scored.append((score, -index, {"text": sentence, "matched": matched[:4]}))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = [item[2] for item in scored[:limit]]

    if not selected and fallback_first:
        for sentence in sentences[:fallback_first]:
            if any(keyword in sentence.lower() for keyword in exclude_list):
                continue
            selected.append({"text": sentence, "matched": []})
    return selected


def _citation(doc_title: str, section_title: str, page_start: int, page_end: int) -> str:
    pages = f"第 {page_start} 页" if page_end <= page_start else f"第 {page_start}-{page_end} 页"
    return f"{doc_title or '文献'} - {section_title or '未命名章节'}（{pages}）"


def _message_text(response: Any) -> str:
    """兼容 str content 与多段 content 的模型返回。"""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "output_text"):
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


def _escape_invalid_json_backslashes(text: str) -> str:
    """将 JSON 字符串里未双写的 LaTeX 反斜杠（如 \\alpha、\\sqrt）转义为合法反斜杠。"""
    return re.sub(
        r'\\(["\\/bfnrtu])|\\',
        lambda m: m.group(0) if m.group(1) is not None else r"\\",
        text,
    )


def _parse_json_object(raw: str) -> Any:
    """从模型输出中取第一个可解析的 JSON 对象，容忍代码块、前后解释与未转义的 LaTeX 反斜杠。"""
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        snippet = text[index:]
        try:
            value, _ = decoder.raw_decode(snippet)
            if isinstance(value, dict):
                return value
        except ValueError:
            try:
                value, _ = decoder.raw_decode(_escape_invalid_json_backslashes(snippet))
                if isinstance(value, dict):
                    return value
            except ValueError:
                continue
    return None


def _normalize_cite_marks(text: str) -> str:
    return re.sub(r"\[\s*([Ee]\d+)\s*\]", lambda m: f"[{m.group(1).upper()}]", text)


class DocumentReader:
    """单篇论文的真实索引读取器。"""

    def __init__(self, retriever: Any, doc_id: str):
        if retriever is None:
            raise ValueError("向量索引尚未就绪")
        self.retriever = retriever
        self.doc_hash = normalize_doc_hash(doc_id)
        self.paper_meta: dict[str, Any] = {}
        self.sections: list[dict[str, Any]] = []
        self.elements: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        paper_records = getattr(self.retriever, "list_paper_records", lambda: [])() or []
        for record in paper_records:
            meta = dict((record or {}).get("metadata") or {})
            if _record_doc_hash(meta) == self.doc_hash:
                self.paper_meta = meta
                break

        section_records = (
            getattr(self.retriever, "list_section_records", lambda _: [])(self.doc_hash) or []
        )
        element_records = (
            getattr(self.retriever, "list_element_records", lambda _: [])(self.doc_hash) or []
        )
        if not self.paper_meta and not section_records:
            raise KeyError(f"document not found: {self.doc_hash}")

        self.elements = [self._normalize_element(record) for record in element_records]
        self.sections = [
            self._normalize_section(record, index) for index, record in enumerate(section_records)
        ]
        self.sections.sort(
            key=lambda item: (_section_number_order(item["section_number"]), item["_index"])
        )
        self._strip_table_text_from_sections()
        self._sections_by_id = {
            section["section_id"]: section for section in self.sections if section["section_id"]
        }
        self._group_roles = self._infer_group_roles()
        self._role_cache: dict[str, str] = {}
        self._role_visiting: set[str] = set()

        if not self.paper_meta:
            first = self.sections[0] if self.sections else {}
            self.paper_meta = {
                "doc_hash": self.doc_hash,
                "title": first.get("paper_title") or first.get("title") or self.doc_hash,
            }

    def _strip_table_text_from_sections(self) -> None:
        """把混进章节正文的表格文本剥掉。

        索引构建时章节记录由该节全部分块拼接而成，表格分块（HTML/Markdown 序列化）
        往往很长且排在前面，会让按窗口读取的模型先看到一屏表格。表格本身仍可通过
        ``read_table_or_figure`` 单独读取。整节只有表格时保留原文，避免章节变空。
        """
        tables_by_section: dict[str, list[str]] = {}
        for element in self.elements:
            if "table" not in element["element_type"]:
                continue
            text = element["text"].strip()
            if len(text) >= 40:
                tables_by_section.setdefault(element["section_id"], []).append(text)
        for section in self.sections:
            body = section["text"]
            for table_text in tables_by_section.get(section["section_id"], []):
                body = body.replace(table_text, " ")
            if body != section["text"] and body.strip():
                section["text"] = _clean_text(body)

    def _normalize_section(self, record: dict[str, Any], index: int) -> dict[str, Any]:
        meta = dict((record or {}).get("metadata") or {})
        section_id = str(meta.get("section_id") or (record or {}).get("id") or "").strip()
        title = str(meta.get("section_title") or "").strip()
        page_start = _page(meta.get("start_page"))
        page_end = _page(meta.get("end_page"), page_start)
        raw_text = str((record or {}).get("document") or meta.get("text_content") or "")
        text = _clean_text(raw_text)
        if not text:
            raw_text = "\n\n".join(
                element["text"]
                for element in self.elements
                if element["section_id"] == section_id and element["text"]
            )
            text = _clean_text(raw_text)
        images: list[dict[str, Any]] = parse_images(meta.get("images"))
        return {
            "_index": index,
            "section_id": section_id,
            "parent_id": str(meta.get("parent_id") or "").strip(),
            "section_title": title,
            "section_hierarchy": str(meta.get("section_hierarchy") or title).strip(),
            "section_number": str(meta.get("section_number") or index + 1),
            "page_start": page_start,
            "page_end": page_end,
            "chunk_count": _as_int(meta.get("chunk_count")),
            "is_noise_section": bool(meta.get("is_noise_section")),
            "section_role": str(meta.get("section_role") or "").strip(),
            "paper_title": str(meta.get("paper_title") or meta.get("title") or "").strip(),
            "text": text,
            "raw_text": raw_text,
            "images": images,
        }

    def _normalize_element(self, record: dict[str, Any]) -> dict[str, Any]:
        meta = dict((record or {}).get("metadata") or {})
        text = _clean_text(meta.get("text_content") or (record or {}).get("document") or "")
        return {
            "element_id": str(meta.get("element_id") or (record or {}).get("id") or "").strip(),
            "section_id": str(meta.get("section_id") or "").strip(),
            "section_title": str(meta.get("section_title") or "").strip(),
            "element_type": str(
                meta.get("element_type") or meta.get("source_type") or "text"
            ).lower(),
            "page": _page(meta.get("page")),
            "text": text,
            "images": parse_images(meta.get("images")),
            "bboxes": parse_bboxes(meta.get("bboxes")),
        }

    @property
    def title(self) -> str:
        return str(
            self.paper_meta.get("title")
            or self.paper_meta.get("paper_title")
            or self.paper_meta.get("file_name")
            or self.doc_hash
        ).strip()

    @property
    def year(self) -> int | None:
        for key in ("year", "publish_year", "publication_year"):
            value = self.paper_meta.get(key)
            if value not in (None, ""):
                parsed = _as_int(value, -1)
                return parsed if parsed > 0 else None
        return None

    def _explicit_role(self, section: dict[str, Any]) -> str:
        title = normalize_section_title(section.get("section_title"))
        hierarchy = normalize_section_title(section.get("section_hierarchy"))
        combined = f"{title} {hierarchy}".strip()
        if not combined:
            return "other"
        paper_title = normalize_section_title(section.get("paper_title"))
        if paper_title and title == paper_title:
            return "title"
        if "abstract" in combined or "摘要" in combined:
            return "abstract"
        if "introduction" in combined or "引言" in combined:
            return "introduction"
        if (
            "related work" in combined
            or "relatedwork" in combined
            or "background" in combined
            or "相关工作" in combined
        ):
            return "related_work"
        if (
            "limitation" in combined
            or "future work" in combined
            or "broader impact" in combined
            or "局限" in combined
        ):
            return "limitation"
        if "conclusion" in combined or "结论" in combined:
            return "conclusion"
        if (
            "experiment" in combined
            or "evaluation" in combined
            or "result" in combined
            or "ablation" in combined
            or "sample quality" in combined
            or "classification" in combined
            or "detection" in combined
            or "segmentation" in combined
            or "translation" in combined
            or "summarization" in combined
            or "parsing" in combined
            or "question answering" in combined
            or "variation" in combined
            or "analysis" in combined
            or "benchmark" in combined
            or "baseline" in combined
            or "实验" in combined
        ):
            return "experiment"
        if "discussion" in combined or "讨论" in combined:
            return "discussion"
        if (
            "method" in combined
            or "approach" in combined
            or "model" in combined
            or "framework" in combined
            or "architecture" in combined
            or "algorithm" in combined
            or "process" in combined
            or "objective" in combined
            or "training" in combined
            or "encoder" in combined
            or "decoder" in combined
            or "方法" in combined
        ):
            return "method"
        if section.get("is_noise_section"):
            return "noise"
        return "other"

    @staticmethod
    def _section_group_info(section: dict[str, Any]) -> tuple[str, bool]:
        """从标题前缀取一级编号；返回 (编号, 是否一级章节)。"""
        title = str(section.get("section_title") or "")
        match = re.match(r"\s*(\d+)(?:\.(\d+))?", title)
        if match:
            return match.group(1), not bool(match.group(2))
        number = str(section.get("section_number") or "").strip()
        if "." in number:
            match = re.match(r"\s*(\d+)", number)
            return (match.group(1), False) if match else ("", False)
        return "", False

    @classmethod
    def _section_group(cls, section: dict[str, Any]) -> str:
        return cls._section_group_info(section)[0]

    def _infer_group_roles(self) -> dict[str, str]:
        """按一级编号推断章节角色，兼容只有 3.1/4.1 而没有 3/4 父章节的 PDF。"""
        groups: dict[str, list[dict[str, Any]]] = {}
        for section in self.sections:
            group, _ = self._section_group_info(section)
            if not group:
                continue
            groups.setdefault(group, []).append(section)

        group_roles: dict[str, str] = {}
        for group, members in groups.items():
            top_level = [member for member in members if self._section_group_info(member)[1]]
            candidates = top_level or members
            roles = [self._explicit_role(member) for member in candidates]
            roles = [role for role in roles if role != "other"]
            if roles:
                group_roles[group] = Counter(roles).most_common(1)[0][0]
        return group_roles

    def section_role(self, section: dict[str, Any]) -> str:
        """判定章节角色；子章节优先继承父章节，其次继承同编号一级章节角色。

        优先读取索引时 AI 标注的 section_role metadata（如果存在且有效），
        没有才走规则链（_explicit_role → parent_id 继承 → 组投票）。
        """
        if not section:
            return "other"
        section_id = section.get("section_id") or f"_anon_{id(section)}"
        cached = self._role_cache.get(section_id)
        if cached:
            return cached
        if section_id in self._role_visiting:
            return "other"
        self._role_visiting.add(section_id)
        try:
            # 优先读 metadata 里的 AI 标注角色（已固化到索引中）
            ai_role = str(section.get("section_role") or "").strip().lower()
            if ai_role and ai_role != "other":
                # 允许 AI 标注覆盖；noise/title/abstract 这些 AI 标注也信任
                self._role_cache[section_id] = ai_role
                return ai_role

            role = self._explicit_role(section)
            parent_id = section.get("parent_id")
            if role == "other" and parent_id:
                parent = self._sections_by_id.get(parent_id)
                if parent:
                    parent_role = self.section_role(parent)
                    if parent_role in {"method", "experiment"}:
                        role = parent_role
            if role == "other":
                group_role = self._group_roles.get(self._section_group(section))
                if group_role in {
                    "abstract",
                    "introduction",
                    "related_work",
                    "method",
                    "experiment",
                    "limitation",
                    "discussion",
                    "conclusion",
                }:
                    role = group_role
            elif role in {"method", "experiment"}:
                # 子章节标题常带 model/training 等词；一级章节角色更可靠时优先继承。
                group, is_top = self._section_group_info(section)
                group_role = self._group_roles.get(group)
                if not is_top and group_role in {"method", "experiment"}:
                    role = group_role
            self._role_cache[section_id] = role
            return role
        finally:
            self._role_visiting.discard(section_id)

    def outline(self) -> dict[str, Any]:
        table_by_section: dict[str, int] = {}
        for element in self.elements:
            if "table" in element["element_type"]:
                table_by_section[element["section_id"]] = (
                    table_by_section.get(element["section_id"], 0) + 1
                )
        sections = []
        image_urls: set[str] = set()
        for section in self.sections:
            for image in section["images"]:
                image_urls.add(image["url"])
            sections.append(
                {
                    "section_id": section["section_id"],
                    "section_title": section["section_title"],
                    "section_hierarchy": section["section_hierarchy"],
                    "section_number": section["section_number"],
                    "role": self.section_role(section),
                    "page_start": section["page_start"],
                    "page_end": section["page_end"],
                    "chunk_count": section["chunk_count"],
                    "table_count": table_by_section.get(section["section_id"], 0),
                    "image_count": len(section["images"]),
                    "is_noise_section": section["is_noise_section"],
                }
            )
        return {
            "doc_hash": self.doc_hash,
            "title": self.title,
            "year": self.year,
            "sections": sections,
            "counts": {
                "sections": len(sections),
                "tables": sum(table_by_section.values()),
                "images": len(image_urls),
                "noise_sections": sum(1 for item in sections if item["is_noise_section"]),
            },
        }

    def find_section(
        self, section_id: str = "", section_title: str = ""
    ) -> dict[str, Any] | None:
        wanted_id = str(section_id or "").strip()
        wanted_title = normalize_section_title(section_title)
        for section in self.sections:
            if wanted_id and section["section_id"] == wanted_id:
                return section
        if wanted_title:
            for section in self.sections:
                if normalize_section_title(section["section_title"]) == wanted_title:
                    return section
        return None

    def read_section(
        self,
        section_id: str = "",
        section_title: str = "",
        *,
        max_chars: int = MAX_SECTION_CHARS,
    ) -> dict[str, Any]:
        section = self.find_section(section_id, section_title)
        if section is None:
            raise KeyError("section not found")
        text = section["text"]
        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars].rstrip() + "…"
        return {
            "section_id": section["section_id"],
            "section_title": section["section_title"],
            "section_number": section["section_number"],
            "role": self.section_role(section),
            "page_start": section["page_start"],
            "page_end": section["page_end"],
            "text": text,
            "truncated": truncated,
            "images": section["images"],
        }

    def find_evidence_element(
        self, section_id: str, snippet_text: str
    ) -> dict[str, Any] | None:
        """按章节与摘录文本反查最匹配的完整元素分块（段落/表格）。"""
        needle = _clean_text(snippet_text).lower()
        if not needle:
            return None
        candidates = [
            el for el in self.elements if not section_id or el.get("section_id") == section_id
        ]
        if not candidates:
            candidates = self.elements
        prefix = needle[:80].rstrip("…")
        for el in candidates:
            el_text = str(el.get("text") or "").lower()
            if prefix and prefix in el_text:
                return el
        tokens = [tok for tok in re.findall(r"[a-z0-9\u4e00-\u9fff]{3,}", needle)][:12]
        if not tokens:
            return None
        best_el: dict[str, Any] | None = None
        best_hits = 0
        for el in candidates:
            el_text = str(el.get("text") or "").lower()
            hits = sum(1 for tok in tokens if tok in el_text)
            if hits > best_hits:
                best_hits = hits
                best_el = el
        if best_el is not None and best_hits >= max(2, len(tokens) // 3):
            return best_el
        return None

    def find_evidence_location(
        self, section_id: str, snippet_text: str
    ) -> tuple[int | None, list[dict[str, Any]]]:
        """按章节与摘录文本反查最匹配的元素页码与 PDF bboxes 坐标框。"""
        el = self.find_evidence_element(section_id, snippet_text)
        if el is None:
            return None, []
        return _page(el.get("page")) or None, list(el.get("bboxes") or [])

    def read_table_or_figure(
        self,
        section_id: str = "",
        *,
        max_items: int = 10,
        max_chars: int = MAX_SECTION_CHARS,
    ) -> dict[str, Any]:
        wanted_section = str(section_id or "").strip()
        tables: list[dict[str, Any]] = []
        for element in self.elements:
            if "table" not in element["element_type"]:
                continue
            if wanted_section and element["section_id"] != wanted_section:
                continue
            text = element["text"]
            if len(text) > max_chars:
                text = text[:max_chars].rstrip() + "…"
            section = self.find_section(element["section_id"])
            tables.append(
                {
                    "element_id": element["element_id"],
                    "section_id": element["section_id"],
                    "section_title": section["section_title"]
                    if section
                    else element["section_title"],
                    "page": element["page"],
                    "text": text,
                    "bboxes": list(element.get("bboxes") or []),
                }
            )
            if len(tables) >= max_items:
                break

        images: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for element in self.elements:
            if wanted_section and element["section_id"] != wanted_section:
                continue
            for image in element["images"]:
                if image["url"] in seen_urls:
                    continue
                seen_urls.add(image["url"])
                section = self.find_section(element["section_id"])
                images.append(
                    {
                        **image,
                        "section_id": element["section_id"],
                        "section_title": section["section_title"]
                        if section
                        else element["section_title"],
                    }
                )
                if len(images) >= max_items:
                    break
            if len(images) >= max_items:
                break
        for section in self.sections:
            if wanted_section and section["section_id"] != wanted_section:
                continue
            for image in section["images"]:
                if image["url"] in seen_urls:
                    continue
                seen_urls.add(image["url"])
                images.append(
                    {
                        **image,
                        "section_id": section["section_id"],
                        "section_title": section["section_title"],
                    }
                )
                if len(images) >= max_items:
                    break
            if len(images) >= max_items:
                break
        return {"tables": tables, "images": images}


def _extract_status_code(exc: Exception) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    resp = getattr(exc, "response", None)
    resp_code = getattr(resp, "status_code", None)
    return resp_code if isinstance(resp_code, int) else None


def format_llm_error_hint(exc: Exception) -> str:
    """将模型 API 异常转成用户可读的排查提示（避免吞掉 402/401/404 等真实原因）。"""
    code = _extract_status_code(exc)
    lowered = str(exc or "").lower()
    if code == 402 or "insufficient_balance" in lowered or "insufficient balance" in lowered:
        return "当前生成模型 API 余额不足（HTTP 402），请充值或在「模型 API 设置」中切换可用模型配置"
    if (
        code == 401
        or "invalid_api_key" in lowered
        or "invalid api key" in lowered
        or "unauthorized" in lowered
        or "authentication" in lowered
    ):
        return "当前生成模型 API Key 无效或鉴权失败（HTTP 401），请在「模型 API 设置」中检查密钥"
    if code == 403 or "forbidden" in lowered:
        return "当前生成模型 API 无访问权限（HTTP 403），请在「模型 API 设置」中检查配置"
    if code == 404 or "model_not_found" in lowered:
        return "配置的生成模型名称不存在（HTTP 404），请在「模型 API 设置」中检查模型名"
    if code == 429 or "rate_limit" in lowered or "rate limit" in lowered:
        return "当前生成模型 API 触发限流（HTTP 429），请稍后重试"
    detail = re.sub(r"\s+", " ", str(exc or exc.__class__.__name__)).strip()
    return f"生成模型 API 调用失败：{detail[:160]}"


class ReadingAgent:
    """按真实章节内容生成结构化精读笔记。"""

    CATEGORY_RULES: dict[str, dict[str, Any]] = {
        "contributions": {
            "label": "贡献与主张",
            "roles": ("abstract", "introduction", "conclusion"),
            "keywords": (
                "we propose",
                "we present",
                "we introduce",
                "this paper",
                "contribution",
                "novel",
                "提出",
                "贡献",
                "创新",
                "本文",
            ),
            "fallback_first": 2,
        },
        "method": {
            "label": "方法与机制",
            "roles": ("method",),
            "keywords": (
                "we use",
                "we adopt",
                "our method",
                "architecture",
                "algorithm",
                "training",
                "encoder",
                "decoder",
                "模块",
                "步骤",
                "训练",
                "方法",
            ),
            "fallback_first": 2,
        },
        "experiments": {
            "label": "实验与结果",
            "roles": ("experiment",),
            "keywords": (
                "dataset",
                "benchmark",
                "accuracy",
                "f1",
                "bleu",
                "baseline",
                "experiment",
                "outperform",
                "数据集",
                "基准",
                "准确率",
                "实验",
                "结果",
                "提升",
            ),
            "fallback_first": 2,
        },
        "limitations": {
            "label": "局限与未来工作",
            "roles": ("limitation", "discussion", "conclusion"),
            "keywords": (
                "limitation",
                "future work",
                "however",
                "cannot",
                "only",
                "局限",
                "不足",
                "未来",
                "但是",
            ),
            "fallback_first": 1,
        },
    }

    def __init__(self, retriever: Any, llm: Any = None):
        self.retriever = retriever
        self.llm = llm

    def _reader(self, doc_id: str) -> DocumentReader:
        return DocumentReader(self.retriever, doc_id)

    @staticmethod
    def _focus_category(focus: str) -> str:
        normalized = str(focus or "").lower()
        if any(word in normalized for word in ("方法", "机制", "method", "mechanism")):
            return "method"
        if any(word in normalized for word in ("实验", "结果", "数据", "experiment", "result")):
            return "experiments"
        if any(word in normalized for word in ("局限", "未来", "limitation", "future")):
            return "limitations"
        if any(word in normalized for word in ("贡献", "创新", "contribution", "novel")):
            return "contributions"
        return ""

    @classmethod
    def _category_order(cls, focus: str) -> list[str]:
        default = ["contributions", "method", "experiments", "limitations"]
        priority: list[str] = []
        focused = cls._focus_category(focus)
        if focused:
            priority.append(focused)
        for category in default:
            if category not in priority:
                priority.append(category)
        return priority

    def _evidence(
        self,
        reader: DocumentReader,
        section: dict[str, Any],
        snippet: dict[str, Any],
        category: str,
    ) -> dict[str, Any]:
        matched_el = reader.find_evidence_element(section["section_id"], snippet["text"])
        loc_page = (_page(matched_el.get("page")) or None) if matched_el else None
        loc_bboxes = list(matched_el.get("bboxes") or []) if matched_el else []
        page_start = loc_page or section["page_start"]
        page_end = loc_page or section["page_end"]
        return {
            "category": category,
            "text": snippet["text"],
            "element_id": str(matched_el.get("element_id") or "") if matched_el else "",
            "paragraph_text": str(matched_el.get("text") or "") if matched_el else "",
            "matched_terms": list(snippet.get("matched") or []),
            "section_id": section["section_id"],
            "section_title": section["section_title"],
            "section_number": section["section_number"],
            "page_start": page_start,
            "page_end": page_end,
            "bboxes": loc_bboxes,
            "citation": _citation(
                reader.title,
                section["section_title"],
                page_start,
                page_end,
            ),
        }

    def _collect_category(
        self,
        reader: DocumentReader,
        category: str,
        *,
        max_sections: int,
        max_chars_per_section: int,
        trace: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        rule = self.CATEGORY_RULES[category]
        sections = [
            section for section in reader.sections if reader.section_role(section) in rule["roles"]
        ]
        collected: list[dict[str, Any]] = []
        read_section_ids: list[str] = []
        for section in sections[:max_sections]:
            read_section_ids.append(section["section_id"])
            section_text = section["text"][:max_chars_per_section]
            snippets = extract_snippets(
                section_text,
                rule["keywords"],
                limit=MAX_EVIDENCE_PER_CATEGORY - len(collected),
                fallback_first=rule["fallback_first"],
            )
            for snippet in snippets:
                collected.append(self._evidence(reader, section, snippet, category))
            trace.append(
                {
                    "action": "read_section",
                    "category": category,
                    "section_id": section["section_id"],
                    "section_title": section["section_title"],
                    "page_start": section["page_start"],
                    "page_end": section["page_end"],
                    "snippets": len(snippets),
                }
            )
            if len(collected) >= MAX_EVIDENCE_PER_CATEGORY:
                break
        return collected[:MAX_EVIDENCE_PER_CATEGORY], read_section_ids

    @staticmethod
    def _key_terms(reader: DocumentReader, evidences: list[dict[str, Any]]) -> list[str]:
        texts = [reader.title] + [item["text"] for item in evidences]
        terms: list[str] = []
        seen: set[str] = set()
        patterns = (
            re.compile(r"\b[A-Z][A-Z0-9][A-Z0-9\-]{1,12}\b"),
            re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+\b"),
        )
        for text in texts:
            for pattern in patterns:
                for term in pattern.findall(text):
                    cleaned = term.strip("-")
                    if cleaned.lower() in seen or cleaned.lower() in {
                        "the",
                        "this",
                        "our",
                        "we",
                    }:
                        continue
                    seen.add(cleaned.lower())
                    terms.append(cleaned)
        return terms[:MAX_KEY_TERMS]

    def run(
        self,
        doc_id: str,
        *,
        focus: str = "",
        max_sections: int = 8,
        max_chars_per_section: int = MAX_SECTION_FOR_RUN,
        skill_prompt: str | None = None,
    ) -> dict[str, Any]:
        reader = self._reader(doc_id)
        outline = reader.outline()
        focus_category = self._focus_category(focus)
        order = self._category_order(focus)
        section_budget = max(1, int(max_sections))
        artifacts = reader.read_table_or_figure(max_items=4)
        trace: list[dict[str, Any]] = [
            {
                "action": "get_outline",
                "sections": len(reader.sections),
                "tables": outline["counts"]["tables"],
                "images": outline["counts"]["images"],
            },
            {
                "action": "read_table_or_figure",
                "tables": len(artifacts["tables"]),
                "images": len(artifacts["images"]),
            },
        ]
        notes: dict[str, list[dict[str, Any]]] = {}
        used_sections: list[str] = []
        remaining = section_budget

        for index, category in enumerate(order):
            if remaining <= 0:
                break
            rule = self.CATEGORY_RULES[category]
            candidates = [
                section
                for section in reader.sections
                if reader.section_role(section) in rule["roles"]
            ]
            if not candidates:
                notes[category] = []
                continue

            remaining_categories = max(1, len(order) - index)
            if category == focus_category and remaining_categories > 1:
                # 侧重点优先拿剩余预算的一半，避免平均分配把重点类别稀释掉。
                allowance = max(2, remaining // 2)
            else:
                allowance = max(1, remaining // remaining_categories)
            allowance = max(1, min(len(candidates), allowance, remaining))

            collected, read_ids = self._collect_category(
                reader,
                category,
                max_sections=allowance,
                max_chars_per_section=max_chars_per_section,
                trace=trace,
            )
            notes[category] = collected
            new_sections = [section_id for section_id in read_ids if section_id not in used_sections]
            used_sections.extend(new_sections)
            remaining -= len(new_sections)

        # 实验类证据不足时补读表格；表格文本按行抽句，保持原始表头/数值。
        if len(notes.get("experiments", [])) < MAX_EVIDENCE_PER_CATEGORY:
            for table in artifacts["tables"]:
                section = reader.find_section(table["section_id"]) or {
                    "section_id": table["section_id"],
                    "section_title": table["section_title"],
                    "section_number": "",
                    "page_start": table["page"],
                    "page_end": table["page"],
                }
                if reader.section_role(section) != "experiment":
                    continue
                for snippet in extract_snippets(
                    table["text"],
                    self.CATEGORY_RULES["experiments"]["keywords"],
                    limit=1,
                    fallback_first=1,
                ):
                    table_page = table.get("page") or section["page_start"]
                    notes.setdefault("experiments", []).append(
                        {
                            "category": "experiments",
                            "text": snippet["text"],
                            "matched_terms": list(snippet.get("matched") or []),
                            "section_id": section["section_id"],
                            "section_title": section["section_title"],
                            "section_number": section["section_number"],
                            "page_start": table_page,
                            "page_end": table_page or section["page_end"],
                            "element_type": "table",
                            "bboxes": list(table.get("bboxes") or []),
                            "citation": _citation(
                                reader.title,
                                section["section_title"],
                                table_page,
                                table_page or section["page_end"],
                            ),
                        }
                    )
                    if len(notes["experiments"]) >= MAX_EVIDENCE_PER_CATEGORY:
                        break
                if len(notes["experiments"]) >= MAX_EVIDENCE_PER_CATEGORY:
                    break

        all_evidence = [item for values in notes.values() for item in values]
        for index, item in enumerate(all_evidence, start=1):
            item["evidence_id"] = f"E{index}"
        terms = self._key_terms(reader, all_evidence)
        coverage = {category: len(notes.get(category, [])) for category in self.CATEGORY_RULES}
        missing = [category for category, count in coverage.items() if count == 0]
        status = "complete" if not missing else "partial" if all_evidence else "insufficient"
        citations = list(dict.fromkeys(item["citation"] for item in all_evidence))
        summary = self._summarize(reader, notes, focus, skill_prompt=skill_prompt)

        return {
            "agent": "reading",
            "doc_hash": reader.doc_hash,
            "title": reader.title,
            "year": reader.year,
            "focus": focus,
            "focus_category": focus_category,
            "outline": outline,
            "notes": notes,
            "summaries": summary["summaries"],
            "summary_status": summary["status"],
            "summary_error": summary.get("error") or "",
            "key_terms": terms,
            "note_markdown": self._markdown(
                reader, notes, terms, missing, focus=focus, summaries=summary["summaries"]
            ),
            "trace": trace,
            "coverage": coverage,
            "coverage_ratio": round(len([count for count in coverage.values() if count]) / len(coverage), 2),
            "evidence_count": len(all_evidence),
            "missing_notes": missing,
            "citations": citations,
            "status": status,
            "sections_read": list(dict.fromkeys(used_sections)),
            "budget": {
                "max_sections": section_budget,
                "sections_read": len(set(used_sections)),
                "remaining": max(0, remaining),
            },
            "tables": artifacts["tables"],
            "images": artifacts["images"],
        }

    def _summarize(
        self,
        reader: DocumentReader,
        notes: dict[str, list[dict[str, Any]]],
        focus: str,
        required: Iterable[str] | None = None,
        skill_prompt: str | None = None,
    ) -> dict[str, Any]:
        """用已抽到的证据句做分模块归纳；失败时返回空，前端回退到原文清单。

        ``required`` 是用户点名、归纳里必须写到的内容（如 “3.4 节”“附录 A”）；
        只在有对应证据时约束，不要求模型凭空补内容。
        """
        if self.llm is None:
            return {"summaries": {}, "status": "disabled"}
        evidence = [item for values in notes.values() for item in values]
        if not evidence:
            return {"summaries": {}, "status": "empty"}

        label_map = {
            "contributions": "贡献与主张",
            "method": "方法与机制",
            "experiments": "实验与结果",
            "limitations": "局限与未来工作",
        }
        blocks = [f"论文：{reader.title}"]
        if reader.year:
            blocks.append(f"年份：{reader.year}")
        if focus:
            blocks.append(f"精读侧重：{focus}")
        required_items = [
            str(item).strip() for item in (required or []) if str(item or "").strip()
        ]
        if required_items:
            blocks.append(
                "\n用户点名必须覆盖的内容：" + "、".join(required_items)
                + "。这些内容对应的证据所在的模块，归纳里必须有一句写到它"
                "（写出该小节/公式的结论并标注证据编号）；若证据里确实没有，不要编造。"
            )
        for category, label in label_map.items():
            items = notes.get(category, [])
            blocks.append(f"\n## {label}（{category}）")
            if not items:
                blocks.append("- 该模块无证据")
                continue
            for item in items:
                claim = _clean_text(item.get("claim"))
                claim_prefix = f"要点：{claim}；原文：" if claim else ""
                evidence_body = str(item.get("paragraph_text") or item["text"])[:900]
                blocks.append(
                    f"- [{item.get('evidence_id', 'E?')}] {claim_prefix}{evidence_body}"
                    f"（{item['section_number']} {item['section_title']}，第 {item['page_start']} 页）"
                )

        sys_prompt = append_skill_prompt(SUMMARY_SYSTEM_PROMPT, skill_prompt)
        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content="\n".join(blocks)),
                ]
            )
            raw = _message_text(response)
        except Exception as exc:  # 模型不可用不阻塞精读
            logger.warning(f"精读归纳调用失败，回退抽取式结果：{exc}")
            return {"summaries": {}, "status": "failed", "error": format_llm_error_hint(exc)}

        data = _parse_json_object(raw)
        if not isinstance(data, dict):
            logger.warning("精读归纳返回非 JSON，回退抽取式结果")
            return {"summaries": {}, "status": "failed"}

        valid_ids = {item["evidence_id"] for item in evidence}
        summaries: dict[str, dict[str, Any]] = {}
        for category, label in label_map.items():
            value = data.get(category)
            if value is None:
                value = data.get(label)
            if isinstance(value, dict):
                value = value.get("text") or value.get("summary")
            text = _clean_markdown_text(value)[:MAX_SUMMARY_CHARS]
            if not text:
                continue
            cited: list[str] = []
            for raw_id in re.findall(r"\[\s*([Ee]\d+)\s*\]", text):
                evidence_id = raw_id.upper()
                if evidence_id in valid_ids and evidence_id not in cited:
                    cited.append(evidence_id)
            summaries[category] = {"text": _normalize_cite_marks(text), "citations": cited}
        if not summaries:
            return {"summaries": {}, "status": "failed"}
        return {"summaries": summaries, "status": "ok"}

    @staticmethod
    def _markdown(
        reader: DocumentReader,
        notes: dict[str, list[dict[str, Any]]],
        key_terms: list[str],
        missing: list[str],
        *,
        focus: str = "",
        summaries: dict[str, dict[str, Any]] | None = None,
    ) -> str:
        label_map = {
            "contributions": "贡献与主张",
            "method": "方法与机制",
            "experiments": "实验与结果",
            "limitations": "局限与未来工作",
        }
        lines = [f"# {reader.title} 精读笔记", ""]
        if focus:
            lines.extend([f"> 精读侧重点：{focus}", ""])
        for category, label in label_map.items():
            lines.append(f"## {label}")
            summary = (summaries or {}).get(category)
            if summary and summary.get("text"):
                for summary_line in str(summary["text"]).splitlines():
                    lines.append(f"> {summary_line}" if summary_line.strip() else ">")
                lines.append("")
            items = notes.get(category, [])
            if not items:
                lines.append("- 未在索引章节中找到直接证据。")
            else:
                for item in items:
                    lines.append(
                        f"- [{item.get('evidence_id', '')}] {item['text']}（{item['citation']}）"
                    )
            lines.append("")
        lines.append("## 关键术语")
        lines.append("- " + ("、".join(key_terms) if key_terms else "未提取到明确术语"))
        lines.append("")
        if missing:
            lines.append(
                f"> 未覆盖类别：{', '.join(missing)}；以上仅为索引原文摘录，不含模型补写。"
            )
        return "\n".join(lines).strip()
