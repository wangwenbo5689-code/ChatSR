"""精读会话：外部事实库、预算台账、五个工具的实现与每轮状态卡。"""

from __future__ import annotations

import re
from typing import Any

from app.services.reading_agent import DocumentReader, _clean_text, split_sentences
from app.services.reading_agent_gates import _extract_refs, _norm, _section_label, requested_targets
from app.services.reading_agent_prompts import (
    READ_LIMIT,
    SKELETON_READ_LIMIT,
    SKELETON_SECTION_KEYS,
    STATE_TEMPLATE,
)

# 每节留存在证据库里的原句上限；状态卡按 [s12#n] 编号供模型直接引用。
BANK_PER_SECTION = 6


class _ReadingSession:
    """单篇精读的会话状态：外部事实库 + 预算台账 + 已读到章节。"""

    def __init__(self, reader: DocumentReader, *, char_budget: int, max_steps: int):
        self.reader = reader
        self.char_budget = char_budget
        self.max_steps = max_steps
        self.chars_read = 0
        self.ledger: dict[str, int] = {}
        self.trace: list[dict[str, Any]] = []
        self.last_result = ""
        self.invalid_steps = 0
        self.final_rejects = 0
        self.recent: list[str] = []
        self.cache: dict[str, str] = {}
        self.evidence_bank: dict[str, list[str]] = {}
        self.table_bank: dict[str, str] = {}
        self.section_digest: dict[str, str] = {}
        self.tables_read: set[str] = set()
        self.table_sections: set[str] = set()
        self.refs_seen: dict[str, set[str]] = {"eq": set(), "table": set()}
        self.question = ""
        self.prefilled: list[str] = []
        self._call_signatures: list[str] = []
        self._table_by_id = {
            element["element_id"]: element
            for element in reader.elements
            if element.get("element_type") == "table"
        }
        self.ref_index = self._build_ref_index()
        # 模型只看到短编号：章节 s1…sN、表格 t1…tM；落盘与对外结果仍是完整哈希 id。
        self._alias_to_id = {
            f"s{index}": section["section_id"]
            for index, section in enumerate(
                (s for s in reader.sections if not s["is_noise_section"]), 1
            )
        }
        self._id_to_alias = {value: key for key, value in self._alias_to_id.items()}
        self._alias_to_element = {
            f"t{index}": element_id for index, element_id in enumerate(self._table_by_id, 1)
        }
        self._element_to_alias = {value: key for key, value in self._alias_to_element.items()}

    # ---- 编号映射 -------------------------------------------------------
    def section_alias(self, section_id: str) -> str:
        return self._id_to_alias.get(str(section_id or "").strip(), str(section_id or ""))

    def element_alias(self, element_id: str) -> str:
        return self._element_to_alias.get(str(element_id or "").strip(), str(element_id or ""))

    def resolve_id(self, value: str) -> str:
        """短编号 → 完整 section_id；其他写法原样返回，完整 id 仍然可用。"""
        wanted = str(value or "").strip()
        return self._alias_to_id.get(wanted, wanted)

    def resolve_element(self, value: str) -> str:
        wanted = str(value or "").strip()
        return self._alias_to_element.get(wanted, wanted)

    def resolve_quote_ref(self, ref: str) -> tuple[str, str] | None:
        """``s12#2`` → (完整 section_id, 原句)；引用号不存在时返回 None。"""
        match = re.fullmatch(r"(s\d+)\s*#\s*(\d{1,2})", str(ref or "").strip().lower())
        if not match:
            return None
        section_id = self._alias_to_id.get(match.group(1))
        bank = self.evidence_bank.get(section_id or "") or []
        index = int(match.group(2)) - 1
        if not 0 <= index < len(bank):
            return None
        return section_id, bank[index]

    def _build_ref_index(self) -> dict[str, dict[str, set[str]]]:
        """建立 Eq./Table 编号到章节的索引，用来检查 final 是否引用了未读定义。"""
        index: dict[str, dict[str, set[str]]] = {"eq": {}, "table": {}}
        for section in self.reader.sections:
            if section["is_noise_section"]:
                continue
            for line in str(section["text"]).splitlines():
                match = re.search(r"\(\s*(\d{1,2})\s*\)\s*$", line.strip())
                if match:
                    index["eq"].setdefault(match.group(1), set()).add(section["section_id"])
            for match in re.finditer(r"\bTable\s+(\d{1,2})\b", section["text"], flags=re.I):
                index["table"].setdefault(match.group(1), set()).add(section["section_id"])
        return index

    # ---- 工具实现 -------------------------------------------------------
    def list_sections(self) -> str:
        lines = []
        for section in self.reader.sections:
            if section["is_noise_section"]:
                continue
            lines.append(
                f"- {self.section_alias(section['section_id'])} | {section['section_number']} "
                f"{section['section_title']} | 第 {section['page_start']}-{section['page_end']} 页"
                f" | {len(section['text'])} 字 | 表 {sum(1 for e in self._table_by_id.values() if e['section_id'] == section['section_id'])}"
                f" 图 {len(section['images'])}"
            )
        return f"共 {len(lines)} 个正文章节：\n" + "\n".join(lines)

    def _resolve_section(self, section_id: str) -> dict[str, Any] | None:
        wanted = self.resolve_id(section_id)
        section = self.reader.find_section(wanted) if wanted else None
        if section is not None:
            return section
        for candidate in self.reader.sections:
            candidate_id = candidate["section_id"]
            if wanted and (wanted.endswith(candidate_id) or candidate_id in wanted):
                return candidate
        if wanted.isdigit():
            for candidate in self.reader.sections:
                if candidate["section_number"] == wanted:
                    return candidate
        return None

    def read_section(self, section_id: str, offset: int = 0, limit: int = READ_LIMIT) -> str:
        section = self._resolve_section(section_id)
        if section is None:
            valid = "、".join(
                f"{self.section_alias(s['section_id'])}({s['section_title']})"
                for s in self.reader.sections
                if not s["is_noise_section"]
            )
            return (
                f"错误：section_id 不存在（{section_id}）。可用编号：{valid[:600]}。"
                "只能使用章节清单里的编号（如 s12）。"
            )
        text = section["text"]
        total = len(text)
        offset = max(0, min(int(offset or 0), total))
        limit = max(200, min(int(limit or READ_LIMIT), 2400))
        chunk = text[offset : offset + limit]
        self.chars_read += len(chunk)
        key = section["section_id"]
        self.ledger[key] = self.ledger.get(key, 0) + len(chunk)
        self._remember(section, chunk)
        if offset >= total:
            alias = self.section_alias(section["section_id"])
            return f"[{alias}] 已读到末尾（全文 {total} 字）。"
        header = (
            f"[{self.section_alias(section['section_id'])} {section['section_number']} "
            f"{section['section_title']}"
            f" | 第 {section['page_start']}-{section['page_end']} 页"
            f" | 本次 {offset}-{offset + len(chunk)} / 共 {total} 字]"
        )
        return f"{header}\n{chunk}"

    def _track_refs(self, text: str) -> None:
        refs = _extract_refs(text)
        for kind in ("eq", "table"):
            self.refs_seen[kind].update(refs[kind])

    def _remember(self, section: dict[str, Any], chunk: str) -> None:
        """留存刚读过的可引用原句，避免模型为了抄原句反复重读同一节。"""
        if not chunk:
            return
        self._track_refs(chunk)
        units = split_sentences(chunk)
        units += [
            _clean_text(line) for line in str(chunk).splitlines() if len(_clean_text(line)) >= 12
        ]
        scored: list[tuple[int, str]] = []
        for unit in units:
            if len(unit) > 600:
                continue
            if not unit:
                continue
            math_hits = len(re.findall(r"[=<>αβγμσ∇√^_0-9]", unit))
            # 证据库同时是引用号的来源：整段长行降权，优先留可作引文的原句。
            score = math_hits * 2 + min(len(unit), 200) - (150 if len(unit) > 400 else 0)
            scored.append((score, unit))
        scored.sort(key=lambda item: item[0], reverse=True)
        bank = self.evidence_bank.setdefault(section["section_id"], [])
        for _, unit in scored:
            if unit in bank:
                continue
            bank.append(unit)
            if len(bank) >= BANK_PER_SECTION:
                break
        if len(bank) > BANK_PER_SECTION:
            del bank[BANK_PER_SECTION:]
        digest_pool = [unit for unit in bank if 30 <= len(unit) <= 240] or bank
        if digest_pool:
            keywords = (
                "we ",
                "our ",
                "this ",
                "propose",
                "show",
                "result",
                "objective",
                "loss",
                "model",
                "training",
                "improv",
            )
            best = max(
                digest_pool,
                key=lambda unit: (
                    sum(key in unit.lower() for key in keywords) * 10 + min(len(unit), 200)
                ),
            )
            self.section_digest[section["section_id"]] = _clean_text(best)[:200]

    def search(self, keyword: str, limit: int = 8) -> str:
        keyword = str(keyword or "").strip()
        if len(keyword) < 2:
            return "错误：keyword 至少两个字符。"
        matches: list[str] = []
        seen: set[str] = set()
        for section in self.reader.sections:
            for sentence in split_sentences(section["text"]):
                if keyword.lower() not in sentence.lower():
                    continue
                key = _norm(sentence)[:120]
                if key in seen:
                    continue
                seen.add(key)
                matches.append(
                    f"- [{self.section_alias(section['section_id'])} | {section['section_number']}"
                    f" {section['section_title']} | 第 {section['page_start']} 页] {sentence[:240]}"
                )
                if len(matches) >= max(1, min(int(limit or 8), 12)):
                    break
            if len(matches) >= max(1, min(int(limit or 8), 12)):
                break
        if not matches:
            # 章节正文已剥离表格文本，数字/指标类关键词要到表格元素里找。
            table_hits = [
                element
                for element in self.reader.elements
                if element.get("element_type") == "table"
                and keyword.lower() in str(element.get("text") or "").lower()
            ]
            if table_hits:
                lines = [
                    f"- [表格 {self.element_alias(element['element_id'])} | {element['section_title']}"
                    f" | 第 {element['page']} 页] {element['text'][:160]}…"
                    for element in table_hits[:4]
                ]
                return (
                    f"正文没有命中，但在 {len(table_hits)} 张表格里找到「{keyword}」"
                    "（用 read_table 读整表）：\n" + "\n".join(lines)
                )
            return f"没有命中「{keyword}」的原文句子。可以换关键词，或直接读相关章节。"
        return f"命中 {len(matches)} 句：\n" + "\n".join(matches)

    def list_elements(self) -> str:
        lines = []
        for element in self.reader.elements:
            if element.get("element_type") == "table":
                lines.append(
                    f"- [表格] {self.element_alias(element['element_id'])} | {element['section_title']}"
                    f" | 第 {element['page']} 页 | {len(element['text'])} 字"
                )
        for section in self.reader.sections:
            for image in section["images"]:
                lines.append(
                    f"- [配图] {image.get('caption') or '无图注'}"
                    f" | {section['section_number']} {section['section_title']}"
                    f" | 第 {image.get('page') or section['page_start']} 页"
                )
        if not lines:
            return "当前索引没有表格或配图。"
        return "\n".join(lines)

    def read_table(self, element_id: str, limit: int = 1200) -> str:
        element = self._table_by_id.get(self.resolve_element(element_id))
        if element is None:
            return f"错误：element_id 不存在（{element_id}）。请先调用 list_elements。"
        text = element["text"]
        chunk = text[: max(300, min(int(limit or 1200), 2000))]
        self.chars_read += len(chunk)
        self.tables_read.add(element["element_id"])
        self.table_bank[element["element_id"]] = chunk[:1200]
        self._track_refs(chunk)
        section = self._resolve_section(element["section_id"])
        if section is not None:
            self.table_sections.add(section["section_id"])
        return (
            f"[表格 {self.element_alias(element['element_id'])} | {element['section_title']}"
            f" | 第 {element['page']} 页 | {len(text)} 字]\n{chunk}"
        )

    # ---- 骨架预读 -------------------------------------------------------
    def prefill_skeleton(self) -> list[str]:
        """第 0 步由代码读摘要 / 引言 / 结论的开头，灌进证据库与速览。

        这三节几乎每篇都有、几乎每次都要读；交给模型决策只是多花两三轮，
        预读后模型从第 1 轮起就带着骨架去补方法与实验。计入字符预算。
        """
        sections = [section for section in self.reader.sections if not section["is_noise_section"]]
        read_ids: list[str] = []
        for keys in SKELETON_SECTION_KEYS:
            # 摘要/引言取第一处；结论取最后一处，避免命中正文中间的 discussion。
            matches = [
                item
                for item in sections
                if any(key in str(item["section_title"]).lower() for key in keys)
            ]
            if "conclusion" in keys:
                matches.reverse()
            section = next(
                (item for item in matches if item["section_id"] not in self.ledger), None
            )
            if section is None:
                continue
            self.read_section(section["section_id"], 0, SKELETON_READ_LIMIT)
            read_ids.append(section["section_id"])
        self.prefilled = read_ids
        self.last_result = ""
        return read_ids

    # ---- 状态卡 --------------------------------------------------------
    def state_card(self, *, question: str, steps_left: int, doc_meta: dict[str, Any]) -> str:
        read_bits = []
        for section_id, chars in self.ledger.items():
            section = self._resolve_section(section_id) or {}
            read_bits.append(
                f"{self.section_alias(section_id)} {section.get('section_number', '')} "
                f"{section.get('section_title', section_id)}（{chars} 字）"
            )
        read_line = "；".join(read_bits) if read_bits else "尚未读取任何章节"
        gap_bits = []
        if steps_left > 1:
            requested_unread = [
                f"{_section_label(section)} {section['section_title']}"
                for group in requested_targets(self.question or "", self.reader)
                for section in group["sections"]
                if not section["is_noise_section"] and section["section_id"] not in self.ledger
            ]
            if requested_unread:
                gap_bits.append("用户点名、尚未读：" + "、".join(requested_unread[:4]))
            candidates = {
                "experiments": (
                    "experiment",
                    "result",
                    "translation",
                    "evaluation",
                    "training",
                    "ablation",
                    "analysis",
                ),
                "limitations": ("limitation", "discussion", "future work", "conclusion"),
            }
            for category, keywords in candidates.items():
                unread = [
                    f"{section.get('section_number', '')} {section['section_title']}"
                    for section in self.reader.sections
                    if not section["is_noise_section"]
                    and section["section_id"] not in self.ledger
                    and any(key in str(section["section_title"]).lower() for key in keywords)
                ]
                if unread:
                    gap_bits.append(f"{category}: " + "、".join(unread[:3]))
        gap_block = (
            "尚未读取、但标题可能承载对应模块的章节（可自行判断是否需要）：\n- "
            + "\n- ".join(gap_bits)
            + "\n"
            if gap_bits
            else ""
        )
        pending_refs = []
        for kind, label in (("eq", "Eq."), ("table", "Table ")):
            for number in self.refs_seen.get(kind, set()):
                target_ids = self.ref_index.get(kind, {}).get(number)
                if not target_ids:
                    continue
                if any(
                    target in self.ledger or target in self.table_sections for target in target_ids
                ):
                    continue
                target = self._resolve_section(next(iter(target_ids))) or {}
                pending_refs.append(
                    f"{label}{number} → {_section_label(target)} "
                    f"{target.get('section_title', '')}（未读）"
                )
        if pending_refs:
            gap_block += (
                "文本引用了、但定义所在节尚未读的编号（final 引用这些编号会被退回）：\n- "
                + "\n- ".join(pending_refs[:6])
                + "\n"
            )
        outline_lines = []
        for section in self.reader.sections:
            if section["is_noise_section"]:
                continue
            tables = sum(
                1
                for element in self._table_by_id.values()
                if element["section_id"] == section["section_id"]
            )
            outline_lines.append(
                f"- {self.section_alias(section['section_id'])} | {section['section_title']}"
                f" | 第 {section['page_start']}-{section['page_end']} 页"
                f" | {len(section['text'])} 字 | 表{tables} 图{len(section['images'])}"
            )
        recent = "\n".join(self.recent[-5:]) if self.recent else "（暂无）"
        bank_lines = []
        bank_chars = 0
        for section_id, quotes in self.evidence_bank.items():
            section = self._resolve_section(section_id) or {}
            bank_lines.append(
                f"- {self.section_alias(section_id)} | {section.get('section_number', '')} "
                f"{section.get('section_title', '')}"
            )
            for number, quote in enumerate(quotes, 1):
                if bank_chars + len(quote) > 8000:
                    break
                ref = f"{self.section_alias(section_id)}#{number}"
                bank_lines.append(f"  · [{ref}] {quote}")
                bank_chars += len(quote)
            if bank_chars >= 8000:
                break
        evidence_block = (
            "已读原文摘录（final 的 quotes 可直接写引用号，如 s12#2；也仍可逐字复制原句；不足再读）：\n"
            + "\n".join(bank_lines)
            + "\n"
            if bank_lines
            else ""
        )
        table_lines = []
        for element_id, chunk in self.table_bank.items():
            element = self._table_by_id.get(element_id) or {}
            table_lines.append(
                f"- {self.element_alias(element_id)} | {element.get('section_title', '')} "
                f"| 第 {element.get('page', '')} 页: {chunk[:500]}"
            )
        table_block = (
            "已读表格摘录（表格引文从这里复制；不要当作章节正文）：\n"
            + "\n".join(table_lines)
            + "\n"
            if table_lines
            else ""
        )
        digest_lines = []
        for section_id, digest in self.section_digest.items():
            section = self._resolve_section(section_id) or {}
            digest_lines.append(
                f"- {self.section_alias(section_id)} | {_section_label(section)} "
                f"{section.get('section_title', '')}: {digest}"
            )
        digest_block = (
            "已读章节速览（每节一句原文关键句，只用于建立全局关系，引用时仍要逐字复制摘录）：\n"
            + "\n".join(digest_lines)
            + "\n"
            if digest_lines
            else ""
        )
        last_block = (
            f"最近一次工具结果：\n{self.last_result}" if self.last_result else "尚未调用任何工具。"
        )
        return STATE_TEMPLATE.format(
            title=doc_meta["title"],
            year=doc_meta.get("year") or "年份未知",
            section_count=doc_meta["section_count"],
            chunk_count=doc_meta["chunk_count"],
            table_count=doc_meta["table_count"],
            image_count=doc_meta["image_count"],
            question=question or "（未指定，按标准精读处理）",
            outline="\n".join(outline_lines),
            read_sections=read_line,
            digest_block=digest_block,
            evidence_block=evidence_block,
            table_block=table_block,
            gap_block=gap_block,
            recent=recent,
            chars_read=self.chars_read,
            char_budget=self.char_budget,
            steps_left=steps_left,
            max_steps=self.max_steps,
            last_block=last_block,
        )
