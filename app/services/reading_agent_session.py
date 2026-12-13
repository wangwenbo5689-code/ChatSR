"""精读会话：外部事实库、预算台账、七个工具的实现与追加式前缀/增量消息。"""

from __future__ import annotations

import re
from typing import Any

from app.services.reading_agent import (
    MAX_EVIDENCE_TEXT,
    DocumentReader,
    _clean_text,
    split_sentences,
)
from app.services.reading_agent_gates import _extract_refs, _norm, _section_label, requested_targets
from app.services.reading_agent_prompts import (
    READ_LIMIT,
    SKELETON_READ_LIMIT,
    SKELETON_SECTION_KEYS,
)

# 每节留存在证据库里的原句上限；按 [s12#n] 编号增量下发供模型直接引用。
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
        # 由阅读记忆带入摘录、本次没有真正读过的章节：可以引用，但不计入已读。
        self.inherited: set[str] = set()
        self._reported_quotes: set[str] = set()
        self._reported_tables: set[str] = set()

    # ---- 阅读记忆 -------------------------------------------------------
    def seed_memory(self, memory: dict[str, Any] | None) -> list[str]:
        """把同一文献此前精读抽到的摘录灌进会话，返回因此可直接引用的章节编号。

        用户这次点名了小节/附录时，只带摘要、引言、结论三节的摘录：点名式追问本来
        只需读那一节，带入全篇摘录只会把初始前缀撑大、把模型带偏。
        """
        if not isinstance(memory, dict):
            return []
        groups = requested_targets(self.question or "", self.reader)
        if groups:
            skeleton_ids = {
                section["section_id"]
                for section in self.reader.sections
                if not section["is_noise_section"]
                and any(
                    key in str(section["section_title"]).lower()
                    for keys in SKELETON_SECTION_KEYS
                    for key in keys
                )
            }
            allowed = skeleton_ids
        else:
            allowed = None
        bank = {
            section_id: [str(quote) for quote in quotes]
            for section_id, quotes in (memory.get("evidence_bank") or {}).items()
            if isinstance(quotes, list) and quotes and (allowed is None or section_id in allowed)
        }
        if not bank:
            return []
        self.evidence_bank.update(bank)
        for section_id in bank:
            self.section_digest.setdefault(
                section_id, str((memory.get("section_digest") or {}).get(section_id) or "")
            )
        self.section_digest = {key: value for key, value in self.section_digest.items() if value}
        self.table_bank.update(
            {
                element_id: str(chunk)
                for element_id, chunk in (memory.get("table_bank") or {}).items()
                if chunk
            }
        )
        self.tables_read.update(str(item) for item in memory.get("tables_read") or [])
        self.table_sections.update(str(item) for item in memory.get("table_sections") or [])
        for kind in ("eq", "table"):
            self.refs_seen[kind].update(
                str(item) for item in (memory.get("refs_seen") or {}).get(kind) or []
            )
        self.inherited = set(bank) - set(self.ledger)
        return sorted(
            (self.section_alias(section_id) for section_id in self.inherited),
            key=lambda alias: (len(alias), alias),
        )

    def is_read(self, section_id: str) -> bool:
        """本次读过，或阅读记忆里已有该节摘录。"""
        return section_id in self.ledger or section_id in self.inherited

    def forget_inherited(self, section_id: str) -> None:
        self.inherited.discard(section_id)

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
            raw_source = str(section.get("raw_text") or section["text"])
            for line in raw_source.splitlines():
                match = re.search(r"(?:\\tag\{\s*(\d{1,2})\s*\}|\(\s*(\d{1,2})\s*\))\s*$", line.strip())
                if match:
                    num = match.group(1) or match.group(2)
                    index["eq"].setdefault(num, set()).add(section["section_id"])
            for match in re.finditer(r"\bTable\s+(\d{1,2})\b", section["text"], flags=re.I):
                index["table"].setdefault(match.group(1), set()).add(section["section_id"])
        for element in getattr(self.reader, "elements", []) or []:
            sec_id = str(element.get("section_id") or "").strip()
            if not sec_id:
                continue
            el_text = str(element.get("text") or "")
            if element.get("element_type") == "equation" or "\\tag{" in el_text:
                for match in re.finditer(r"\\tag\{\s*(\d{1,2})\s*\}|\(\s*(\d{1,2})\s*\)\s*$", el_text):
                    num = match.group(1) or match.group(2)
                    index["eq"].setdefault(num, set()).add(sec_id)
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
        remaining = max(0, self.char_budget - self.chars_read)
        if remaining <= 0:
            alias = self.section_alias(section["section_id"])
            return (
                f"[{alias}] 本次精读字符预算已用尽（{self.chars_read}/{self.char_budget} 字），"
                "请基于已读摘录直接提交 final。"
            )
        limit = max(1, min(max(200, min(int(limit or READ_LIMIT), 2400)), remaining))
        chunk = text[offset : offset + limit]
        self.chars_read += len(chunk)
        key = section["section_id"]
        self.ledger[key] = self.ledger.get(key, 0) + len(chunk)
        self._remember(section, chunk)
        self.inherited.discard(section["section_id"])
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

    def read_sections_batch(self, section_ids: list[str], limit: int = 1600) -> str:
        """一次批量读取最多 4 个章节的开头正文，减少多轮往返延迟。"""
        if not isinstance(section_ids, list) or not section_ids:
            return "错误：section_ids 必须是非空章节编号列表（如 [\"s3\", \"s5\"]）。"
        per_limit = max(300, min(int(limit or 1600), 2000))
        blocks: list[str] = []
        if len(section_ids) > 4:
            skipped = ", ".join(str(x) for x in section_ids[4:])
            blocks.append(
                f"提示：单次最多批量读取 4 个章节，本次已读取前 4 个，其余章节（{skipped}）未读取，请另起一轮。"
            )
        for sid in section_ids[:4]:
            blocks.append(self.read_section(str(sid or ""), offset=0, limit=per_limit))
            if self.chars_read >= self.char_budget:
                break
        return "\n\n".join(blocks)

    def search_and_read(self, keyword: str, max_sections: int = 2, limit: int = 1400) -> str:
        """检索关键词并直接读取前 max_sections 个未读命中章节，把检索+读取合并为一步。"""
        keyword = str(keyword or "").strip()
        if len(keyword) < 2:
            return "错误：keyword 至少两个字符。"
        search_out = self.search(keyword, limit=8)
        cap = max(1, min(int(max_sections or 2), 3))
        per_limit = max(400, min(int(limit or 1400), 2000))
        hit_aliases: list[str] = []
        for match in re.finditer(r"-\s*\[(s\d+)\s*\|", search_out):
            alias = match.group(1)
            sec = self._resolve_section(alias)
            if sec and not self.is_read(sec["section_id"]) and alias not in hit_aliases:
                hit_aliases.append(alias)
            if len(hit_aliases) >= cap:
                break
        if not hit_aliases:
            return search_out
        read_blocks: list[str] = []
        probe_tokens = [keyword.lower(), *(t.lower() for t in keyword.split() if len(t) >= 2)]
        for alias in hit_aliases:
            sec = self._resolve_section(alias)
            sec_text = str((sec or {}).get("text") or "")
            sec_lower = sec_text.lower()
            offset = 0
            for token in probe_tokens:
                match_pos = sec_lower.find(token)
                if match_pos >= 0:
                    if match_pos >= per_limit - 200:
                        offset = max(0, match_pos - 300)
                    break
            read_blocks.append(self.read_section(alias, offset=offset, limit=per_limit))
            if self.chars_read >= self.char_budget:
                break
        return f"{search_out}\n\n[自动读取命中章节]\n" + "\n\n".join(read_blocks)

    def _track_refs(self, text: str) -> None:
        refs = _extract_refs(text)
        for kind in ("eq", "table"):
            self.refs_seen[kind].update(refs[kind])

    def _remember(self, section: dict[str, Any], chunk: str) -> None:
        """留存刚读过的可引用段落/微段，避免模型孤立断句或反复重读同一节。"""
        if not chunk:
            return
        self._track_refs(chunk)
        norm_chunk = _clean_text(chunk).lower()
        section_id = section["section_id"]

        # 1) 优先取本节真实入库的 prose element 段落分块（与当前读取窗口有文本交集）
        units: list[str] = []
        for el in self.reader.elements:
            if el.get("section_id") != section_id:
                continue
            el_type = str(el.get("element_type") or "text").lower()
            if "table" in el_type or "figure" in el_type or "picture" in el_type:
                continue
            el_text = _clean_text(el.get("text"))
            if len(el_text) < 20:
                continue
            probe = el_text[:80].lower()
            tail_probe = el_text[-80:].lower() if len(el_text) > 80 else probe
            if probe in norm_chunk or tail_probe in norm_chunk:
                clipped = (
                    el_text[:MAX_EVIDENCE_TEXT].rstrip() + "…"
                    if len(el_text) > MAX_EVIDENCE_TEXT
                    else el_text
                )
                if clipped not in units:
                    units.append(clipped)

        # 2) 若无对应 element 段落（如合成测试或纯文本兜底），把相邻 2-3 句合并成连贯微段
        if not units:
            sentences = split_sentences(chunk)
            buf: list[str] = []
            buf_len = 0
            for sent in sentences:
                if buf and (buf_len + len(sent) > 550 or len(buf) >= 3):
                    units.append(" ".join(buf))
                    buf = []
                    buf_len = 0
                buf.append(sent)
                buf_len += len(sent)
                if buf_len >= 220 and len(buf) >= 2:
                    units.append(" ".join(buf))
                    buf = []
                    buf_len = 0
            if buf:
                units.append(" ".join(buf))
            if len(units) < 2 and len(sentences) >= 2:
                units = list(sentences)

        scored: list[tuple[int, str]] = []
        for unit in units:
            if len(unit) > MAX_EVIDENCE_TEXT or not unit:
                continue
            math_hits = len(re.findall(r"[=<>αβγμσ∇√^_0-9]", unit))
            score = math_hits * 2 + min(len(unit), 360)
            scored.append((score, unit))
        scored.sort(key=lambda item: item[0], reverse=True)
        bank = self.evidence_bank.setdefault(section_id, [])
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

    @staticmethod
    def _search_tokens(keyword: str) -> list[str]:
        low = str(keyword or "").strip().lower()
        tokens = re.findall(r"[a-z0-9][a-z0-9_.-]{1,}|[\u4e00-\u9fff]{2,}", low)
        deduped: list[str] = []
        seen: set[str] = set()
        for tok in tokens:
            if tok not in seen:
                seen.add(tok)
                deduped.append(tok)
        return deduped

    def search(self, keyword: str, limit: int = 8) -> str:
        keyword = str(keyword or "").strip()
        if len(keyword) < 2:
            return "错误：keyword 至少两个字符。"
        max_hits = max(1, min(int(limit or 8), 12))
        matches: list[str] = []
        seen: set[str] = set()
        lower_kw = keyword.lower()

        # 1) 优先精确子串匹配
        for section in self.reader.sections:
            for sentence in split_sentences(section["text"]):
                if lower_kw not in sentence.lower():
                    continue
                key = _norm(sentence)[:120]
                if key in seen:
                    continue
                seen.add(key)
                matches.append(
                    f"- [{self.section_alias(section['section_id'])} | {section['section_number']}"
                    f" {section['section_title']} | 第 {section['page_start']} 页] {sentence[:240]}"
                )
                if len(matches) >= max_hits:
                    break
            if len(matches) >= max_hits:
                break

        # 2) 多词短语精确命中不足时，自动退回词元重叠打分（避免 “BLEU WMT” 等非相邻词返回 0 命中）
        tokens = self._search_tokens(keyword)
        if len(matches) < max_hits and len(tokens) >= 2:
            min_required = min(len(tokens), 2)
            scored_hits: list[tuple[int, int, str, str]] = []
            for section in self.reader.sections:
                for sentence in split_sentences(section["text"]):
                    sent_low = sentence.lower()
                    hit_count = sum(1 for tok in tokens if tok in sent_low)
                    if hit_count < min_required:
                        continue
                    key = _norm(sentence)[:120]
                    if key in seen:
                        continue
                    line = (
                        f"- [{self.section_alias(section['section_id'])} | {section['section_number']}"
                        f" {section['section_title']} | 第 {section['page_start']} 页] {sentence[:240]}"
                    )
                    scored_hits.append((hit_count, -len(sentence), key, line))
            scored_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _hits, _neg_len, key, line in scored_hits:
                if key in seen:
                    continue
                seen.add(key)
                matches.append(line)
                if len(matches) >= max_hits:
                    break

        if not matches:
            # 章节正文已剥离表格文本，数字/指标类关键词要到表格元素里找（同样支持多词重叠）。
            table_hits = [
                element
                for element in self.reader.elements
                if element.get("element_type") == "table"
                and (
                    lower_kw in str(element.get("text") or "").lower()
                    or (
                        len(tokens) >= 2
                        and sum(
                            1 for tok in tokens if tok in str(element.get("text") or "").lower()
                        )
                        >= min(len(tokens), 2)
                    )
                )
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

    def semantic_search(self, query: str, limit: int = 6) -> str:
        """跨语言/同义词向量语义检索本篇文献的段落与表格，补充字面检索的不足。"""
        query = str(query or "").strip()
        if len(query) < 2:
            return "错误：query 至少两个字符。"
        cap = max(1, min(int(limit or 6), 12))
        retrieve_fn = getattr(self.reader.retriever, "retrieve_child_candidates", None)
        if not callable(retrieve_fn):
            return self.search(query, limit=cap)
        try:
            hits = retrieve_fn(
                query,
                topn=cap,
                allowed_doc_hashes={self.reader.doc_hash},
            )
        except Exception:
            return self.search(query, limit=cap)
        if not hits:
            return self.search(query, limit=cap)
        lines: list[str] = []
        for item in hits[:cap]:
            meta = getattr(item, "metadata", None) or {}
            text = _clean_text(getattr(item, "text", "") or "")
            if not text:
                continue
            sec_id = str(meta.get("section_id") or "")
            alias = self.section_alias(sec_id) if sec_id else "s?"
            sec_title = str(meta.get("section_title") or "")
            page = meta.get("page") or meta.get("page_start") or "?"
            el_type = str(meta.get("element_type") or "text")
            tag = "表格" if "table" in el_type else "段落"
            lines.append(f"- [{alias} | {sec_title} | 第 {page} 页 | {tag}] {text[:320]}")
        if not lines:
            return self.search(query, limit=cap)
        return (
            f"语义检索 “{query}” 命中 {len(lines)} 处（可用 read_section / read_table 读取完整上下文）：\n"
            + "\n".join(lines)
        )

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
                (item for item in matches if item["section_id"] not in self.evidence_bank), None
            )
            if section is None:
                continue
            self.read_section(section["section_id"], 0, SKELETON_READ_LIMIT)
            read_ids.append(section["section_id"])
        self.prefilled = list(read_ids)
        # 阅读记忆里已有摘要/结论摘录时不再重读，但仍视为骨架已就位。
        for section in sections:
            if section["section_id"] in self.inherited and any(
                key in str(section["section_title"]).lower()
                for keys in SKELETON_SECTION_KEYS
                for key in keys
            ):
                read_ids.append(section["section_id"])
        self.last_result = ""
        return read_ids

    @staticmethod
    def _question_terms(question: str) -> set[str]:
        text = str(question or "").lower()
        terms = set(re.findall(r"[a-z][a-z0-9\-]{1,}", text))
        for run in re.findall(r"[\u4e00-\u9fff]+", text):
            terms.update(run[index : index + 2] for index in range(max(len(run) - 1, 1)))
        return terms

    def _ordered_bank(self, question: str) -> dict[str, list[str]]:
        """摘录按与问题的相关度排序（相同则按章节顺序），相关章节才不会被首轮上限挤掉。"""
        terms = self._question_terms(question)
        if not terms:
            return self.evidence_bank
        scored: list[tuple[int, int, str, list[str]]] = []
        for section_id, quotes in self.evidence_bank.items():
            section = self._resolve_section(section_id) or {}
            haystack = " ".join(
                [
                    str(section.get("section_title", "")),
                    self.section_digest.get(section_id, ""),
                    *quotes,
                ]
            ).lower()
            hits = sum(1 for term in terms if term in haystack)
            alias = self.section_alias(section_id)
            order = int(alias[1:]) if alias[1:].isdigit() else 10**6
            scored.append((-hits, order, section_id, quotes))
        scored.sort(key=lambda item: (item[0], item[1]))
        return {section_id: quotes for _, _, section_id, quotes in scored}

    def _requested_unread_hints(self, steps_left: int) -> list[str]:
        """返回用户点名但尚未读取的正文章节提示，避免直到提交 final 才被闸门退回。"""
        if steps_left <= 1:
            return []
        return [
            f"{self.section_alias(section['section_id'])} {_section_label(section)} {section['section_title']}"
            for group in requested_targets(self.question or "", self.reader)
            for section in group["sections"]
            if not section["is_noise_section"] and not self.is_read(section["section_id"])
        ][:4]

    def _pending_ref_hints(self) -> list[str]:
        """扫描已读文本引用但定义所在章节尚未读取的 Eq./Table 编号。"""
        pending_refs: list[str] = []
        for kind, label in (("eq", "Eq."), ("table", "Table ")):
            for number in self.refs_seen.get(kind, set()):
                target_ids = self.ref_index.get(kind, {}).get(number)
                if not target_ids:
                    continue
                if any(
                    self.is_read(target) or target in self.table_sections for target in target_ids
                ):
                    continue
                target = self._resolve_section(next(iter(target_ids))) or {}
                pending_refs.append(
                    f"{label}{number} → {_section_label(target)} "
                    f"{target.get('section_title', '')}（未读）"
                )
        return pending_refs

    def bootstrap_prompt(self, *, question: str, doc_meta: dict[str, Any]) -> str:
        """构建只发送一次的静态初始前缀（论文元信息 + 完整目录 + 预读骨架摘录），最大化 KV Prefix Cache 命中。"""
        outline_lines: list[str] = []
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
        prefill_char_cap = max(1500, int(self.char_budget * 0.3))
        used_chars = 0
        truncated_prefill = False
        bank_lines: list[str] = []
        for section_id, quotes in self._ordered_bank(question).items():
            section = self._resolve_section(section_id) or {}
            header_line = (
                f"- {self.section_alias(section_id)} | {section.get('section_number', '')} "
                f"{section.get('section_title', '')}"
            )
            section_lines: list[str] = []
            section_chars = len(header_line) + 1
            for number, quote in enumerate(quotes, 1):
                ref = f"{self.section_alias(section_id)}#{number}"
                quote_line = f"  · [{ref}] {quote}"
                if bank_lines and used_chars + section_chars + len(quote_line) + 1 > prefill_char_cap:
                    truncated_prefill = True
                    break
                if not bank_lines and section_lines and section_chars + len(quote_line) + 1 > prefill_char_cap:
                    truncated_prefill = True
                    break
                self._reported_quotes.add(ref)
                section_lines.append(quote_line)
                section_chars += len(quote_line) + 1
            if section_lines:
                bank_lines.append(header_line)
                bank_lines.extend(section_lines)
                used_chars += section_chars
            if truncated_prefill:
                break
        if truncated_prefill:
            bank_lines.append("（其余预读摘录将在后续轮次按需增量下发）")
        table_lines: list[str] = []
        table_budget = max(800, prefill_char_cap - used_chars)
        table_used = 0
        for element_id, chunk in self.table_bank.items():
            element = self._table_by_id.get(element_id) or {}
            line = (
                f"- {self.element_alias(element_id)} | {element.get('section_title', '')} "
                f"| 第 {element.get('page', '')} 页: {chunk[:500]}"
            )
            if table_lines and table_used + len(line) + 1 > table_budget:
                break
            self._reported_tables.add(element_id)
            table_lines.append(line)
            table_used += len(line) + 1
        prefill_block = (
            "\n预读摘录（final 的 quotes 可直接写引用号如 s1#1）：\n" + "\n".join(bank_lines)
            if bank_lines
            else ""
        )
        if table_lines:
            prefill_block += "\n\n预读表格摘录（表格引文可从这里复制）：\n" + "\n".join(table_lines)
        return (
            f"论文：{doc_meta['title']}（{doc_meta.get('year') or '年份未知'}，"
            f"{doc_meta['section_count']} 节，{doc_meta['chunk_count']} 片段，"
            f"{doc_meta['table_count']} 表 {doc_meta['image_count']} 图）\n"
            f"用户意图：{question or '（未指定，按标准精读处理）'}\n\n"
            f"章节清单（编号 | 标题 | 页码 | 字数 | 表/图）：\n"
            + "\n".join(outline_lines)
            + prefill_block
            + f"\n\n预算上限：{self.char_budget} 字 / {self.max_steps} 步。\n"
            "请开始调用工具读取关键章节，或信息充足时直接提交 final。"
        )

    def prepare_step_delta(
        self, *, question: str, steps_left: int
    ) -> tuple[str, list[str], list[str]]:
        """构建每轮追加的增量消息，但先不提交已下发标记，由调用方在模型成功响应后再提交。"""
        step_char_cap = max(1500, int(self.char_budget * 0.25))
        new_quotes: list[str] = []
        pending_quote_refs: list[str] = []
        used_quote_chars = 0
        for section_id, quotes in self._ordered_bank(question).items():
            if len(new_quotes) >= 12 or used_quote_chars >= step_char_cap:
                break
            alias = self.section_alias(section_id)
            for number, quote in enumerate(quotes, 1):
                if len(new_quotes) >= 12:
                    break
                ref = f"{alias}#{number}"
                if ref in self._reported_quotes:
                    continue
                line = f"· [{ref}] {quote}"
                if new_quotes and used_quote_chars + len(line) + 1 > step_char_cap:
                    break
                pending_quote_refs.append(ref)
                new_quotes.append(line)
                used_quote_chars += len(line) + 1
        new_tables: list[str] = []
        pending_table_ids: list[str] = []
        used_table_chars = 0
        for element_id, chunk in self.table_bank.items():
            if len(new_tables) >= 4:
                break
            if element_id in self._reported_tables:
                continue
            element = self._table_by_id.get(element_id) or {}
            line = (
                f"- {self.element_alias(element_id)} | {element.get('section_title', '')} "
                f"| 第 {element.get('page', '')} 页: {chunk[:500]}"
            )
            if new_tables and used_table_chars + len(line) + 1 > 2000:
                break
            pending_table_ids.append(element_id)
            new_tables.append(line)
            used_table_chars += len(line) + 1
        parts: list[str] = []
        if self.last_result:
            parts.append(f"工具执行结果：\n{self.last_result}")
        if new_quotes:
            parts.append("新增可引用摘录编号：\n" + "\n".join(new_quotes))
        if new_tables:
            parts.append("新增已读表格摘录（表格引文可从这里复制）：\n" + "\n".join(new_tables))
        requested_unread = self._requested_unread_hints(steps_left)
        if requested_unread:
            parts.append("用户点名、尚未读取的章节：\n- " + "\n- ".join(requested_unread))
        pending_refs = self._pending_ref_hints()
        if pending_refs:
            parts.append(
                "定义未读提醒（final 引用这些编号会被退回）：\n- " + "\n- ".join(pending_refs[:6])
            )
        parts.append(
            f"预算进度：已读 {self.chars_read}/{self.char_budget} 字，剩余 {steps_left} 步。"
        )
        if self.chars_read >= self.char_budget:
            parts.append("注意：读取预算已用尽，本轮必须提交 final。")
        if steps_left <= 1:
            parts.append(f"注意：本轮只剩 {steps_left} 步，必须立即提交 final，不要再调用工具。")
        elif steps_left <= 3:
            parts.append(f"注意：只剩 {steps_left} 步，先补最关键缺口，下一步立即提交 final。")
        return "\n\n".join(parts), pending_quote_refs, pending_table_ids

    def commit_reported(self, quote_refs: list[str], table_ids: list[str]) -> None:
        """在模型成功接收该轮增量消息后提交已下发标记，避免重试丢失摘录。"""
        self._reported_quotes.update(quote_refs)
        self._reported_tables.update(table_ids)

    def step_delta(self, *, question: str, steps_left: int) -> str:
        """构建每轮追加的增量消息并立即提交已下发标记。"""
        text, quote_refs, table_ids = self.prepare_step_delta(
            question=question, steps_left=steps_left
        )
        self.commit_reported(quote_refs, table_ids)
        return text
