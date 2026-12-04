"""工具循环精读 Agent：读什么由模型决定，代码只负责取证与校验。

与确定性流水线（`reading_agent.ReaderAgent`）的区别：

1. 不再按章节角色标签挑选 Method / Experiments，而是把「列章节、读章节、检索原句、
   读表格」交给模型自己按需调用；
2. 每轮上下文只放一张代码重写的状态卡（已读章节、字符预算、剩余步数），
   章节原文存在外部事实库里，模型要细节就用 offset 续读，避免上下文被原文堆满；
3. 提交结论时要求每条论断附带逐字引文与 section_id，代码校验引文确实出现在原文中
   才编号 `E#`；对不上的整条丢弃，并记入 trace 的 `unverified` 计数。

模型不可用时，路由层回退到确定性流水线，接口行为不变。
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from app.services.reading_agent import (
    DocumentReader,
    ReadingAgent,
    _citation,
    _clean_text,
    _message_text,
    _parse_json_object,
    split_sentences,
)

CATEGORY_LABELS = {
    "contributions": "贡献与主张",
    "method": "方法与机制",
    "experiments": "实验与结果",
    "limitations": "局限与未来工作",
}
DEFAULT_ORDER = ["contributions", "method", "experiments", "limitations"]
MAX_STEPS = 22
MAX_CHARS = 30000
READ_LIMIT = 2000
FULL_TEXT_MAX_CHARS = 16000
FULL_TEXT_MAX_SECTIONS = 8
CATEGORY_SECTION_HINTS = {
    "contributions": ("abstract", "introduction", "contribution", "overview"),
    "method": (
        "method",
        "approach",
        "model",
        "architecture",
        "algorithm",
        "preliminar",
        "background",
        "appendix",
    ),
    "experiments": (
        "experiment",
        "result",
        "evaluation",
        "translation",
        "ablation",
        "analysis",
        "appendix",
    ),
    "limitations": ("limitation", "discussion", "conclusion", "future", "appendix"),
}
MAX_NOTES_PER_CATEGORY = 8

TOOL_GUIDE = """可用工具（每次只调用一个）：
1. list_sections {} → 全部章节的编号、标题、页码、字数、表格/图数量（不含章节角色标签，由你判断）
2. read_section {"section_id": "...", "offset": 0, "limit": 2000} → 读取章节原文窗口；越界自动截断
3. search {"keyword": "...", "limit": 8} → 在整篇章节里检索原句，返回命中句与所在章节、页码
4. list_elements {} → 表格与配图的清单（element_id、所在章节、页码、字数）
5. read_table {"element_id": "...", "limit": 1200} → 读取表格原文窗口"""

SYSTEM_PROMPT = f"""你是科研论文精读 Agent。你的任务不是按固定流程走，而是自己判断该读哪些章节、
读到什么程度，最后交出可核验的结构化笔记。

硬性要求：
- 只能引用来自己读取过的章节或表格原文，逐字复制，不得改写、翻译或拼接；不得引入外部知识。
- 每条论断必须附至少一条逐字引文（英文原句按原文照抄）和它所在的 section_id。
  `quote.text` 必须是章节正文里的完整句子，不能是章节标题、不能是你的中文概括或改写；
  如果只记得章节标题，先重新读该节再引用。
- 四个模块固定为 contributions（贡献与主张）、method（方法与机制）、experiments（实验与结果）、
  limitations（局限与未来工作）；你可以自行决定每个模块写几条、哪些模块判为缺失，
  但不得新增模块名，也不得用结论段硬凑“局限”。
- 一次精读有步数和字符预算；预算紧张时优先补齐缺口最大的模块，而不是把一篇读到底。
- 质量下限：只要索引中存在对应材料，每个模块应尽量拿到 2-4 条互不重复的证据，
  让最终归纳能写清“做了什么、怎么做、结果是多少、限制在哪”，而不是每个模块一句话。
  有摘要、引言、方法、实验、结论这类章节时，默认至少覆盖摘要 + 方法 + 实验/结果 + 结论，
  不要只读结论段就提交 final。
- 实验模块优先取主结果：数据集、评价指标、与最强基线的对比数字、训练成本；有主结果表就读表，
  不要只写消融或变体实验。方法模块要覆盖整体结构与关键计算步骤；贡献要写清与前人工作的差异。
- 用户点名要的章节、公式或实验（例如“3.3 的公式”“4.4 插值实验”“附录推导”），
  必须作为对应模块的具体证据写出来，claim 里要写出公式/损失的名字与关键项（如 Lsimple、L0、数据缩放），
  不能只给通用摘要或“详见某节”；读到了却写不进去，视为没完成任务。
- 用户点名要附录推导时，先读附录再补其他细节，不要把附录留到最后一步；附录引文同样要逐字原句。
- 如果结论/讨论里明确写了局限、失败情形或未来工作，必须放进 limitations 并引用原句；
  只有确实读过后仍没有这类表述，才可把 limitations 标为 missing，不能默认留空。
- 背景知识不足不是终点：哪一块只有标题或概述，就继续 read_section / search / read_table 把正文补上，
  直到拿到逐字原句；只有在预算耗尽且确实读不到时才在 missing 里说明。
- 读到 “Eq. (12)”“Table 1”这类引用时，先看状态卡的章节速览和“定义未读”提示；
  如果公式/表格的定义不在本节，先读定义所在章节，再在自己的 claim 里引用编号。final 里出现
  未读定义章节的 Eq./Table 编号会被代码退回。
- 章节速览只帮你建立跨节关系，不能直接当引文；quote.text 仍必须逐字复制原文摘录或重新读到的原句。
- 收束条件：四个模块都已有 2 条以上可引用证据，或某模块已明确读到“未提及/仅在小数据集验证”，
  才提交 final；工具调用通常 8-14 次完成，预算足够时不要停在最低限度，超过 16 次会被强制收束。

{TOOL_GUIDE}

每轮只输出一个 JSON，二选一：
A. 调用工具：{{"tool": "<工具名>", "args": {{...}}, "why": "<一句话说明为什么要这一步>"}}
B. 提交结论：
{{"final": {{"notes": [{{"category": "contributions", "claim": "<一条中文要点，写清具体结论/数字/组件，不要空话>",
   "quotes": [{{"section_id": "s_3", "text": "<逐字英文原句>"}}]}}],
   "missing": ["limitations"], "review": "<一句话说明哪些模块证据不足、为什么>"}}}}

不要输出 JSON 以外的内容；不要重复调用同一段已经读过的内容。"""

STATE_TEMPLATE = """论文：{title}（{year}，{section_count} 节，{chunk_count} 片段，{table_count} 表 {image_count} 图）
用户意图：{question}

章节清单（section_id | 标题 | 页码 | 字数 | 表/图）：
{outline}

已读章节：{read_sections}
{digest_block}{evidence_block}{table_block}{gap_block}最近决策：
{recent}
预算：已读 {chars_read} 字 / 上限 {char_budget} 字；剩余步数 {steps_left}/{max_steps}
{last_block}
下一轮：继续调用工具，或提交 final。"""


FULL_TEXT_SYSTEM_PROMPT = """你是科研论文精读 Agent。这篇论文足够短，全文已经一次性提供给你，
不需要再调用工具。请直接通读全文，按四个固定模块交出可核验的结构化笔记：
contributions / method / experiments / limitations。

要求：
- 只能引用给你全文里的原句，逐字复制，不得翻译、改写或拼接；quote.text 不能是章节标题。
- 每条 claim 写清具体组件、公式名、数据集、指标或数字；每个模块尽量 2-4 条证据。
- 用户点名的章节、公式或实验必须写进对应模块，不能只给概述。
- 只输出一个 JSON：{"final":{"notes":[{"category":"method","claim":"...",
  "quotes":[{"section_id":"...","text":"..."}]}],"missing":[],"review":"..."}}
- 不要输出 JSON 以外的任何内容。"""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _section_label(section: dict[str, Any]) -> str:
    """章节标题里的编号（3.4 / A）优先，其次才是索引自带的序号。"""
    title = str(section.get("section_title") or "")
    match = re.match(r"\s*([A-Za-z]|\d+(?:\.\d+)*)\b", title)
    if match:
        return match.group(1)
    return str(section.get("section_number") or "").strip()


def _mostly_covered(claim: str, text: str) -> bool:
    """claim 的主要内容已出现在归纳里时不再重复追加。"""

    def grams(value: str) -> set[str]:
        clean = re.sub(r"[\s，。；、：:（）()\[\]“”\"'…,.]+", "", value)
        return {clean[i : i + 4] for i in range(max(0, len(clean) - 3))}

    claim_grams = grams(claim)
    if not claim_grams:
        return True
    return len(claim_grams & grams(text)) / len(claim_grams) >= 0.4


def _extract_refs(text: str) -> dict[str, set[str]]:
    """抽取文本里的公式、表格与章节引用编号。"""
    refs: dict[str, set[str]] = {"eq": set(), "table": set(), "section": set()}
    for match in re.finditer(r"\bEq(?:uation)?\.?\s*\(?\s*(\d{1,2})\s*\)?", text, flags=re.I):
        refs["eq"].add(match.group(1))
    for match in re.finditer(r"\bTable\s+(\d{1,2})\b", text, flags=re.I):
        refs["table"].add(match.group(1))
    for match in re.finditer(r"\bSection\s+(\d+(?:\.\d+)*)", text, flags=re.I):
        refs["section"].add(match.group(1))
    return refs


# ---- 质量闸门分类 --------------------------------------------------------
# 硬错误：引文不可核验 / 用户点名未覆盖 / 引用了没读过的定义，值得多花步数补证；
# 软问题：证据偏少、模块偏置，最后一步按当前版本收束，不拖延。
HARD_GATE_KINDS = ("protocol", "quote", "requested", "ref")
GATE_KIND_LABELS = {
    "protocol": "协议错误",
    "quote": "引文不可核验",
    "requested": "点名内容未覆盖",
    "ref": "引用未读定义",
    "coverage": "证据覆盖不足",
}

APPENDIX_TITLE_KEYS = ("appendix", "extended derivation", "derivation", "附录")
# 用户问“公式/推导”时，claim 里至少要出现其中一个标记，否则只是在写通用描述。
FORMULA_MARKERS = ("公式", "目标", "损失", "参数化", "解码", "缩放", "等式", "=", "推导")
# 形如 Lsimple / L0 / x_0 / q(x_t) 的公式记号；claim 提到了、归纳里却没有时补写进去。
_FORMULA_TOKEN_RE = re.compile(
    r"\bL(?:simple|vlb|cond|\d+|[a-z]\d*)\b|\b[A-Za-z]{1,3}_[A-Za-z0-9]{1,3}\b|"
    r"\bEq\.\s*\(?\d+\)?|[α-ωΑ-Ω]",
    flags=re.I,
)
# 按章节标题判断“该节核心内容是否被引文支撑”的检查项，数据驱动，不写死某篇论文。
SECTION_CONTENT_CHECKS = (
    {
        "title_keys": ("simplified", "simple objective", "simplif"),
        "name": "简化后的训练目标",
        "source_keys": ("simple objective", "simplif", "reweight", "re-weight"),
        "quote_keys": ("simpl", "weight", "reweight", "objective"),
    },
)


def formula_tokens(text: str) -> set[str]:
    return {match.group(0).replace(" ", "").lower() for match in _FORMULA_TOKEN_RE.finditer(text)}


def requested_targets(question: str, reader: DocumentReader) -> list[dict[str, Any]]:
    """解析用户点名的内容：带编号的小节（3.4）与附录，映射到索引里的章节。

    闸门、状态卡、归纳约束共用这一份解析，避免三处各写一套正则。
    """
    text = str(question or "")
    numbers = list(dict.fromkeys(re.findall(r"\b\d{1,2}(?:\.\d{1,2})+\b", text)))[:5]
    targets: list[dict[str, Any]] = []
    for number in numbers:
        sections = [
            section
            for section in reader.sections
            if not section["is_noise_section"] and _section_label(section) == number
        ]
        if sections:
            targets.append({"label": f"{number} 节", "sections": sections, "kind": "section"})
    wants_appendix = "附录" in text or "appendix" in text.lower()
    if wants_appendix:
        appendix_sections = [
            section
            for section in reader.sections
            if not section["is_noise_section"]
            and any(key in str(section["section_title"]).lower() for key in APPENDIX_TITLE_KEYS)
        ]
        if appendix_sections:
            targets.append(
                {
                    "label": "附录推导",
                    "sections": appendix_sections,
                    "kind": "appendix",
                }
            )
    return targets


def _section_display(section: dict[str, Any]) -> str:
    """“3.4 Simplified training objective”；标题自带编号时不重复前缀。"""
    title = str(section.get("section_title") or "").strip()
    label = _section_label(section)
    if label and not title.lower().startswith(label.lower()):
        return f"{label} {title}".strip()
    return title or label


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
        self._call_signatures: list[str] = []
        self._table_by_id = {
            element["element_id"]: element
            for element in reader.elements
            if element.get("element_type") == "table"
        }
        self.ref_index = self._build_ref_index()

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
                f"- {section['section_id']} | {section['section_number']} "
                f"{section['section_title']} | 第 {section['page_start']}-{section['page_end']} 页"
                f" | {len(section['text'])} 字 | 表 {sum(1 for e in self._table_by_id.values() if e['section_id'] == section['section_id'])}"
                f" 图 {len(section['images'])}"
            )
        return f"共 {len(lines)} 个正文章节：\n" + "\n".join(lines)

    def _resolve_section(self, section_id: str) -> dict[str, Any] | None:
        wanted = str(section_id or "").strip()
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
                f"{s['section_id']}({s['section_title']})"
                for s in self.reader.sections
                if not s["is_noise_section"]
            )
            return (
                f"错误：section_id 不存在（{section_id}）。可用 id：{valid[:600]}。"
                "只能使用章节清单里的 section_id。"
            )
        text = section["text"]
        total = len(text)
        offset = max(0, min(int(offset or 0), total))
        limit = max(200, min(int(limit or READ_LIMIT), 2400))
        chunk = text[offset : offset + limit]
        self.chars_read += len(chunk)
        self.ledger[section_id] = self.ledger.get(section_id, 0) + len(chunk)
        self._remember(section, chunk)
        if offset >= total:
            return f"[{section_id}] 已读到末尾（全文 {total} 字）。"
        header = (
            f"[{section_id} {section['section_number']} {section['section_title']}"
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
            scored.append((math_hits * 2 + min(len(unit), 200), unit))
        scored.sort(key=lambda item: item[0], reverse=True)
        bank = self.evidence_bank.setdefault(section["section_id"], [])
        for _, unit in scored:
            if unit in bank:
                continue
            bank.append(unit)
            if len(bank) >= 4:
                break
        if len(bank) > 4:
            del bank[4:]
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
                    f"- [{section['section_id']} | {section['section_number']}"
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
                    f"- [表格 {element['element_id']} | {element['section_title']}"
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
                    f"- [表格] {element['element_id']} | {element['section_title']}"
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
        element = self._table_by_id.get(str(element_id or "").strip())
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
            f"[表格 {element['element_id']} | {element['section_title']}"
            f" | 第 {element['page']} 页 | {len(text)} 字]\n{chunk}"
        )

    # ---- 状态卡 --------------------------------------------------------
    def state_card(self, *, question: str, steps_left: int, doc_meta: dict[str, Any]) -> str:
        read_bits = []
        for section_id, chars in self.ledger.items():
            section = self._resolve_section(section_id) or {}
            read_bits.append(
                f"{section.get('section_number', '')} {section.get('section_title', section_id)}"
                f"（{chars} 字）"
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
                f"- {section['section_id']} | {section['section_title']}"
                f" | 第 {section['page_start']}-{section['page_end']} 页"
                f" | {len(section['text'])} 字 | 表{tables} 图{len(section['images'])}"
            )
        recent = "\n".join(self.recent[-5:]) if self.recent else "（暂无）"
        bank_lines = []
        bank_chars = 0
        for section_id, quotes in self.evidence_bank.items():
            section = self._resolve_section(section_id) or {}
            bank_lines.append(
                f"- {section_id} | {section.get('section_number', '')} "
                f"{section.get('section_title', '')}"
            )
            for quote in quotes:
                if bank_chars + len(quote) > 8000:
                    break
                bank_lines.append(f"  · {quote}")
                bank_chars += len(quote)
            if bank_chars >= 8000:
                break
        evidence_block = (
            "已读原文摘录（可直接从下面逐字复制 quote.text，不要改写公式；不足再读）：\n"
            + "\n".join(bank_lines)
            + "\n"
            if bank_lines
            else ""
        )
        table_lines = []
        for element_id, chunk in self.table_bank.items():
            element = self._table_by_id.get(element_id) or {}
            table_lines.append(
                f"- {element_id} | {element.get('section_title', '')} "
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
                f"- {section_id} | {_section_label(section)} "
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


class AgenticReadingAgent:
    """模型自主决定阅读路径的精读 Agent，输出结构与确定性流水线兼容。"""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        *,
        max_steps: int = MAX_STEPS,
        on_progress: Callable[[str], None] | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.max_steps = max_steps
        self.on_progress = on_progress

    # ---- 主循环 --------------------------------------------------------
    def run(
        self,
        doc_id: str,
        *,
        focus: str = "",
        question: str = "",
        max_chars_per_section: int = 2400,
        mode: str = "tool",
    ) -> dict[str, Any]:
        if self.llm is None:
            raise ValueError("模型未就绪，无法运行工具循环精读")
        reader = DocumentReader(self.retriever, doc_id)
        session = _ReadingSession(reader, char_budget=MAX_CHARS, max_steps=self.max_steps)
        art = reader.read_table_or_figure(max_items=4)
        doc_meta = {
            "title": reader.title,
            "year": reader.year,
            "section_count": len([s for s in reader.sections if not s["is_noise_section"]]),
            "chunk_count": sum(s["chunk_count"] for s in reader.sections),
            "table_count": len(art["tables"]),
            "image_count": len(art["images"]),
        }
        intent = "；".join(bit for bit in [focus and f"侧重：{focus}", question] if bit)
        session.question = intent
        if self._full_text_eligible(reader, mode, intent):
            result = self._run_full_text(
                reader, focus=focus, intent=intent, doc_meta=doc_meta, art=art
            )
            if result is not None:
                return result
            logger.info("短文档全文模式未产出可核验结论，回退章节工具循环")
        final_payload: dict[str, Any] | None = None
        step = 0
        soft_cap = self.max_steps
        while True:
            step += 1
            if step > soft_cap:
                break
            steps_left = soft_cap - step + 1
            card = session.state_card(question=intent, steps_left=steps_left, doc_meta=doc_meta)
            if session.chars_read >= session.char_budget:
                card += "\n注意：读取预算已用尽，本轮必须提交 final。"
            if steps_left <= 1:
                card += f"\n注意：本轮只剩 {steps_left} 步，必须立即提交 final，不要再调用工具。"
            elif steps_left <= 3:
                card += f"\n注意：只剩 {steps_left} 步，先补最关键的缺口，下一步立即提交 final。"
            try:
                response = self.llm.invoke(
                    [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=card)]
                )
                raw = _message_text(response)
            except Exception as exc:
                logger.warning(f"工具循环精读调用失败（第 {step} 步）：{exc}")
                break
            payload = _parse_json_object(raw)
            if not isinstance(payload, dict):
                logger.debug(f"精读第 {step} 步输出无法解析：{raw[:300]}")
                session.invalid_steps += 1
                session.last_result = "上一轮输出不是合法 JSON，请严格按协议输出一个 JSON 对象。"
                session.trace.append({"action": "invalid_output", "step": step})
                if session.invalid_steps >= 3:
                    break
                continue

            if isinstance(payload.get("final"), dict):
                kind, feedback = self._final_feedback(payload["final"], reader, session)
                if feedback and session.chars_read < session.char_budget - 3000:
                    hard = kind in HARD_GATE_KINDS
                    if session.final_rejects >= 3:
                        logger.warning(
                            f"精读 final 连续不合格，按当前版本收束：[{kind}] {feedback}"
                        )
                    elif steps_left <= 1 and hard and soft_cap < self.max_steps + 2:
                        soft_cap = self.max_steps + 2
                        self._reject_final(
                            session, step=step, kind=kind, feedback=feedback, recent=True
                        )
                        logger.info(f"最后一步 final 不合格，延长 {soft_cap - step} 步补证")
                        continue
                    elif steps_left >= 2:
                        self._reject_final(
                            session, step=step, kind=kind, feedback=feedback, recent=True
                        )
                        continue
                    elif hard:
                        self._reject_final(session, step=step, kind=kind, feedback=feedback)
                        continue
                final_payload = payload["final"]
                session.trace.append({"action": "final", "step": step})
                break

            tool = str(payload.get("tool") or "").strip()
            args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
            self._report_progress(session, tool, args)
            why = _clean_text(payload.get("why"))[:160]
            signature = json.dumps({"tool": tool, "args": args}, sort_keys=True, ensure_ascii=False)
            repeated = signature in session.cache
            if repeated:
                result = f"（重复调用，以下为上次结果）\n{session.cache[signature][:1200]}"
            else:
                result = self._call_tool(session, tool, args)
                session.cache[signature] = result
            logger.debug(f"精读第 {step} 步：{tool} {signature} why={why}")
            session._call_signatures.append(signature)
            session.last_result = result[:2400]
            session.recent.append(
                f"#{step} {tool} {json.dumps(args, ensure_ascii=False)[:80]}"
                f" → {result.replace(chr(10), ' ')[:120]}"
            )
            session.trace.append(
                {
                    "action": "tool",
                    "step": step,
                    "tool": tool,
                    "args": args,
                    "why": why,
                    "repeated": repeated,
                    "chars": len(result),
                    "chars_total": session.chars_read,
                }
            )
            if repeated:
                session.invalid_steps = 0
                session.last_result = (
                    "（重复调用）同一章节同一窗口已读过，原文摘录已放在状态卡里，"
                    "直接从那里复制引文；请改读未读章节，或立即提交 final。"
                )
            if session.chars_read >= session.char_budget:
                session.last_result += "\n读取预算已用尽，必须提交 final。"

        if not final_payload:
            raise ValueError("模型未在步数预算内提交结论")

        notes, verification = self._verify_notes(reader, final_payload)
        if verification["verified"] == 0:
            raise ValueError("模型提交的引文无法在原文中定位")

        return self._build_result(
            reader,
            notes,
            verification,
            final_payload,
            focus=focus,
            intent=intent,
            doc_meta=doc_meta,
            art=art,
            trace=session.trace,
            sections_read=sorted(session.ledger.keys()),
            chars_read=session.chars_read,
            char_budget=session.char_budget,
            mode="tool",
        )

    @staticmethod
    def _full_text_eligible(reader: DocumentReader, mode: str, intent: str) -> bool:
        """短论文一次性全文；长论文、点名小节或附录时继续章节循环。"""
        mode = (mode or "auto").strip().lower()
        if mode == "tool":
            return False
        sections = [section for section in reader.sections if not section["is_noise_section"]]
        total_chars = sum(len(section["text"]) for section in sections)
        if total_chars > FULL_TEXT_MAX_CHARS or len(sections) > FULL_TEXT_MAX_SECTIONS:
            return False
        if mode == "full":
            return True
        text = str(intent or "")
        if re.search(r"\b\d{1,2}(?:\.\d{1,2})+\b", text):
            return False
        if "附录" in text or "appendix" in text.lower():
            return False
        if any(key in text for key in ("逐节", "按章节", "每一节")):
            return False
        return True

    def _run_full_text(
        self,
        reader: DocumentReader,
        *,
        focus: str,
        intent: str,
        doc_meta: dict[str, Any],
        art: dict[str, Any],
    ) -> dict[str, Any] | None:
        sections = [section for section in reader.sections if not section["is_noise_section"]]
        parts = []
        for section in sections:
            parts.append(
                f"[{section['section_id']} | {_section_label(section)} "
                f"{section['section_title']} | 第 {section['page_start']}-{section['page_end']} 页]\n"
                f"{section['text']}"
            )
        document = "\n\n".join(parts)
        human = (
            f"论文：{doc_meta['title']}（{doc_meta.get('year') or '年份未知'}）\n"
            f"用户意图：{intent or '（未指定，按标准精读处理）'}\n"
            f"章节数：{len(sections)}；全文 {len(document)} 字。\n\n{document}\n\n"
            "请直接输出 final JSON。"
        )
        for attempt in range(2):
            try:
                response = self.llm.invoke(
                    [SystemMessage(content=FULL_TEXT_SYSTEM_PROMPT), HumanMessage(content=human)]
                )
                raw = _message_text(response)
            except Exception as exc:
                logger.warning(f"全文模式调用失败：{exc}")
                return None
            payload = _parse_json_object(raw)
            if isinstance(payload, dict) and isinstance(payload.get("final"), dict):
                notes, verification = self._verify_notes(reader, payload["final"])
                if (
                    verification["verified"] > 0
                    and len([category for category, values in notes.items() if values]) >= 2
                ):
                    trace = [
                        {
                            "action": "full_text",
                            "step": 1,
                            "chars": len(document),
                            "sections": len(sections),
                            "attempt": attempt + 1,
                        }
                    ]
                    return self._build_result(
                        reader,
                        notes,
                        verification,
                        payload["final"],
                        focus=focus,
                        intent=intent,
                        doc_meta=doc_meta,
                        art=art,
                        trace=trace,
                        sections_read=[section["section_id"] for section in sections],
                        chars_read=len(document),
                        char_budget=MAX_CHARS,
                        mode="full",
                    )
            human += (
                "\n上一轮没有给出可核验的 final；只输出一个 JSON 对象，quote 必须逐字复制全文原句。"
            )
        return None

    def _build_result(
        self,
        reader: DocumentReader,
        notes: dict[str, list[dict[str, Any]]],
        verification: dict[str, Any],
        final_payload: dict[str, Any],
        *,
        focus: str,
        intent: str,
        doc_meta: dict[str, Any],
        art: dict[str, Any],
        trace: list[dict[str, Any]],
        sections_read: list[str],
        chars_read: int,
        char_budget: int,
        mode: str,
    ) -> dict[str, Any]:
        agent = ReadingAgent(self.retriever, llm=self.llm)
        self._emit_progress("取证完成，正在归纳四个模块")
        all_evidence = [item for values in notes.values() for item in values]
        terms = ReadingAgent._key_terms(reader, all_evidence)
        coverage = {category: len(notes.get(category, [])) for category in CATEGORY_LABELS}
        missing = [category for category, count in coverage.items() if count == 0]
        status = "complete" if not missing else "partial" if all_evidence else "insufficient"
        required = [
            group["label"] if group["kind"] == "appendix" else f"{group['label']}（{display}）"
            for group in requested_targets(intent, reader)
            for display in [_section_display(group["sections"][0])]
        ]
        summary = agent._summarize(reader, notes, focus, required=required)
        summary = self._ensure_requested_in_summary(summary, notes, intent, reader)
        citations = list(dict.fromkeys(item["citation"] for item in all_evidence))
        return {
            "agent": "reading",
            "engine": "agent",
            "mode": mode,
            "doc_hash": reader.doc_hash,
            "title": reader.title,
            "year": reader.year,
            "focus": focus,
            "focus_category": ReadingAgent._focus_category(focus),
            "outline": reader.outline(),
            "notes": notes,
            "summaries": summary["summaries"],
            "summary_status": summary["status"],
            "key_terms": terms,
            "note_markdown": ReadingAgent._markdown(
                reader, notes, terms, missing, focus=focus, summaries=summary["summaries"]
            ),
            "trace": trace + [{"action": "verify_quotes", **verification}],
            "coverage": coverage,
            "coverage_ratio": round(
                len([count for count in coverage.values() if count]) / len(coverage), 2
            ),
            "evidence_count": len(all_evidence),
            "missing_notes": missing,
            "citations": citations,
            "status": status,
            "sections_read": sections_read,
            "budget": {
                "max_sections": doc_meta["section_count"],
                "sections_read": len(sections_read),
                "remaining": max(0, char_budget - chars_read),
                "steps": len(trace),
                "max_steps": self.max_steps,
            },
            "tables": art["tables"],
            "images": art["images"],
            "review": _clean_text(final_payload.get("review"))[:300],
        }

    # ---- 结论质量反馈 --------------------------------------------------
    @staticmethod
    def _reject_final(
        session: _ReadingSession,
        *,
        step: int,
        kind: str,
        feedback: str,
        recent: bool = False,
    ) -> None:
        """退回 final：把准确的类别和理由交还给模型，并写入轨迹。"""
        session.final_rejects += 1
        session.last_result = f"结论暂不接受（{GATE_KIND_LABELS.get(kind, kind)}）：{feedback}"
        if recent:
            session.recent.append(f"#{step} final 被退回：{feedback[:100]}")
        session.trace.append(
            {"action": "reject_final", "step": step, "kind": kind, "reason": feedback}
        )
        logger.debug(f"精读 final 退回（第 {step} 步，{kind}）：{feedback}")

    def _report_progress(self, session: _ReadingSession, tool: str, args: dict[str, Any]) -> None:
        """向调用方报告“正在读哪一节”，供问答页展示精读进度。"""
        if self.on_progress is None:
            return
        if tool == "read_section":
            section = session._resolve_section(str(args.get("section_id") or "")) or {}
            detail = _section_display(section) if section else str(args.get("section_id") or "")
            text = f"正在精读 {detail}"
        elif tool == "read_table":
            text = "正在读取结果表格"
        elif tool == "list_elements":
            text = "正在查看表格与配图清单"
        elif tool == "search":
            text = f"正在原文中检索 “{str(args.get('query') or '')[:30]}”"
        elif tool == "list_sections":
            text = "正在梳理论文结构"
        else:
            text = "正在取证"
        self._emit_progress(text)

    def _emit_progress(self, text: str) -> None:
        if self.on_progress is None:
            return
        try:
            self.on_progress(text)
        except Exception as exc:  # 进度回调不能影响精读本身
            logger.debug(f"精读进度回调失败：{exc}")

    @staticmethod
    def _ensure_requested_in_summary(
        summary: dict[str, Any],
        notes: dict[str, list[dict[str, Any]]],
        question: str,
        reader: DocumentReader,
    ) -> dict[str, Any]:
        """用户点名的章节即使归纳层漏写，也把已核验 claim 补进对应模块。"""
        summaries = summary.get("summaries") or {}
        if not summaries:
            return summary
        targets = [
            section
            for group in requested_targets(question, reader)
            for section in group["sections"]
        ]
        markers = FORMULA_MARKERS
        for section in targets:
            items = [
                (category, item)
                for category, values in notes.items()
                for item in values
                if item.get("section_id") == section["section_id"] and item.get("claim")
            ]
            items.sort(
                key=lambda pair: sum(marker in pair[1]["claim"] for marker in markers),
                reverse=True,
            )
            for category, item in items[:1]:
                block = summaries.get(category)
                if not block:
                    block = {"text": "", "citations": []}
                    summaries[category] = block
                text = block.get("text") or ""
                claim = _clean_text(item["claim"]).rstrip("。")
                if not claim:
                    continue
                # 归纳已经引用了同一条证据，说明模型是换了措辞写到它（如 Lsimple→“简化目标(14)”），
                # 再按字面追加只会产生重复段落。
                if item["evidence_id"] in (block.get("citations") or []):
                    continue
                missing_tokens = formula_tokens(claim) - formula_tokens(text)
                if _mostly_covered(claim, text) and not missing_tokens:
                    continue
                addition = f"{claim} [{item['evidence_id']}]。"
                block["text"] = (text.rstrip() + " " + addition)[:2400].strip()
                text = block["text"]
                cites = list(block.get("citations") or [])
                if item["evidence_id"] not in cites:
                    cites.append(item["evidence_id"])
                block["citations"] = cites
        return summary

    # ---- 结论质量反馈 --------------------------------------------------
    @staticmethod
    def _final_feedback(
        payload: dict[str, Any], reader: DocumentReader, session: _ReadingSession
    ) -> tuple[str, str]:
        """审计 final 的引文与覆盖，返回 (类别, 退回理由)；类别见 HARD_GATE_KINDS。

        理由必须说清“哪条引文、为什么不行、下一步做什么”，否则模型会按错误提示
        反复重读同一节。类别决定最后一步是否延长补证。
        """
        notes = payload.get("notes")
        if not isinstance(notes, list):
            return "protocol", "notes 必须是数组，请按协议重新提交。"
        section_ids: set[str] = set()
        verified_sections: set[str] = set()
        total_quotes = 0
        locatable = 0
        bad_quotes: list[str] = []
        failed_by_section: dict[str, list[str]] = {}
        category_counts: dict[str, int] = {}
        section_claims: dict[str, list[str]] = {}
        section_texts: dict[str, list[str]] = {}
        section_titles = {
            _norm(section["section_title"]): section["section_id"] for section in reader.sections
        }
        for entry in notes:
            if not isinstance(entry, dict):
                continue
            category = str(entry.get("category") or "").strip()
            claim = _clean_text(entry.get("claim"))
            quotes = entry.get("quotes")
            if isinstance(quotes, dict):
                quotes = [quotes]
            if not isinstance(quotes, list):
                continue
            for quote in quotes:
                if not isinstance(quote, dict):
                    continue
                total_quotes += 1
                category_counts[category] = category_counts.get(category, 0) + 1
                section_id = str(quote.get("section_id") or "").strip()
                if section_id:
                    section_ids.add(section_id)
                    section_claims.setdefault(section_id, []).append(claim)
                text = _clean_text(quote.get("text"))[:600]
                if section_id and text:
                    section_texts.setdefault(section_id, []).append(text)
                if not text:
                    bad_quotes.append("（空引文）")
                    continue
                if _norm(text) in section_titles or len(text) < 12:
                    bad_quotes.append(text[:40])
                    if section_id:
                        failed_by_section.setdefault(section_id, []).append(f"“{text[:30]}”像标题")
                    continue
                located, _ = AgenticReadingAgent._locate(reader, section_id, text)
                if located is None:
                    located, _, _ = AgenticReadingAgent._fuzzy_locate(reader, section_id, text)
                if located is None:
                    bad_quotes.append(text[:40])
                    if section_id:
                        failed_by_section.setdefault(section_id, []).append(f"“{text[:30]}”")
                else:
                    locatable += 1
                    if section_id:
                        verified_sections.add(section_id)
        if total_quotes and locatable == 0:
            return (
                "quote",
                "引文在原文里一条都定位不到；quote.text 必须是章节正文中的完整原句，"
                "不能填章节标题、中文概括或自己改写的句子。"
                f"例如 {bad_quotes[:1]}。请从状态卡原文摘录里逐字复制后再提交。",
            )
        if bad_quotes and locatable * 2 < total_quotes:
            return (
                "quote",
                "以下引文无法在原文定位："
                + "；".join(bad_quotes[:3])
                + "。这些句子原文里没有，不要重读章节；请从状态卡的原文摘录或工具返回的原文里"
                "逐字复制原句（表格行可整行复制）替换它们。",
            )
        logger.debug(f"final 质量校验：section_ids={sorted(section_ids)} bad={bad_quotes[:3]}")
        for group in requested_targets(session.question, reader):
            targets = group["sections"]
            used = [section for section in targets if section["section_id"] in verified_sections]
            if not used:
                failed = [
                    sample
                    for section in targets
                    for sample in failed_by_section.get(section["section_id"], [])
                ]
                display = "、".join(_section_display(section) for section in targets[:2])
                if failed:
                    return (
                        "quote",
                        f"你为 {group['label']}（{display}）提交了引文，但它在原文里定位不到："
                        + "；".join(failed[:2])
                        + "。不需要重读这一节：直接从状态卡里该节的原文摘录逐字复制一条"
                        "能支撑结论的句子替换它。",
                    )
                if any(section["section_id"] in session.ledger for section in targets):
                    return (
                        "requested",
                        f"用户点名要 {group['label']}，你已经读过 {display}，"
                        "但 final 里一条它的引文都没有。请从状态卡该节的原文摘录里复制一条"
                        "能支撑公式/实验的句子，补进对应模块。",
                    )
                return (
                    "requested",
                    f"用户点名要 {group['label']}，但 {display} 还没读；"
                    "请先 read_section 读它，再引用其中原句。",
                )
            if group["kind"] == "section" and "公式" in session.question:
                claims = [
                    claim
                    for section in used
                    for claim in section_claims.get(section["section_id"], [])
                ]
                if claims and not any(
                    any(marker in claim for marker in FORMULA_MARKERS) for claim in claims
                ):
                    return (
                        "requested",
                        f"用户点名要 {group['label']} 的公式，但 final 里只写了通用描述"
                        f"（{claims[0][:40]}…）。请把该节公式/目标函数的名字与关键项写进 claim。",
                    )
            titles = " ".join(str(section.get("section_title") or "").lower() for section in used)
            texts = [
                text for section in used for text in section_texts.get(section["section_id"], [])
            ]
            corpus = " ".join(str(section["text"]) for section in used).lower()
            for check in SECTION_CONTENT_CHECKS:
                if not any(key in titles for key in check["title_keys"]):
                    continue
                if not any(key in corpus for key in check["source_keys"]):
                    continue
                if not any(
                    any(key in text.lower() for key in check["quote_keys"]) for text in texts
                ):
                    return (
                        "requested",
                        f"用户点名要 {group['label']}，该节核心是{check['name']}，但你引用的原句"
                        f"（{texts[0][:40] if texts else '无'}…）只写了外围细节。"
                        "请换成原文中定义该目标的完整句子（含其名称与权重/各项的说明），"
                        "并在 claim 里写清它具体做了什么。",
                    )
        all_claims = [claim for values in section_claims.values() for claim in values if claim]
        missing_refs = []
        for claim in all_claims:
            refs = _extract_refs(claim)
            for number in sorted(refs["eq"]):
                targets = session.ref_index.get("eq", {}).get(number)
                if not targets:
                    continue
                if not any(target in session.ledger for target in targets):
                    target = next(iter(targets))
                    section = session._resolve_section(target) or {}
                    missing_refs.append(
                        f"Eq. ({number}) 定义在 {_section_label(section)} "
                        f"{section.get('section_title', '')}"
                    )
            for number in sorted(refs["table"]):
                targets = session.ref_index.get("table", {}).get(number)
                if not targets:
                    continue
                if not any(
                    target in session.ledger or target in session.table_sections
                    for target in targets
                ):
                    target = next(iter(targets))
                    section = session._resolve_section(target) or {}
                    missing_refs.append(
                        f"Table {number} 位于 {_section_label(section)} "
                        f"{section.get('section_title', '')}"
                    )
            for label in sorted(refs["section"]):
                targets = [
                    section
                    for section in reader.sections
                    if not section["is_noise_section"] and _section_label(section) == label
                ]
                if targets and not any(
                    section["section_id"] in session.ledger for section in targets
                ):
                    missing_refs.append(f"Section {label} {targets[0].get('section_title', '')}")
        if missing_refs:
            return (
                "ref",
                "claim 里引用了尚未读的定义："
                + "；".join(list(dict.fromkeys(missing_refs))[:4])
                + "。请先 read_section 对应章节，再从已读原文里重新提交可核验的引文。",
            )
        if total_quotes < 3 or len(section_ids) < 2:
            return (
                "coverage",
                "引文太少或只来自一个章节；请从方法、实验等正文段落各取具体原句，不要只引结论段。",
            )
        conclusion_like = {
            section["section_id"]
            for section in reader.sections
            if any(
                word in str(section["section_title"]).lower()
                for word in ("conclusion", "discussion", "总结", "结论")
            )
        }
        shared = section_ids & conclusion_like
        if shared and len(section_ids - conclusion_like) <= 1 and len(shared) >= 2:
            return (
                "coverage",
                "引文几乎全部来自结论/讨论段，无法支撑方法细节与实验数字；"
                "请补读方法与实验章节，引用含具体组件、公式或指标的原句后再提交。",
            )
        exp_candidates = [
            section
            for section in reader.sections
            if not section["is_noise_section"]
            and any(
                word in str(section["section_title"]).lower()
                for word in ("experiment", "result", "translation", "evaluation", "main results")
            )
            and section["section_id"] not in section_ids
        ]
        if category_counts.get("experiments", 0) < 2 and exp_candidates:
            titles = "、".join(
                f"{section.get('section_number', '')} {section['section_title']}"
                for section in exp_candidates[:3]
            )
            return (
                "coverage",
                "实验模块只有 1 条证据，且主结果章节还没读；"
                f"请补读 {titles}，取数据集、指标与基线对比数字（有结果表就读表）。",
            )
        sparse: list[str] = []
        read_but_empty: list[str] = []
        for category, hints in CATEGORY_SECTION_HINTS.items():
            if category_counts.get(category, 0):
                continue
            candidates = [
                section
                for section in reader.sections
                if not section["is_noise_section"]
                and section["section_id"] not in session.ledger
                and any(hint in str(section["section_title"]).lower() for hint in hints)
            ]
            if candidates:
                labels = "、".join(
                    f"{section.get('section_number', '')} {section['section_title']}"
                    for section in candidates[:3]
                )
                sparse.append(f"{CATEGORY_LABELS[category]}（未读：{labels}）")
                continue
            if any(
                not section["is_noise_section"]
                and section["section_id"] in session.ledger
                and any(hint in str(section["section_title"]).lower() for hint in hints)
                for section in reader.sections
            ):
                read_but_empty.append(CATEGORY_LABELS[category])
        if sparse:
            return (
                "coverage",
                "以下模块还没有取证，相关章节也尚未读取："
                + "；".join(sparse)
                + "。请先补读这些章节，取到逐字原句后再提交；确实没有就说明读过后仍无证据。",
            )
        if read_but_empty:
            return (
                "coverage",
                "以下模块的相关章节已经读过，但 final 中没有一条证据："
                + "、".join(read_but_empty)
                + "。请回到这些章节找逐字原句补上；若原文确实没有该方面表述，才在 missing 里说明。",
            )
        return "", ""

    # ---- 工具分派 ------------------------------------------------------
    def _call_tool(self, session: _ReadingSession, tool: str, args: dict[str, Any]) -> str:
        try:
            if tool == "list_sections":
                return session.list_sections()
            if tool == "read_section":
                return session.read_section(
                    str(args.get("section_id") or ""),
                    offset=int(args.get("offset") or 0),
                    limit=int(args.get("limit") or READ_LIMIT),
                )
            if tool == "search":
                return session.search(
                    str(args.get("keyword") or ""), limit=int(args.get("limit") or 8)
                )
            if tool == "list_elements":
                return session.list_elements()
            if tool == "read_table":
                return session.read_table(
                    str(args.get("element_id") or ""), limit=int(args.get("limit") or 1200)
                )
        except (TypeError, ValueError) as exc:
            return f"工具参数错误：{exc}"
        return f"错误：未知工具 {tool}。只能使用 list_sections / read_section / search / list_elements / read_table。"

    # ---- 引文校验 ------------------------------------------------------
    def _verify_notes(
        self, reader: DocumentReader, payload: dict[str, Any]
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        raw_notes = payload.get("notes")
        if not isinstance(raw_notes, list):
            raw_notes = []
        notes: dict[str, list[dict[str, Any]]] = {category: [] for category in CATEGORY_LABELS}
        seen: dict[str, dict[str, Any]] = {}
        verified = corrected = unverified = rejected = 0
        failures: list[str] = []

        for entry in raw_notes:
            if not isinstance(entry, dict):
                continue
            category = str(entry.get("category") or "").strip()
            if category not in CATEGORY_LABELS:
                rejected += 1
                continue
            claim = _clean_text(entry.get("claim"))[:200]
            quotes = entry.get("quotes")
            if isinstance(quotes, dict):
                quotes = [quotes]
            if not isinstance(quotes, list):
                quotes = []
            for quote in quotes:
                if not isinstance(quote, dict):
                    continue
                text = _clean_text(quote.get("text"))[:600]
                section_id = str(quote.get("section_id") or "").strip()
                if len(text) < 12:
                    unverified += 1
                    continue
                located, fixed = self._locate(reader, section_id, text)
                matched_text = None
                if located is None:
                    located, fixed, matched_text = self._fuzzy_locate(reader, section_id, text)
                if located is None:
                    unverified += 1
                    failures.append(text[:60])
                    continue
                if matched_text:
                    text = matched_text
                    corrected += 1
                if fixed:
                    corrected += 1
                key = _norm(text)
                if key in seen:
                    existing = seen[key]
                    if claim and claim not in existing.get("claims", []):
                        existing.setdefault("claims", []).append(claim)
                    continue
                if len(notes[category]) >= MAX_NOTES_PER_CATEGORY:
                    break
                evidence = {
                    "category": category,
                    "text": text,
                    "claim": claim,
                    "claims": [claim] if claim else [],
                    "matched_terms": [],
                    "section_id": located["section_id"],
                    "section_title": located["section_title"],
                    "section_number": located["section_number"],
                    "page_start": located["page_start"],
                    "page_end": located["page_end"],
                    "element_type": located.get("element_type", "text"),
                    "citation": _citation(
                        reader.title,
                        located["section_title"],
                        located["page_start"],
                        located["page_end"],
                    ),
                }
                seen[key] = evidence
                notes[category].append(evidence)
                verified += 1

        evidence_id = 0
        for category in DEFAULT_ORDER:
            for item in notes[category]:
                evidence_id += 1
                item["evidence_id"] = f"E{evidence_id}"

        declared = payload.get("missing")
        declared_missing = [str(item) for item in declared] if isinstance(declared, list) else []
        return notes, {
            "verified": verified,
            "corrected": corrected,
            "unverified": unverified,
            "rejected": rejected,
            "declared_missing": [c for c in declared_missing if c in CATEGORY_LABELS],
            "failed_samples": failures[:3],
        }

    @staticmethod
    def _locate(
        reader: DocumentReader, section_id: str, text: str
    ) -> tuple[dict[str, Any] | None, bool]:
        target = _norm(text)
        section = reader.find_section(section_id) if section_id else None
        if section is not None and target in _norm(section["text"]):
            return section, False
        # 表格行可能被模型当作原文引用：在对应章节的表格元素里补一次匹配
        for element in getattr(reader, "elements", []):
            if "table" not in str(element.get("element_type") or ""):
                continue
            if target not in _norm(element.get("text")):
                continue
            table_section = reader.find_section(element["section_id"])
            if table_section is None:
                continue
            located = dict(table_section)
            located["page_start"] = element["page"]
            located["page_end"] = element["page"]
            located["element_type"] = "table"
            return located, bool(section_id) and section_id != element["section_id"]
        for candidate in reader.sections:
            if candidate["is_noise_section"]:
                continue
            if target in _norm(candidate["text"]):
                return candidate, bool(section_id)
        return None, False

    @staticmethod
    def _fuzzy_locate(
        reader: DocumentReader, section_id: str, text: str
    ) -> tuple[dict[str, Any] | None, bool, str | None]:
        """公式/表格被 PDF 抽取改写时，按 token 重合度回找最接近的原文句。

        命中后引用文本换成原文句，避免把模型重写的公式当成原文。
        """
        target_tokens = set(re.findall(r"[a-z0-9]+", _norm(text)))
        if len(target_tokens) < 4:
            return None, False, None
        target_section = reader.find_section(section_id) if section_id else None

        def best_in_section(section, located, threshold):
            best = None
            units = split_sentences(section["text"])
            units += [
                _clean_text(line)
                for line in str(section["text"]).splitlines()
                if len(_clean_text(line)) >= 8
            ]
            for unit in units:
                unit_tokens = set(re.findall(r"[a-z0-9]+", _norm(unit)))
                if len(unit_tokens) < 4:
                    continue
                score = len(target_tokens & unit_tokens) / len(target_tokens)
                if score < threshold:
                    continue
                if best is None or score > best[0]:
                    best = (score, located, unit)
            return best

        # 优先在模型声明的章节里找：公式被 PDF 抽取打散时通常只在同节内变形。
        if target_section is not None:
            best = best_in_section(target_section, target_section, 0.6)
            if best is not None:
                score, located, unit = best
                return located, False, unit

        # 再允许跨章节纠错，但门槛更高，避免把泛泛句子挂到错误章节。
        best = None
        for section in reader.sections:
            if section["is_noise_section"]:
                continue
            candidate = best_in_section(section, section, 0.82)
            if candidate is not None and (best is None or candidate[0] > best[0]):
                best = candidate
        for element in getattr(reader, "elements", []):
            if "table" not in str(element.get("element_type") or ""):
                continue
            for line in str(element.get("text") or "").splitlines():
                unit = _clean_text(line)
                unit_tokens = set(re.findall(r"[a-z0-9]+", _norm(unit)))
                if not unit_tokens:
                    continue
                score = len(target_tokens & unit_tokens) / len(target_tokens)
                section = reader.find_section(element["section_id"])
                if section is None:
                    continue
                same_section = (
                    target_section is not None
                    and section["section_id"] == target_section["section_id"]
                )
                if score < (0.6 if same_section else 0.82):
                    continue
                if best is None or score > best[0]:
                    located = dict(section)
                    located["page_start"] = element["page"]
                    located["page_end"] = element["page"]
                    located["element_type"] = "table"
                    best = (score, located, unit)
        if best is None:
            return None, False, None
        score, located, unit = best
        fixed = bool(section_id) and section_id != located["section_id"]
        return located, fixed, unit
