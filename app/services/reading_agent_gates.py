"""精读 Agent 的质量闸门：点名目标解析、引文定位、final 审计与归纳补写。

闸门只做可核验的判定（引文能否在原文定位、用户点名是否覆盖、是否引用了未读定义），
不调用模型；返回的 (类别, 理由) 直接交还给模型决定下一步读什么。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from app.services.reading_agent import DocumentReader, _clean_text, split_sentences
from app.services.reading_agent_prompts import CATEGORY_LABELS, CATEGORY_SECTION_HINTS

if TYPE_CHECKING:
    from app.services.reading_agent_session import _ReadingSession


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


_LABEL_RE = re.compile(r"\s*([IVXLC]{1,5}\.?\b|[A-Za-z](?:\.\d+)*|\d+(?:\.\d+)*)\b")
# 附录式标签：A / B.2 / D.3——字母开头，可带子编号。
_APPENDIX_LABEL_RE = re.compile(r"^[A-Z](?:\.\d+)*$")


def _title_label(section: dict[str, Any]) -> str:
    """只看标题自带的编号；标题没有编号时返回空串，不回退到索引序号。"""
    match = _LABEL_RE.match(str(section.get("section_title") or ""))
    return match.group(1).rstrip(".") if match else ""


def _section_label(section: dict[str, Any]) -> str:
    """章节标题里的编号（3.4 / A.1 / III）优先，其次才是索引自带的序号。"""
    return _title_label(section) or str(section.get("section_number") or "").strip()


def _is_numbered_label(label: str) -> bool:
    return bool(re.match(r"^\d+(?:\.\d+)*$", label))


def _appendix_sections(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按结构找附录：标题含 appendix/附录，或字母标签且排在最后一个数字编号章节之后。

    很多 PDF 抽出来的附录标题只有 “A Extended derivations” / “A.1 Illustration”，
    不含 appendix 一词，只靠关键词会把整段附录漏掉。
    """
    candidates = [
        section
        for section in sections
        if not section["is_noise_section"]
        and any(key in str(section["section_title"]).lower() for key in APPENDIX_TITLE_KEYS)
    ]
    numbered_positions = [
        index
        for index, section in enumerate(sections)
        if not section["is_noise_section"] and _is_numbered_label(_title_label(section))
    ]
    if not numbered_positions:
        return candidates
    last_numbered = max(numbered_positions)
    seen = {section["section_id"] for section in candidates}
    for index, section in enumerate(sections):
        if index <= last_numbered or section["is_noise_section"]:
            continue
        if _APPENDIX_LABEL_RE.match(_title_label(section)) and section["section_id"] not in seen:
            candidates.append(section)
    return candidates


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

# 其他模块的 claim 里出现这些词，说明写的其实是局限/未来工作，应归入 limitations。
LIMITATION_CLAIM_MARKERS = (
    "局限",
    "未来工作",
    "不足",
    "未能",
    "不稳定",
    "失败情形",
    "留作",
    "缺点",
    "缺陷",
)


def formula_tokens(text: str) -> set[str]:
    return {match.group(0).replace(" ", "").lower() for match in _FORMULA_TOKEN_RE.finditer(text)}


_ROMAN_SECTION_RE = re.compile(
    r"(?:第\s*|\bSection\s+|\bSec\.?\s*)([IVX]{1,4})(?:\s*节|\b)", re.IGNORECASE
)
_FORMULA_CLAUSE_KEYWORDS = ("公式", "推导", "目标函数", "损失函数", "方程", "equation", "formula")


def _target_asks_for_formula(question: str, target_number: str, section_target_count: int) -> bool:
    """判断用户是否针对该具体小节要求了公式，避免把全句里的“公式”误套到实验/BLEU 小节。"""
    text = str(question or "")
    lowered = text.lower()
    if not any(keyword in lowered for keyword in _FORMULA_CLAUSE_KEYWORDS):
        return False
    if section_target_count <= 1:
        return True
    if not target_number:
        return False
    clauses = re.split(r"[、，,；;。]|(?:\s*(?:和|以及|与)\s*)", text)
    for clause in clauses:
        if target_number.lower() in clause.lower():
            clause_lower = clause.lower()
            if any(keyword in clause_lower for keyword in _FORMULA_CLAUSE_KEYWORDS):
                return True
    return False


def requested_targets(question: str, reader: DocumentReader) -> list[dict[str, Any]]:
    """解析用户点名的内容：带编号的小节（3.4 / 第 III 节）与附录，映射到索引里的章节。

    闸门、预读/增量提醒、归纳约束共用这一份解析，避免三处各写一套正则。
    """
    text = str(question or "")
    numbers = list(dict.fromkeys(re.findall(r"\b\d{1,2}(?:\.\d{1,2})+\b", text)))[:5]
    romans = [
        match.group(1).upper()
        for match in _ROMAN_SECTION_RE.finditer(text)
        if match.group(1).upper() in {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"}
    ]
    for roman in dict.fromkeys(romans):
        if len(numbers) >= 6:
            break
        if roman not in numbers:
            numbers.append(roman)
    targets: list[dict[str, Any]] = []
    for number in numbers:
        sections = [
            section
            for section in reader.sections
            if not section["is_noise_section"]
            and (
                _section_label(section).upper() == number.upper()
                or str(section.get("section_title") or "")
                .strip()
                .upper()
                .startswith(f"{number.upper()} ")
                or str(section.get("section_title") or "")
                .strip()
                .upper()
                .startswith(f"{number.upper()}.")
            )
        ]
        if sections:
            targets.append(
                {
                    "label": f"{number} 节",
                    "number": number,
                    "sections": sections,
                    "kind": "section",
                }
            )
    wants_appendix = "附录" in text or "appendix" in text.lower()
    if wants_appendix:
        appendix_sections = _appendix_sections(reader.sections)
        if appendix_sections:
            targets.append(
                {
                    "label": "附录推导",
                    "number": "",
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


def ensure_requested_in_summary(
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
        section for group in requested_targets(question, reader) for section in group["sections"]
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


def final_feedback(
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
    other_claims: list[str] = []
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
        if category != "limitations" and claim:
            other_claims.append(claim)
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
            located, _ = locate(reader, section_id, text)
            if located is None:
                located, _, _ = fuzzy_locate(reader, section_id, text)
            if located is None:
                bad_quotes.append(text[:40])
                if section_id:
                    failed_by_section.setdefault(section_id, []).append(f"“{text[:30]}”")
            else:
                locatable += 1
                # 引文真实存在、但不在模型声称的章节里（常见于附录与正文重复的推导）：
                # 只能给实际所在的章节记功，否则“附录已取证”会被错判为满足。
                actual = str(located.get("section_id") or section_id)
                if actual:
                    verified_sections.add(actual)
    if total_quotes and locatable == 0:
        return (
            "quote",
            "引文在原文里一条都定位不到；quote.text 必须是章节正文中的完整原句，"
            "不能填章节标题、中文概括或自己改写的句子。"
            f"例如 {bad_quotes[:1]}。请从已下发的原文摘录里逐字复制后再提交。",
        )
    if bad_quotes and locatable * 2 < total_quotes:
        return (
            "quote",
            "以下引文无法在原文定位："
            + "；".join(bad_quotes[:3])
            + "。这些句子原文里没有，不要重读章节；请从已下发的原文摘录或工具返回的原文里"
            "逐字复制原句（表格行可整行复制）替换它们。",
        )
    logger.debug(f"final 质量校验：section_ids={sorted(section_ids)} bad={bad_quotes[:3]}")
    targets_groups = requested_targets(session.question, reader)
    section_target_count = sum(1 for item in targets_groups if item["kind"] == "section")
    for group in targets_groups:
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
                    + "。不需要重读这一节：直接从已下发的该节原文摘录逐字复制一条"
                    "能支撑结论的句子替换它。",
                )
            if any(session.is_read(section["section_id"]) for section in targets):
                return (
                    "requested",
                    f"用户点名要 {group['label']}，你已经读过 {display}，"
                    "但 final 里一条它的引文都没有。请从已下发的该节原文摘录里复制一条"
                    "能支撑公式/实验的句子，补进对应模块。",
                )
            return (
                "requested",
                f"用户点名要 {group['label']}，但 {display} 还没读；"
                "请先 read_section 读它，再引用其中原句。",
            )
        if group["kind"] == "section" and _target_asks_for_formula(
            session.question, str(group.get("number") or ""), section_target_count
        ):
            claims = [
                claim for section in used for claim in section_claims.get(section["section_id"], [])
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
        texts = [text for section in used for text in section_texts.get(section["section_id"], [])]
        corpus = " ".join(str(section["text"]) for section in used).lower()
        for check in SECTION_CONTENT_CHECKS:
            if not any(key in titles for key in check["title_keys"]):
                continue
            if not any(key in corpus for key in check["source_keys"]):
                continue
            if not any(any(key in text.lower() for key in check["quote_keys"]) for text in texts):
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
                target in session.ledger or target in session.table_sections for target in targets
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
            if targets and not any(section["section_id"] in session.ledger for section in targets):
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
    misplaced_limitation_claims = [
        claim
        for claim in other_claims
        if any(marker in claim for marker in LIMITATION_CLAIM_MARKERS)
    ]
    declared = payload.get("missing")
    declared = (
        {str(item).strip().lower() for item in declared} if isinstance(declared, list) else set()
    )
    for category, hints in CATEGORY_SECTION_HINTS.items():
        if category_counts.get(category, 0):
            continue
        candidates = [
            section
            for section in reader.sections
            if not section["is_noise_section"]
            and not session.is_read(section["section_id"])
            and any(hint in str(section["section_title"]).lower() for hint in hints)
        ]
        if candidates:
            labels = "、".join(
                f"{section.get('section_number', '')} {section['section_title']}"
                for section in candidates[:3]
            )
            sparse.append(f"{CATEGORY_LABELS[category]}（未读：{labels}）")
            continue
        if category in declared:
            # 已读相关章节且模型明确声明“读过后仍无证据”，不再强求。
            continue
        if any(
            not section["is_noise_section"]
            and session.is_read(section["section_id"])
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
    # 模型常把局限/未来工作写成方法或实验的要点，再把 limitations 声明为 missing。
    if not category_counts.get("limitations", 0) and misplaced_limitation_claims:
        return (
            "coverage",
            "limitations 模块没有证据，但其他模块里有描述局限、失败情形或未来工作的要点"
            f"（如“{misplaced_limitation_claims[0][:40]}…”）。这类要点应写进 limitations 并附原句，"
            "不要留在方法/实验模块，也不要把 limitations 声明为 missing。",
        )
    # 没有标题含 limitation 的章节时上面的检查不会触发：空模块必须补证据或明确声明 missing。
    undeclared = [
        CATEGORY_LABELS[category]
        for category in CATEGORY_LABELS
        if not category_counts.get(category, 0) and category not in declared
    ]
    if undeclared:
        return (
            "coverage",
            "以下模块没有任何证据，也没有在 missing 里声明："
            + "、".join(undeclared)
            + "。局限与未来工作常写在讨论/结论或实验的失败情形里；"
            "请从已读章节的摘录里取原句补进该模块（不要写进别的模块）；"
            "读过后原文确实没有，才把该模块名写进 missing。",
        )
    return "", ""


def locate(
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


def _fuzzy_tokens(text: str) -> set[str]:
    """同时支持英文词元与中文字符，避免纯中文引文无法模糊定位。"""
    normed = _norm(text)
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", normed))


def fuzzy_locate(
    reader: DocumentReader, section_id: str, text: str
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """公式/表格被 PDF 抽取改写时，按 token 重合度回找最接近的原文句。

    命中后引用文本换成原文句，避免把模型重写的公式当成原文。
    """
    target_tokens = _fuzzy_tokens(text)
    if len(target_tokens) < 4:
        return None, False, None
    target_section = reader.find_section(section_id) if section_id else None

    def best_in_section(section, located, threshold):
        best = None
        units = split_sentences(section["text"])
        units += [
            _clean_text(line)
            for line in str(section.get("raw_text") or section["text"]).splitlines()
            if len(_clean_text(line)) >= 8
        ]
        for unit in units:
            unit_tokens = _fuzzy_tokens(unit)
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
            unit_tokens = _fuzzy_tokens(unit)
            if not unit_tokens:
                continue
            score = len(target_tokens & unit_tokens) / len(target_tokens)
            section = reader.find_section(element["section_id"])
            if section is None:
                continue
            same_section = (
                target_section is not None and section["section_id"] == target_section["section_id"]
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
