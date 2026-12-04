import re
from typing import Any

from app.core.rag_defaults import (
    EMBEDDING_MODEL_DIRNAME,
    EMBEDDING_MODEL_NAME,
    default_generation_limits,
    default_retrieval_strategy,
)

ACADEMIC_TOKENIZER_MODEL_NAME = EMBEDDING_MODEL_NAME
ACADEMIC_TOKENIZER_LOCAL_DIRNAME = EMBEDDING_MODEL_DIRNAME

# 表格类检索来源的标记，拼接在“来源”描述末尾；生成端据此把表格来源单独归类
TABLE_SOURCE_MARKER = " · 表格"


def _is_table_metadata(meta: dict[str, Any] | None) -> bool:
    for key in ("element_type", "source_type", "type", "level"):
        kind = str((meta or {}).get(key) or "").lower()
        if "table" in kind or "\u8868\u683c" in kind:
            return True
    return False


def _merge_generation_limits(override: dict[str, Any] | None) -> dict[str, Any]:
    limits = default_generation_limits()
    if isinstance(override, dict):
        limits.update(override)
    return limits


def _merge_retrieval_strategy(override: dict[str, Any] | None) -> dict[str, Any]:
    merged = default_retrieval_strategy()
    if not isinstance(override, dict):
        return merged

    merged.update({k: v for k, v in override.items() if k != "dynamic_selection"})
    base_dynamic = default_retrieval_strategy().get("dynamic_selection", {})
    override_dynamic = override.get("dynamic_selection", {})
    if isinstance(override_dynamic, dict):
        for intent_key, intent_cfg in override_dynamic.items():
            if isinstance(intent_cfg, dict):
                merged_cfg = dict(base_dynamic.get(intent_key, {}))
                merged_cfg.update(intent_cfg)
                base_dynamic[intent_key] = merged_cfg
    merged["dynamic_selection"] = base_dynamic
    return merged


def make_chunk_item(
    text: str,
    level: str = "paragraph",
    section_title: str = "",
    page: Any = None,
    source_type: str = "text",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item_metadata = {
        "level": level,
        "section_title": section_title,
        "page": page,
        "source_type": source_type,
    }
    if metadata:
        item_metadata.update(metadata)
    return {"text": text, "metadata": item_metadata}


def add_source_numbers(lst: list[dict]) -> list[str]:
    results = []
    for idx, item in enumerate(lst):
        text = item.get("text", "")
        meta = item.get("metadata", {})

        paper_title = meta.get("paper_title") or meta.get("title") or "\u672a\u77e5\u6587\u732e"
        section_title = meta.get("section_title") or "\u672a\u77e5\u7ae0\u8282"
        page = meta.get("page") or meta.get("start_page")

        source_info = f"{paper_title} - {section_title}"
        if page and page != "?":
            source_info += f" (\u7b2c {page} \u9875)"
        if _is_table_metadata(meta):
            source_info += TABLE_SOURCE_MARKER

        results.append(f'[{idx + 1}] (\u6765\u6e90: {source_info})\n"{text}"')
    return results


# Docling 在未启用公式解码阶段时，会为无法转 LaTeX 的公式插入该占位符。
# 它会污染检索上下文并被模型原样复述，统一在此剔除。
_FORMULA_PLACEHOLDER_RE = re.compile(r"<!--\s*formula-not-decoded\s*-->")


def strip_formula_placeholders(text):
    """移除 Docling 公式占位符注释 `<!-- formula-not-decoded -->`。"""
    if not text:
        return text
    cleaned = _FORMULA_PLACEHOLDER_RE.sub("", text)
    # 折叠因删除占位符留下的多余空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned
