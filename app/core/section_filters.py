import re
from typing import Any

NOISE_SECTION_KEYWORDS = {
    "references",
    "bibliography",
    "acknowledgments",
    "acknowledgements",
    "acknowledgment",
    "acknowledgement",
    "author contributions",
    "authors contributions",
    "author contribution",
    "contribution statement",
    "conflict of interest",
    "conflicts of interest",
    "competing interests",
    "declaration of interests",
    "financial support",
    "ethics statement",
    "ethics approval",
    "data availability",
    "code availability",
    "supplementary material",
    "supplementary information",
    "supplemental material",
    "参考文献",
    "致谢",
    "作者贡献",
    "利益冲突",
    "资金支持",
    "基金资助",
    "伦理声明",
    "数据可用性",
    "代码可用性",
    "补充材料",
}

# 容易出现在正文专业标题里的词（如 Feature Correspondence / Reference Implementation），
# 只在整节标题完全匹配时视为噪声，不做子串误杀。
EXACT_NOISE_SECTION_TITLES = {
    "reference",
    "correspondence",
    "funding",
    "consent",
    "biography",
    "biographies",
}

METHOD_SECTION_KEYWORDS = {
    "method",
    "methods",
    "methodology",
    "approach",
    "proposed method",
    "proposed approach",
    "materials and methods",
    "experimental methods",
    "model architecture",
    "implementation details",
    "方法",
    "方法学",
    "研究方法",
    "实验方法",
    "材料与方法",
    "模型架构",
    "实现细节",
}

EXPERIMENT_SECTION_KEYWORDS = {
    "experiment",
    "experiments",
    "experimental results",
    "results",
    "result",
    "evaluation",
    "evaluations",
    "analysis",
    "ablation",
    "ablation study",
    "case study",
    "实验",
    "实验结果",
    "结果",
    "评估",
    "分析",
    "消融",
    "消融实验",
}

GAP_SECTION_KEYWORDS = {
    "limitation",
    "limitations",
    "future work",
    "future directions",
    "open challenges",
    "discussion",
    "conclusion",
    "conclusions",
    "broader impact",
    "broader impacts",
    "limitations and broader impacts",
    "局限",
    "局限性",
    "未来工作",
    "讨论",
    "结论",
    "不足",
    "影响",
    "广泛影响",
    "局限性及广泛影响",
}

SURVEY_SECTION_KEYWORDS = {
    "introduction",
    "related work",
    "background",
    "motivation",
    "preliminaries",
    "conclusion",
    "conclusions",
    "discussion",
    "future work",
    "引言",
    "相关工作",
    "背景",
    "动机",
    "结论",
    "讨论",
    "未来工作",
}


def _matches_keywords(normalized: str, keywords: set[str]) -> bool:
    if not normalized:
        return False
    for keyword in keywords:
        keyword = keyword.lower()
        is_non_ascii_keyword = any(ord(char) > 127 for char in keyword)
        if (
            keyword == normalized
            or normalized.startswith(f"{keyword} ")
            or normalized.endswith(f" {keyword}")
            or f" {keyword} " in normalized
            or (is_non_ascii_keyword and keyword in normalized)
        ):
            return True
    return False


def normalize_section_title(title: Any) -> str:
    text = str(title or "").strip().lower()
    text = re.sub(r"^\s*[\divx]+[\.\)\-: ]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .:-_()[]{}【】（）")


def is_noise_section_title(title: Any) -> bool:
    normalized = normalize_section_title(title)
    if not normalized:
        return False
    if normalized in EXACT_NOISE_SECTION_TITLES:
        return True
    for keyword in NOISE_SECTION_KEYWORDS:
        keyword = keyword.lower()
        is_non_ascii_keyword = any(ord(char) > 127 for char in keyword)
        if (
            keyword == normalized
            or normalized.startswith(f"{keyword} ")
            or normalized.startswith(f"{keyword}:")
            or normalized.endswith(f" {keyword}")
            or (is_non_ascii_keyword and normalized.startswith(keyword))
        ):
            return True
    return False


def is_noise_section_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict):
        return False
    if meta.get("is_noise_section") is True:
        return True
    if is_noise_section_title(meta.get("section_title")):
        return True
    hierarchy = meta.get("section_hierarchy")
    if isinstance(hierarchy, str):
        return any(is_noise_section_title(part) for part in hierarchy.split(">"))
    if isinstance(hierarchy, list):
        return any(is_noise_section_title(part) for part in hierarchy)
    return False


def is_method_section_title(title: Any) -> bool:
    return _matches_keywords(normalize_section_title(title), METHOD_SECTION_KEYWORDS)


def is_method_section_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict) or meta.get("is_noise_section") is True:
        return False
    if is_method_section_title(meta.get("section_title")):
        return True
    hierarchy = meta.get("section_hierarchy")
    if isinstance(hierarchy, str):
        return any(is_method_section_title(part) for part in hierarchy.split(">"))
    if isinstance(hierarchy, list):
        return any(is_method_section_title(part) for part in hierarchy)
    return False


def is_experiment_section_title(title: Any) -> bool:
    return _matches_keywords(normalize_section_title(title), EXPERIMENT_SECTION_KEYWORDS)


def is_experiment_section_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict) or meta.get("is_noise_section") is True:
        return False
    if is_experiment_section_title(meta.get("section_title")):
        return True
    hierarchy = meta.get("section_hierarchy")
    if isinstance(hierarchy, str):
        return any(is_experiment_section_title(part) for part in hierarchy.split(">"))
    if isinstance(hierarchy, list):
        return any(is_experiment_section_title(part) for part in hierarchy)
    return False


def is_gap_section_title(title: Any) -> bool:
    return _matches_keywords(normalize_section_title(title), GAP_SECTION_KEYWORDS)


def is_gap_section_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict) or meta.get("is_noise_section") is True:
        return False
    if is_gap_section_title(meta.get("section_title")):
        return True
    hierarchy = meta.get("section_hierarchy")
    if isinstance(hierarchy, str):
        return any(is_gap_section_title(part) for part in hierarchy.split(">"))
    if isinstance(hierarchy, list):
        return any(is_gap_section_title(part) for part in hierarchy)
    return False


def is_survey_section_title(title: Any) -> bool:
    return _matches_keywords(normalize_section_title(title), SURVEY_SECTION_KEYWORDS)


def is_survey_section_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict) or meta.get("is_noise_section") is True:
        return False
    if is_survey_section_title(meta.get("section_title")):
        return True
    hierarchy = meta.get("section_hierarchy")
    if isinstance(hierarchy, str):
        return any(is_survey_section_title(part) for part in hierarchy.split(">"))
    if isinstance(hierarchy, list):
        return any(is_survey_section_title(part) for part in hierarchy)
    return False


def is_table_element_metadata(meta: dict[str, Any] | None) -> bool:
    if not isinstance(meta, dict):
        return False
    kind = " ".join(
        str(meta.get(key) or "")
        for key in ("element_type", "source_type", "type", "level")
    ).lower()
    return "table" in kind or "表格" in kind
