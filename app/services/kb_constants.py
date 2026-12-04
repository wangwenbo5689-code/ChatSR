"""知识库服务的共享常量：状态值、字段长度上限、年份范围与 LLM 标注提示词。"""

STATUS_INDEXED = "indexed"


STATUS_PENDING = "pending"


STATUS_FILE_MISSING = "file_missing"


VALID_STATUS = (STATUS_INDEXED, STATUS_PENDING, STATUS_FILE_MISSING)


VALID_SORTS = ("updated_desc", "updated_asc", "title", "year_desc", "chunks_desc")


MAX_TITLE_LENGTH = 200


MAX_AUTHORS_LENGTH = 300


MAX_VENUE_LENGTH = 200


MAX_NOTE_LENGTH = 2000


MIN_YEAR = 1800


MAX_YEAR = 2100


LLM_TAG_SYSTEM_PROMPT = """你是科研文献主题标注助手。请根据每篇论文的标题、摘要、作者、年份和期刊/会议，为其生成 3-5 个中文主题标签。

要求：
1. 标签要具体，能反映论文的研究主题、方法、任务或应用领域；专有模型、方法、数据集等通用英文名称保留原文，例如 Transformer、RAG、Diffusion、ImageNet。
2. 不要使用“论文、研究、方法、实验、文献”等过于宽泛的词，也不要编造原文没有出现的主题。
3. 每篇论文 3-5 个标签，每个标签尽量控制在 10 个汉字以内。
4. 只输出 JSON 数组，不要 Markdown、不要解释文字。格式严格为：
[{"doc_id":"文档ID","tags":["标签1","标签2","标签3"]}]
"""
