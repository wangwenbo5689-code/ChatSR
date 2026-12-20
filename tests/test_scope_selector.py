"""LLM 文献决策回归测试：合法选择、越界过滤、空结果与异常回退。"""

from __future__ import annotations

from app.services.scope_selector import llm_select_papers

PAPERS = [
    {"path": "/a.pdf", "title": "Denoising Diffusion Probabilistic Models", "year": "2020"},
    {"path": "/b.pdf", "title": "Score-Based Generative Modeling", "year": "2021"},
    {"path": "/c.pdf", "title": "Graph Neural Networks for Protein Prediction", "year": "2022"},
]


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    def __init__(self, content: str | Exception) -> None:
        self._content = content

    def bind(self, **_kwargs) -> _FakeLLM:
        return self

    def invoke(self, _messages) -> _FakeResponse:
        if isinstance(self._content, Exception):
            raise self._content
        return _FakeResponse(self._content)


def test_selects_by_index():
    llm = _FakeLLM('{"picks": [1, 2], "reason": "扩散模型相关"}')
    result = llm_select_papers(llm, "对比讲扩散的那两篇", PAPERS)
    assert result is not None
    assert [item["path"] for item in result] == ["/a.pdf", "/b.pdf"]
    assert result[0]["confidence"] == 0.95


def test_drops_out_of_range_index():
    llm = _FakeLLM('{"picks": [1, 99, 2], "reason": "x"}')
    result = llm_select_papers(llm, "对比", PAPERS)
    assert result is not None
    assert [item["path"] for item in result] == ["/a.pdf", "/b.pdf"]


def test_tolerates_code_fence_json():
    llm = _FakeLLM('```json\n{"picks": [3]}\n```')
    result = llm_select_papers(llm, "蛋白质预测那篇", PAPERS)
    assert result is not None
    assert result[0]["path"] == "/c.pdf"


def test_empty_picks_returns_none():
    llm = _FakeLLM('{"picks": []}')
    assert llm_select_papers(llm, "无关问题", PAPERS) is None


def test_llm_exception_returns_none():
    llm = _FakeLLM(RuntimeError("api down"))
    assert llm_select_papers(llm, "对比", PAPERS) is None


def test_none_llm_returns_none():
    assert llm_select_papers(None, "对比", PAPERS) is None
