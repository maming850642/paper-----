from unittest.mock import patch, MagicMock

from research_topic_copilot.agents.retrieval import extract_keywords, run_retrieval
from research_topic_copilot.models import (
    Direction,
    DirectionTree,
    Hotness,
    LiteratureSet,
    Paper,
    SourceTier,
    SubDirection,
)


def test_extract_keywords_basic():
    result = extract_keywords("大模型 医疗诊断 罕见病")
    assert len(result) >= 1


def test_extract_keywords_chinese_delimiters():
    result = extract_keywords("大模型，医疗诊断、罕见病")
    assert len(result) >= 1


def test_extract_keywords_full_sentence():
    result = extract_keywords("我对大模型在医疗诊断中的应用很感兴趣")
    assert len(result) >= 1
    assert any("医疗" in kw or "大模型" in kw for kw in result)


def test_extract_keywords_empty():
    result = extract_keywords("")
    assert result == []


def test_extract_keywords_whitespace_only():
    result = extract_keywords("   ")
    assert result == []


def test_extract_keywords_english():
    result = extract_keywords("large language model medical diagnosis")
    assert len(result) >= 1


def test_extract_keywords_mixed():
    result = extract_keywords("LLM在医疗AI中的应用")
    assert len(result) >= 1


def test_extract_keywords_filters_stopwords():
    result = extract_keywords("我想要知道的关于AI的研究")
    assert "我" not in result
    assert "知道" not in result
    assert "的" not in result


def test_run_retrieval_chinese_medical():
    result = run_retrieval("大模型在医疗诊断中的应用")
    assert isinstance(result, LiteratureSet)
    assert result.total_count > 0
    assert len(result.search_keywords) > 0


def test_run_retrieval_rare_disease():
    result = run_retrieval("罕见病诊断研究")
    assert isinstance(result, LiteratureSet)
    assert result.total_count > 0


def test_run_retrieval_empty_input():
    result = run_retrieval("")
    assert result.total_count == 0
    assert result.papers == []


def test_run_retrieval_deduplication():
    result = run_retrieval("医疗诊断")
    titles = [p.title for p in result.papers]
    assert len(titles) == len(set(titles))


def test_run_retrieval_source_distribution():
    result = run_retrieval("大模型 医疗")
    if result.total_count > 0:
        total_dist = sum(result.source_distribution.values())
        assert total_dist == result.total_count


def test_run_retrieval_keyword_extraction():
    result = run_retrieval("我对大语言模型在医疗健康中的应用很感兴趣")
    assert len(result.search_keywords) > 0


def test_run_analysis_empty():
    lit_set = LiteratureSet(
        papers=[],
        total_count=0,
        source_distribution={},
        search_keywords=[],
    )
    from research_topic_copilot.agents.analysis import run_analysis
    result = run_analysis(lit_set)
    assert result.total_directions == 0


def test_run_analysis_with_papers():
    papers = [
        Paper(
            title=f"测试论文 {i}",
            authors=["作者A"],
            abstract="关于医疗AI诊断的测试摘要",
            year=2025,
            source="arxiv",
            source_tier=SourceTier.B,
        )
        for i in range(10)
    ]
    lit_set = LiteratureSet(
        papers=papers,
        total_count=10,
        source_distribution={"arxiv": 10},
        search_keywords=["医疗", "AI"],
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = DirectionTree(
        directions=[
            Direction(name="AI诊断", paper_count=7, hotness=Hotness.RISING),
            Direction(name="数据增强", paper_count=3, hotness=Hotness.STABLE),
        ],
        total_directions=2,
        coverage_ratio=1.0,
    )

    with patch("research_topic_copilot.agents.analysis.get_structured_llm", return_value=mock_llm):
        from research_topic_copilot.agents.analysis import run_analysis
        result = run_analysis(lit_set)

    assert result.total_directions == 2
