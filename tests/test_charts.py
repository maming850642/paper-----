from research_topic_copilot.components.charts import (
    create_source_distribution_pie,
    create_comparison_bar_chart,
    create_rationale_text,
)
from research_topic_copilot.models import (
    CandidatePath,
    ComparisonMatrix,
    PaperRef,
    RationaleItem,
    SourceTier,
)


def test_source_distribution_pie():
    fig = create_source_distribution_pie({"arxiv": 5, "pubmed": 3, "semantic_scholar": 2})
    assert fig is not None
    assert len(fig.data) > 0


def test_comparison_bar_chart():
    matrix = ComparisonMatrix(
        paths=[
            CandidatePath(title="P1", description="d", scores={"innovation": 4.0, "feasibility": 3.0, "impact": 5.0}),
            CandidatePath(title="P2", description="d", scores={"innovation": 3.0, "feasibility": 4.0, "impact": 3.0}),
        ],
    )
    fig = create_comparison_bar_chart(matrix)
    assert fig is not None
    assert len(fig.data) > 0


def test_rationale_text():
    items = [
        RationaleItem(
            claim="test claim",
            evidence=[PaperRef(title="P", authors=["A"], year=2024, source="arxiv", source_tier=SourceTier.B)],
            reasoning="test reasoning",
        )
    ]
    text = create_rationale_text(items)
    assert "test claim" in text
    assert "test reasoning" in text


def test_rationale_text_empty():
    text = create_rationale_text([])
    assert text == ""


def test_source_distribution_pie_empty():
    fig = create_source_distribution_pie({})
    assert fig is not None
