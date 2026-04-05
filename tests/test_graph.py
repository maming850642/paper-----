from unittest.mock import patch, MagicMock

from research_topic_copilot.graph import (
    retrieval_node,
    analysis_node,
    comparison_node,
    convergence_node,
    route_after_feedback,
    build_graph,
)
from research_topic_copilot.models import (
    ComparisonMatrix,
    CandidatePath,
    Direction,
    DirectionTree,
    Hotness,
    LiteratureSet,
    Paper,
    SourceTier,
    TopicRecommendation,
    UserAction,
)


def test_retrieval_node():
    state = {
        "user_input": "medical AI rare disease",
        "session_id": "test",
        "extracted_keywords": [],
        "messages": [],
    }
    result = retrieval_node(state)
    assert result["current_stage"] == "retrieval_done"
    assert result["literature_set"] is not None
    assert len(result["messages"]) > 0


def test_retrieval_node_empty_input():
    state = {
        "user_input": "",
        "session_id": "test",
        "extracted_keywords": [],
        "messages": [],
    }
    result = retrieval_node(state)
    assert result["literature_set"].total_count == 0


def test_analysis_node_with_papers():
    lit_set = LiteratureSet(
        papers=[
            Paper(
                title="Test",
                authors=["A"],
                abstract="Test abstract",
                year=2025,
                source="arxiv",
                source_tier=SourceTier.B,
            )
        ],
        total_count=1,
        source_distribution={"arxiv": 1},
        search_keywords=["test"],
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = DirectionTree(
        directions=[Direction(name="D1", paper_count=1)],
        total_directions=1,
        coverage_ratio=1.0,
    )

    state = {
        "literature_set": lit_set,
        "messages": [],
    }

    with patch("research_topic_copilot.agents.analysis.get_structured_llm", return_value=mock_llm):
        result = analysis_node(state)

    assert result["current_stage"] == "analysis_done"


def test_analysis_node_no_papers():
    state = {
        "literature_set": LiteratureSet(
            papers=[], total_count=0, source_distribution={}, search_keywords=[]
        ),
        "messages": [],
    }
    result = analysis_node(state)
    assert result["current_stage"] == "analysis_failed"


def test_comparison_node():
    tree = DirectionTree(
        directions=[Direction(name="D1", paper_count=5, hotness=Hotness.RISING)],
        total_directions=1,
        coverage_ratio=1.0,
    )

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = ComparisonMatrix(
        paths=[
            CandidatePath(
                title="P1",
                description="desc",
                scores={"innovation": 4.0, "feasibility": 3.0, "impact": 5.0},
            )
        ],
        dimensions_explained={"innovation": "test"},
    )

    state = {
        "direction_tree": tree,
        "messages": [],
    }

    with patch("research_topic_copilot.agents.comparison.get_structured_llm", return_value=mock_llm):
        result = comparison_node(state)

    assert result["current_stage"] == "comparison_done"


def test_convergence_node():
    matrix = ComparisonMatrix(
        paths=[
            CandidatePath(
                title="P1",
                description="desc",
                scores={"innovation": 4.0, "feasibility": 3.0, "impact": 5.0},
            )
        ],
    )

    mock_result = MagicMock()
    mock_result.recommendations = [
        TopicRecommendation(
            topic_title="T1",
            research_question="Q1",
            confidence_score=0.9,
        )
    ]

    mock_llm = MagicMock()
    mock_llm.invoke.return_value = mock_result

    state = {
        "comparison_matrix": matrix,
        "user_feedback": None,
        "messages": [],
    }

    with patch("research_topic_copilot.agents.convergence.get_structured_llm", return_value=mock_llm):
        result = convergence_node(state)

    assert result["current_stage"] == "done"


def test_route_approve():
    state = {"user_feedback": {"action": UserAction.APPROVE, "back_to": None, "message": None}}
    assert route_after_feedback(state) == "next"


def test_route_revise():
    state = {"user_feedback": {"action": UserAction.REVISE, "back_to": None, "message": "adjust"}}
    assert route_after_feedback(state) == "revise"


def test_route_back():
    state = {"user_feedback": {"action": UserAction.BACK, "back_to": "retrieval", "message": None}}
    assert route_after_feedback(state) == "back_to_retrieval"


def test_route_no_feedback():
    state = {"user_feedback": None}
    assert route_after_feedback(state) == "wait"


def test_build_graph():
    graph = build_graph()
    assert graph is not None
