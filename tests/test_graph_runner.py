from unittest.mock import patch
from research_topic_copilot.graph_runner import (
    GraphRunner,
    STAGE_INPUT,
    STAGE_RETRIEVAL_DONE,
    STAGE_ANALYSIS_DONE,
    STAGE_COMPARISON_DONE,
    STAGE_DONE,
)
from research_topic_copilot.models import (
    ComparisonMatrix,
    CandidatePath,
    Direction,
    DirectionTree,
    Hotness,
    TopicRecommendation,
)


def test_init_creates_thread_id():
    runner = GraphRunner()
    assert runner.thread_id is not None
    assert len(runner.thread_id) > 0


def test_get_state_returns_default_on_new_thread():
    runner = GraphRunner()
    state = runner.get_state()
    assert state is not None
    assert state.get("current_stage") == STAGE_INPUT


def test_get_current_stage_default():
    runner = GraphRunner()
    stage = runner.get_current_stage()
    assert stage == STAGE_INPUT


def test_run_retrieval_with_mock_data():
    runner = GraphRunner()
    runner.run_retrieval("rare disease")
    state = runner.get_state()
    assert state.get("literature_set") is not None


def test_run_retrieval_empty():
    runner = GraphRunner()
    runner.run_retrieval("")
    state = runner.get_state()
    assert state["current_stage"] == STAGE_INPUT


def test_run_retrieval_updates_stage():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    stage = runner.get_current_stage()
    assert stage == STAGE_RETRIEVAL_DONE


def test_run_analysis_with_mock():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    mock_tree = DirectionTree(
        directions=[Direction(name="D1", paper_count=5, hotness=Hotness.RISING)],
        total_directions=1,
        coverage_ratio=1.0,
    )
    with patch("research_topic_copilot.graph_runner.run_analysis_agent", return_value=mock_tree):
        runner.run_analysis()
    state = runner.get_state()
    assert state["current_stage"] == STAGE_ANALYSIS_DONE


def test_run_analysis_no_literature():
    runner = GraphRunner()
    runner.run_analysis()
    state = runner.get_state()
    assert state["current_stage"] == "analysis_failed"


def test_run_comparison_with_mock():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    mock_tree = DirectionTree(
        directions=[Direction(name="D1", paper_count=5)],
        total_directions=1,
        coverage_ratio=1.0,
    )
    mock_matrix = ComparisonMatrix(
        paths=[CandidatePath(title="P1", description="d", scores={"innovation": 4.0})],
    )
    with patch("research_topic_copilot.graph_runner.run_analysis_agent", return_value=mock_tree), \
         patch("research_topic_copilot.graph_runner.run_comparison_agent", return_value=mock_matrix):
        runner.run_analysis()
        runner.run_comparison()
    state = runner.get_state()
    assert state["current_stage"] == STAGE_COMPARISON_DONE


def test_run_convergence_with_mock():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    mock_tree = DirectionTree(
        directions=[Direction(name="D1", paper_count=5)],
        total_directions=1,
        coverage_ratio=1.0,
    )
    mock_matrix = ComparisonMatrix(
        paths=[CandidatePath(title="P1", description="d", scores={"innovation": 4.0})],
    )
    mock_recs = [TopicRecommendation(topic_title="T1", research_question="Q1", confidence_score=0.9)]
    with patch("research_topic_copilot.graph_runner.run_analysis_agent", return_value=mock_tree), \
         patch("research_topic_copilot.graph_runner.run_comparison_agent", return_value=mock_matrix), \
         patch("research_topic_copilot.graph_runner.run_convergence_agent", return_value=mock_recs):
        runner.run_analysis()
        runner.run_comparison()
        runner.run_convergence()
    state = runner.get_state()
    assert state["current_stage"] == STAGE_DONE


def test_rollback_to_stage():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    runner.rollback_to(STAGE_INPUT)
    stage = runner.get_current_stage()
    assert stage == STAGE_INPUT


def test_reset():
    runner = GraphRunner()
    runner.run_retrieval("test")
    runner.reset()
    stage = runner.get_current_stage()
    assert stage == STAGE_INPUT


def test_rollback_clears_downstream():
    runner = GraphRunner()
    runner.run_retrieval("medical AI")
    mock_tree = DirectionTree(
        directions=[Direction(name="D1", paper_count=5)],
        total_directions=1,
        coverage_ratio=1.0,
    )
    with patch("research_topic_copilot.graph_runner.run_analysis_agent", return_value=mock_tree):
        runner.run_analysis()

    # 回滚到检索阶段，分析数据应被清除
    runner.rollback_to(STAGE_RETRIEVAL_DONE)
    state = runner.get_state()
    assert state.get("direction_tree") is None
    assert state["current_stage"] == STAGE_RETRIEVAL_DONE
