from research_topic_copilot.models import (
    CandidatePath,
    ComparisonMatrix,
    Direction,
    DirectionTree,
    Feasibility,
    Hotness,
    LiteratureSet,
    Paper,
    PaperRef,
    RationaleItem,
    SourceTier,
    SubDirection,
    TopicRecommendation,
    SOURCE_TIER_WEIGHTS,
)


def test_source_tier_values():
    assert SourceTier.A.value == "A"
    assert SourceTier.B.value == "B"
    assert SourceTier.C.value == "C"


def test_hotness_values():
    assert Hotness.RISING.value == "rising"
    assert Hotness.STABLE.value == "stable"
    assert Hotness.DECLINING.value == "declining"


def test_paper_creation():
    paper = Paper(
        title="Test Paper",
        authors=["Author A", "Author B"],
        abstract="Test abstract content",
        year=2025,
        source="arxiv",
        source_tier=SourceTier.A,
    )
    assert paper.title == "Test Paper"
    assert len(paper.authors) == 2
    assert paper.doi is None


def test_paper_ref():
    ref = PaperRef(
        title="Ref Paper",
        authors=["X"],
        year=2024,
        source="pubmed",
        source_tier=SourceTier.B,
    )
    assert ref.title == "Ref Paper"


def test_literature_set():
    papers = [
        Paper(
            title=f"Paper {i}",
            authors=["A"],
            abstract="Abstract",
            year=2025,
            source="arxiv",
            source_tier=SourceTier.C,
        )
        for i in range(3)
    ]
    lit_set = LiteratureSet(
        papers=papers,
        total_count=3,
        source_distribution={"arxiv": 3},
        search_keywords=["test"],
    )
    assert lit_set.total_count == 3
    assert lit_set.source_distribution["arxiv"] == 3


def test_direction_tree():
    tree = DirectionTree(
        directions=[
            Direction(
                name="AI in Healthcare",
                paper_count=10,
                sub_directions=[SubDirection(name="NLP", paper_count=5)],
                hotness=Hotness.RISING,
                gap_indicators=["rare disease gap"],
            )
        ],
        total_directions=1,
        coverage_ratio=0.85,
    )
    assert tree.total_directions == 1
    assert tree.directions[0].hotness == Hotness.RISING
    assert len(tree.directions[0].sub_directions) == 1


def test_comparison_matrix():
    matrix = ComparisonMatrix(
        paths=[
            CandidatePath(
                title="Path A",
                description="Description",
                scores={"innovation": 4.0, "feasibility": 3.5, "impact": 4.5},
            )
        ],
        dimensions_explained={"innovation": "test"},
    )
    assert len(matrix.paths) == 1
    assert matrix.paths[0].scores["innovation"] == 4.0


def test_topic_recommendation():
    rec = TopicRecommendation(
        topic_title="Test Topic",
        research_question="Why?",
        rationale=[
            RationaleItem(
                claim="Claim",
                evidence=[],
                reasoning="Reasoning",
            )
        ],
        confidence_score=0.85,
        feasibility=Feasibility(
            data_availability="good",
            method_basis="existing",
            risk_factors=["risk1"],
        ),
    )
    assert rec.confidence_score == 0.85
    assert rec.feasibility is not None
    assert len(rec.feasibility.risk_factors) == 1
    assert rec.session_id != ""
    assert rec.generation_timestamp != ""


def test_source_tier_weights():
    assert SOURCE_TIER_WEIGHTS[SourceTier.A] == 1.0
    assert SOURCE_TIER_WEIGHTS[SourceTier.B] == 0.7
    assert SOURCE_TIER_WEIGHTS[SourceTier.C] == 0.4


def test_default_values():
    direction = Direction(name="Test", paper_count=1)
    assert direction.hotness == Hotness.STABLE
    assert direction.sub_directions == []
    assert direction.gap_indicators == []

    path = CandidatePath(title="P", description="D", scores={})
    assert path.evidence == []
    assert path.strengths == []
    assert path.weaknesses == []
