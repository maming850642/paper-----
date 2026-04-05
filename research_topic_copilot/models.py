from __future__ import annotations

import operator
import uuid
from datetime import datetime
from enum import Enum
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class SourceTier(str, Enum):
    A = "A"
    B = "B"
    C = "C"


class Hotness(str, Enum):
    RISING = "rising"
    STABLE = "stable"
    DECLINING = "declining"


class UserAction(str, Enum):
    APPROVE = "approve"
    REVISE = "revise"
    BACK = "back"


class Paper(BaseModel):
    title: str
    authors: list[str]
    abstract: str
    year: int
    source: str
    source_tier: SourceTier
    doi: str | None = None


class PaperRef(BaseModel):
    title: str
    authors: list[str]
    year: int
    source: str
    source_tier: SourceTier
    doi: str | None = None


class LiteratureSet(BaseModel):
    papers: list[Paper]
    total_count: int
    source_distribution: dict[str, int]
    search_keywords: list[str]


class SubDirection(BaseModel):
    name: str
    paper_count: int


class Direction(BaseModel):
    name: str
    paper_count: int
    sub_directions: list[SubDirection] = Field(default_factory=list)
    hotness: Hotness = Hotness.STABLE
    gap_indicators: list[str] = Field(default_factory=list)


class DirectionTree(BaseModel):
    directions: list[Direction]
    total_directions: int
    coverage_ratio: float


class CandidatePath(BaseModel):
    title: str
    description: str
    scores: dict[str, float]
    evidence: list[PaperRef] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)


class ComparisonMatrix(BaseModel):
    paths: list[CandidatePath]
    dimensions_explained: dict[str, str] = Field(default_factory=dict)


class RationaleItem(BaseModel):
    claim: str
    evidence: list[PaperRef] = Field(default_factory=list)
    reasoning: str


class Feasibility(BaseModel):
    data_availability: str = ""
    method_basis: str = ""
    risk_factors: list[str] = Field(default_factory=list)


class AlternativeTopic(BaseModel):
    title: str
    brief_reason: str


class TopicRecommendation(BaseModel):
    topic_title: str
    research_question: str
    rationale: list[RationaleItem] = Field(default_factory=list)
    confidence_score: float
    feasibility: Feasibility | None = None
    alternative_paths: list[AlternativeTopic] | None = None
    total_papers_analyzed: int = 0
    generation_timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])


class UserFeedback(TypedDict):
    action: UserAction
    back_to: str | None
    message: str | None


class ResearchTopicState(TypedDict, total=False):
    user_input: str
    session_id: str
    extracted_keywords: list[str]
    literature_set: LiteratureSet | None
    direction_tree: DirectionTree | None
    comparison_matrix: ComparisonMatrix | None
    recommendations: list[TopicRecommendation] | None
    user_feedback: UserFeedback | None
    current_stage: str
    messages: Annotated[list[str], operator.add]
    error_message: str


SOURCE_TIER_WEIGHTS: dict[SourceTier, float] = {
    SourceTier.A: 1.0,
    SourceTier.B: 0.7,
    SourceTier.C: 0.4,
}

# ---- 阶段常量 ----

STAGE_INPUT = "input"
STAGE_RETRIEVAL_DONE = "retrieval_done"
STAGE_ANALYSIS_DONE = "analysis_done"
STAGE_COMPARISON_DONE = "comparison_done"
STAGE_DONE = "done"

# 用于 clear_from_stage 的节点名到字段的映射
NODE_STAGES = ["retrieval", "analysis", "comparison", "convergence"]

NODE_FIELD_MAP: dict[str, list[str]] = {
    "retrieval": ["literature_set", "extracted_keywords"],
    "analysis": ["direction_tree"],
    "comparison": ["comparison_matrix"],
    "convergence": ["recommendations"],
}

STAGE_ORDER = [STAGE_INPUT, STAGE_RETRIEVAL_DONE, STAGE_ANALYSIS_DONE, STAGE_COMPARISON_DONE, STAGE_DONE]

STAGE_DISPLAY: dict[str, str] = {
    STAGE_INPUT: "输入",
    STAGE_RETRIEVAL_DONE: "文献检索",
    STAGE_ANALYSIS_DONE: "方向分析",
    STAGE_COMPARISON_DONE: "路径比较",
    STAGE_DONE: "选题收敛",
}

STAGE_INDEX_MAP: dict[str, int] = {
    STAGE_INPUT: 0,
    STAGE_RETRIEVAL_DONE: 1,
    "retrieval_failed": 1,
    STAGE_ANALYSIS_DONE: 2,
    "analysis_failed": 2,
    STAGE_COMPARISON_DONE: 3,
    "comparison_failed": 3,
    STAGE_DONE: 4,
    "convergence_failed": 4,
}
