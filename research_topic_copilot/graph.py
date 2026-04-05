from __future__ import annotations

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import MemorySaver

from research_topic_copilot.models import ResearchTopicState, NODE_STAGES, NODE_FIELD_MAP


def clear_from_stage(state: ResearchTopicState, stage: str) -> dict:
    """清除指定阶段及其后续阶段的所有输出数据。"""
    idx = NODE_STAGES.index(stage) if stage in NODE_STAGES else len(NODE_STAGES)
    updates: dict = {"current_stage": stage, "user_feedback": None}
    for s in NODE_STAGES[idx + 1:]:
        for field in NODE_FIELD_MAP.get(s, []):
            updates[field] = None
    return updates


def build_graph() -> CompiledStateGraph:
    """构建最小化 LangGraph 图，仅用于 checkpoint 状态管理。"""
    builder = StateGraph(ResearchTopicState)
    builder.add_node("_noop", lambda state: {})
    builder.set_entry_point("_noop")
    builder.add_edge("_noop", END)
    return builder.compile(checkpointer=MemorySaver())
