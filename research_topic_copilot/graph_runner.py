from __future__ import annotations

import logging
import time
import uuid

from langgraph.checkpoint.memory import MemorySaver

from research_topic_copilot.graph import build_graph, clear_from_stage
from research_topic_copilot.agents.retrieval import run_retrieval as run_retrieval_agent
from research_topic_copilot.agents.analysis import run_analysis as run_analysis_agent
from research_topic_copilot.agents.comparison import run_comparison as run_comparison_agent
from research_topic_copilot.agents.convergence import run_convergence as run_convergence_agent
from research_topic_copilot.events import EventBus, EventType, set_active_bus, get_active_bus
from research_topic_copilot.models import (
    UserAction,
    STAGE_INPUT,
    STAGE_RETRIEVAL_DONE,
    STAGE_ANALYSIS_DONE,
    STAGE_COMPARISON_DONE,
    STAGE_DONE,
    STAGE_ORDER,
    STAGE_DISPLAY,
    STAGE_INDEX_MAP,
)

logger = logging.getLogger(__name__)

_SESSION_ID_LENGTH = 8
_INPUT_PREVIEW_LENGTH = 200
_ERROR_TRUNCATION_LIMIT = 500

_DEFAULT_STATE = {
    "user_input": "",
    "session_id": "",
    "extracted_keywords": [],
    "literature_set": None,
    "direction_tree": None,
    "comparison_matrix": None,
    "recommendations": None,
    "user_feedback": None,
    "current_stage": STAGE_INPUT,
    "messages": [],
    "error_message": "",
}


class GraphRunner:
    def __init__(self, thread_id: str | None = None) -> None:
        self.thread_id = thread_id or str(uuid.uuid4())[:_SESSION_ID_LENGTH]
        self._graph = build_graph()
        self._event_bus: EventBus | None = None

    @property
    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    def set_event_bus(self, bus: EventBus) -> None:
        self._event_bus = bus

    def get_state(self) -> dict:
        try:
            snapshot = self._graph.get_state(self._config)
            values = snapshot.values if snapshot and snapshot.values else None
            if values:
                return dict(values)
        except Exception as e:
            logger.error("Failed to get graph state: %s", e, exc_info=True)
        return dict(_DEFAULT_STATE)

    def get_current_stage(self) -> str:
        state = self.get_state()
        return state.get("current_stage", STAGE_INPUT)

    def _persist(self, updates: dict) -> None:
        state = self.get_state()
        state.update(updates)
        self._graph.update_state(self._config, state)

    def _emit(self, event_type: EventType, agent: str, data: dict | None = None, duration_ms: int | None = None) -> None:
        if self._event_bus:
            self._event_bus.emit(event_type, agent, data, duration_ms)

    def run_retrieval(self, user_input: str) -> None:
        if self._event_bus:
            self._event_bus.clear()
        set_active_bus(self._event_bus)
        self._emit(EventType.AGENT_START, "retrieval", {"user_input": user_input[:_INPUT_PREVIEW_LENGTH]})
        start = time.time()
        try:
            lit_set = run_retrieval_agent(user_input)
            duration = int((time.time() - start) * 1000)
            self._persist({
                "user_input": user_input,
                "extracted_keywords": lit_set.search_keywords,
                "literature_set": lit_set,
                "current_stage": STAGE_RETRIEVAL_DONE if lit_set.total_count > 0 else STAGE_INPUT,
                "messages": [f"[检索] 完成，找到 {lit_set.total_count} 篇文献"],
                "error_message": "",
            })
            self._emit(EventType.AGENT_END, "retrieval", {"paper_count": lit_set.total_count}, duration_ms=duration)
        except Exception as e:
            duration = int((time.time() - start) * 1000)
            logger.error("retrieval failed: %s", e, exc_info=True)
            self._emit(EventType.ERROR, "retrieval", {"error": str(e)[:_ERROR_TRUNCATION_LIMIT]}, duration_ms=duration)
            self._persist({
                "current_stage": "retrieval_failed",
                "literature_set": None,
                "error_message": f"检索失败: {e}",
            })
        finally:
            set_active_bus(None)

    def run_analysis(self) -> None:
        state = self.get_state()
        lit_set = state.get("literature_set")
        if not lit_set or not hasattr(lit_set, "papers") or not lit_set.papers:
            self._persist({
                "current_stage": "analysis_failed",
                "direction_tree": None,
                "error_message": "无文献数据，无法执行分析",
            })
            return
        set_active_bus(self._event_bus)
        self._emit(EventType.AGENT_START, "analysis", {"paper_count": lit_set.total_count})
        start = time.time()
        try:
            tree = run_analysis_agent(lit_set)
            duration = int((time.time() - start) * 1000)
            self._persist({
                "direction_tree": tree,
                "current_stage": STAGE_ANALYSIS_DONE if tree.directions else "analysis_failed",
                "messages": [f"[分析] 完成，识别 {tree.total_directions} 个方向"],
                "error_message": "",
            })
            self._emit(EventType.AGENT_END, "analysis", {"direction_count": tree.total_directions}, duration_ms=duration)
        except Exception as e:
            duration = int((time.time() - start) * 1000)
            logger.error("analysis failed: %s", e, exc_info=True)
            self._emit(EventType.ERROR, "analysis", {"error": str(e)[:_ERROR_TRUNCATION_LIMIT]}, duration_ms=duration)
            self._persist({
                "current_stage": "analysis_failed",
                "direction_tree": None,
                "error_message": f"分析失败: {e}",
            })
        finally:
            set_active_bus(None)

    def run_comparison(self) -> None:
        state = self.get_state()
        tree = state.get("direction_tree")
        if not tree or not tree.directions:
            self._persist({
                "current_stage": "comparison_failed",
                "comparison_matrix": None,
                "error_message": "无方向数据，无法执行比较",
            })
            return
        set_active_bus(self._event_bus)
        self._emit(EventType.AGENT_START, "comparison", {"direction_count": len(tree.directions)})
        start = time.time()
        try:
            matrix = run_comparison_agent(tree)
            duration = int((time.time() - start) * 1000)
            self._persist({
                "comparison_matrix": matrix,
                "current_stage": STAGE_COMPARISON_DONE if matrix.paths else "comparison_failed",
                "messages": [f"[比较] 完成，生成 {len(matrix.paths)} 条候选路径"],
                "error_message": "",
            })
            self._emit(EventType.AGENT_END, "comparison", {"path_count": len(matrix.paths)}, duration_ms=duration)
        except Exception as e:
            duration = int((time.time() - start) * 1000)
            logger.error("comparison failed: %s", e, exc_info=True)
            self._emit(EventType.ERROR, "comparison", {"error": str(e)[:_ERROR_TRUNCATION_LIMIT]}, duration_ms=duration)
            self._persist({
                "current_stage": "comparison_failed",
                "comparison_matrix": None,
                "error_message": f"比较失败: {e}",
            })
        finally:
            set_active_bus(None)

    def run_convergence(self) -> None:
        state = self.get_state()
        matrix = state.get("comparison_matrix")
        if not matrix or not matrix.paths:
            self._persist({
                "current_stage": "convergence_failed",
                "recommendations": None,
                "error_message": "无比较数据，无法生成建议",
            })
            return
        set_active_bus(self._event_bus)
        self._emit(EventType.AGENT_START, "convergence", {"path_count": len(matrix.paths)})
        start = time.time()
        try:
            recs = run_convergence_agent(matrix)
            duration = int((time.time() - start) * 1000)
            self._persist({
                "recommendations": recs,
                "current_stage": STAGE_DONE if recs else "convergence_failed",
                "messages": [f"[收敛] 完成，生成 {len(recs)} 条建议"],
                "error_message": "",
            })
            self._emit(EventType.AGENT_END, "convergence", {"recommendation_count": len(recs)}, duration_ms=duration)
        except Exception as e:
            duration = int((time.time() - start) * 1000)
            logger.error("convergence failed: %s", e, exc_info=True)
            self._emit(EventType.ERROR, "convergence", {"error": str(e)[:_ERROR_TRUNCATION_LIMIT]}, duration_ms=duration)
            self._persist({
                "current_stage": "convergence_failed",
                "recommendations": None,
                "error_message": f"生成失败: {e}",
            })
        finally:
            set_active_bus(None)

    def rollback_to(self, target_stage: str) -> None:
        if target_stage == STAGE_INPUT:
            state = dict(_DEFAULT_STATE)
        else:
            state = self.get_state()
            node_map = {
                STAGE_RETRIEVAL_DONE: "retrieval",
                STAGE_ANALYSIS_DONE: "analysis",
                STAGE_COMPARISON_DONE: "comparison",
                STAGE_DONE: "convergence",
            }
            target_node = node_map.get(target_stage)
            if target_node:
                cleared = clear_from_stage(state, target_node)
                state.update(cleared)
            state["user_feedback"] = None
            state["error_message"] = ""
        state["current_stage"] = target_stage
        self._graph.update_state(self._config, state)

    def reset(self) -> None:
        self.thread_id = str(uuid.uuid4())[:_SESSION_ID_LENGTH]
        self._graph = build_graph()
