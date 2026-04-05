from __future__ import annotations

import logging
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    LLM_PROMPT = "llm_prompt"
    LLM_RESPONSE = "llm_response"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    ERROR = "error"


class AgentEvent(BaseModel):
    event_type: EventType
    agent_name: str
    timestamp: datetime = Field(default_factory=datetime.now)
    data: dict = Field(default_factory=dict)
    duration_ms: int | None = None


class EventBus:
    def __init__(self) -> None:
        self._events: list[AgentEvent] = []

    def emit(
        self,
        event_type: EventType,
        agent_name: str,
        data: dict | None = None,
        duration_ms: int | None = None,
    ) -> AgentEvent:
        event = AgentEvent(
            event_type=event_type,
            agent_name=agent_name,
            timestamp=datetime.now(),
            data=data or {},
            duration_ms=duration_ms,
        )
        self._events.append(event)
        logger.debug("EventBus emit: %s from %s, data keys: %s", event_type.value, agent_name, list(data.keys()) if data else [])
        return event

    def get_events(self, agent_name: str | None = None) -> list[AgentEvent]:
        if agent_name is None:
            return list(self._events)
        return [e for e in self._events if e.agent_name == agent_name]

    def get_agent_names(self) -> list[str]:
        return list(dict.fromkeys(e.agent_name for e in self._events))

    def total_duration_ms(self) -> int:
        total = 0
        for e in self._events:
            if e.duration_ms is not None:
                total += e.duration_ms
        return total

    def tool_call_count(self) -> int:
        return sum(1 for e in self._events if e.event_type == EventType.TOOL_END)

    def clear(self) -> None:
        self._events.clear()


# NOTE: _active_bus 全局变量存在线程安全隐患（多用户并发时可能竞争）。
# 保留向后兼容，推荐后续重构为通过参数传递 EventBus。
_active_bus: EventBus | None = None


def set_active_bus(bus: EventBus | None) -> None:
    global _active_bus
    _active_bus = bus


def get_active_bus() -> EventBus | None:
    return _active_bus
