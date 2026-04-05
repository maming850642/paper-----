from __future__ import annotations

import logging

import streamlit as st

from research_topic_copilot.events import EventBus, EventType

logger = logging.getLogger(__name__)


_DISPLAY_NAMES = {
    "retrieval": "检索",
    "analysis": "分析",
    "comparison": "比较",
    "convergence": "收敛",
}

_EVENT_ICONS = {
    EventType.AGENT_START: "circle",
    EventType.AGENT_END: "circle-check",
    EventType.LLM_PROMPT: "chat",
    EventType.LLM_RESPONSE: "message",
    EventType.TOOL_START: "wrench",
    EventType.TOOL_END: "gear",
    EventType.ERROR: "exclamation-triangle",
}


def _format_duration(ms: int | None) -> str:
    if ms is None:
        return ""
    if ms < 1000:
        return f"{ms}ms"
    return f"{ms / 1000:.1f}s"


def _render_agent_events(bus: EventBus, agent_name: str) -> None:
    display_name = _DISPLAY_NAMES.get(agent_name, agent_name)
    events = bus.get_events(agent_name)
    logger.debug("Rendering agent: %s, events count: %d", agent_name, len(events))

    agent_start = None
    agent_end = None
    tool_calls = 0
    for e in events:
        if e.event_type == EventType.AGENT_START:
            agent_start = e
        elif e.event_type == EventType.AGENT_END:
            agent_end = e
        elif e.event_type == EventType.TOOL_START:
            tool_calls += 1

    duration_str = ""
    if agent_end and agent_end.duration_ms is not None:
        duration_str = f" ({_format_duration(agent_end.duration_ms)})"
    elif agent_start:
        duration_str = " (运行中...)"

    status_label = "完成" if agent_end else ("失败" if any(e.event_type == EventType.ERROR for e in events) else "运行中")

    with st.container():
        st.markdown(f"**[{display_name}] - {status_label}{duration_str}**")

        for event in events:
            if event.event_type == EventType.AGENT_START or event.event_type == EventType.AGENT_END:
                continue

            if event.event_type == EventType.TOOL_START:
                tool_name = event.data.get("tool_name", "unknown")
                tool_input = event.data.get("input", "")
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;Tool: `{tool_name}`")
                if tool_input:
                    st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;输入: `{tool_input}`")

            elif event.event_type == EventType.TOOL_END:
                output = event.data.get("output", "")
                duration = _format_duration(event.duration_ms) if event.duration_ms else ""
                dur_text = f" [{duration}]" if duration else ""
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;返回{dur_text}: `{output}`")

            elif event.event_type == EventType.LLM_PROMPT:
                prompt = event.data.get("prompt", "")
                st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;**Prompt**:")
                st.text(prompt)

            elif event.event_type == EventType.LLM_RESPONSE:
                response = event.data.get("response", "")
                duration = _format_duration(event.duration_ms) if event.duration_ms else ""
                dur_text = f" [{duration}]" if duration else ""
                st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;**Response{dur_text}**:")
                st.text(response)

            elif event.event_type == EventType.ERROR:
                error_msg = event.data.get("error", "Unknown error")
                st.error(f"错误: {error_msg}")


def render_reasoning_panel(event_bus: EventBus | None) -> None:
    logger.debug("render_reasoning_panel called, bus is None: %s", event_bus is None)
    if event_bus is None or not event_bus.get_events():
        logger.debug("No events to display")
        return

    agent_names = event_bus.get_agent_names()
    logger.debug("Agent names: %s", agent_names)
    if not agent_names:
        return

    total_duration = event_bus.total_duration_ms()
    tool_count = event_bus.tool_call_count()
    duration_str = _format_duration(total_duration)

    agent_count = len(agent_names)

    with st.expander(f"推理过程 ({agent_count} 个Agent, {tool_count} 次Tool调用, 耗时{duration_str})", expanded=False):
        for agent_name in agent_names:
            _render_agent_events(event_bus, agent_name)
            st.divider()
