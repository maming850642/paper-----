from __future__ import annotations

import time
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from research_topic_copilot.events import EventBus, EventType

_AGENT_NODE_NAMES = {"retrieval", "analysis", "comparison", "convergence"}


class ResearchCallbackHandler(BaseCallbackHandler):
    def __init__(self, event_bus: EventBus) -> None:
        self._bus = event_bus
        self._start_times: dict[str, float] = {}
        self._current_agent: str = ""

    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs: Any) -> None:
        prompt_text = prompts[0][:2000] if prompts else ""
        agent = self._current_agent or serialized.get("name", "unknown")
        self._bus.emit(
            EventType.LLM_PROMPT,
            agent,
            {"prompt": prompt_text, "serialized_name": serialized.get("name", "")},
        )
        run_id = str(kwargs.get("run_id", "llm"))
        self._start_times[run_id] = time.time()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        agent = self._current_agent or "unknown"
        run_id = str(kwargs.get("run_id", "llm"))
        duration = 0
        if run_id in self._start_times:
            duration = int((time.time() - self._start_times.pop(run_id)) * 1000)

        output_text = ""
        if response.generations and response.generations[0]:
            gen = response.generations[0][0]
            output_text = getattr(gen, "text", "") or ""
            if not output_text and hasattr(gen, "message"):
                content = getattr(gen.message, "content", "")
                output_text = str(content)[:1000] if content else ""

        self._bus.emit(
            EventType.LLM_RESPONSE,
            agent,
            {"response": output_text[:1000]},
            duration_ms=duration,
        )

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        tool_name = serialized.get("name", "unknown_tool")
        agent = self._current_agent or "unknown"
        self._bus.emit(
            EventType.TOOL_START,
            agent,
            {"tool_name": tool_name, "input": str(input_str)[:500]},
        )
        run_id = str(kwargs.get("run_id", tool_name))
        self._start_times[run_id] = time.time()

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        run_id = str(kwargs.get("run_id", ""))
        duration = 0
        if run_id in self._start_times:
            duration = int((time.time() - self._start_times.pop(run_id)) * 1000)

        agent = self._current_agent or "unknown"
        output_str = str(output)[:500] if output else ""
        self._bus.emit(
            EventType.TOOL_END,
            agent,
            {"output": output_str},
            duration_ms=duration,
        )

    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs: Any) -> None:
        name = serialized.get("name", "")
        if name in _AGENT_NODE_NAMES:
            self._current_agent = name
            self._bus.emit(EventType.AGENT_START, name, {})
            self._start_times[f"agent_{name}"] = time.time()

    def on_chain_end(self, outputs: dict, **kwargs: Any) -> None:
        serialized = kwargs.get("serialized", {})
        name = serialized.get("name", "")
        if name in _AGENT_NODE_NAMES:
            duration = 0
            key = f"agent_{name}"
            if key in self._start_times:
                duration = int((time.time() - self._start_times.pop(key)) * 1000)
            self._bus.emit(EventType.AGENT_END, name, {}, duration_ms=duration)
            self._current_agent = ""

    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None:
        agent = self._current_agent or "unknown"
        self._bus.emit(
            EventType.ERROR,
            agent,
            {"error": str(error)[:500]},
        )
