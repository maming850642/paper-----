from __future__ import annotations

import logging
import threading
from typing import TypeVar

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from research_topic_copilot.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_llm_instance: ChatOpenAI | None = None
_llm_lock = threading.Lock()


def get_llm() -> ChatOpenAI:
    global _llm_instance
    if _llm_instance is None:
        with _llm_lock:
            if _llm_instance is None:
                logger.info("Creating LLM instance: base_url=%s, model=%s", settings.openai_api_base, settings.openai_model_name)
                _llm_instance = ChatOpenAI(
                    api_key=settings.openai_api_key,
                    base_url=settings.openai_api_base,
                    model=settings.openai_model_name,
                    temperature=settings.temperature,
                    max_tokens=settings.max_tokens,
                    request_timeout=settings.openai_timeout,
                )
                logger.info("LLM instance created successfully")
    return _llm_instance


def get_structured_llm(schema: type[T]) -> ChatOpenAI:
    return get_llm().with_structured_output(schema)


def get_tool_llm(tools: list) -> ChatOpenAI:
    return get_llm().bind_tools(tools)
