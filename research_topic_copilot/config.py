from __future__ import annotations

import logging
import os

from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    openai_api_key: str = "ollama"
    openai_api_base: str = "http://localhost:11434/v1"
    openai_model_name: str = "qwen2.5:7b"
    openai_timeout: int = 120
    temperature: float = 0.3
    max_tokens: int = 14096
    default_top_k: int = 3
    min_confidence_threshold: float = 0.3
    competitive_gap: float = 0.05

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
_masked_key = settings.openai_api_key[:4] + "****" + settings.openai_api_key[-4:] if len(settings.openai_api_key) > 8 else "****"
logger.info("Config loaded - CWD: %s, API_BASE: %s, MODEL: %s, KEY: %s", os.getcwd(), settings.openai_api_base, settings.openai_model_name, _masked_key)
