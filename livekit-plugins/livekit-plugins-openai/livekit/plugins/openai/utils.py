from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from typing import Any

from .log import logger

AsyncAzureADTokenProvider = Callable[[], str | Awaitable[str]]


def drop_unsupported_cache_options(model: str, options: dict[str, Any]) -> None:
    if model == "gpt-5.4" and "prompt_cache_options" in options:
        logger.warning("Ignoring prompt_cache_options because gpt-5.4 does not support them.")
        del options["prompt_cache_options"]


def get_base_url(base_url: str | None) -> str:
    if not base_url:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return base_url


__all__ = ["get_base_url", "AsyncAzureADTokenProvider"]
