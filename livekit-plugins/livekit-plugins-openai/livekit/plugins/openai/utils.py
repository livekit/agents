from __future__ import annotations

import os
from collections.abc import Awaitable, Callable

from livekit.agents.inference.llm import PromptCacheOptions
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from .log import logger

AsyncAzureADTokenProvider = Callable[[], str | Awaitable[str]]


def resolve_llm_defaults(
    model: NotGivenOr[str], prompt_cache_options: NotGivenOr[PromptCacheOptions]
) -> tuple[str, NotGivenOr[PromptCacheOptions]]:
    if is_given(model):
        return model, prompt_cache_options

    if is_given(prompt_cache_options):
        logger.warning(
            "Ignoring prompt_cache_options because the default model gpt-5.4 does not "
            "support them. Select a model that supports these options."
        )
    return "gpt-5.4", NOT_GIVEN


def get_base_url(base_url: str | None) -> str:
    if not base_url:
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return base_url


__all__ = ["get_base_url", "AsyncAzureADTokenProvider"]
