from __future__ import annotations

import pytest
from openai.types import Reasoning

from livekit.agents.types import NOT_GIVEN
from livekit.agents.utils import is_given
from livekit.plugins.xai import responses

pytestmark = pytest.mark.unit


async def test_default_model_disables_reasoning() -> None:
    llm = responses.LLM(api_key="test-key")
    try:
        assert llm.model == "grok-4.3"
        assert is_given(llm._opts.reasoning)
        assert llm._opts.reasoning.effort == "none"
    finally:
        await llm.aclose()


async def test_explicit_default_model_does_not_add_reasoning() -> None:
    llm = responses.LLM(model="grok-4.3", api_key="test-key")
    try:
        assert llm._opts.reasoning is NOT_GIVEN
    finally:
        await llm.aclose()


async def test_explicit_reasoning_is_kept() -> None:
    reasoning = Reasoning(effort="low")
    llm = responses.LLM(api_key="test-key", reasoning=reasoning)
    try:
        assert llm._opts.reasoning is reasoning
    finally:
        await llm.aclose()
