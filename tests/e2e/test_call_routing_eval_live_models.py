"""Labeled quality of what the routing model does with a call to a remote agent."""

import contextlib
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from livekit.agents.inference import LLM

from .framework.models import live_model_environment
from .framework.routing import (
    CALL_TOOL,
    CallCase,
    RoutingModel,
    call_cases,
    evaluate_call_routing,
)

pytestmark = pytest.mark.live_models


@contextlib.asynccontextmanager
async def routing_model(tool: str) -> AsyncIterator[RoutingModel]:
    env = live_model_environment()
    prompt = os.environ.get("E2E_ROUTING_PROMPT")
    async with LLM(
        os.environ.get("E2E_ROUTING_MODEL", "google/gemma-4-31b-it"),
        api_key=env["LIVEKIT_INFERENCE_API_KEY"],
        api_secret=env["LIVEKIT_INFERENCE_API_SECRET"],
        base_url=env["LIVEKIT_INFERENCE_URL"],
    ) as provider:
        yield RoutingModel(provider, prompt=Path(prompt).read_text() if prompt else None, tool=tool)


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=f"{case.split}-{case.id}") for case in call_cases()]
)
async def test_the_routing_model_judges_the_labeled_call(case: CallCase, tmp_path: Path) -> None:
    async with routing_model(CALL_TOOL) as model:
        await evaluate_call_routing(case, model, tmp_path)
