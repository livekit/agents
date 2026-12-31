"""The model-quality harness keeps actual provider verdicts and checks native input state."""

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from livekit.agents.llm import ChatContext, FunctionToolCall
from tests.e2e.framework.routing import (
    CALL_TOOL,
    RoutingModel,
    call_cases,
    evaluate_call_routing,
    evaluate_routing,
    routing_cases,
    routing_summary,
    verdict_summary,
)
from tests.fakes import FakeLLM, last_input, tool_call


@pytest.mark.parametrize(
    ("case_id", "candidates", "unclear"),
    [
        ("date-explanation", [], False),
        ("names-last-only", [1], False),
        ("approvals-ambiguous", [], True),
    ],
)
async def test_a_recorded_verdict_reaches_native_input_state(
    case_id: str, candidates: list[int], unclear: bool, tmp_path: Path
) -> None:
    case = next(case for case in routing_cases() if case.id == case_id)
    routing = RoutingModel(
        FakeLLM([tool_call("route_input_response", candidates=candidates, unclear=unclear)])
    )
    await evaluate_routing(case, routing, tmp_path)
    report = json.loads((tmp_path / "live-model-report.json").read_text())
    assert report["observations"]["passed"] is True
    assert report["models"]["frontend"] == "scripted"


async def test_an_incorrect_model_selection_keeps_the_failed_case_as_evidence(
    tmp_path: Path,
) -> None:
    case = next(case for case in routing_cases() if case.id == "date-explanation")
    routing = RoutingModel(
        FakeLLM([tool_call("route_input_response", candidates=[0], unclear=False)])
    )
    directory = tmp_path / "failed"
    directory.mkdir()
    with pytest.raises(AssertionError, match="expected input routing"):
        await evaluate_routing(case, routing, directory)
    report = json.loads((directory / "live-model-report.json").read_text())
    assert report["observations"]["passed"] is False
    assert report["observations"]["actual"]["candidates"] == [0]
    summary = routing_summary(tmp_path)
    assert summary["cases"] == 1 and summary["exact_passes"] == 0
    assert summary["unexpected_selection_cases"] == 1


@pytest.mark.parametrize(
    ("case_id", "verdict", "correct"),
    [
        ("fix-back-thursday", {"action": "continue", "candidate": 0, "response": None}, True),
        ("answer-date", {"action": "respond", "candidate": 0, "response": 0}, True),
        ("new-restaurant", {"action": "skip", "candidate": 0, "response": None}, False),
        ("fix-city", {"action": "new", "candidate": None, "response": None}, False),
        ("stop-flight", {"action": "unclear", "candidate": None, "response": None}, True),
        ("effect-ticket", {"action": "continue", "candidate": 0, "response": None}, True),
        ("talk-again-reworded", {"action": "skip", "candidate": 0, "response": None}, True),
        ("unheld-date", {"action": "respond", "candidate": 0, "response": None}, True),
        ("unheard-is-it-done", {"action": "skip", "candidate": 0, "response": None}, True),
        ("named-card", {"action": "continue", "candidate": 0, "response": None}, True),
    ],
)
async def test_a_recorded_call_verdict_is_judged_against_its_label(
    case_id: str, verdict: dict[str, Any], correct: bool, tmp_path: Path
) -> None:
    case = next(case for case in call_cases() if case.id == case_id)

    def judge(history: ChatContext) -> FunctionToolCall:
        if "proposed_call" in json.loads(last_input(history) or ""):
            return tool_call(CALL_TOOL, **verdict)
        return tool_call("route_input_response", candidates=[0], unclear=False)

    directory = tmp_path / case_id
    directory.mkdir()
    with contextlib.nullcontext() if correct else pytest.raises(AssertionError, match=case_id):
        await evaluate_call_routing(case, RoutingModel(FakeLLM(judge)), directory)
    summary = verdict_summary(tmp_path)
    assert summary["correct"] == {case.split: {case.kind: f"{int(correct)}/1"}}
    assert summary["wrong_skip"] == int(case_id == "new-restaurant")
    assert summary["wrong_new"] == int(case_id == "fix-city")
    assert summary["without_verdict"] == 0
