"""A voice session's options: temporary overrides layered over the base options."""

from __future__ import annotations

import pytest

from livekit.agents import Agent, TurnHandlingOptions, VoiceSession, inference
from tests.fakes import FakeLLM, until


# Catches: an override leaking past its block when the block raises.
async def test_an_override_applies_inside_its_block_and_the_base_returns_even_after_a_raise() -> (
    None
):
    async with VoiceSession(
        llm=FakeLLM(), vad=None, turn_handling={"endpointing": {"min_delay": 0.3}}
    ) as session:
        await session.start(Agent(instructions="Help."))

        def min_delay() -> float:
            return session.options["endpointing"]["min_delay"]

        with pytest.raises(RuntimeError, match="interaction failed"):
            async with session.override_options(turn_handling={"endpointing": {"min_delay": 1.2}}):
                await until(lambda: min_delay() == 1.2, "the override never applied")
                raise RuntimeError("interaction failed")

        await until(lambda: min_delay() == 0.3, "the base never came back")


@pytest.mark.parametrize(
    ("credentials", "turn_handling", "expected_model", "adaptive", "warns"),
    [
        (True, {}, "turn-detector-v1", True, False),
        (True, {"interruption": {"mode": "vad"}}, "turn-detector-v1", False, False),
        (False, {}, "turn-detector-v1-mini", False, False),
        (False, {"interruption": {"mode": "adaptive"}}, "turn-detector-v1-mini", False, True),
    ],
)
async def test_detector_defaults_in_production(
    no_livekit_credentials: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    credentials: bool,
    turn_handling: TurnHandlingOptions,
    expected_model: str,
    adaptive: bool,
    warns: bool,
) -> None:
    for name in (
        "LIVEKIT_INFERENCE_API_KEY",
        "LIVEKIT_INFERENCE_API_SECRET",
        "LIVEKIT_TOKEN",
        "LIVEKIT_DEV_MODE",
        "LIVEKIT_REMOTE_EOT_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    if credentials:
        monkeypatch.setenv("LIVEKIT_API_KEY", "key")
        monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")

    # Give aligned streaming STT its own credentials so the detectors cannot inherit them.
    stt = inference.STT(model="deepgram/nova-3", api_key="stt-key", api_secret="stt-secret")
    async with VoiceSession(stt=stt, turn_handling=turn_handling) as session:
        assert session._turn_detector is not None
        assert session._turn_detector.model == expected_model
        detector = session._adapter._interruption_detector(Agent(instructions="Help."), None)
        assert isinstance(detector, inference.AdaptiveInterruptionDetector) is adaptive
        assert ("failed to create AdaptiveInterruptionDetector" in caplog.messages) is warns
