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


_CLOUD = {
    "LIVEKIT_URL": "wss://x.livekit.cloud",
    "LIVEKIT_API_KEY": "key",
    "LIVEKIT_API_SECRET": "secret",
}
_SELF_HOSTED = {**_CLOUD, "LIVEKIT_URL": "wss://self.host"}
_INFERENCE = {
    "LIVEKIT_INFERENCE_API_KEY": "inference-key",
    "LIVEKIT_INFERENCE_API_SECRET": "inference-secret",
}
_VAD: TurnHandlingOptions = {"interruption": {"mode": "vad"}}
_ADAPTIVE: TurnHandlingOptions = {"interruption": {"mode": "adaptive"}}


@pytest.mark.parametrize(
    ("env", "turn_handling", "expected_model", "adaptive", "warns"),
    [
        (_CLOUD, {}, "turn-detector-v1", True, False),
        (_CLOUD, _VAD, "turn-detector-v1", False, False),
        ({"LIVEKIT_URL": "wss://x.livekit.cloud"}, {}, "turn-detector-v1-mini", False, False),
        (_SELF_HOSTED, {}, "turn-detector-v1-mini", False, False),
        (
            {"LIVEKIT_API_KEY": "key", "LIVEKIT_API_SECRET": "secret"},
            {},
            "turn-detector-v1-mini",
            False,
            False,
        ),
        (
            {**_SELF_HOSTED, "LIVEKIT_INFERENCE_API_KEY": "key"},
            {},
            "turn-detector-v1-mini",
            False,
            False,
        ),
        ({**_SELF_HOSTED, **_INFERENCE}, {}, "turn-detector-v1", True, False),
        (_SELF_HOSTED, _ADAPTIVE, "turn-detector-v1-mini", True, False),
        ({}, _ADAPTIVE, "turn-detector-v1-mini", False, True),
    ],
)
async def test_detector_defaults_in_production(
    no_livekit_credentials: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    env: dict[str, str],
    turn_handling: TurnHandlingOptions,
    expected_model: str,
    adaptive: bool,
    warns: bool,
) -> None:
    for name in (*_INFERENCE, "LIVEKIT_TOKEN", "LIVEKIT_DEV_MODE", "LIVEKIT_REMOTE_EOT_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    # Give aligned streaming STT its own credentials so the detectors cannot inherit them.
    stt = inference.STT(model="deepgram/nova-3", api_key="stt-key", api_secret="stt-secret")
    async with VoiceSession(stt=stt, turn_handling=turn_handling) as session:
        assert session._turn_detector is not None
        assert session._turn_detector.model == expected_model
        detector = session._adapter._interruption_detector(Agent(instructions="Help."), None)
        assert isinstance(detector, inference.AdaptiveInterruptionDetector) is adaptive
        assert ("failed to create AdaptiveInterruptionDetector" in caplog.messages) is warns


async def test_explicit_turn_detector_settings_on_a_self_hosted_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in _SELF_HOSTED.items():
        monkeypatch.setenv(name, value)
    for name in _INFERENCE:
        monkeypatch.delenv(name, raising=False)
    assert inference.TurnDetector(version="v1").model == "turn-detector-v1"
    assert inference.TurnDetector(api_key="key", api_secret="secret").model == "turn-detector-v1"
