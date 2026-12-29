"""Phonic realtime: per-tool option combinations the API rejects must raise on every entry point.

``RealtimeModel.update_options`` fans out to live sessions, so validating only inside
``RealtimeSession.update_options`` let an invalid config through when no session was live, and
left the model partially updated when several were (regression for #8637).
"""

from __future__ import annotations

import pytest

from livekit.plugins.phonic.realtime import RealtimeModel

pytestmark = pytest.mark.plugin("phonic")

INVALID_CONFIGS = [
    [{"name": "t", "wait_for_response": True}],
    [{"name": "t", "execution_mode": "async", "uninterruptible": True}],
    [
        {
            "name": "t",
            "execution_mode": "async",
            "wait_for_response": True,
            "allow_tool_chaining": True,
        }
    ],
]


@pytest.mark.parametrize("configs", INVALID_CONFIGS)
def test_init_rejects_invalid_tool_configs(configs: list) -> None:
    with pytest.raises(ValueError):
        RealtimeModel(api_key="test", phonic_agent="agent", configs_for_tools=configs)


@pytest.mark.parametrize("configs", INVALID_CONFIGS)
def test_model_update_options_rejects_without_session(configs: list) -> None:
    model = RealtimeModel(api_key="test", phonic_agent="agent")
    with pytest.raises(ValueError):
        model.update_options(configs_for_tools=configs)


class _RecordingSession:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def update_options(self, **kwargs: object) -> None:
        self.calls.append(kwargs)


def test_model_update_options_rejects_before_touching_sessions() -> None:
    model = RealtimeModel(api_key="test", phonic_agent="agent")
    sessions = [_RecordingSession(), _RecordingSession()]
    for sess in sessions:
        model._sessions.add(sess)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        model.update_options(voice="other", configs_for_tools=INVALID_CONFIGS[0])
    assert all(not sess.calls for sess in sessions)


def test_model_update_options_accepts_valid_tool_configs() -> None:
    model = RealtimeModel(api_key="test", phonic_agent="agent")
    sess = _RecordingSession()
    model._sessions.add(sess)  # type: ignore[arg-type]
    configs = [{"name": "t", "execution_mode": "async", "wait_for_response": True}]
    model.update_options(configs_for_tools=configs)
    assert sess.calls[0]["configs_for_tools"] == configs
