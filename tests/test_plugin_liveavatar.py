"""LiveAvatar server events drive the avatar's speaking state and playback notifications."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import numpy as np
import pytest

from livekit import rtc
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.plugins.liveavatar.avatar import SAMPLE_RATE, AvatarSession

pytestmark = pytest.mark.unit


class _FakeAudioBuffer:
    def __init__(self) -> None:
        self.started = 0
        self.finished: list[tuple[float, bool]] = []

    def notify_playback_started(self) -> None:
        self.started += 1

    def notify_playback_finished(self, playback_position: float, interrupted: bool) -> None:
        self.finished.append((playback_position, interrupted))


@pytest.fixture
def avatar(monkeypatch: pytest.MonkeyPatch) -> tuple[AvatarSession, _FakeAudioBuffer]:
    def _fake_api(*_args: Any, **_kwargs: Any) -> object:
        return object()

    monkeypatch.setattr("livekit.plugins.liveavatar.avatar.LiveAvatarAPI", _fake_api)
    session = AvatarSession(api_key="test-key", avatar_id="av-1")
    buf = _FakeAudioBuffer()
    session._audio_buffer = buf  # type: ignore[assignment]
    return session, buf


def test_session_connected_still_unblocks_forwarding(avatar):
    session, _ = avatar
    assert not session._session_connected.is_set()
    session._handle_server_event({"type": "session.state_updated", "state": "connected"})
    assert session._session_connected.is_set()


def test_state_updated_talking_marks_speaking_and_playback_started(avatar):
    session, buf = avatar
    session._handle_server_event(
        {
            "type": "agent.state_updated",
            "previous_state": "listening",
            "new_state": "talking",
        }
    )
    assert session._avatar_speaking is True
    assert buf.started == 1
    assert buf.finished == []


def test_state_updated_listening_finishes_playback(avatar):
    session, buf = avatar
    session._playback_position = 1.25
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._handle_server_event(
        {
            "type": "agent.state_updated",
            "previous_state": "talking",
            "new_state": "listening",
        }
    )
    assert session._avatar_speaking is False
    assert buf.started == 1
    assert buf.finished == [(1.25, False)]


def test_buffer_acks_do_not_drive_speaking_state(avatar):
    session, buf = avatar
    session._handle_server_event({"type": "agent.audio_buffer_appended"})
    session._handle_server_event({"type": "agent.audio_buffer_committed"})
    assert session._avatar_speaking is False
    assert buf.started == 0
    assert buf.finished == []


def test_speak_started_and_talking_are_idempotent(avatar):
    session, buf = avatar
    session._handle_server_event({"type": "agent.speak_started"})
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    assert session._avatar_speaking is True
    assert buf.started == 1


def test_audio_buffer_cleared_marks_interrupted(avatar):
    session, buf = avatar
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._handle_server_event({"type": "agent.audio_buffer_cleared"})
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "talking", "new_state": "idle"}
    )
    assert session._avatar_interrupted is True
    assert session._avatar_speaking is False
    assert buf.finished == []


def test_error_event_is_logged(avatar, caplog: pytest.LogCaptureFixture):
    session, buf = avatar
    with caplog.at_level(logging.ERROR, logger="livekit.plugins.liveavatar"):
        session._handle_server_event(
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": "bad audio"},
            }
        )
    record = next(r for r in caplog.records if r.getMessage() == "received a LiveAvatar error")
    assert getattr(record, "lk.pii.error")["type"] == "invalid_request_error"
    assert "bad audio" not in record.getMessage()
    assert session._avatar_speaking is False
    assert buf.started == 0


async def test_barge_in_sends_interrupt_after_talking(avatar):
    session, _buf = avatar
    session._handle_server_event(
        {"type": "agent.state_updated", "previous_state": "idle", "new_state": "talking"}
    )
    session._audio_playing = True
    session._on_clear_buffer()
    if session._tasks:
        await asyncio.gather(*session._tasks)

    msg = session._msg_ch.recv_nowait()
    assert msg["type"] == "agent.interrupt"


async def test_barge_in_skips_interrupt_when_never_talking(avatar):
    session, _buf = avatar
    session._handle_server_event({"type": "agent.audio_buffer_appended"})
    session._audio_playing = True
    session._on_clear_buffer()
    if session._tasks:
        await asyncio.gather(*session._tasks)

    with pytest.raises(ChanEmpty):
        session._msg_ch.recv_nowait()


def _make_stereo_frame(
    sample_rate: int, duration_s: float, left: int, right: int
) -> rtc.AudioFrame:
    samples = int(sample_rate * duration_s)
    stereo = np.empty((samples, 2), dtype=np.int16)
    stereo[:, 0] = left
    stereo[:, 1] = right
    return rtc.AudioFrame(
        data=stereo.tobytes(),
        sample_rate=sample_rate,
        num_channels=2,
        samples_per_channel=samples,
    )


async def test_resample_audio_downmixes_stereo_at_target_sample_rate(
    avatar: tuple[AvatarSession, _FakeAudioBuffer],
) -> None:
    session, _ = avatar
    frame = _make_stereo_frame(SAMPLE_RATE, 0.1, left=1000, right=3000)

    out = list(session._resample_audio(frame))

    assert len(out) == 1
    assert out[0].sample_rate == SAMPLE_RATE
    assert out[0].num_channels == 1
    assert out[0].duration == pytest.approx(0.1)
    assert session._audio_resampler is None
    samples = np.frombuffer(out[0].data, dtype=np.int16)
    assert np.all(samples == 2000)


async def test_resample_audio_downmixes_stereo_before_resampling(
    avatar: tuple[AvatarSession, _FakeAudioBuffer],
) -> None:
    session, _ = avatar
    frames = [_make_stereo_frame(48000, 0.1, left=1000, right=3000) for _ in range(5)]

    out = [f for frame in frames for f in session._resample_audio(frame)]
    assert session._audio_resampler is not None
    out.extend(session._audio_resampler.flush())

    total_duration = sum(f.duration for f in out)
    assert all(f.sample_rate == SAMPLE_RATE and f.num_channels == 1 for f in out)
    # Without downmixing first, a mono resampler treats interleaved stereo samples
    # as mono and produces ~1.0s (2x duration) instead of ~0.5s.
    assert total_duration == pytest.approx(0.5, abs=0.02)
    merged = np.concatenate([np.frombuffer(f.data, dtype=np.int16) for f in out])
    # Skip filter warm-up/tail edges and verify the steady-state downmixed amplitude (~2000).
    steady = merged[len(merged) // 4 : (3 * len(merged)) // 4]
    assert np.mean(steady) == pytest.approx(2000, abs=50)
