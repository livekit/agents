from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, vad
from livekit.agents.inference import vad as inference_vad
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.speech_handle import SpeechHandle

if TYPE_CHECKING:
    from livekit.plugins.silero import vad as silero_vad

pytestmark = pytest.mark.unit

_SAMPLE_RATE = 16000
_WINDOW_SAMPLES = 512


class _Model:
    sample_rate = _SAMPLE_RATE
    window_size_samples = _WINDOW_SAMPLES

    def predict(self, samples: np.ndarray) -> float:
        return float(np.any(samples))

    __call__ = predict

    def reset(self) -> None:
        pass


@pytest.fixture(params=["inference", "silero"])
def vad_impl(request: pytest.FixtureRequest) -> Iterator[inference_vad.VAD | silero_vad.VAD]:
    options = {
        "min_speech_duration": 0.032,
        "min_silence_duration": 0.032,
        "prefix_padding_duration": 0.064,
        "max_buffered_speech": 0.256,
        "activation_threshold": 0.5,
        "deactivation_threshold": 0.4,
    }
    if request.param == "inference":
        with patch.object(inference_vad, "_NativeVAD", _Model):
            yield inference_vad.VAD(**options)
    else:
        silero_vad = pytest.importorskip("livekit.plugins.silero.vad", exc_type=ModuleNotFoundError)
        with (
            patch.object(silero_vad.onnx_model, "new_inference_session"),
            patch.object(silero_vad.onnx_model, "OnnxModel", side_effect=lambda **_: _Model()),
        ):
            yield silero_vad.VAD.load(**options)


async def _push_window(stream: vad.VADStream, value: int) -> list[vad.VADEvent]:
    stream.push_frame(
        rtc.AudioFrame(
            data=np.full(_WINDOW_SAMPLES, value, dtype=np.int16).tobytes(),
            sample_rate=_SAMPLE_RATE,
            num_channels=1,
            samples_per_channel=_WINDOW_SAMPLES,
        )
    )
    events = []
    while True:
        event = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        events.append(event)
        if event.type == vad.VADEventType.INFERENCE_DONE:
            return events


@pytest.mark.parametrize(
    ("limit", "padding"),
    [
        pytest.param(0.096, 0.064, id="overflow"),
        pytest.param(0.096, 0.096, id="padding-longer-than-silence"),
        pytest.param(0.208, 0.064, id="partial-last-window"),
        pytest.param(0.096, 0.016, id="sub-window-padding"),
        pytest.param(0.096, 0.0, id="no-padding"),
        pytest.param(0.256, 0.064, id="no-overflow"),
    ],
)
async def test_next_segment_uses_recent_audio_after_buffer_fills(
    vad_impl: inference_vad.VAD | silero_vad.VAD, limit: float, padding: float
) -> None:
    vad_impl.update_options(
        max_buffered_speech=limit, prefix_padding_duration=padding, min_silence_duration=0.064
    )
    stream = vad_impl.stream()
    try:
        first = [1, 2, 3, 4, 5, 6, 7, 0, 0]
        events = []
        for value in first + [8, 0, 0]:
            events.extend(await _push_window(stream, value))
        stream.end_input()
        events.extend([event async for event in stream])
        starts = [e.frames[0] for e in events if e.type == vad.VADEventType.START_OF_SPEECH]
        ends = [e.frames[0] for e in events if e.type == vad.VADEventType.END_OF_SPEECH]
        assert len(starts) == len(ends) == 2

        # Keep the beginning of the capped utterance, but take the next prefix from
        # the actual end, even if the last window only partly fit.
        prefix = int(padding * _SAMPLE_RATE)
        cap = int(limit * _SAMPLE_RATE) + prefix
        samples = np.repeat(first, _WINDOW_SAMPLES)
        np.testing.assert_array_equal(ends[0].data, samples[:cap])
        second = np.concatenate(
            (samples[len(samples) - prefix :], np.repeat([8, 0, 0], _WINDOW_SAMPLES))
        )
        np.testing.assert_array_equal(starts[1].data, second[: prefix + _WINDOW_SAMPLES])
        np.testing.assert_array_equal(ends[1].data, second)
    finally:
        await stream.aclose()


async def test_padding_survives_shrinking_then_growing_during_speech(
    vad_impl: inference_vad.VAD | silero_vad.VAD,
) -> None:
    vad_impl.update_options(min_silence_duration=0.064)
    stream = vad_impl.stream()
    try:
        for value in range(1, 8):
            await _push_window(stream, value)

        # Shrinking drops the last two windows from the utterance. Growing again
        # must not bring the old cut point back into the next prefix.
        vad_impl.update_options(max_buffered_speech=0.096)
        await _push_window(stream, 0)
        vad_impl.update_options(max_buffered_speech=0.256, prefix_padding_duration=0.096)
        await _push_window(stream, 0)
        await _push_window(stream, 8)
        start = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        assert start.type == vad.VADEventType.START_OF_SPEECH
        np.testing.assert_array_equal(
            start.frames[0].data, np.repeat([7, 0, 0, 8], _WINDOW_SAMPLES)
        )
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    ("grow_after", "initial_padding", "new_limit", "expanded_padding", "expected"),
    [
        pytest.param(7, 0.064, 0.320, 0.192, [8, 9, 10, 11, 12, 0, 13], id="resumed-writes"),
        pytest.param(9, 0.064, 0.320, 0.288, [8, 9, 10, 11, 12, 0, 13], id="stop-at-gap"),
        pytest.param(7, 0.0, 0.320, 0.224, [8, 9, 10, 11, 12, 0, 13], id="initially-no-padding"),
        pytest.param(7, 0.064, 0.144, 0.192, [11, 12, 0, 13], id="overflow-again"),
    ],
)
async def test_growing_padding_after_recording_resumes(
    vad_impl: inference_vad.VAD | silero_vad.VAD,
    grow_after: int,
    initial_padding: float,
    new_limit: float,
    expanded_padding: float,
    expected: list[int],
) -> None:
    vad_impl.update_options(max_buffered_speech=0.096, prefix_padding_duration=initial_padding)
    stream = vad_impl.stream()
    try:
        for value in range(1, grow_after + 1):
            await _push_window(stream, value)
        vad_impl.update_options(max_buffered_speech=new_limit)
        for value in range(grow_after + 1, 13):
            await _push_window(stream, value)
        vad_impl.update_options(prefix_padding_duration=expanded_padding)
        await _push_window(stream, 0)
        await _push_window(stream, 13)
        start = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        assert start.type == vad.VADEventType.START_OF_SPEECH
        np.testing.assert_array_equal(start.frames[0].data, np.repeat(expected, _WINDOW_SAMPLES))
    finally:
        await stream.aclose()


async def test_flush_drops_overflow_padding(vad_impl: inference_vad.VAD | silero_vad.VAD) -> None:
    vad_impl.update_options(max_buffered_speech=0.096)
    stream = vad_impl.stream()
    try:
        for value in range(1, 8):
            await _push_window(stream, value)
        stream.flush()
        await _push_window(stream, 8)
        start = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        assert start.type == vad.VADEventType.START_OF_SPEECH
        np.testing.assert_array_equal(start.frames[0].data, np.full(_WINDOW_SAMPLES, 8))
    finally:
        await stream.aclose()


@pytest.mark.parametrize("option", ["max_buffered_speech", "prefix_padding_duration"])
@pytest.mark.parametrize("resize", ["shrink", "grow", "shrink_then_grow"])
async def test_resize_buffer_during_speech(
    vad_impl: inference_vad.VAD | silero_vad.VAD, option: str, resize: str
) -> None:
    stream = vad_impl.stream()
    try:
        # Fill beyond the capacity that will remain after either update.
        for value in range(1, 10):
            await _push_window(stream, value)

        samples = np.repeat(np.arange(1, 10, dtype=np.int16), _WINDOW_SAMPLES)
        if resize != "grow":
            vad_impl.update_options(**{option: 0.016})
            retained = int((0.080 if option == "max_buffered_speech" else 0.272) * _SAMPLE_RATE)
            samples = samples[:retained]
        if resize != "shrink":
            vad_impl.update_options(**{option: 0.512})
            samples = np.concatenate([samples, np.zeros(_WINDOW_SAMPLES, dtype=np.int16)])

        await _push_window(stream, 0)
        event = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        assert event.type == vad.VADEventType.END_OF_SPEECH
        assert event.frames[0].samples_per_channel == len(samples)
        np.testing.assert_array_equal(event.frames[0].data, samples)

        # Both the next speech segment and an explicit reset must remain usable.
        for reset in (False, True):
            if reset:
                stream.flush()
            await _push_window(stream, 10)
            events = await _push_window(stream, 0)
            assert any(event.type == vad.VADEventType.START_OF_SPEECH for event in events)
            event = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
            assert event.type == vad.VADEventType.END_OF_SPEECH
            assert event.frames[0].samples_per_channel == len(event.frames[0].data)
            assert 10 in event.frames[0].data
    finally:
        await stream.aclose()


@pytest.mark.parametrize("resize", ["shrink", "grow"])
async def test_resize_buffer_while_referenced(
    vad_impl: inference_vad.VAD | silero_vad.VAD, resize: str
) -> None:
    # ndarray.resize() refuses to resize a buffer that anything else references, and on
    # Python 3.14 it also refuses one only held by the stream, so resizing must copy.
    stream = vad_impl.stream()
    try:
        for value in range(1, 4):
            await _push_window(stream, value)

        held = stream._speech_buffer
        samples = np.repeat(np.arange(1, 4, dtype=np.int16), _WINDOW_SAMPLES)
        if resize == "shrink":
            vad_impl.update_options(max_buffered_speech=0.016)
            samples = samples[: int(0.080 * _SAMPLE_RATE)]
        else:
            vad_impl.update_options(max_buffered_speech=0.512)
            samples = np.concatenate([samples, np.zeros(_WINDOW_SAMPLES, dtype=np.int16)])
        assert stream._speech_buffer is not held

        await _push_window(stream, 0)
        event = await asyncio.wait_for(stream.__anext__(), timeout=2.0)
        assert event.type == vad.VADEventType.END_OF_SPEECH
        np.testing.assert_array_equal(event.frames[0].data, samples)
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    ("windows", "speech_duration", "interrupt_at"),
    [
        pytest.param([1] * 4, 0.128, None, id="short-speech"),
        pytest.param([1] * 15, 0.480, None, id="first-silent-window"),
        pytest.param([1] * 16, 0.512, 16, id="continuous-speech"),
        pytest.param([1] * 8 + [0] * 4 + [1] * 4, 0.512, 16, id="internal-pause"),
    ],
)
async def test_vad_interruption_excludes_trailing_silence(
    vad_impl: inference_vad.VAD | silero_vad.VAD,
    windows: list[int],
    speech_duration: float,
    interrupt_at: int | None,
) -> None:
    vad_impl.update_options(
        min_speech_duration=0.05, min_silence_duration=0.55, max_buffered_speech=2.0
    )
    session = AgentSession(
        vad=vad_impl,
        turn_handling={
            "turn_detection": "vad",
            "interruption": {
                "mode": "vad",
                "min_duration": 0.5,
                "resume_false_interruption": False,
            },
        },
        aec_warmup_duration=None,
    )
    activity = AgentActivity(Agent(instructions="test"), session)
    handle = SpeechHandle.create(allow_interruptions=True)
    activity._current_speech = handle

    stream = vad_impl.stream()
    try:
        for value in windows + [0] * 18:
            stream.push_frame(
                rtc.AudioFrame(
                    data=np.full(_WINDOW_SAMPLES, value, dtype=np.int16).tobytes(),
                    sample_rate=_SAMPLE_RATE,
                    num_channels=1,
                    samples_per_channel=_WINDOW_SAMPLES,
                )
            )
        stream.end_input()

        transitions = []
        first_interruption = None
        async for event in stream:
            if event.type == vad.VADEventType.INFERENCE_DONE:
                activity.on_vad_inference_done(event)
                if handle.interrupted and first_interruption is None:
                    first_interruption = event.samples_index // _WINDOW_SAMPLES
            else:
                transitions.append(event)

        assert [event.type for event in transitions] == [
            vad.VADEventType.START_OF_SPEECH,
            vad.VADEventType.END_OF_SPEECH,
        ]
        assert transitions[0].speech_duration == pytest.approx(0.064)
        assert transitions[1].speech_duration == pytest.approx(speech_duration)
        assert first_interruption == interrupt_at
    finally:
        await stream.aclose()
        await session.aclose()
