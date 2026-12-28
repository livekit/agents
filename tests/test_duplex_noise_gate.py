"""Regression tests for AdaptiveNoiseGate around the floor a burst opens on."""

from __future__ import annotations

import numpy as np
import pytest

from livekit import rtc
from livekit.agents.llm.duplex_adapter import AdaptiveNoiseGate

pytestmark = [pytest.mark.unit]

SAMPLE_RATE = 24000
FRAME_MS = 100


def _frame(level: float, *, duration_ms: int = FRAME_MS) -> rtc.AudioFrame:
    """A frame whose RMS is exactly ``level`` (0..1), from an alternating square wave."""
    num_samples = SAMPLE_RATE * duration_ms // 1000
    amplitude = int(level * 32767)
    samples = np.empty(num_samples, dtype=np.int16)
    samples[0::2] = amplitude
    samples[1::2] = -amplitude
    return rtc.AudioFrame(
        data=samples.tobytes(),
        sample_rate=SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=num_samples,
    )


def test_speech_that_opens_the_gate_stays_open_until_real_silence() -> None:
    """Speech that opens the gate before a whole silence stretch is learned must not close it
    again on its own level: the burst keeps the floor it opened on."""
    gate = AdaptiveNoiseGate(min_silence_duration=0.5)
    for _ in range(4):
        assert not gate.update(_frame(0.001))

    # sustained speech after less than 500 ms of initial silence stays open
    assert all(gate.update(_frame(0.3)) for _ in range(10))

    # and real silence still closes the burst after the full window
    for _ in range(4):
        assert gate.update(_frame(0.001))
    assert not gate.update(_frame(0.001))
