import io
import pathlib
import wave

import numpy as np
import pytest

import livekit
from livekit import rtc

# On Windows, livekit-blingfire's wheel (delvewheel patch) installs
# site-packages/livekit/__init__.py, turning the `livekit` namespace into a regular package.
# Make this checkout's livekit/plugins importable anyway, so the tests run against the source.
_SRC = str(pathlib.Path(__file__).resolve().parents[1] / "livekit")
if _SRC not in list(livekit.__path__):
    livekit.__path__.append(_SRC)


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch):
    monkeypatch.delenv("KLASSIFIER_API_KEY", raising=False)


def make_frame(seconds: float, sample_rate: int = 48000, freq: float = 440.0) -> rtc.AudioFrame:
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    samples = (np.sin(2 * np.pi * freq * t) * 8000).astype(np.int16)
    return rtc.AudioFrame(
        data=samples.tobytes(), sample_rate=sample_rate, num_channels=1, samples_per_channel=n
    )


def make_wav(seconds: float, sample_rate: int = 16000, streaming_header: bool = False) -> bytes:
    frame = make_frame(seconds, sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(frame.data.tobytes())
    data = bytearray(buf.getvalue())
    if streaming_header:
        # streamed WAV: sizes unknown up front
        data[4:8] = b"\xff\xff\xff\xff"
        data[40:44] = b"\xff\xff\xff\xff"
    return bytes(data)
