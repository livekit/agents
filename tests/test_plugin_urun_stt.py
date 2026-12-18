"""Construction checks for ``livekit.plugins.urun.STT``.

The streaming lifecycle runs in ``tests/stt_harness`` against the local protocol in
``livekit-plugins/livekit-plugins-urun/tests/stt_protocol.py``.
"""

import pytest

from livekit.plugins.urun import STT
from livekit.plugins.urun.stt import _transcription_url

pytestmark = pytest.mark.unit


def test_api_key_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("URUN_API_KEY", "env-key")
    assert STT()._opts.api_key == "env-key"

    monkeypatch.delenv("URUN_API_KEY")
    with pytest.raises(ValueError, match="URUN_API_KEY"):
        STT()


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "https://inference.urun.sh/v1",
            "wss://inference.urun.sh/v1/realtime?intent=transcription&model=nemotron-3.5-asr%3Afp16",
        ),
        (
            "http://localhost:8080/v1/",
            "ws://localhost:8080/v1/realtime?intent=transcription&model=nemotron-3.5-asr%3Afp16",
        ),
    ],
)
def test_transcription_url_binds_the_encoded_model(base_url, expected):
    assert _transcription_url(base_url, "nemotron-3.5-asr:fp16") == expected


def test_invalid_base_url_fails_at_construction():
    with pytest.raises(ValueError, match="base_url"):
        STT(api_key="test-key", base_url="inference.urun.sh/v1")


def test_capabilities_describe_a_commit_driven_stream():
    capabilities = STT(api_key="test-key").capabilities
    assert capabilities.streaming
    assert capabilities.interim_results
    assert capabilities.manual_flush
    assert not capabilities.offline_recognize
