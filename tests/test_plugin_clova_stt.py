from __future__ import annotations

import json

import numpy as np
import pytest

from livekit import rtc
from livekit.plugins import clova

pytestmark = pytest.mark.unit


class _FakeResponse:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def json(self):
        return {"text": "안녕하세요", "confidence": 0.9}


class _FakeSession:
    def __init__(self):
        self.params = None

    def post(self, url, *, data, headers, timeout):
        for options, _, value in data._fields:
            if options["name"] == "params":
                self.params = json.loads(value)
        return _FakeResponse()


def _frame() -> rtc.AudioFrame:
    samples = np.zeros(1600, dtype=np.int16)
    return rtc.AudioFrame(
        data=samples.tobytes(), sample_rate=16000, num_channels=1, samples_per_channel=1600
    )


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("ko", "ko-KR"),
        ("korean", "ko-KR"),
        ("ko-KR", "ko-KR"),
        ("ja-JP", "ja"),
        ("ja", "ja"),
        ("en", "en-US"),
        ("zh-CN", "zh-cn"),
    ],
)
async def test_language_sent_as_clova_code(language, expected):
    session = _FakeSession()
    stt = clova.STT(
        language=language, secret="secret", invoke_url="https://clova.test", http_session=session
    )

    event = await stt.recognize([_frame()])

    assert session.params["language"] == expected
    assert event.alternatives[0].text == "안녕하세요"
