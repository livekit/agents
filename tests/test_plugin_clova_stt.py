"""CLOVA request language selection without a live provider."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from livekit import rtc
from livekit.agents.types import NOT_GIVEN
from livekit.plugins import clova

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "initial, updated, override, expected",
    [
        ("en-001", None, None, "en-US"),
        ("ja", "eng-001", None, "en-US"),
        ("ko-KR", None, "en-001", "en-US"),
        ("ja-001", None, None, "ja"),
        ("en", None, "cmn-Hant-TW", "zh-tw"),
        ("zh-CN", None, None, "zh-cn"),
        ("ko-KR", None, None, "ko-KR"),
    ],
)
async def test_clova_upload_language(
    initial: str, updated: str | None, override: str | None, expected: str
) -> None:
    session = MagicMock(spec=aiohttp.ClientSession)
    response = session.post.return_value.__aenter__.return_value
    response.json = AsyncMock(return_value={"text": "hello", "confidence": 1.0})
    recognizer = clova.STT(
        language=initial, secret="test", invoke_url="https://example.invalid", http_session=session
    )
    if updated is not None:
        recognizer.update_options(language=updated)

    frame = rtc.AudioFrame.create(16000, 1, 160)
    with patch("livekit.plugins.clova.stt.aiohttp.FormData"):
        await recognizer.recognize(frame, language=override if override is not None else NOT_GIVEN)

    form = session.post.call_args.kwargs["data"]
    fields = dict(call.args for call in form.add_field.call_args_list)
    assert json.loads(fields["params"]) == {"language": expected, "completion": "sync"}
