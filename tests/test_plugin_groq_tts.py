from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from livekit.agents import APIConnectOptions, APIError
from livekit.plugins import groq

pytestmark = pytest.mark.unit


async def test_chunked_synthesize_preserves_api_error_on_non_audio_response() -> None:
    body = '{"error":"bad response"}'
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.content_type = "application/json"
    resp.text = AsyncMock(return_value=body)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=resp)
    cm.__aexit__ = AsyncMock(return_value=None)
    session = MagicMock()
    session.post = MagicMock(return_value=cm)

    tts = groq.TTS(api_key="test-key", http_session=session)
    with pytest.raises(APIError) as exc_info:
        async with tts.synthesize("hello", conn_options=APIConnectOptions(max_retry=0)) as stream:
            await stream.collect()

    assert type(exc_info.value) is APIError
    assert exc_info.value.message == "Groq returned non-audio data"
    assert exc_info.value.body == body
    assert exc_info.value.retryable is True
