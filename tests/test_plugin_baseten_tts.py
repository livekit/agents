import base64
import json
from pathlib import Path
from unittest.mock import Mock

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIConnectOptions
from livekit.plugins import baseten

from .stt_reconnect import FakeWebSocket

pytestmark = pytest.mark.unit

_ENDPOINT = "wss://test.invalid/ws"


class _QwenSocket(FakeWebSocket):
    async def send_str(self, data: str) -> None:
        await super().send_str(data)
        if json.loads(data)["type"] == "input.done":
            self.incoming.put_nowait(
                aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, b"\x01\x00" * 2400, "")
            )
            self.respond({"type": "session.done"})


@pytest.mark.parametrize(("scheme", "method"), [("https", "post"), ("wss", "ws_connect")])
async def test_orpheus_uses_bearer_authentication(
    monkeypatch: pytest.MonkeyPatch, scheme: str, method: str
) -> None:
    request = Mock(side_effect=aiohttp.ClientConnectionError("connection closed"))
    conn_options = APIConnectOptions(max_retry=0)
    async with aiohttp.ClientSession() as session:
        monkeypatch.setattr(session, method, request)
        async with baseten.TTS(
            model="orpheus",
            model_endpoint=f"{scheme}://test.invalid/tts",
            api_key="test-key",
            http_session=session,
        ) as provider:
            with pytest.raises(APIConnectionError):
                if scheme == "wss":
                    async with provider.stream(conn_options=conn_options) as stream:
                        stream.push_text("Hello")
                        stream.end_input()
                        await anext(stream)
                else:
                    async with provider.synthesize("Hello", conn_options=conn_options) as chunked:
                        await anext(chunked)

    request.assert_called_once()
    assert request.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("local_reference", [True, False], ids=["local", "hosted"])
async def test_qwen_stream_authorizes_and_sends_reference_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, local_reference: bool
) -> None:
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"reference audio")
    ref_audio = str(reference) if local_reference else "https://test.invalid/reference.wav"

    socket = _QwenSocket()
    ws_connect = Mock(return_value=socket)
    async with aiohttp.ClientSession() as session:
        monkeypatch.setattr(session, "ws_connect", ws_connect)
        async with baseten.TTS(
            model="qwen3-tts",
            model_endpoint=_ENDPOINT,
            api_key="test-key",
            voice="test-voice",
            ref_audio=ref_audio,
            http_session=session,
        ) as provider:
            async with provider.stream(conn_options=APIConnectOptions(max_retry=0)) as stream:
                stream.push_text("Hello")
                stream.end_input()
                frames = [event.frame async for event in stream]

    assert frames
    config = socket.sent[0]
    assert isinstance(config, str)
    sent_reference = json.loads(config)["ref_audio"]
    if local_reference:
        prefix, encoded = sent_reference.split(",", 1)
        assert prefix.startswith("data:audio/")
        assert prefix.endswith(";base64")
        assert base64.b64decode(encoded) == reference.read_bytes()
    else:
        assert sent_reference == ref_audio
    ws_connect.assert_called_once()
    assert ws_connect.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


async def test_list_voices_authenticates_with_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    socket = FakeWebSocket()
    socket.respond({"type": "voice.list", "voices": [], "uploaded_voices": []})
    ws_connect = Mock(return_value=socket)
    monkeypatch.setattr(aiohttp.ClientSession, "ws_connect", ws_connect)

    response = await baseten.list_voices(model_endpoint=_ENDPOINT, api_key="test-key")

    assert response["voices"] == []
    ws_connect.assert_called_once()
    assert ws_connect.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"
