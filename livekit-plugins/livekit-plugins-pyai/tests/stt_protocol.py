"""Local PyAI Hear WebSocket protocol for streaming recognition."""

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Hear(Protocol):
    async def open(self, request):
        assert request.path == "/v1/audio/transcriptions/stream"
        assert request.query["protocol"] == "pyai-hear-v1"
        assert request.query["model"] == "pyai-hear"
        assert request.query["encoding"] == "pcm16"
        assert request.query["sample_rate"] == "16000"
        assert request.query["interim_results"] == "true"
        assert "test-key" not in request.query_string
        protocols = request.headers["Sec-WebSocket-Protocol"].split(",")
        assert [p.strip() for p in protocols] == ["pyai.v1", "pyai-key.test-key"]
        self.configured = True

    async def receive(self, message):
        if message.type == aiohttp.WSMsgType.BINARY:
            assert message.data and len(message.data) % 2 == 0
            await self.connection.accept_audio(message.data)
            return
        assert json_message(message) == {"type": "commit"}
        await self.connection.finalize()

    async def send_transcript(self, result):
        if not result.final:
            self.connection.send({"type": "partial", "text": result.text})
            return
        turn = {
            "utterance_id": str(result.index),
            "text": result.text,
            "detected_language": "en",
            "endpoint_reason": "client_commit",
        }
        self.connection.send({"type": "speech_final", **turn})
        self.connection.send({"type": "final", **turn}, final=True)


def create_stt(server, monkeypatch):
    from livekit.plugins.pyai import STT

    return STT(api_key="test-key", base_url=server.ws_url)


PROVIDERS = (
    Provider(
        "pyai",
        Hear,
        create_stt,
        ("https://docs.pyai.com/guides/streaming-stt#wire-protocol",),
        live_constructor="livekit.plugins.pyai:STT",
        required_env=("PYAI_API_KEY",),
        completion_on_close=False,
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_audio",
                body={"type": "error", "error": {"code": "invalid_audio"}},
                after_audio=True,
            ),
        ),
    ),
)
