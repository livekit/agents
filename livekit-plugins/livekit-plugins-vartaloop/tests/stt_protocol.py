"""Vartaloop ``WS /v1/stt/stream``: a start message with the audio format, binary PCM, "finalize"
for a final while the stream stays open, and "end" for the last final and a close with 1000."""

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message

SOURCE = "https://docs.vartaloop.ai/speech-to-text/phone-streams/"


class Vartaloop(Protocol):
    async def open(self, request):
        assert request.path == "/v1/stt/stream"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.query["language"] == "hi"
        assert request.query["endpointing"] == "160"
        self.connection.send({"type": "ready", "sample_rate": 16000, "endpointing": 160})

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event["type"]
        if kind == "start":
            assert not peer.audio, "the settings come before the first audio"
            assert event["format"] == "audio/l16;rate=16000"
            self.configured = True
        elif kind == "finalize":
            await self.answer()
        else:
            assert kind == "end"
            peer.end_input()
            await self.answer()
            peer.close()

    async def answer(self):
        # a finalize is always answered, with an empty final when nothing is left to say
        self.from_finalize = True
        peer = self.connection
        if peer.final_offset < len(peer.audio):
            await peer.finalize()
        else:
            peer.server.final_requested.set()
            await self.send_transcript(peer.result(final=True))
        self.from_finalize = False

    async def send_transcript(self, result):
        start_ms, end_ms = result.start * 1000, result.end * 1000
        words = [
            {"word": result.text, "start_ms": start_ms, "end_ms": end_ms, "confidence": 0.9}
        ] * bool(result.text)
        message = {
            "type": "final" if result.final else "partial",
            "text": result.text,
            "spoken": result.text,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "confidence": 0.9,
            "words": words,
        }
        if result.final:
            asked = getattr(self, "from_finalize", False)
            message |= {"from_finalize": asked, "speech_final": not asked}
        self.connection.send(message, final=result.final)


def create_stt(server, monkeypatch):
    from livekit.plugins.vartaloop import STT

    return STT(api_key="test-key", base_url=server.url, http_session=server.client_session())


PROVIDERS = (
    Provider(
        "vartaloop",
        Vartaloop,
        create_stt,
        (SOURCE,),
        # a close without the last final would have lost it
        completion_on_close=False,
        request_errors=(
            RequestError("auth", body={"error": "missing or wrong x-api-key"}, http_status=401),
            RequestError(
                "busy",
                body={"error": "all stream slots are in use"},
                http_status=503,
                retryable=True,
            ),
            RequestError(
                "setting",
                body={"type": "error", "status": 400, "error": "sample rate 7000 is not supported"},
                close_code=1008,
                after_audio=True,
            ),
        ),
        live_constructor="livekit.plugins.vartaloop:STT",
        required_env=("VARTALOOP_STT_API_KEY",),
    ),
)
