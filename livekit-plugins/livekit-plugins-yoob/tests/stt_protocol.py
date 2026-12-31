"""Yoob live transcription: binary PCM in; partial, final and done events out.

The server opens with ``ready``. ``{"type": "end"}`` closes the current utterance (its final follows);
``{"type": "stop"}`` ends the input, and the server sends the last finals and then ``done``.
A close without ``done`` loses the last results.
"""

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Transcriptions(Protocol):
    async def open(self, request):
        assert request.headers.get("Authorization") == "Bearer test-key"
        self.configured = True
        self.connection.send({"type": "ready", "id": "test-session", "sample_rate": 16000})

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event.get("type")
        if kind == "end":
            await peer.finalize()
        elif kind == "stop":
            peer.end_input()
            await peer.finalize()
            peer.send({"type": "done"}, final=True)
        else:
            raise AssertionError(f"unexpected message: {event}")

    async def send_transcript(self, result):
        event = {
            "type": "final" if result.final else "partial",
            "utt": result.index,
            "text": result.text,
            "start": result.start,
            "end": result.end,
        }
        if result.final:
            event["reason"] = "manual"
        self.connection.send(event, final=result.final)


def create_stt(server, monkeypatch):
    from livekit.plugins.yoob import STT

    return STT(api_key="test-key", base_url=server.url)


PROVIDERS = (
    Provider(
        "yoob",
        Transcriptions,
        create_stt,
        ("https://app.yoob.com/public/docs/speech-to-text#realtime",),
        request_errors=(
            RequestError(
                "auth",
                body={
                    "type": "error",
                    "code": "invalid_api_key",
                    "message": "Missing or incorrect API key",
                },
                close_code=1008,
            ),
        ),
        completion_on_close=False,
        live_constructor="livekit.plugins.yoob:STT",
        required_env=("YOOB_API_KEY",),
    ),
)
