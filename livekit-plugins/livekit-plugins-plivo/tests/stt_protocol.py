"""Plivo Realtime STT: binary PCM, Finalize, then CloseStream and a normal close.

Wire specification: livekit-plugins/livekit-plugins-plivo/README.md and
livekit-plugins/livekit-plugins-plivo/livekit/plugins/plivo/stt.py.
"""

import base64

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Plivo(Protocol):
    async def open(self, request):
        assert request.path == "/v1/Account/test-id/STT/Realtime/"
        assert request.headers["Authorization"] == (
            "Basic " + base64.b64encode(b"test-id:test-token").decode()
        )
        assert dict(request.query) == {
            "model": "mayna-v1",
            "language": "en",
            "encoding": "linear16",
            "sample_rate": "16000",
            "interim_results": "true",
            "vad_events": "true",
            "endpointing": "200",
            "utterance_end_ms": "1000",
            "punct_hold": "0",
        }
        self.configured = True

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            assert message.data, "Plivo does not use empty audio to finish"
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        assert set(event) == {"type"}
        kind = event["type"]
        if kind == "Finalize":
            await peer.finalize()
        elif kind == "CloseStream":
            peer.end_input()
            await peer.finalize()
            peer.close(1000)
        else:
            assert kind == "KeepAlive", f"unknown Plivo command: {kind}"

    async def send_transcript(self, result):
        self.connection.send(
            {
                "type": "Results",
                "metadata": {"request_id": "test-session"},
                "is_final": result.final,
                "speech_final": result.final,
                "start": result.start,
                "duration": result.end - result.start,
                "channel": {
                    "alternatives": [
                        {
                            "transcript": result.text,
                            "confidence": 1,
                            "words": [
                                {
                                    "word": result.text,
                                    "start": result.start,
                                    "end": result.end,
                                    "confidence": 1,
                                }
                            ],
                        }
                    ]
                },
            },
            final=result.final,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.plivo import STT

    return STT(auth_id="test-id", auth_token="test-token", base_url=server.url)


PROVIDERS = (
    Provider(
        "plivo",
        Plivo,
        create_stt,
        (
            "livekit-plugins/livekit-plugins-plivo/README.md",
            "livekit-plugins/livekit-plugins-plivo/livekit/plugins/plivo/stt.py",
        ),
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_request",
                body={
                    "type": "error",
                    "code": "invalid_request",
                    "status_code": 400,
                    "message": "the engine refused this stream's audio or request",
                },
                close_code=1008,
                after_audio=True,
            ),
        ),
    ),
)
