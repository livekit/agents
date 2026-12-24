"""Camb.ai live transcription wire contract.

https://docs.camb.ai/api-reference/websockets/listen
Finalize ends the current utterance and keeps the session open; CloseStream flushes and closes it.
"""

import aiohttp

from tests.stt_harness.fixtures import TransportFixture, plugin
from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Listen(Protocol):
    async def open(self, request):
        assert request.path == "/streaming-transcription/listen"
        assert request.headers["x-api-key"] == "test-key"
        assert request.query["encoding"] == "linear16"
        assert request.query["sample_rate"] == "16000"
        assert request.query["channels"] == "1"
        assert request.query["language"] == "en-us"
        self.configured = True
        self.connection.send({"type": "Ready"})

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            assert message.data, "Camb.ai does not use empty audio to finish"
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event["type"]
        if kind == "Finalize":
            await peer.finalize()
        elif kind == "CloseStream":
            peer.end_input()
            await peer.finalize()
            peer.close()
        else:
            assert kind == "KeepAlive", f"unknown Camb.ai command: {kind}"

    async def send_transcript(self, result):
        self.connection.send(
            {
                "type": "Results",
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
                            ]
                            if result.final
                            else [],
                        }
                    ]
                },
                "metadata": {"request_id": "test-session"},
            },
            final=result.final,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.cambai import STT

    return STT(api_key="test-key", base_url=server.ws_url)


PROVIDERS = (
    Provider(
        "cambai",
        Listen,
        create_stt,
        (__doc__.splitlines()[2],),
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "policy", close_code=1008, close_reason="invalid request", after_audio=True
            ),
        ),
        transport_fixture=TransportFixture(
            "cambai",
            plugin("cambai.stt"),
            initial_messages=({"type": "Ready"},),
            completion_messages=(
                {
                    "type": "Results",
                    "is_final": True,
                    "speech_final": True,
                    "start": 0,
                    "duration": 0.1,
                    "channel": {
                        "alternatives": [
                            {
                                "transcript": "words",
                                "confidence": 1,
                                "words": [
                                    {"word": "words", "start": 0, "end": 0.1, "confidence": 1.0}
                                ],
                            }
                        ]
                    },
                    "metadata": {"request_id": "test"},
                },
            ),
            stop_message={"type": "CloseStream"},
        ),
        live_constructor="livekit.plugins.cambai.stt:STT",
        required_env=("CAMB_API_KEY",),
        live_options={},
        live_options_from_env={},
    ),
)
