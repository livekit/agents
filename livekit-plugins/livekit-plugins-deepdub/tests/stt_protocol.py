"""Deepdub: start message, binary audio, finalize, empty TEXT end, finished, close.

https://docs.deepdub.ai/api-reference/stt/realtime
The server finishes with `"finished": true` and closes with code 1000.
"""

import aiohttp

from tests.stt_harness.fixtures import TransportFixture, plugin
from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Deepdub(Protocol):
    async def receive(self, message):
        peer = self.connection
        if not self.configured:
            config = json_message(message)
            assert config["model"] == "chorus"
            assert config["audio_format"] == "pcm_s16le"
            assert config["sample_rate"] == 16000
            assert config["num_channels"] == 1
            self.configured = True
        elif message.type == aiohttp.WSMsgType.BINARY:
            await peer.accept_audio(message.data)
        elif message.data == "":
            peer.end_input()
            await peer.finalize()
            peer.send({"tokens": [], "finished": True}, final=True)
            peer.close()
        else:
            event = json_message(message)
            if event["type"] == "finalize":
                await peer.finalize()
                peer.send({"tokens": [{"text": "<fin>", "is_final": True}]}, final=True)
            else:
                assert event["type"] == "keepalive"

    async def send_transcript(self, result):
        tokens = [
            {
                "text": result.text,
                "is_final": result.final,
                "language": "en",
                "start_ms": result.start * 1000,
                "end_ms": result.end * 1000,
                "confidence": 1,
            }
        ]
        if result.final:
            tokens.append({"text": "<end>", "is_final": True})
        self.connection.send(
            {"tokens": tokens, "total_audio_proc_ms": result.end * 1000}, final=result.final
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.deepdub import STT

    return STT(api_key="test-key", base_url=server.ws_url)


PROVIDERS = (
    Provider(
        "deepdub",
        Deepdub,
        create_stt,
        (__doc__.splitlines()[2],),
        # Errors are a JSON message, then the close; 503 no_capacity closes with 1013.
        request_errors=(
            RequestError(
                "auth",
                body={
                    "error_code": 401,
                    "error_type": "unauthorized",
                    "error_message": "Invalid API key",
                },
                close_code=1000,
            ),
            RequestError(
                "invalid_input",
                body={
                    "error_code": 400,
                    "error_type": "invalid_request",
                    "error_message": "Invalid audio format",
                },
                close_code=1000,
                after_audio=True,
            ),
            RequestError(
                "no_capacity",
                body={
                    "error_code": 503,
                    "error_type": "no_capacity",
                    "error_message": "Try again later",
                },
                close_code=1013,
                retryable=True,
            ),
        ),
        transport_fixture=TransportFixture(
            "deepdub",
            plugin("deepdub.stt"),
            completion_messages=(
                {
                    "tokens": [
                        {
                            "text": "words",
                            "start_ms": 0,
                            "end_ms": 100,
                            "confidence": 1.0,
                            "is_final": True,
                            "language": "en",
                        },
                        {"text": "<end>", "is_final": True},
                    ],
                    "total_audio_proc_ms": 200,
                },
                {"tokens": [], "finished": True},
            ),
            stop_message="",
        ),
        live_constructor="livekit.plugins.deepdub.stt:STT",
        required_env=("DEEPDUB_API_KEY",),
        live_options={},
        live_options_from_env={},
        completion_on_close=False,
    ),
)
