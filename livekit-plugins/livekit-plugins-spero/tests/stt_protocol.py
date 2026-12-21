"""Spero Audio Odesa-1 streaming STT: ready handshake, binary PCM16, flush, stop -> session_summary."""

import aiohttp

from tests.stt_harness.fixtures import TransportFixture, plugin
from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class SperoLive(Protocol):
    async def open(self, request):
        assert request.headers["Authorization"] == "Bearer test-key"
        assert "api_key" not in request.query
        assert "token" not in request.query
        self.configured = True
        self.connection.server.automatic_finals = True
        self.connection.send(
            {
                "type": "ready",
                "model": request.query.get("model", "odesa-1-pro"),
                "language": request.query.get("language", "en"),
                "transcription_mode": request.query.get("transcription_mode", "verbatim"),
                "smart_format": True,
            }
        )

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            assert message.data, "Spero audio frames are non-empty PCM16"
            await peer.accept_audio(message.data)
            return

        event = json_message(message)
        kind = event["type"]
        if kind == "flush":
            await peer.finalize()
        elif kind == "stop":
            peer.end_input()
            await peer.finalize()
            peer.send({"type": "session_summary", "total_audio_s": 0.1, "turns": 1}, final=True)
            peer.close()
        else:
            raise AssertionError(f"unknown Spero STT client event: {kind}")

    async def send_transcript(self, result):
        peer = self.connection
        if not result.final:
            peer.send(
                {
                    "type": "partial",
                    "text": result.text,
                    "stable": result.text,
                    "audio_s": result.end,
                }
            )
            return
        peer.send(
            {
                "type": "final",
                "turn_id": result.index,
                "text": result.text,
                "audio_s": result.end,
                "total_audio_s": result.end,
            },
            final=True,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.spero import STT

    return STT(api_key="test-key", base_url=server.url)


PROVIDERS = (
    Provider(
        "spero",
        SperoLive,
        create_stt,
        ("https://spero.audio/docs/streaming",),
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_model",
                body={"type": "error", "code": "invalid_model", "message": "unknown model"},
            ),
            RequestError("bad_request", close_code=4400, close_reason="invalid param"),
        ),
        transport_fixture=TransportFixture(
            "spero",
            plugin("spero.stt"),
            initial_messages=(
                {
                    "type": "ready",
                    "model": "odesa-1-pro",
                    "language": "en",
                    "transcription_mode": "verbatim",
                    "smart_format": True,
                },
            ),
            completion_messages=({"type": "session_summary", "total_audio_s": 0.1, "turns": 1},),
            stop_message={"type": "stop"},
        ),
        live_constructor="livekit.plugins.spero.stt:STT",
        required_env=("SPERO_API_KEY",),
        live_options={},
        live_options_from_env={},
    ),
)
