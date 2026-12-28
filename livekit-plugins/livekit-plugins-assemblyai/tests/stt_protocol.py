"""Universal Streaming v3: Begin, audio, Turn, Terminate, Termination, close."""

import json
from dataclasses import replace

import aiohttp

from tests.stt_harness.fixtures import TransportFixture, plugin
from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Universal(Protocol):
    async def open(self, request):
        assert request.headers["Authorization"]
        assert request.query["sample_rate"] == "16000"
        self.configured = True
        self.connection.send({"type": "Begin", "id": "test-session", "expires_at": 9999999999})

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            data = message.data
            expected = peer.server.expected_audio
            if expected is not None:
                # AssemblyAI rejects chunks under 50 ms, so the plugin pads the final tail
                # with silence; only that trailing silence may extend the input
                remaining = max(len(expected) - len(peer.server.received_audio), 0)
                assert not any(data[remaining:]), "audio extends the input with non-silence"
                data = data[:remaining]
                if not data:
                    return
            await peer.accept_audio(data)
            return
        event = json_message(message)
        if event["type"] == "Terminate":
            peer.end_input()
            await peer.finalize()
            peer.send(
                {"type": "Termination", "audio_duration_seconds": 1, "session_duration_seconds": 1},
                final=True,
            )
            peer.close()
        elif event["type"] == "ForceEndpoint":
            await peer.finalize()
        else:
            assert event["type"] in ("UpdateConfiguration", "KeepAlive")

    async def send_transcript(self, result):
        self.connection.send(
            {
                "type": "Turn",
                "turn_order": result.index,
                "transcript": result.text,
                "end_of_turn": result.final,
                "turn_is_formatted": result.final,
                "words": [
                    {
                        "text": result.text,
                        "start": result.start * 1000,
                        "end": result.end * 1000,
                        "confidence": 1,
                        "word_is_final": result.final,
                    }
                ],
                "end_of_turn_confidence": 1 if result.final else 0,
            },
            final=result.final,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.assemblyai import STT

    return STT(api_key="test-key", base_url=server.ws_url, sample_rate=16000)


PROVIDERS = (
    Provider(
        "assemblyai",
        Universal,
        create_stt,
        ("https://www.assemblyai.com/docs/streaming/message-sequence",),
        # Error protocol: https://www.assemblyai.com/docs/streaming/common-session-errors-and-closures
        request_errors=(
            RequestError(
                "auth",
                body={
                    "type": "Error",
                    "error_code": 1008,
                    "error": "Unauthorized Connection: Invalid API key",
                },
                close_code=1008,
            ),
            RequestError(
                "invalid_audio_chunk",
                body={
                    "type": "Error",
                    "error_code": 3007,
                    "error": "Input duration violation: 10 ms. Expected between 50 and 1000 ms",
                },
                close_code=3007,
                after_audio=True,
            ),
            RequestError(
                "invalid_message",
                body={
                    "type": "Error",
                    "error_code": 3006,
                    "error": "Invalid Message Type: Unsupported",
                },
                close_code=3006,
                after_audio=True,
            ),
            RequestError(
                "rate_limited",
                body={
                    "type": "Error",
                    "error_code": 1008,
                    "error": "Unauthorized Connection: Too many concurrent sessions",
                },
                close_code=1008,
                retryable=True,
            ),
            RequestError(
                "idle_timeout",
                body={
                    "type": "Error",
                    "error_code": 3006,
                    "error": "Session terminated due to inactivity: No messages received for 60 seconds",
                },
                close_code=3006,
                retryable=True,
            ),
        ),
        transport_fixture=TransportFixture(
            "assemblyai",
            plugin("assemblyai.stt"),
            initial_messages=({"type": "Begin", "id": "test-session", "expires_at": 1e12},),
            completion_messages=(
                {
                    "type": "Turn",
                    "transcript": "words",
                    "end_of_turn": True,
                    "turn_is_formatted": True,
                    "turn_order": 0,
                    "words": [],
                },
            ),
            stop_message={"type": "Terminate"},
        ),
        live_constructor="livekit.plugins.assemblyai.stt:STT",
        required_env=("ASSEMBLYAI_API_KEY",),
        live_options={},
        live_options_from_env={},
        completion_on_close=False,
    ),
)


# At most 10 codes, each one that Universal-3.6 Pro supports.
LANGUAGE_CODES_36 = ["en", "es", "fr", "de", "it", "pt", "tr", "ja", "ru", "ko"]


class Universal36(Universal):
    async def open(self, request):
        assert request.query["speech_model"] == "universal-3-6-pro"
        assert json.loads(request.query["language_codes"]) == LANGUAGE_CODES_36
        await super().open(request)


def create_universal_36_stt(server, monkeypatch):
    from livekit.plugins.assemblyai import STT

    return STT(
        api_key="test-key",
        base_url=server.ws_url,
        sample_rate=16000,
        model="universal-3-6-pro",
        language_codes=LANGUAGE_CODES_36,
    )


PROVIDERS += (
    replace(
        PROVIDERS[0],
        name="assemblyai_universal36",
        protocol=Universal36,
        create_stt=create_universal_36_stt,
        transport_fixture=None,
        live_options={"model": "universal-3-6-pro", "language_codes": LANGUAGE_CODES_36},
    ),
)
