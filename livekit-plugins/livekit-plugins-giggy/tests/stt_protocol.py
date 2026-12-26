"""Giggy: start/ready, binary PCM16 16 kHz audio, interim/final transcripts, stop then OK close."""

from aiohttp import WSMsgType

from tests.stt_harness.fixtures import TransportFixture, plugin
from tests.stt_harness.protocol import Protocol, Provider
from tests.stt_harness.server import json_message


class Giggy(Protocol):
    async def open(self, request):
        assert request.path == "/v1/audio/transcriptions"
        assert request.headers.get("Authorization") == "Bearer test-key"

    async def receive(self, message):
        peer = self.connection
        if not self.configured:
            event = json_message(message)
            assert event["type"] == "start"
            assert event["format"] == "raw"
            assert event["encoding"] == "LINEAR16"
            assert event["sampleRateHz"] == 16000
            self.configured = True
            peer.send({"type": "ready"})
            return
        if message.type == WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        if event["type"] == "stop":
            peer.end_input()
            await peer.finalize()
            peer.send({"type": "input_complete"}, final=True)
            peer.close()
        else:
            raise AssertionError(f"unknown Giggy message: {event}")

    async def send_transcript(self, result):
        self.connection.send(
            {
                "type": "transcription",
                "generation_uuid": f"gen-{result.index}",
                "is_final": result.final,
                "language": "en",
                "alternatives": [{"transcript": result.text}],
            },
            final=result.final,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.giggy import STT

    return STT(api_key="test-key", base_url=f"{server.url.rstrip('/')}/v1")


PROVIDERS = (
    Provider(
        "giggy",
        Giggy,
        create_stt,
        ("https://giggy.ai/docs/speech-api#api-stt-streaming",),
        sample_rate=16000,
        transport_fixture=TransportFixture(
            "giggy",
            plugin("giggy.stt"),
            completion_messages=(
                {
                    "type": "transcription",
                    "generation_uuid": "gen-1",
                    "is_final": True,
                    "language": "en",
                    "alternatives": [{"transcript": "words"}],
                },
            ),
            initial_messages=({"type": "ready"},),
            stop_message={"type": "stop"},
        ),
        live_constructor="livekit.plugins.giggy.stt:STT",
        required_env=("GIGGY_API_KEY",),
        live_options={},
        live_options_from_env={},
    ),
)
