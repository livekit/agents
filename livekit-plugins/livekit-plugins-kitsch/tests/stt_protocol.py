"""Kitsch Labs PCM transcription with server VAD and correlated manual commit ACKs."""

import base64
import re

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Kitsch(Protocol):
    def __init__(self, connection):
        super().__init__(connection)
        self.commit_id = None

    async def open(self, request):
        assert request.path == "/v1/speech-to-text/stream"
        assert request.headers["Authorization"] == "Bearer test-key"
        self.connection.send({"type": "session.created", "session": {"id": "test-session"}})

    async def receive(self, message):
        peer = self.connection
        event = json_message(message)
        kind = event["type"]
        if kind == "session.update":
            settings = event["session"]["audio"]["input"]
            assert settings["format"] == {"type": "audio/pcm", "rate": 24000}
            assert settings["turn_detection"] == {"type": "server_vad"}
            assert settings["transcription"]["model"] == "kitsch-stt-v1"
            assert settings["transcription"]["include_partial"] is True
            assert settings["include_commit_ack"] is True
            self.configured = True
            peer.send({"type": "session.updated", "session": event["session"]})
        elif kind == "input_audio_buffer.append":
            assert self.configured
            await peer.accept_audio(base64.b64decode(event["audio"], validate=True))
        elif kind == "input_audio_buffer.commit":
            assert self.configured
            identifier = event["event_id"]
            assert re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", identifier)
            if peer.final_offset == len(peer.audio):
                await peer.acknowledge(
                    {
                        "type": "input_audio_buffer.commit_ack",
                        "client_event_id": identifier,
                        "status": "empty",
                        "item_id": None,
                    }
                )
            else:
                self.commit_id = identifier
                await peer.finalize()
        else:
            raise AssertionError(f"unknown transcription command: {kind}")

    async def send_transcript(self, result):
        peer = self.connection
        item = f"item-{result.index}"
        if result.final:
            await peer.acknowledge({"type": "input_audio_buffer.committed", "item_id": item})
            if self.commit_id is not None:
                await peer.acknowledge(
                    {
                        "type": "input_audio_buffer.commit_ack",
                        "client_event_id": self.commit_id,
                        "status": "committed",
                        "item_id": item,
                    }
                )
                self.commit_id = None
            peer.send(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item,
                    "transcript": result.text,
                },
                final=True,
            )
        else:
            peer.send(
                {
                    "type": "conversation.item.input_audio_transcription.partial",
                    "item_id": item,
                    "stable_text": "",
                    "provisional_text": result.text,
                }
            )


def create_stt(server, monkeypatch):
    from livekit.plugins.kitsch import STT

    return STT(api_key="test-key", base_url=server.url, http_session=server.client_session())


PROVIDERS = (
    Provider(
        "kitsch",
        Kitsch,
        create_stt,
        (
            "https://github.com/livekit/agents/blob/main/livekit-plugins/livekit-plugins-kitsch/README.md#streaming-stt-protocol",
        ),
        sample_rate=24000,
        completion_on_close=False,
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_input",
                body={"type": "error", "error": {"code": "invalid_audio"}},
                after_audio=True,
            ),
            RequestError("capacity", http_status=503, retryable=True),
        ),
        live_constructor="livekit.plugins.kitsch:STT",
        required_env=("KITSCH_API_KEY",),
    ),
)
