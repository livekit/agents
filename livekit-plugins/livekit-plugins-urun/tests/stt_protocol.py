"""uRun realtime transcription: the model on the URL, configure, append, commit, completion.

https://developers.openai.com/api/docs/guides/realtime-transcription
https://docs.urun.sh/docs/voice/use-the-voice-agent-api
The session is bound to ``?intent=transcription&model=...`` at upgrade time, so the
``session.update`` names no model and disables server turn detection. Audio that arrives
before the update is acknowledged configures a plain realtime session instead. The server
transcribes a turn only when the client commits it, and an empty turn is never committed.
"""

import asyncio
import base64

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message

MODEL = "nemotron-3.5-asr:fp16"


class Transcription(Protocol):
    def __init__(self, connection):
        super().__init__(connection)
        self.partial = ""
        self.commit_received = asyncio.Event()

    async def open(self, request):
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.path == "/v1/realtime"
        assert request.query["intent"] == "transcription"
        assert request.query["model"] == MODEL
        # the model reaches the server URL-encoded
        assert "model=nemotron-3.5-asr%3Afp16" in request.raw_path
        self.connection.send({"type": "session.created", "session": {"id": "sess_test"}})

    async def receive(self, message):
        peer = self.connection
        event = json_message(message)
        kind = event["type"]
        if kind == "session.update":
            assert not self.configured, "duplicate session.update"
            session = event["session"]
            audio_input = session["audio"]["input"]
            assert session["type"] == "transcription"
            assert "model" not in session and "model" not in audio_input["transcription"]
            assert audio_input["format"] == {"type": "audio/pcm", "rate": 24000}
            assert audio_input["turn_detection"] is None
            await peer.acknowledge({"type": "session.updated", "session": session})
            # appends that overtook the acknowledgement would fail accept_audio
            self.configured = True
        elif kind == "input_audio_buffer.append":
            await peer.accept_audio(base64.b64decode(event["audio"], validate=True))
        elif kind == "input_audio_buffer.commit":
            assert self.configured
            assert peer.final_offset < len(peer.audio), "an empty turn was committed"
            await peer.finalize()
            self.commit_received.set()
        else:
            raise AssertionError(f"unknown transcription command: {kind}")

    async def send_transcript(self, result):
        peer = self.connection
        item_id = f"item-{result.index}"
        if result.final:
            self.partial = ""
            await peer.acknowledge({"type": "input_audio_buffer.committed", "item_id": item_id})
            peer.send(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "content_index": 0,
                    "transcript": result.text,
                },
                final=True,
            )
        else:
            delta = result.text[len(self.partial) :]
            self.partial = result.text
            peer.send(
                {
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item_id,
                    "content_index": 0,
                    "delta": delta,
                }
            )

    async def finish_turn(self):
        # a turn ends when the client commits it on flush
        await self.commit_received.wait()
        self.commit_received.clear()


def create_stt(server, monkeypatch):
    from livekit.plugins.urun import STT

    monkeypatch.delenv("URUN_API_KEY", raising=False)
    return STT(api_key="test-key", base_url=server.url + "/v1", model=MODEL)


def _error(code, message):
    return {"type": "error", "code": code, "message": message}


REQUEST_ERRORS = (
    RequestError(
        "auth",
        http_status=401,
        body={"error": {"type": "invalid_request_error", "message": "Invalid API key"}},
    ),
    RequestError(
        "model_not_found",
        http_status=404,
        body={
            "error": {
                "type": "invalid_request_error",
                "code": "model_not_found",
                "message": "The model does not exist or you do not have access to it.",
            }
        },
    ),
    RequestError(
        "insufficient_credits",
        body=_error("insufficient_credits", "The organization has no credits left."),
    ),
    RequestError(
        "queue_timeout",
        body=_error("queue_timeout", "No capacity became available in time."),
        retryable=True,
    ),
)


PROVIDERS = (
    Provider(
        "urun",
        Transcription,
        create_stt,
        tuple(__doc__.splitlines()[2:4]),
        request_errors=REQUEST_ERRORS,
        sample_rate=24000,
        completion_on_close=False,
        live_constructor="livekit.plugins.urun.stt:STT",
        required_env=("URUN_API_KEY",),
    ),
)
