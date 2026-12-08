"""Chariot ASR: binary PCM; manual or server VAD commits; input.done gets the closing transcript."""

from dataclasses import replace

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message

GUIDE = "https://docs.chariot.in/guides/speech-to-text/websocket"
REFERENCE = "https://docs.chariot.in/api-reference/endpoint/asr-websocket"


class ChariotASR(Protocol):
    async def open(self, request):
        assert request.headers["chariotai-api-key"] == "test-key"
        assert "api_key" not in request.query, "the key belongs in the header"
        query = request.query
        assert query["model_type"] == "chariot-1-asr-realtime"
        assert query["audio_format"] == "pcm_16000"
        assert query["commit_strategy"] in ("manual", "vad")
        self.vad_events = query.get("vad_events", str(query["commit_strategy"] == "vad").lower())
        self.text = ""  # the current segment's text so far; each delta carries what is new
        self.speaking = False
        self.configured = True
        self.connection.send(
            {
                "type": "session.started",
                "session_id": "test-session",
                "model_type": query["model_type"],
                "audio_format": query["audio_format"],
                "sample_rate": 16000,
                "commit_strategy": query["commit_strategy"],
                "max_duration_seconds": 10800,
            }
        )

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event["type"]
        if kind == "input.commit":
            # a commit with no audio since the previous one is a no-op with no answer
            await peer.finalize()
        elif kind == "input.done":
            # the remaining uncommitted audio, then a normal close; earlier commits are not
            # repeated
            peer.end_input()
            peer.server.final_requested.set()
            tail = peer.result(final=True).text if peer.final_offset < len(peer.audio) else ""
            peer.send(
                {"type": "transcript.done", "text": tail, "audio_seconds": len(peer.audio) / 32000},
                final=True,
            )
            peer.close()
        else:
            assert kind == "keepalive", f"unexpected message type {kind!r}"

    async def send_transcript(self, result):
        peer = self.connection
        if result.final:
            self.text = ""
            self.speaking = False
            peer.send(
                {
                    "type": "transcript.committed",
                    "segment_id": result.index,
                    "text": result.text,
                    "start": result.start,
                    "end": result.end,
                    "audio_seconds": result.end,
                },
                final=True,
            )
            return
        if self.vad_events == "true" and not self.speaking:
            self.speaking = True
            peer.send(
                {
                    "type": "input_audio_buffer.speech_started",
                    "audio_start_ms": round(result.start * 1000),
                }
            )
        assert result.text.startswith(self.text)
        if delta := result.text[len(self.text) :]:
            self.text = result.text
            peer.send({"type": "transcript.delta", "text": delta})


class ManualCommits(ChariotASR):
    async def finish_turn(self):
        # only the client's input.commit ends a segment, and receive() answers it
        pass


def _refusal(name, code, message, *, retryable=False):
    # a terminal error event carries the close code, and the server then closes with it
    return RequestError(
        name,
        body={"type": "error", "code": code, "message": message},
        close_code=code,
        close_reason=message[:120],
        retryable=retryable,
    )


REQUEST_ERRORS = (
    _refusal("unauthorized", 1008, "unauthorized: missing, invalid, or expired credentials"),
    _refusal("insufficient_credits", 4402, "Insufficient credits"),
    _refusal("concurrency_limit", 4429, "Too many concurrent sessions", retryable=True),
    _refusal(
        "server_error",
        1011,
        "Authentication is temporarily unavailable. Please retry.",
        retryable=True,
    ),
    # mid-session policy closes, refused at the start here: a new connection clears them
    _refusal("idle_timeout", 1008, "Idle timeout", retryable=True),
    _refusal(
        "pending_audio_limit",
        1008,
        "Pending audio limit exceeded. Wait for transcript.committed before sending more audio.",
        retryable=True,
    ),
)


def create_stt(server, monkeypatch, **kwargs):
    from livekit.plugins.chariot import STT

    return STT(api_key="test-key", base_url=server.url, **kwargs)


def create_server_vad_stt(server, monkeypatch):
    return create_stt(server, monkeypatch, server_vad={})


PROVIDERS = (
    Provider(
        "chariot",
        ManualCommits,
        create_stt,
        (GUIDE, REFERENCE),
        request_errors=REQUEST_ERRORS,
        live_constructor="livekit.plugins.chariot:STT",
        required_env=("CHARIOT_API_KEY",),
    ),
)

PROVIDERS += (
    replace(
        PROVIDERS[0],
        name="chariot_server_vad",
        protocol=ChariotASR,
        create_stt=create_server_vad_stt,
        live_options={"server_vad": {}},
    ),
)
