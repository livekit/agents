"""Trelis Streaming ASR: connected, binary PCM16, finalize/flush_done, done, close.

https://trelis.com/api/streaming-asr/
https://trelis.com/api/streaming-multispeaker-transcription/
"""

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError


class Trelis(Protocol):
    async def open(self, request):
        assert request.path == "/v1/audio/transcriptions/stream"
        assert request.headers.get("Authorization") == "Bearer test-key"
        assert request.query.get("encoding") == "pcm_s16le"
        assert request.query.get("sample_rate") == "16000"
        self.configured = True
        self.connection.send(
            {
                "type": "connected",
                "request_id": "req_test_stream",
                "model": request.query.get("model", "streaming-transcription-1"),
                "sample_rate": 16000,
                "encoding": "pcm_s16le",
                "channels": 1,
            }
        )

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        assert message.type == aiohttp.WSMsgType.TEXT
        cmd = message.data.strip().lower()
        if cmd in ("finalize", "flush"):
            await peer.finalize()
            peer.send({"type": "flush_done", "request_id": "req_test_stream"}, final=True)
        elif cmd in ("done", "end"):
            peer.end_input()
            await peer.finalize()
            peer.send(
                {
                    "type": "done",
                    "request_id": "req_test_stream",
                    "audio_seconds": round(len(peer.audio) / (2 * 16000), 3),
                },
                final=True,
            )
            peer.close()
        else:
            raise AssertionError(f"unknown Trelis STT command: {message.data!r}")

    async def send_transcript(self, result):
        if result.final:
            if result.text:
                self.connection.send(
                    {
                        "type": "turn.end",
                        "text": result.text,
                        "language": "en",
                        "reason": "endpoint",
                    },
                    final=True,
                )
        elif result.text:
            self.connection.send(
                {
                    "type": "turn.update",
                    "text": result.text,
                    "language": "en",
                }
            )


def create_stt(server, monkeypatch):
    from livekit.plugins.trelis import STT

    return STT(api_key="test-key", base_url=server.url, sample_rate=16000)


PROVIDERS = (
    Provider(
        "trelis",
        Trelis,
        create_stt,
        (
            "https://trelis.com/api/streaming-asr/",
            "https://trelis.com/api/streaming-multispeaker-transcription/",
        ),
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError("rate_limited", http_status=429, retryable=True),
            RequestError(
                "service_busy",
                body={
                    "type": "error",
                    "code": "service_busy",
                    "detail": "Streaming capacity is temporarily full.",
                },
                close_code=1013,
                retryable=True,
            ),
            RequestError(
                "invalid_audio",
                body={
                    "type": "error",
                    "code": "invalid_audio",
                    "detail": "Invalid PCM audio frame.",
                },
                close_code=1008,
                after_audio=True,
            ),
        ),
        completion_on_close=False,
        live_constructor="livekit.plugins.trelis.stt:STT",
        required_env=("TRELIS_API_KEY",),
        live_options={},
        live_options_from_env={},
    ),
)
