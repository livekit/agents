"""EchoNova ``WS /v1/speech-to-text/stream``: session.started, binary PCM, segment finals.

https://echonova.ai/docs/reference/stt-stream
`end_segment` transcribes the open segment and keeps the session open. `stop`
transcribes the remaining audio, then the server sends `session.ended` and closes.
There are no interim results: one final transcript per segment.
"""

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message

MAX_FRAME_BYTES = 64 * 1024


class SpeechToTextStream(Protocol):
    async def open(self, request):
        assert request.path == "/v1/speech-to-text/stream"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.query["sample_rate"] == "16000"
        assert request.query["encoding"] == "pcm_s16le"
        assert request.query["language"] in ("auto", "ar", "en")
        # The server also ends a segment on its own after 15 s of audio; the harness's
        # segment boundaries stand in for that cut.
        self.connection.server.automatic_finals = True
        # Audio is accepted once the session has started.
        self.configured = True
        self.stopping = False
        self.connection.send(
            {
                "type": "session.started",
                "sessionId": "test-session",
                "language": request.query["language"],
                "sampleRate": 16000,
                "maxSessionSeconds": 1500,
                "jobId": "test-job",
            }
        )

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            assert 0 < len(message.data) <= MAX_FRAME_BYTES, "frames are 1 B to 64 KiB"
            assert len(message.data) % 2 == 0, "16-bit PCM frames have an even byte count"
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event["type"]
        if kind == "end_segment":
            await peer.finalize()
        elif kind == "stop":
            # The remaining transcripts, then session.ended, then a normal close.
            self.stopping = True
            peer.end_input()
            await peer.finalize()
            peer.send(
                {
                    "type": "session.ended",
                    "reason": "stopped",
                    "totalSeconds": len(peer.audio) / 32000,
                    "creditsConsumed": 0,
                },
                final=True,
            )
            peer.close()
        elif kind == "ping":
            peer.send({"type": "pong"})
        elif kind == "terminology":
            peer.send({"type": "terminology.set"})
        else:
            raise AssertionError(f"unknown EchoNova STT message: {kind}")

    async def send_transcript(self, result):
        if not result.final:
            return  # the service sends no interim results
        self.connection.send(
            {
                "type": "transcript",
                "segmentId": result.index,
                "text": result.text,
                "language": "en",
                "durationSeconds": result.end - result.start,
                "creditsConsumed": 0,
                "isFinal": True,
            },
            # Segment transcripts are ordinary results; only what answers `stop` (the
            # last transcripts and session.ended) completes the input.
            final=self.stopping,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.echonova import STT

    return STT(api_key="test-key", base_url=server.url)


def _error(code):
    return {"type": "error", "code": code, "message": "rejected"}


PROVIDERS = (
    Provider(
        "echonova",
        SpeechToTextStream,
        create_stt,
        (__doc__.splitlines()[2],),
        # Only session.ended completes the input; a close before it may lose transcripts.
        completion_on_close=False,
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError("payment_required", http_status=402),
            # The rate limit, or every one of the workspace's concurrent streams in use.
            RequestError("rate_limited", http_status=429, retryable=True),
            RequestError(
                "insufficient_balance", body=_error("insufficient_balance"), close_code=4002
            ),
            RequestError("spending_limit", body=_error("spending_limit"), close_code=4029),
            RequestError(
                "upstream_error", body=_error("upstream_error"), close_code=1011, retryable=True
            ),
        ),
        live_constructor="livekit.plugins.echonova.stt:STT",
        required_env=("ECHONOVA_API_KEY",),
        live_options={"language": "en"},
        progress_requires_final=True,
    ),
)
