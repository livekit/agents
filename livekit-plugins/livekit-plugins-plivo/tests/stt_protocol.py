"""Plivo Realtime STT: binary PCM, Finalize, then CloseStream and a normal close.

Wire specification: livekit-plugins/livekit-plugins-plivo/README.md and
livekit-plugins/livekit-plugins-plivo/livekit/plugins/plivo/stt.py.
"""

import base64

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


class Plivo(Protocol):
    async def open(self, request):
        assert request.path == "/v1/Account/test-id/STT/Realtime/"
        assert request.headers["Authorization"] == (
            "Basic " + base64.b64encode(b"test-id:test-token").decode()
        )
        query = dict(request.query)
        self.keyterm = query.pop("keyterm", None)  # the words to expect, comma-separated
        assert query == {
            "model": "mayna-v1",
            "language": "en",
            "encoding": "linear16",
            "sample_rate": "16000",
            "interim_results": "true",
            "vad_events": "true",
            "endpointing": "200",
            "utterance_end_ms": "1000",
            "punct_hold": "0",
        }
        self.configured = True

    async def receive(self, message):
        peer = self.connection
        if message.type == aiohttp.WSMsgType.BINARY:
            assert message.data, "Plivo does not use empty audio to finish"
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        assert set(event) == {"type"}
        kind = event["type"]
        if kind == "Finalize":
            if peer.final_offset < len(peer.audio):
                await peer.finalize()
            else:  # nothing left to finalize: the answer is an empty final
                peer.server.final_requested.set()
                self.connection.send(_results("", 0.0, 0.0, final=True, from_finalize=True))
        elif kind == "CloseStream":
            peer.end_input()
            await peer.finalize()
            peer.close(1000)
        else:
            assert kind == "KeepAlive", f"unknown Plivo command: {kind}"

    async def send_transcript(self, result):
        self.connection.send(
            _results(result.text, result.start, result.end, final=result.final),
            final=result.final,
        )


def _results(text, start, end, *, final, from_finalize=False):
    words = [{"word": text, "start": start, "end": end, "confidence": 1}] if text else []
    return {
        "type": "Results",
        "metadata": {"request_id": "test-session"},
        "is_final": final,
        "speech_final": final and not from_finalize,
        "from_finalize": from_finalize,
        "start": start,
        "duration": end - start,
        "channel": {"alternatives": [{"transcript": text, "confidence": 1, "words": words}]},
    }


def create_stt(server, monkeypatch):
    from livekit.plugins.plivo import STT

    return STT(auth_id="test-id", auth_token="test-token", base_url=server.url)


PROVIDERS = (
    Provider(
        "plivo",
        Plivo,
        create_stt,
        (
            "livekit-plugins/livekit-plugins-plivo/README.md",
            "livekit-plugins/livekit-plugins-plivo/livekit/plugins/plivo/stt.py",
        ),
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_request",
                body={
                    "type": "error",
                    "code": "invalid_request",
                    "status_code": 400,
                    "message": "the engine refused this stream's audio or request",
                },
                close_code=1008,
                after_audio=True,
            ),
        ),
    ),
)
