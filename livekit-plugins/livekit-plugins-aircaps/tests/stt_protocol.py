"""AirCaps Live 1: endpoint lookup over HTTP, then JSON control and binary PCM16 audio.

https://aircaps.ai/docs/guides/live-1
The client looks up a session address, opens it, sends `start` and waits for `ready`.
`finalize` ends the open turn and keeps the session open. `finish` ends the session: the
server sends the remaining finals, then `finished`, and closes. Each `transcript` event
carries the whole session transcript; a final covers all of it.
"""

from aiohttp import WSMsgType, web

from tests.stt_harness.protocol import Protocol, Provider, RequestError
from tests.stt_harness.server import json_message


async def bootstrap(server, request):
    assert request.path == "/v1/realtime/endpoint" and request.method == "GET"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.query["model"] == "aircaps-live-1"
    return web.json_response(
        {"websocket_url": f"{server.ws_url}/v1/realtime", "model": "aircaps-live-1"}
    )


class Live(Protocol):
    def __init__(self, connection):
        super().__init__(connection)
        self.final_text = ""

    async def open(self, request):
        assert request.path == "/v1/realtime"
        assert request.headers["Authorization"] == "Bearer test-key"

    async def receive(self, message):
        peer = self.connection
        if message.type == WSMsgType.BINARY:
            await peer.accept_audio(message.data)
            return
        event = json_message(message)
        kind = event["type"]
        if not self.configured:
            assert kind == "start", "the first message must be start"
            assert event["encoding"] == "pcm_s16le"
            assert event["sample_rate"] == 16000 and event["channels"] == 1
            self.configured = True
            peer.send({"type": "ready"})
        elif kind == "finalize":
            await peer.finalize()
        elif kind == "finish":
            peer.end_input()
            await peer.finalize()
            peer.send({"type": "finished"}, final=True)
            peer.close()
        else:
            assert kind in ("configure", "ping"), f"unknown message: {kind}"

    async def send_transcript(self, result):
        text = f"{self.final_text} {result.text}".strip()
        if result.final:
            self.final_text = text
        self.connection.send(
            {"type": "transcript", "text": text, "is_final": result.final}, final=result.final
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.aircaps import STT

    return STT(api_key="test-key", base_url=server.url, http_session=server.client_session())


PROVIDERS = (
    Provider(
        "aircaps",
        Live,
        create_stt,
        (__doc__.splitlines()[2],),
        bootstrap=bootstrap,
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "unauthorized",
                body={"type": "error", "code": "unauthorized", "message": "invalid key"},
            ),
            RequestError(
                "rate_limited",
                body={"type": "error", "code": "rate_limited", "message": "busy"},
                retryable=True,
            ),
        ),
        live_constructor="livekit.plugins.aircaps:STT",
        required_env=("AIRCAPS_API_KEY",),
    ),
)
