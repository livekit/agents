"""Klassifier live transcription: Socket.IO v5 over Engine.IO v4, WebSocket transport only.

The client connects to ``/socket.io/?EIO=4&transport=websocket&apiKey=...``, joins the room
``solo_<socket id>``, waits for ``room.status`` ready, sends ``solo.audio.pcm`` events whose
argument is base64 16 kHz mono PCM16 text (the server cannot parse binary attachments), receives
``solo.transcript`` events and leaves with ``leave.room``. Leaving ends the session; the service
sends no end-of-input completion, so the drain is best effort.

The Engine.IO and Socket.IO framing below is written from the protocol specifications, so the
real python-socketio client is exercised end to end.
"""

from __future__ import annotations

import base64
import binascii
import json
import re

import aiohttp

from tests.stt_harness.protocol import Protocol, Provider, RequestError

# Engine.IO v4 packet types
EIO_OPEN, EIO_CLOSE, EIO_PING, EIO_PONG, EIO_MESSAGE = "0", "1", "2", "3", "4"
# Socket.IO v5 packet types (inside an Engine.IO message)
SIO_CONNECT, SIO_DISCONNECT, SIO_EVENT, SIO_ACK = "0", "1", "2", "3"
SIO_BINARY_EVENT, SIO_BINARY_ACK = "5", "6"

# "<type>[<attachments>-][<namespace>,][<ack id>]<json>": the default namespace is omitted
SIO_PACKET = re.compile(r"^(?P<type>\d)(?:(?P<attachments>\d+)-)?(?:(?P<nsp>/[^,]*),)?(?P<id>\d*)")


class KlassifierSocketIO(Protocol):
    def __init__(self, connection):
        super().__init__(connection)
        self.engine_sid = f"eio-{id(self):x}"
        self.socket_sid: str | None = None
        self.room_id: str | None = None
        self.language = "en"
        self.completed: list[dict] = []

    async def open(self, request):
        query = request.query
        assert request.path == "/socket.io/", f"unexpected Socket.IO path: {request.path}"
        assert query.get("EIO") == "4", "the server speaks Engine.IO v4"
        assert query.get("transport") == "websocket", "only the WebSocket transport is enabled"
        assert query.get("apiKey"), "the API key is sent in the handshake query"
        handshake = {
            "sid": self.engine_sid,
            "upgrades": [],
            "pingInterval": 25000,
            "pingTimeout": 20000,
            "maxPayload": 1048576,
        }
        self.connection.send(EIO_OPEN + json.dumps(handshake))

    def emit(self, event: str, data, *, final: bool = False) -> None:
        packet = EIO_MESSAGE + SIO_EVENT + json.dumps([event, data])
        self.connection.send(packet, final=final)

    async def receive(self, message):
        assert message.type == aiohttp.WSMsgType.TEXT, "the server cannot parse binary frames"
        packet = message.data
        kind, body = packet[:1], packet[1:]
        if kind == EIO_PONG:
            return
        if kind == EIO_CLOSE:
            return
        assert kind == EIO_MESSAGE, f"unexpected Engine.IO packet: {packet!r}"

        header = SIO_PACKET.match(body)
        assert header is not None, f"malformed Socket.IO packet: {body!r}"
        sio_type = header["type"]
        assert sio_type not in (SIO_BINARY_EVENT, SIO_BINARY_ACK), (
            "binary Socket.IO attachments cannot be parsed by the server"
        )
        assert header["nsp"] in (None, "/"), f"unexpected namespace: {header['nsp']}"
        payload = body[header.end() :]

        if sio_type == SIO_CONNECT:
            assert self.socket_sid is None, "duplicate namespace connect"
            self.socket_sid = f"sio-{id(self):x}"
            await self.reply(EIO_MESSAGE + SIO_CONNECT + json.dumps({"sid": self.socket_sid}))
            # the server drives the Engine.IO v4 heartbeat
            await self.reply(EIO_PING)
            return
        if sio_type == SIO_DISCONNECT:
            return
        assert sio_type == SIO_EVENT, f"unexpected Socket.IO packet: {body!r}"
        assert self.socket_sid is not None, "event before the namespace connect"
        event, *args = json.loads(payload)
        ack_id = header["id"]

        if event == "join.room":
            self.join(*args)
        elif event == "solo.audio.pcm":
            assert self.room_id is not None, "audio before join.room"
            assert len(args) == 1 and isinstance(args[0], str), "audio must be one base64 string"
            try:
                audio = base64.b64decode(args[0], validate=True)
            except binascii.Error as error:
                raise AssertionError("audio is not valid base64") from error
            assert audio and len(audio) % 2 == 0, "audio must be whole 16-bit samples"
            await self.connection.accept_audio(audio)
        elif event == "leave.room":
            assert args == [{"roomId": self.room_id}], f"unexpected leave.room: {args}"
            peer = self.connection
            if not peer.input_ended:
                peer.end_input(require_all=not peer.request_rejected)
            if ack_id:
                # netty-socketio acknowledges a handled event (AckMode.AUTO_SUCCESS_ONLY)
                await self.reply(EIO_MESSAGE + SIO_ACK + ack_id + "[]")
        else:
            raise AssertionError(f"unknown Klassifier event: {event}")

    def join(self, data=None, *rest):
        assert not rest, "join.room takes one argument"
        assert self.room_id is None, "duplicate join.room"
        assert isinstance(data, dict), "join.room takes an object"
        assert data.get("roomId") == f"solo_{self.socket_sid}", (
            "the solo room is named after the Socket.IO session id"
        )
        options = data.get("connectionOptions")
        assert isinstance(options, dict), "join.room needs connectionOptions"
        assert isinstance(options.get("language"), str) and options["language"]
        assert options.get("task") == "transcribe"
        assert isinstance(options.get("multilingual"), bool)
        assert isinstance(options.get("use_vad"), bool)
        self.room_id = data["roomId"]
        self.language = options["language"]
        self.configured = True
        self.emit("room.status", {"status": "ready", "message": "Python service ready"})

    async def reply(self, packet: str) -> None:
        """Protocol replies may overtake transcripts held by the harness."""
        if not self.connection.ws.closed:
            await self.connection.ws.send_str(packet)

    async def send_transcript(self, result):
        if not result.text:
            return
        segment = {
            "start": result.start,
            "end": result.end,
            "raw_start": result.start,
            "text": result.text,
            "completed": result.final,
        }
        if result.final:
            self.completed = [*self.completed, segment][-3:]
            segments = self.completed
        else:
            # every message repeats the recent completed segments before the open one
            segments = [*self.completed, segment]
        original = {"language": self.language, "segments": segments}
        self.emit(
            "solo.transcript",
            {"originalText": json.dumps(original), "roomId": self.room_id, "totalTime": "00:01"},
            final=result.final,
        )


def create_stt(server, monkeypatch):
    from livekit.plugins.klassifier import STT

    return STT(api_key="test-key", stream_url=server.url, final_timeout=1.0)


PROVIDERS = (
    Provider(
        "klassifier",
        KlassifierSocketIO,
        create_stt,
        (
            "https://app.klassifier.com/api-keys-stt",
            "https://socket.io/docs/v4/socket-io-protocol/",
            "https://socket.io/docs/v4/engine-io-protocol/",
        ),
        request_errors=(RequestError("auth", http_status=401),),
        # python-engineio owns the Engine.IO heartbeat; there are no WebSocket-level pings
        uses_websocket_monitor=False,
        completion_unknown_reason=(
            "Klassifier sends no completion for the end of input; leave.room ends the session"
        ),
        live_constructor="livekit.plugins.klassifier:STT",
        required_env=("KLASSIFIER_API_KEY",),
    ),
)
