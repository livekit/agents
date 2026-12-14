import asyncio
import json
import struct
import time
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web

from livekit import api, rtc
from livekit.agents import AgentSession, APIConnectionError, APIConnectOptions, utils
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.agents.voice.transcription import TranscriptSynchronizer
from livekit.plugins.talkingavatar import (
    AvatarSession,
    TalkingAvatarException,
    avatar as talkingavatar_avatar,
)
from livekit.plugins.talkingavatar.avatar import SAMPLE_RATE, _AvatarAudioOutput

from .fake_io import FakeTextOutput

pytestmark = pytest.mark.unit


def _frame(seconds: float) -> rtc.AudioFrame:
    return rtc.AudioFrame.create(SAMPLE_RATE, 1, int(SAMPLE_RATE * seconds))


def _output() -> tuple[_AvatarAudioOutput, utils.aio.Chan, list, list]:
    ch = utils.aio.Chan[bytes | str]()
    out = _AvatarAudioOutput(ch)
    started: list = []
    finished: list = []
    out.on("playback_started", started.append)
    out.on(
        "playback_finished",
        lambda ev: finished.append((round(ev.playback_position, 3), ev.interrupted)),
    )
    return out, ch, started, finished


def _sent(ch: utils.aio.Chan) -> list:
    msgs = []
    while True:
        try:
            msgs.append(ch.recv_nowait())
        except utils.aio.channel.ChanEmpty:
            return msgs


async def test_segment_finishes_once_heard():
    out, ch, started, finished = _output()
    for _ in range(3):
        await out.capture_frame(_frame(0.1))
    out.flush()

    msgs = _sent(ch)
    assert len(msgs) == 3
    play_at, rate = struct.unpack_from("<dI", msgs[0])
    assert (play_at, rate, len(msgs[0])) == (0, SAMPLE_RATE, 12 + 2 * 2400)

    assert finished == []
    out._on_event({"type": "speech_started"})
    assert len(started) == 1
    out._on_event({"type": "speech_ended", "playedMs": 300})
    assert finished == [(0.3, False)]
    await asyncio.wait_for(out.wait_for_playout(), 1)


async def test_queue_running_dry_mid_segment_is_not_the_end():
    out, _, started, finished = _output()
    await out.capture_frame(_frame(0.2))
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 200})  # the TTS fell behind
    assert finished == []

    await out.capture_frame(_frame(0.2))
    out._on_event({"type": "speech_started"})
    out.flush()
    assert finished == []
    out._on_event({"type": "speech_ended", "playedMs": 200})
    assert (len(started), finished) == (1, [(0.4, False)])


async def test_heard_before_flush_finishes_at_flush():
    out, _, _, finished = _output()
    await out.capture_frame(_frame(0.2))
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 200})
    out.flush()
    assert finished == []  # once the wrappers above have finished their own flush()
    await asyncio.sleep(0)
    assert finished == [(0.2, False)]


async def test_next_segment_waits_for_its_own_start():
    out, _, started, finished = _output()
    await out.capture_frame(_frame(0.2))
    out.flush()
    out._on_event({"type": "speech_started"})
    await out.capture_frame(_frame(0.2))  # sent while the avatar's run ends: a run of its own
    out.flush()
    out._on_event({"type": "speech_ended", "playedMs": 200})
    assert (len(started), finished) == (1, [(0.2, False)])

    out._on_event({"type": "speech_started"})
    assert len(started) == 2
    out._on_event({"type": "speech_ended", "playedMs": 200})
    assert finished == [(0.2, False), (0.2, False)]


async def test_back_to_back_segments_share_one_run():
    out, _, started, finished = _output()
    for _ in range(2):
        await out.capture_frame(_frame(0.3))
        out.flush()
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 600})  # one run for both
    assert finished == [(0.3, False), (0.3, False)]
    assert len(started) == 2
    assert abs(started[1].created_at - (time.time() - 0.3)) < 0.05  # it began 0.3 s before the end


async def test_each_run_is_reported_as_progress():
    out, _, _, _ = _output()
    log: list = []
    out.on("playback_progressed", lambda ev: log.append(("progress", ev.offset, ev.duration)))
    out.on("playback_finished", lambda ev: log.append(("finished", ev.playback_position)))

    def rounded() -> list:
        return [(k, *(round(v, 3) for v in vs)) for k, *vs in log]

    await out.capture_frame(_frame(0.2))
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 200})  # the TTS fell behind
    await out.capture_frame(_frame(0.2))
    out.flush()
    await out.capture_frame(_frame(0.3))  # queued back to back with it
    out.flush()
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 500})  # one run for the rest of both
    assert rounded() == [
        ("progress", 0.0, 0.2),
        ("progress", 0.2, 0.2),
        ("finished", 0.4),
        ("progress", 0.0, 0.3),  # only once the segment before it has finished
        ("finished", 0.3),
    ]

    await out.capture_frame(_frame(1.0))
    out.flush()
    out._on_event({"type": "speech_started"})
    out.clear_buffer()
    log.clear()
    out._on_event({"type": "cleared", "playedMs": 300})
    assert rounded() == [("progress", 0.0, 0.3), ("finished", 0.3)]


async def test_interruption_reports_what_was_heard():
    out, ch, _, finished = _output()
    await out.capture_frame(_frame(1.0))
    out.flush()
    out._on_event({"type": "speech_started"})
    _sent(ch)

    out.clear_buffer()
    out.clear_buffer()  # the agent session clears twice on an interruption
    assert _sent(ch) == [json.dumps({"type": "clear"})]
    assert finished == []

    out._on_event({"type": "cleared", "playedMs": 300})
    assert finished == [(0.3, True)]
    await asyncio.wait_for(out.wait_for_playout(), 1)

    out.clear_buffer()  # nothing playing: nothing to send
    assert _sent(ch) == []


async def test_lost_connection_does_not_hang_the_agent():
    out, ch, _, finished = _output()
    await out.capture_frame(_frame(0.5))
    out.flush()
    out._on_closed()
    assert finished == [(0.0, True)]

    _sent(ch)
    await out.capture_frame(_frame(0.5))
    out.flush()
    await asyncio.sleep(0)
    assert finished == [(0.0, True), (0.0, True)]
    assert _sent(ch) == []


async def test_stereo_audio_is_sent_as_mono():
    out, ch, _, finished = _output()
    stereo = rtc.AudioFrame.create(SAMPLE_RATE, 2, 2400)  # 0.1 s
    await out.capture_frame(stereo)
    out.flush()
    assert len(_sent(ch)[0]) == 12 + 2 * 2400  # one sample per sample time, not two
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 100})
    assert finished == [(0.1, False)]


async def test_short_tail_flushed_before_the_run_ends_waits_for_its_own_run():
    out, _, _, finished = _output()
    await out.capture_frame(_frame(1.0))
    out._on_event({"type": "speech_started"})
    await out.capture_frame(_frame(0.04))  # sent while the avatar's run ends
    out.flush()
    out._on_event({"type": "speech_ended", "playedMs": 1000})
    assert finished == []  # 40 ms are still queued at the avatar
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 40})
    assert finished == [(1.04, False)]


async def test_transcript_is_complete_when_heard_before_flush():
    out, _, _, _ = _output()
    sync = TranscriptSynchronizer(next_in_chain_audio=out, next_in_chain_text=FakeTextOutput())
    finished: list = []
    sync.audio_output.on("playback_finished", finished.append)

    await sync.text_output.capture_text("Hello there")
    sync.text_output.flush()
    await sync.audio_output.capture_frame(_frame(0.2))
    out._on_event({"type": "speech_started"})
    out._on_event({"type": "speech_ended", "playedMs": 200})  # before the TTS stream ended
    sync.audio_output.flush()
    await asyncio.sleep(0)
    assert [(ev.interrupted, ev.synchronized_transcript) for ev in finished] == [
        (False, "Hello there")
    ]
    await sync.aclose()


async def test_long_frames_are_sent_in_chunks_of_one_second():
    out, ch, _, _ = _output()
    await out.capture_frame(_frame(2.5))  # the API takes messages up to 1 MiB
    assert [len(m) - 12 for m in _sent(ch)] == [2 * SAMPLE_RATE, 2 * SAMPLE_RATE, SAMPLE_RATE]


class _FakeAvatarServer:
    """The Talking Avatar realtime API: "ready" for a good key, close 4001 for a bad one."""

    def __init__(self) -> None:
        self.start_msg: dict | None = None
        self.audio_bytes = 0
        self.close_code: int | None = None
        self.close_on_audio: int | None = None  # close with this code once audio arrives
        self.junk = False  # send malformed text before "ready", and with each audio message
        self.ready = True  # False: the avatar is still starting
        self.connections = 0

    async def handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.connections += 1
        self.start_msg = json.loads((await ws.receive()).data)
        if self.start_msg["apiKey"] != "tav_good":
            await ws.close(code=4001)
            return ws
        if not self.ready:
            await ws.receive()  # until the client leaves
            return ws
        if self.junk:
            await ws.send_str("<html>502 Bad Gateway</html>")
        await ws.send_json({"type": "ready", "width": 832, "height": 468, "audio": True})
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                self.audio_bytes += len(msg.data) - 12
                if self.close_on_audio:
                    await ws.close(code=self.close_on_audio)
                if self.junk:  # then play it
                    for junk in ("not json", '"ping"', "[]"):
                        await ws.send_str(junk)
                    played_ms = (len(msg.data) - 12) // 2 * 1000 // 24000
                    await ws.send_json({"type": "speech_started"})
                    await ws.send_json({"type": "speech_ended", "playedMs": played_ms})
            elif json.loads(msg.data)["type"] == "clear":
                await ws.send_json({"type": "cleared", "playedMs": 0})
        self.close_code = ws.close_code
        return ws


async def _until(cond: Callable[[], bool]) -> None:
    """Wait for the fake server's side of the socket to catch up."""
    async with asyncio.timeout(1):
        while not cond():
            await asyncio.sleep(0.002)


def _fake_room() -> SimpleNamespace:
    local = SimpleNamespace(identity="agent-1", kind=rtc.ParticipantKind.PARTICIPANT_KIND_AGENT)
    return SimpleNamespace(
        name="room-1",
        local_participant=local,
        remote_participants={},
        isconnected=lambda: True,
        on=lambda *a: None,
        off=lambda *a: None,
    )


_LK = {"livekit_url": "wss://lk.test", "livekit_api_key": "key", "livekit_api_secret": "secret" * 6}


@pytest.fixture
async def fake_server() -> AsyncIterator[tuple[_FakeAvatarServer, str]]:
    server = _FakeAvatarServer()
    app = web.Application()
    app.router.add_get("/", server.handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield server, f"ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/"  # type: ignore[union-attr]
    finally:
        await runner.cleanup()


async def test_session_starts_in_the_room_and_closes(fake_server):
    server, url = fake_server
    bad = AvatarSession(api_key="tav_bad", api_url=url, conn_options=APIConnectOptions(max_retry=0))
    with pytest.raises(TalkingAvatarException, match="invalid or missing API key"):
        await bad.start(AgentSession(), _fake_room(), **_LK)
    await bad.aclose()

    session = AgentSession()
    avatar = AvatarSession(api_key="tav_good", avatar_id="ava7", api_url=url)
    await avatar.start(session, _fake_room(), **_LK)

    start = server.start_msg
    assert start is not None
    assert (start["avatar"], start["livekitUrl"], start["sampleRate"]) == (
        "ava7",
        "wss://lk.test",
        24000,
    )
    assert start["audio"] == {"publish": True, "trackName": "avatar-audio"}
    claims = api.TokenVerifier("key", "secret" * 6).verify(start["token"])
    assert claims.identity == avatar.avatar_identity
    assert claims.kind == "agent"
    assert claims.attributes == {ATTRIBUTE_PUBLISH_ON_BEHALF: "agent-1"}
    assert (
        claims.video.room == "room-1" and claims.video.room_join and not claims.video.can_subscribe
    )

    assert session.output.audio is avatar._audio_output
    await session.output.audio.capture_frame(_frame(0.1))
    session.output.audio.flush()
    await _until(lambda: server.audio_bytes == 2 * 2400)

    await avatar.aclose()
    await _until(lambda: server.close_code is not None)
    assert server.close_code == 1000  # billing stops


async def test_ready_timeout_is_not_retried(fake_server, monkeypatch):
    server, url = fake_server
    server.ready = False
    monkeypatch.setattr(talkingavatar_avatar, "READY_TIMEOUT", 0.02)
    avatar = AvatarSession(
        api_key="tav_good", api_url=url, conn_options=APIConnectOptions(max_retry=2)
    )
    with pytest.raises(APIConnectionError, match="not ready in time"):
        await avatar.start(AgentSession(), _fake_room(), **_LK)
    # the avatar may still be joining: a second one would take its place in the room
    assert server.connections == 1


async def test_provider_close_interrupts_and_ends_the_agent_session(fake_server):
    server, url = fake_server
    server.close_on_audio = 4003  # the 3-hour limit
    session = AgentSession()
    calls: list = []
    session.interrupt = lambda force=False: calls.append(("interrupt", force))  # type: ignore[method-assign]
    session.shutdown = lambda drain=True: calls.append(("shutdown", drain))  # type: ignore[method-assign]
    avatar = AvatarSession(api_key="tav_good", api_url=url)
    await avatar.start(session, _fake_room(), **_LK)
    out = avatar._audio_output
    assert out is not None
    out.on("playback_finished", lambda ev: calls.append(("finished", ev.interrupted)))

    await out.capture_frame(_frame(0.1))
    out.flush()
    await _until(lambda: len(calls) == 3)
    # interrupted before its playout is released, so the reply is not taken as fully heard
    assert calls == [("interrupt", True), ("finished", True), ("shutdown", False)]
    await avatar.aclose()


async def test_malformed_messages_are_ignored(fake_server):
    server, url = fake_server
    server.junk = True
    session = AgentSession()
    calls: list = []
    session.shutdown = lambda drain=True: calls.append(("shutdown", drain))  # type: ignore[method-assign]
    avatar = AvatarSession(
        api_key="tav_good", api_url=url, conn_options=APIConnectOptions(max_retry=0)
    )
    await avatar.start(session, _fake_room(), **_LK)  # despite the junk before "ready"
    out = avatar._audio_output
    assert out is not None
    out.on("playback_finished", lambda ev: calls.append(("finished", ev.interrupted)))

    await out.capture_frame(_frame(0.1))
    out.flush()
    await _until(lambda: bool(calls))
    await asyncio.sleep(0.01)  # a shutdown would follow right after
    assert calls == [("finished", False)]  # still playing, and the agent session is still up
    await avatar.aclose()
