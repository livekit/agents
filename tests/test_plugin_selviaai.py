"""Unit tests for the Selvia AI avatar plugin: the session calls against a local scripted API, the
start and close of an ``AvatarSession`` in a faked room, and which words go with which sound."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit import rtc
from livekit.agents import APIConnectOptions
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT, TimedString
from livekit.agents.voice.io import AgentOutput, AudioOutput, AudioOutputCapabilities, TextOutput
from livekit.plugins import selviaai
from livekit.plugins.selviaai import _speech, api as api_module, avatar as avatar_module

pytestmark = [pytest.mark.unit, pytest.mark.plugin("selviaai")]

START = "/v1/sessions"
STOP = "/v1/sessions/s1/stop"
STARTED = (201, {"session_id": "s1"})
STARTING = (202, {"status": "starting", "retry_after": 0.01})


class FakeAPI:
    """Answers starts from a queue; a cleared gate holds the answers back, as a slow server would."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.answers: deque[tuple[int, dict[str, Any]]] = deque()
        self.gate, self.stop_gate = asyncio.Event(), asyncio.Event()
        self.gate.set()
        self.stop_gate.set()
        self.url = ""

    @property
    def paths(self) -> list[str]:
        return [path for path, _ in self.calls]

    async def handle(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer sk"
        self.calls.append((request.path, await request.json() if request.can_read_body else None))
        if request.path == STOP:
            await self.stop_gate.wait()
            return web.json_response({})
        if request.method == "GET":
            return web.json_response({"status": "ended", "end_reason": "session_limit"})
        await self.gate.wait()
        status, body = self.answers.popleft() if len(self.answers) > 1 else self.answers[0]
        return web.json_response(body, status=status)


@pytest_asyncio.fixture
async def fake_api() -> AsyncIterator[FakeAPI]:
    fake = FakeAPI()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", fake.handle)
    async with TestServer(app) as server:
        fake.url = str(server.make_url("/"))
        yield fake


class FakeRoom(rtc.EventEmitter[str]):
    """Not connected at first, so the base class doesn't wait for the avatar."""

    name = "room"
    connected = False

    def __init__(self) -> None:
        super().__init__()
        self.packets: list[dict[str, Any]] = []
        self.local_participant = self

    def isconnected(self) -> bool:
        return self.connected

    async def publish_data(
        self, payload: str, *, reliable: bool, destination_identities: list[str], topic: str
    ) -> None:
        assert reliable and topic == "selvia.speech"
        assert len(payload.encode()) < 15_000  # LiveKit's limit for one packet
        self.packets.append(json.loads(payload))


class FakeAgentSession(rtc.EventEmitter[str]):
    def __init__(self) -> None:
        super().__init__()
        self.output = AgentOutput(lambda: None, lambda: None, lambda: None)
        self.current_speech: FakeReply | None = None
        self.agent_state = "thinking"


class FakeReply:
    """A reply that is over a moment after it was interrupted."""

    def __init__(self, agent: FakeAgentSession) -> None:
        self.agent = agent
        self.output_at_end: AudioOutput | None = None
        self.text_output_at_end: TextOutput | None = None
        self.interrupted = False
        self.callbacks: list[Any] = []

    def add_done_callback(self, callback: Any) -> None:
        self.callbacks.append(callback)

    def interrupt(self, *, force: bool) -> None:
        assert force  # also a reply that visitors can't interrupt
        self.interrupted = True
        asyncio.get_running_loop().call_later(0.01, self._end)

    def _end(self) -> None:
        self.output_at_end = self.agent.output.audio
        self.text_output_at_end = self.agent.output.transcription
        for callback in self.callbacks:
            callback(self)


class FakeSound(AudioOutput):
    """In place of the avatar's sound output and of the agent's own track."""

    def __init__(self, *_: Any, **__: Any) -> None:
        super().__init__(label="fake", capabilities=AudioOutputCapabilities(pause=False))
        self.started = self.closed = False

    async def start(self) -> None:
        self.started = True

    async def aclose(self) -> None:
        self.closed = True

    async def capture_frame(self, frame: rtc.AudioFrame) -> None: ...

    def flush(self) -> None: ...

    def clear_buffer(self) -> None: ...


class AvatarSound(FakeSound):
    in_reply = False


class AgentTrack(FakeSound): ...


class FakeJob:
    local_participant_identity = "my-agent"

    def add_shutdown_callback(self, _: Any) -> None: ...

    async def create_participant_token(self, **kwargs: Any) -> str:
        assert kwargs["kind"] == "agent"
        assert kwargs["attributes"] == {"lk.publish_on_behalf": "my-agent"}
        return "avatar-token"


@pytest.fixture
def avatar(fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch) -> selviaai.AvatarSession:
    monkeypatch.setattr(avatar_module, "get_job_context", lambda: FakeJob())
    monkeypatch.setattr(avatar_module, "SelviaAIAudioOutput", AvatarSound)
    monkeypatch.setattr(avatar_module, "_ParticipantAudioOutput", AgentTrack)
    monkeypatch.setattr(avatar_module, "_REASON_DELAY", 0)
    monkeypatch.setenv("LIVEKIT_URL", "wss://livekit.test")
    return selviaai.AvatarSession(
        agent_id=7,
        api_key="sk",
        api_url=fake_api.url,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=2.0),
    )


async def _start(avatar: selviaai.AvatarSession, agent: FakeAgentSession) -> FakeRoom:
    room = FakeRoom()
    await avatar.start(agent, room)  # type: ignore[arg-type]
    room.connected = True
    return room


async def _until(condition: Any) -> None:
    for _ in range(600):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("it never happened")


def _no_listeners(agent: FakeAgentSession) -> bool:
    return not any(agent._events.values())


# -- start and close --


def test_api_key_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SELVIAAI_API_KEY", raising=False)
    with pytest.raises(selviaai.SelviaAIException, match="SELVIAAI_API_KEY"):
        selviaai.AvatarSession(agent_id=7)


async def test_api_key_is_never_sent_unencrypted(avatar: selviaai.AvatarSession) -> None:
    avatar._api_url = "http://talk.selviaai.com"
    agent = FakeAgentSession()
    with pytest.raises(selviaai.SelviaAIException, match="https://"):
        await _start(avatar, agent)
    assert _no_listeners(agent)


async def test_start_waits_for_an_avatar_and_close_stops_it_once(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI
) -> None:
    fake_api.answers.extend([STARTING, STARTED])
    agent = FakeAgentSession()
    await _start(avatar, agent)

    request = {
        "agent_id": 7,
        "mode": "render",
        "livekit": {"url": "wss://livekit.test", "token": "avatar-token"},
    }
    assert fake_api.calls == [(START, request)] * 2
    assert avatar.session_id == "s1" and isinstance(agent.output.audio, AvatarSound)

    fake_api.stop_gate.clear()
    agent.emit("close", None)
    closing = asyncio.create_task(avatar.aclose())
    await _until(lambda: STOP in fake_api.paths)
    await asyncio.sleep(0.02)
    assert not closing.done()  # not before the session has really ended
    fake_api.stop_gate.set()
    await closing
    await avatar.aclose()
    assert fake_api.paths == [START, START, STOP]
    assert _no_listeners(agent)
    assert isinstance(agent.output.audio, AvatarSound)  # a closed agent needs no track of its own


async def test_start_gives_up_before_its_time_is_over(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_module, "_STARTING_TIMEOUT", api_module._ANSWER_TIMEOUT)
    fake_api.answers.append(STARTING)
    with pytest.raises(selviaai.SelviaAIException) as e:
        await _start(avatar, FakeAgentSession())
    assert e.value.code == "no_capacity"
    assert fake_api.paths == [START]  # a second answer could have come too late


@pytest.mark.parametrize(
    ("status", "detail", "code", "message"),
    [
        (409, {"code": "concurrency_limit", "message": "Too many."}, "concurrency_limit", "Too"),
        # the value of a field that is not valid stays out of the message
        (
            422,
            [{"loc": ["body", "livekit", "url"], "msg": "Field required", "input": "SECRET"}],
            None,
            r"^livekit\.url: Field required$",
        ),
    ],
)
async def test_refused_start_is_not_repeated_and_leaves_nothing(
    avatar: selviaai.AvatarSession,
    fake_api: FakeAPI,
    status: int,
    detail: Any,
    code: str | None,
    message: str,
) -> None:
    fake_api.answers.append((status, {"detail": detail}))
    agent = FakeAgentSession()
    with pytest.raises(selviaai.SelviaAIException, match=message) as e:
        await _start(avatar, agent)
    assert (e.value.code, e.value.status_code) == (code, status)
    assert fake_api.paths == [START]
    assert agent.output.audio is None and _no_listeners(agent)


async def test_agent_closes_while_the_avatar_is_starting(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI
) -> None:
    fake_api.answers.append((202, {"retry_after": 30}))
    agent = FakeAgentSession()
    start = asyncio.create_task(_start(avatar, agent))
    await _until(lambda: fake_api.calls)
    await asyncio.sleep(0.05)
    agent.emit("close", None)
    with pytest.raises(selviaai.SelviaAIException) as e:
        await asyncio.wait_for(start, 2)  # not after the 30 seconds
    assert e.value.code == "closed"
    assert fake_api.paths == [START]


@pytest.mark.parametrize("cancel", [True, False])
async def test_session_opened_after_giving_up_is_stopped(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI, cancel: bool
) -> None:
    fake_api.answers.append(STARTED)
    fake_api.gate.clear()
    agent = FakeAgentSession()
    start = asyncio.create_task(_start(avatar, agent))
    await _until(lambda: fake_api.calls)
    closing = None
    if cancel:
        start.cancel()
    else:
        closing = asyncio.create_task(avatar.aclose())
    await asyncio.sleep(0.02)
    fake_api.gate.set()
    with pytest.raises(asyncio.CancelledError if cancel else selviaai.SelviaAIException):
        await start
    if closing:
        await closing
    assert fake_api.paths == [START, STOP]
    assert agent.output.audio is None and _no_listeners(agent)


async def test_close_does_not_wait_for_a_start_that_hangs(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(avatar_module, "_CLOSE_TIMEOUT", 0.05)
    fake_api.answers.append(STARTED)
    fake_api.gate.clear()
    start = asyncio.create_task(_start(avatar, FakeAgentSession()))
    await _until(lambda: fake_api.calls)
    await asyncio.wait_for(avatar.aclose(), 1)
    fake_api.gate.set()  # the answer comes after all
    with pytest.raises(selviaai.SelviaAIException):
        await start
    assert fake_api.paths == [START, STOP]


@pytest.mark.parametrize("agent_first", [False, True])
@pytest.mark.parametrize(("closed_by_app", "speaking"), [(False, True), (True, False)])
async def test_agent_goes_on_with_its_own_voice(
    avatar: selviaai.AvatarSession,
    fake_api: FakeAPI,
    caplog: pytest.LogCaptureFixture,
    agent_first: bool,
    closed_by_app: bool,
    speaking: bool,
) -> None:
    fake_api.answers.append(STARTED)
    agent = FakeAgentSession()
    own = AgentTrack()
    if agent_first:
        agent.output.audio = own
    room = await _start(avatar, agent)
    sound = agent.output.audio
    assert isinstance(sound, AvatarSound)
    reply = agent.current_speech = FakeReply(agent)
    sound.in_reply = speaking

    if closed_by_app:
        await avatar.aclose()
    else:
        room.emit("participant_disconnected", SimpleNamespace(identity="a visitor"))
        assert avatar._left_atask is None
        room.emit("participant_disconnected", SimpleNamespace(identity=avatar.avatar_identity))
        assert avatar._left_atask is not None
        await avatar._left_atask
        [record] = [r for r in caplog.records if "left the room" in r.message]
        assert record.levelname == "WARNING" and record.reason == "session_limit"  # type: ignore[attr-defined]
    await asyncio.sleep(0)
    assert isinstance(agent.output.audio, AgentTrack)
    assert (agent.output.audio is own) == agent_first
    assert agent.output.audio.started != agent_first  # its own track is in the room already
    # a reply that was cut off is over before the switch; one without any sound yet goes on
    assert reply.output_at_end is (sound if speaking else None)

    await avatar.aclose()
    assert not any(room._events.values())
    agent.emit("close", None)
    if avatar._agent_voice_atask:
        await avatar._agent_voice_atask
    assert agent.output.audio.closed != agent_first  # LiveKit closes the track it has made
    assert _no_listeners(agent)


@pytest.mark.parametrize("sound_on", [True, False])
async def test_reply_the_avatar_was_still_playing_is_cut_off_at_once(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI, sound_on: bool
) -> None:
    fake_api.answers.append(STARTED)
    agent = FakeAgentSession()
    room = await _start(avatar, agent)
    reply = agent.current_speech = FakeReply(agent)
    agent.agent_state = "speaking"  # all its sound was sent, so the output has nothing pending
    agent.output.set_audio_enabled(sound_on)
    room.emit("participant_disconnected", SimpleNamespace(identity=avatar.avatar_identity))
    # a moment later the agent would count it as heard to the end; a written reply just goes on
    assert reply.interrupted == sound_on
    await avatar.aclose()


@pytest.mark.parametrize("agent_closes", [False, True])
async def test_close_during_the_switch(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI, agent_closes: bool
) -> None:
    fake_api.answers.append(STARTED)
    agent = FakeAgentSession()
    room = await _start(avatar, agent)
    agent.output.audio.in_reply = True  # type: ignore[union-attr]
    agent.current_speech = FakeReply(agent)
    room.emit("participant_disconnected", SimpleNamespace(identity=avatar.avatar_identity))
    await asyncio.sleep(0)
    if agent_closes:
        agent.emit("close", None)
        assert avatar._left_atask is not None
        await avatar._left_atask
    await avatar.aclose()
    assert isinstance(agent.output.audio, AvatarSound if agent_closes else AgentTrack)


async def test_close_gives_the_agent_its_voice_before_the_server_has_answered(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI
) -> None:
    fake_api.answers.append(STARTED)
    fake_api.stop_gate.clear()
    agent = FakeAgentSession()
    await _start(avatar, agent)
    closing = asyncio.create_task(avatar.aclose())
    while STOP not in fake_api.paths:
        await asyncio.sleep(0.01)
    assert not closing.done()
    assert isinstance(agent.output.audio, AgentTrack)  # the next reply is heard in the room
    fake_api.stop_gate.set()
    await closing


async def test_sound_output_set_by_the_app_is_kept(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI
) -> None:
    fake_api.answers.append(STARTED)
    agent = FakeAgentSession()
    await _start(avatar, agent)
    agent.output.audio = other = FakeSound()
    await avatar.aclose()
    assert agent.output.audio is other


# -- the words beside the sound --


class Notes(_speech.SpeechNotes):
    def __init__(self) -> None:
        self.room = FakeRoom()
        super().__init__(self.room, destination_identity="avatar")  # type: ignore[arg-type]

    async def sent(self) -> list[dict[str, Any]]:
        if self._send_atask:
            await self._send_atask
        return self.room.packets

    async def texts(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for note in await self.sent():
            out[note["segment"]] = out.get(note["segment"], "") + note.get("text", "")
        return out


@pytest.fixture
def notes(monkeypatch: pytest.MonkeyPatch) -> Notes:
    monkeypatch.setattr(_speech, "_BATCH_SECONDS", 0)
    return Notes()


def _frame(*words: tuple[str, float]) -> rtc.AudioFrame:
    frame = rtc.AudioFrame(b"\0\0" * 240, 24000, 1, 240)
    if words:
        timed = [TimedString(word, start_time=start) for word, start in words]
        frame.userdata[USERDATA_TIMED_TRANSCRIPT] = timed
    return frame


@pytest.mark.parametrize(
    ("steps", "want"),
    [
        # the text comes first, and the next reply's text while this one still sounds
        (["t:One. ", "end", "s:A", "t:Two.", "end", "s:A", "s:B"], {"A": "One. ", "B": "Two."}),
        # a realtime model: the sound comes first
        (["s:A", "t:After the sound.", "end"], {"A": "After the sound."}),
        # interrupted before any sound: never said, so not put on the next reply
        (["t:Never said.", "end", "dropped", "s:A", "t:Said.", "end"], {"A": "Said."}),
        # a reply that never got a sound
        (["t:Lost.", "end", "t:Kept.", "s:A"], {"A": "Kept."}),
    ],
)
async def test_text_goes_with_its_own_sound(
    notes: Notes, steps: list[str], want: dict[str, str]
) -> None:
    for step in steps:
        kind, _, value = step.partition(":")
        if kind == "t":
            notes.text(value)
        elif kind == "s":
            notes.sound(value, _frame())
        elif kind == "end":
            notes.text_end()
        else:
            notes.dropped()
    assert await notes.texts() == want


async def test_word_times_and_long_texts(notes: Notes) -> None:
    notes.sound("A", _frame(("Hi", 0.0), (" ", 0.1), ("you.", 0.21234)))
    notes.text("ä" * 10_000)
    sent = await notes.sent()
    assert [n["words"] for n in sent if "words" in n] == [[["Hi", 0.0], ["you.", 0.212]]]
    assert "".join(n.get("text", "") for n in sent) == "ä" * 10_000


@pytest.mark.parametrize("size", [1, 3, 7, 500])
@pytest.mark.parametrize(
    ("text", "want"),
    [
        ('<expr type="expression" label="really excited"/> Great!', "[enthusiasm] Great!"),
        ('<expr type="expression" label="Thoughtful"/> Lovely.', "[thoughtful] Lovely."),
        ('Oh. <expr type="sound" label="sigh"/>Well.', "Oh. Well."),
        ('Code <expr type="spell">A7X9</expr>.', "Code A7X9."),
        (
            "5 < 6 and <b>bold</b> stay, also at the end <",
            "5 < 6 and <b>bold</b> stay, also at the end <",
        ),
    ],
)
def test_expressive_markup(text: str, want: str, size: int) -> None:
    markers = _speech.Markers()
    pieces = [markers.push(text[i : i + size]) for i in range(0, len(text), size)]
    assert "".join(pieces) + markers.flush() == want


async def test_transcript_is_passed_on_unchanged(
    avatar: selviaai.AvatarSession, fake_api: FakeAPI
) -> None:
    got: list[str] = []

    class Subtitles(TextOutput):
        async def capture_text(self, text: str) -> None:
            got.append(text)

        def flush(self) -> None:
            got.append("|")

    fake_api.answers.append(STARTED)
    agent = FakeAgentSession()
    await _start(avatar, agent)
    subtitles = Subtitles(label="subtitles", next_in_chain=None)
    agent.output.transcription = subtitles  # AgentSession.start() makes it only now
    agent.emit("agent_state_changed", None)
    agent.emit("speech_created", None)
    assert agent.output.transcription.next_in_chain is subtitles
    await agent.output.transcription.capture_text("Hi")
    agent.output.transcription.flush()
    assert got == ["Hi", "|"]
    tap = agent.output.transcription
    reply = agent.current_speech = FakeReply(agent)
    agent.agent_state = "speaking"
    await avatar.aclose()
    assert reply.text_output_at_end is tap  # changed in the middle, what was said would be lost
    assert agent.output.transcription is subtitles
