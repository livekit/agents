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
from livekit.agents.voice.io import TextOutput
from livekit.plugins import selviaai
from livekit.plugins.selviaai import _speech, avatar as avatar_module

pytestmark = [pytest.mark.unit, pytest.mark.plugin("selviaai")]

START = "/v1/sessions"
STOP = "/v1/sessions/s1/stop"
STARTED = (201, {"session_id": "s1"})
STARTING = (202, {"status": "starting", "retry_after": 0.01})


class FakeAPI:
    """Answers POSTs from a queue; ``gate`` holds an answer back, as a slow start would."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.answers: deque[tuple[int, dict[str, Any]]] = deque()
        self.gate = asyncio.Event()
        self.gate.set()
        self.url = ""

    @property
    def paths(self) -> list[str]:
        return [path for path, _ in self.calls]

    async def handle(self, request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer sk"
        self.calls.append((request.path, await request.json() if request.can_read_body else None))
        if request.path == STOP:
            return web.json_response({})
        await self.gate.wait()
        status, body = self.answers.popleft() if len(self.answers) > 1 else self.answers[0]
        return web.json_response(body, status=status)


@pytest_asyncio.fixture
async def fake_api() -> AsyncIterator[FakeAPI]:
    fake = FakeAPI()
    app = web.Application()
    app.router.add_post("/{path:.*}", fake.handle)
    async with TestServer(app) as server:
        fake.url = str(server.make_url("/"))
        yield fake


class FakeRoom(rtc.EventEmitter[str]):
    """A room that is not connected, so the base class neither waits for the avatar nor removes it."""

    name = "room"

    def __init__(self) -> None:
        super().__init__()
        self.packets: list[dict[str, Any]] = []
        self.local_participant = self

    def isconnected(self) -> bool:
        return False

    async def publish_data(
        self, payload: str, *, reliable: bool, destination_identities: list[str], topic: str
    ) -> None:
        assert reliable and topic == "selvia.speech"
        assert len(payload.encode()) < 15_000  # LiveKit's limit for one packet
        self.packets.append(json.loads(payload))


class FakeAgentSession(rtc.EventEmitter[str]):
    def __init__(self) -> None:
        super().__init__()
        self.tails: list[Any] = []
        self.output = SimpleNamespace(transcription=None, replace_audio_tail=self.tails.append)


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
    monkeypatch.setattr(avatar_module, "SelviaAIAudioOutput", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setenv("LIVEKIT_URL", "wss://livekit.test")
    return selviaai.AvatarSession(
        agent_id=7,
        api_key="sk",
        api_url=fake_api.url,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=2.0),
    )


async def _start(avatar: selviaai.AvatarSession, agent: FakeAgentSession) -> None:
    await avatar.start(agent, FakeRoom())  # type: ignore[arg-type]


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
    assert avatar.session_id == "s1" and len(agent.tails) == 1

    agent.emit("close", None)
    await avatar.aclose()
    await avatar.aclose()
    assert fake_api.paths == [START, START, STOP]
    assert _no_listeners(agent)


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
    assert not agent.tails and _no_listeners(agent)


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
    assert not agent.tails and _no_listeners(agent)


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
    await avatar.aclose()
