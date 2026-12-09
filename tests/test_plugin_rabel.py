"""livekit-plugins-rabel: the wrapper's rules on a scripted speech-to-text.

The wrapper runs against an in-memory stand-in of the Rabel API (version 3 of its conversation).
The tests check its rules, that it fails open (API down, slow, refusing, erroring: the events are
exactly the inner speech-to-text's), and, in a session made of LiveKit's own fakes, that a right
guess starts the agent's reply sooner and a wrong one never later.

No network: the stand-in is handed to the plugin as its `http_session`, and its WebSocket is a pair
of queues. The tests run on the virtual-time loop (tests/virtual_time.py), whose clock the plugin
reads through `time.perf_counter()`. The scripts' words are made up.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AgentStateChangedEvent,
    APIConnectionError,
    APIConnectOptions,
    LanguageCode,
    UserStateChangedEvent,
    llm,
    stt,
)
from livekit.agents.testing import fake_job_context
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, TimedString
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.plugins import rabel
from livekit.plugins.rabel import stt as rabel_stt
from livekit.plugins.rabel.stt import words_of

from .fake_llm import FakeLLM
from .fake_session import FakeActions, create_session, run_session

SESSION_TIMEOUT = 60.0

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


@pytest.fixture
def four_early_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The defaults the plugin assumes outside a job, set at the README's `max_retries` 4.

    Every test that streams through the wrapper uses it, except the two that check LiveKit's own
    defaults.
    """
    monkeypatch.setattr(rabel_stt, "_DEFAULT_LIMITS", rabel_stt._HostLimits(max_starts=4))


T = stt.SpeechEventType


# -------------------------------------------------- a scripted inner speech-to-text

# in a script: LiveKit commits a turn, which the wrapper sees as the caller's message added to the
# conversation
COMMIT = "livekit_commit"


def ev(at: float, typ: Any, text: str | None = None, conf: float | None = None) -> tuple:
    return (at, typ, text, conf)


class ScriptedSTT(stt.STT):
    """Emits its script in order.

    Each entry: seconds after the first audio frame, event type, text, last word's confidence.
    """

    def __init__(self, script: list[tuple], language: str = "en") -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))
        self.script = script
        self.language = language

    @property
    def provider(self) -> str:
        return "Scripted"

    @property
    def model(self) -> str:
        return "Script-1"

    async def _recognize_impl(
        self, buffer: Any, *, language: Any = NOT_GIVEN, conn_options: Any = None
    ) -> stt.SpeechEvent:
        raise NotImplementedError

    def stream(
        self, *, language: Any = NOT_GIVEN, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS
    ) -> ScriptedStream:
        return ScriptedStream(stt=self, conn_options=conn_options)


class ScriptedStream(stt.RecognizeStream):
    async def _run(self) -> None:
        await self._input_ch.recv()
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        for at, typ, text, conf in self._stt.script:  # type: ignore[attr-defined]
            if typ == COMMIT:
                continue
            wait = t0 + at - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            alts = []
            if text is not None:
                words = [TimedString(w, confidence=0.99) for w in text.split()]
                if words and conf is not None:
                    words[-1] = TimedString(str(words[-1]), confidence=conf)
                alts = [
                    stt.SpeechData(
                        language=LanguageCode(getattr(self._stt, "language", "en")),
                        text=text,
                        words=words,
                        confidence=0.9,
                    )
                ]
            self._event_ch.send_nowait(stt.SpeechEvent(type=typ, alternatives=alts))
        async for _ in self._input_ch:
            pass


def user_item(text: str) -> ConversationItemAddedEvent:
    return ConversationItemAddedEvent(item=llm.ChatMessage(role="user", content=[text or ""]))


# -------------------------------------------------- an in-memory stand-in of the Rabel API


class FakeWS:
    """The client's end of one conversation: what it sends goes to the stand-in at once, what the
    stand-in sends waits in a queue for `receive()`."""

    def __init__(self, api: FakeAPI) -> None:
        self._api = api
        self._in: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self.closed = False
        self.close_code: int | None = None
        self.got_hello = False
        # half-open: the line died without a close; sends and pings vanish and nothing comes back
        self.half_open = False

    async def send_str(self, data: str) -> None:
        if self.closed:
            raise ConnectionResetError("closed")
        if not self.half_open:
            self._api.on_message(self, json.loads(data))

    async def receive(self) -> aiohttp.WSMessage:
        return await self._in.get()

    async def ping(self, message: bytes = b"") -> None:
        if self.closed:
            raise ConnectionResetError("closed")
        if not self.half_open:  # the API's WebSocket server answers a ping at once
            self._in.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.PONG, message, None))

    async def pong(self, message: bytes = b"") -> None:
        if self.closed:
            raise ConnectionResetError("closed")

    async def close(self) -> bool:
        self._end()
        return True

    def push(self, m: dict | str) -> None:
        if not self.closed:
            data = m if isinstance(m, str) else json.dumps(m)
            self._in.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, data, None))

    def _end(self) -> None:
        if not self.closed:
            self.closed = True
            self.close_code = aiohttp.WSCloseCode.OK
            self._in.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.CLOSED, None, None))


class FakeSession:
    """Stands in for the `aiohttp.ClientSession` the plugin is given. With no API, connecting fails
    as a refused connection does."""

    closed = False

    def __init__(self, api: FakeAPI | None) -> None:
        self._api = api

    async def ws_connect(self, url: str, **kw: Any) -> FakeWS:
        if self._api is None:
            raise aiohttp.ClientConnectionError("connection refused")
        return self._api.connect()


class FakeAPI:
    """v: 3 answers as the API serves today (`ready` with `"v": 3`); 2 as an API that answers an
    older version (`ready` with `"v": 2`). min_chance: the `ready`'s, else the hello's. mode: "ok"
    (guess `answers[heard words]` after `delay` s), "refuse" (an error message, then close),
    "garbage" (broken JSON, a guess for words never sent and a 400), "half-open" (`ready`, then
    the connection goes half-open: nothing sent arrives, pings go unanswered, no close comes),
    "ready-close" (`ready`, then a clean close `close_after` s later).
    `plan` gives a mode for each conversation in turn, the last repeating."""

    def __init__(
        self,
        mode: str = "ok",
        answers: dict[str, str] | None = None,
        delay: float = 0.02,
        status: int = 402,
        error: str = "no_seconds",
        retry_after: float = 60,
        ready_after: float = 0.0,
        v: int = 3,
        chance: float = 0.86,
        send_chance: bool = True,
        min_chance: float | None = None,
        plan: list[str] | None = None,
        close_after: float = 0.0,
    ) -> None:
        self.answers, self.delay = answers or {}, delay
        self.status, self.error, self.retry_after = status, error, retry_after
        self.ready_after, self.v = ready_after, v
        self.chance, self.send_chance, self.min_chance = chance, send_chance, min_chance
        self.plan = plan or [mode]
        self.close_after = close_after
        self.received: list[dict] = []
        self.hello: dict | None = None
        self.connected_at: list[float] = []

    def connect(self) -> FakeWS:
        self.connected_at.append(asyncio.get_running_loop().time())
        return FakeWS(self)

    def _mode(self) -> str:
        return self.plan[min(len(self.connected_at), len(self.plan)) - 1]

    def _ready(self) -> dict:
        # `min_chance` as the hello set it, null when it set none: Bell's balanced setting
        min_chance = self.min_chance
        if min_chance is None:
            min_chance = (self.hello or {}).get("min_chance")
        return {"type": "ready", "v": self.v, "min_chance": min_chance, "hold_line": 0.9}

    def _guess(self, text: str, heard: str) -> dict:
        g = {"type": "guess", "turn": 0, "id": 1, "text": text, "heard": heard}
        if self.send_chance:
            g["chance"] = self.chance
        return g

    def on_message(self, ws: FakeWS, m: dict) -> None:
        loop = asyncio.get_running_loop()
        mode = self._mode()
        if not ws.got_hello:
            ws.got_hello = True
            self.hello = m
            if mode == "refuse":
                ws.push(
                    {
                        "type": "error",
                        "status": self.status,
                        "error": self.error,
                        "message": "refused",
                        "retry_after_s": self.retry_after,
                    }
                )
                ws._end()
            else:
                loop.call_later(self.ready_after, ws.push, self._ready())
                if mode == "ready-close":
                    loop.call_later(self.ready_after + self.close_after, ws._end)
                if mode == "half-open":
                    loop.call_later(self.ready_after, setattr, ws, "half_open", True)
            return
        self.received.append(m)
        if mode == "garbage":
            ws.push("{not json")
            ws.push(self._guess("words never heard", "nothing"))
            ws.push({"type": "error", "status": 400, "error": "bad_message", "message": "x"})
            ws._end()
            return
        if m.get("type") == "heard" and m["text"] in self.answers:
            loop.call_later(self.delay, ws.push, self._guess(self.answers[m["text"]], m["text"]))


async def collect(s: stt.STT, settle: float = 0.3) -> list[tuple]:
    stream = s.stream()
    if isinstance(s, rabel.STT):
        await asyncio.sleep(0.2)  # the API's conversation is ready before the first words
    stream.push_frame(
        rtc.AudioFrame(
            data=b"\x00\x00" * 160, sample_rate=16000, num_channels=1, samples_per_channel=160
        )
    )
    out: list[tuple] = []

    async def read() -> None:
        async for e in stream:
            out.append((e.type, e.alternatives[0].text if e.alternatives else None))

    reader = asyncio.create_task(read())
    script = s.wrapped_stt.script if isinstance(s, rabel.STT) else s.script  # type: ignore[attr-defined]
    if isinstance(s, rabel.STT):
        loop = asyncio.get_running_loop()
        for at, typ, text, _ in script:
            if typ == COMMIT:
                loop.call_later(at, s._push_conversation_item, user_item(text))
    await asyncio.sleep(max(at for at, *_ in script) + settle)
    stream.end_input()
    await asyncio.wait_for(reader, 5)
    await stream.aclose()
    return out


def wrapper(script: list[tuple], api: FakeAPI | None, **kw: Any) -> rabel.STT:
    return rabel.STT(
        ScriptedSTT(script),
        api_key=kw.pop("api_key", "test"),
        base_url="https://api.example",
        http_session=FakeSession(api),  # type: ignore[arg-type]
        **kw,
    )


async def wrapped_run(script: list[tuple], api: FakeAPI | None, settle: float = 0.3, **kw: Any):
    """The events out, the stream's counts and summary, and the API's end_of_turn messages."""
    w = wrapper(script, api, **kw)
    out = await collect(w, settle=settle)
    stream = next(iter(w._streams), None)
    ends = [m for m in api.received if m["type"] == "end_of_turn"] if api else []
    return out, (stream.counts if stream else {}), (stream.summary if stream else {}), ends


async def plain_run(script: list[tuple]) -> list[tuple]:
    return await collect(ScriptedSTT(script))


TURN = [
    ev(0.00, T.START_OF_SPEECH),
    ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like", 0.95),
    ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
    ev(0.55, T.INTERIM_TRANSCRIPT, "I'd like to check my", 0.95),
    ev(0.80, T.PREFLIGHT_TRANSCRIPT, "I'd like to check my balance.", 0.95),
    ev(0.95, T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
    ev(0.95, T.END_OF_SPEECH),
]
TWO_TURNS = [
    *TURN,
    ev(1.40, T.START_OF_SPEECH),
    ev(1.45, T.INTERIM_TRANSCRIPT, "and my", 0.95),
    ev(1.70, T.INTERIM_TRANSCRIPT, "and my savings", 0.95),
    ev(1.90, T.FINAL_TRANSCRIPT, "And my savings."),
    ev(1.90, T.END_OF_SPEECH),
]
# the same with LiveKit's commit of the first turn before the second begins (an early reply waits
# for that commit, and rule 8 holds a guess until it)
TWO_TURNS_COMMITTED = sorted(
    [*TWO_TURNS, ev(1.20, COMMIT, "I'd like to check my balance.")], key=lambda e: e[0]
)
GUESS_BALANCE = "i'd like to check my balance"
AT_CHECK = {"I'd like to check": GUESS_BALANCE}


def hello_v3(**kw: Any) -> dict:
    """the hello the hookup sends: `"type": "hello"` and `"v": 3`; `min_chance` only when the
    developer set one"""
    return {
        "key": "test",
        "type": "hello",
        "v": 3,
        "agent": "default",
        "host": "livekit",
        "learn": True,
        **kw,
    }


# -------------------------------------------------- the hello and the options


@pytest.mark.usefixtures("four_early_starts")
async def test_hello_announces_version_3_and_options_change_from_the_next_stream() -> None:
    api = FakeAPI()
    w = wrapper(TURN, api, agent="front-desk")
    await collect(w)
    assert api.hello == hello_v3(agent="front-desk")
    w.update_options(agent="demo-bank", min_chance=0.9, learn=False)
    await collect(w)
    assert api.hello == hello_v3(agent="demo-bank", min_chance=0.9, learn=False)


@pytest.mark.parametrize(
    "kw",
    [
        {"agent": "Front Desk"},
        {"min_chance": "0.8"},
        {"answer_timeout": 0},
        {"learn": "no"},
        {"report": None},
    ],
    ids=lambda kw: "-".join(kw),
)
def test_options_are_checked(kw: dict) -> None:
    with pytest.raises(ValueError):
        rabel.STT(ScriptedSTT(TURN), api_key="test", **kw)
    w = rabel.STT(ScriptedSTT(TURN), api_key="test", agent="demo-bank")
    with pytest.raises(ValueError):
        w.update_options(**kw)
    assert w._agent == "demo-bank"


# -------------------------------------------------- the rules


@pytest.mark.usefixtures("four_early_starts")
async def test_guess_sent_once_beginnings_held_eager_equal_held() -> None:
    api = FakeAPI(answers=AT_CHECK)
    out, counts, summary, ends = await wrapped_run(TURN, api)
    # one preflight from the guess; the interim that is a beginning of it and the speech-to-text's
    # own preflight with the same words are held back; the final and end of speech pass
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "I'd like"),
        (T.INTERIM_TRANSCRIPT, "I'd like to check"),
        (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my balance."),
        (T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
        (T.END_OF_SPEECH, None),
    ]
    assert counts["guess_sent"] == 1 and counts["interim_held_back"] == 1
    assert counts["eager_held_back"] == 1
    heard = [m for m in api.received if m["type"] == "heard"]
    assert all(set(m) == {"type", "text"} for m in heard), heard  # only the words
    # sent at 0.32 s (the words at 0.30 s, the answer 0.02 s later), the final at 0.95 s
    assert ends == [
        {
            "type": "end_of_turn",
            "text": "I'd like to check my balance.",
            "guess": "kept",
            "head_start_ms": 630,
        }
    ]
    assert summary == {"turns": 1, "guesses": 1, "kept": 1, "dropped": 0, "head_start_ms": 630}


@pytest.mark.parametrize(
    "api_kw, stt_kw, dropped",
    [
        pytest.param(
            {"chance": 0.75, "min_chance": 0.8}, {}, "guess_below_min_chance", id="under-ready"
        ),
        pytest.param({"send_chance": False}, {}, "guess_no_chance", id="no-chance"),
        pytest.param({"delay": 0.3}, {"answer_timeout": 0.1}, "guess_slow", id="slow"),
    ],
)
@pytest.mark.usefixtures("four_early_starts")
async def test_wrong_or_slow_guess_not_used(
    api_kw: dict, stt_kw: dict, dropped: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="livekit.plugins.rabel")
    out, counts, _, ends = await wrapped_run(TURN, FakeAPI(answers=AT_CHECK, **api_kw), **stt_kw)
    assert out == await plain_run(TURN)
    assert counts[dropped] == 1 and "guess_sent" not in counts
    assert [m["guess"] for m in ends] == ["none"]
    lines = [r.getMessage() for r in caplog.records if r.name == "livekit.plugins.rabel"]
    assert len(lines) == 1, lines


@pytest.mark.usefixtures("four_early_starts")
async def test_a_final_after_the_end_of_speech_ends_the_turn() -> None:
    # OpenAI's realtime models with local VAD end speech first and send the final after it
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
        ev(0.55, T.INTERIM_TRANSCRIPT, "I'd like to check my", 0.95),
        ev(0.80, T.END_OF_SPEECH),
        ev(0.95, T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
    ]
    out, _, summary, ends = await wrapped_run(script, FakeAPI(answers=AT_CHECK))
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "I'd like"),
        (T.INTERIM_TRANSCRIPT, "I'd like to check"),
        (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my balance."),
        (T.END_OF_SPEECH, None),
        (T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
    ]
    # one turn, its final words, and Bell's guess kept
    assert ends == [
        {
            "type": "end_of_turn",
            "text": "I'd like to check my balance.",
            "guess": "kept",
            "head_start_ms": 630,
        }
    ]
    assert summary["turns"] == 1 and summary["kept"] == 1


@pytest.mark.usefixtures("four_early_starts")
async def test_a_turn_of_finals_only_reaches_bell() -> None:
    # a speech-to-text that sends no interims (Gnani): no heard, but the turn's end with its words
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.40, T.FINAL_TRANSCRIPT, "Please check my balance."),
        ev(0.40, T.END_OF_SPEECH),
    ]
    api = FakeAPI()
    out, _, _, ends = await wrapped_run(script, api)
    assert out == [(typ, text) for _, typ, text, _ in script]
    assert [m["type"] for m in api.received] == ["end_of_turn"]
    assert ends == [{"type": "end_of_turn", "text": "Please check my balance.", "guess": "none"}]


@pytest.mark.usefixtures("four_early_starts")
async def test_contradicting_interim_passes_and_eager_replaces() -> None:
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "check my", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "check my savings", 0.95),
        ev(0.55, T.PREFLIGHT_TRANSCRIPT, "Check my savings.", 0.95),
        ev(0.70, T.FINAL_TRANSCRIPT, "Check my savings."),
        ev(0.70, T.END_OF_SPEECH),
    ]
    out, counts, _, ends = await wrapped_run(
        script, FakeAPI(answers={"check my": "check my balance"})
    )
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "check my"),
        (T.PREFLIGHT_TRANSCRIPT, "check my balance."),
        (T.INTERIM_TRANSCRIPT, "check my savings"),
        (T.PREFLIGHT_TRANSCRIPT, "Check my savings."),
        (T.FINAL_TRANSCRIPT, "Check my savings."),
        (T.END_OF_SPEECH, None),
    ]
    assert counts["guess_cancelled_by_words"] == 1
    assert [(m["guess"], "head_start_ms" in m) for m in ends] == [("dropped", False)]


@pytest.mark.parametrize(
    "eager, held", [("Yes please do.", True), ("Yes, please do.", False)], ids=["same", "other"]
)
@pytest.mark.usefixtures("four_early_starts")
async def test_the_speech_to_texts_early_start_on_the_guess_is_held_only_as_the_same_string(
    eager: str, held: bool
) -> None:
    # LiveKit remembers the early start's string and, with VAD or turn-detector endpointing, starts
    # again at a final that is another string (audio_recognition: transcript_changed). The
    # speech-to-text's own early start on the guess's words written otherwise (a comma) passes, so
    # LiveKit holds the string its final will have, as without Bell
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "Yes", 0.95),
        ev(0.40, T.PREFLIGHT_TRANSCRIPT, eager, 0.95),
        ev(0.90, T.FINAL_TRANSCRIPT, eager),
        ev(0.90, T.END_OF_SPEECH),
    ]
    out, counts, _, _ = await wrapped_run(script, FakeAPI(answers={"Yes": "yes please do"}))
    passed = [] if held else [(T.PREFLIGHT_TRANSCRIPT, eager)]
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "Yes"),
        (T.PREFLIGHT_TRANSCRIPT, "Yes please do."),
        *passed,
        (T.FINAL_TRANSCRIPT, eager),
        (T.END_OF_SPEECH, None),
    ]
    assert counts["guess_sent"] == 1 and counts.get("eager_held_back", 0) == int(held)


def a_turn_before(at: float, order: str) -> list[tuple]:
    """A turn of the call before the one under test, with its final before the speech-to-text's
    end of speech (Deepgram Flux, AssemblyAI) or after it (OpenAI's realtime models with local
    VAD), and LiveKit's commit."""
    if order == "final_first":
        ends = [ev(at + 0.30, T.FINAL_TRANSCRIPT, "Hello."), ev(at + 0.30, T.END_OF_SPEECH)]
    else:
        ends = [ev(at + 0.30, T.END_OF_SPEECH), ev(at + 0.35, T.FINAL_TRANSCRIPT, "Hello.")]
    return [
        ev(at, T.START_OF_SPEECH),
        ev(at + 0.05, T.INTERIM_TRANSCRIPT, "Hello", 0.95),
        *ends,
        ev(at + 0.45, COMMIT, "Hello."),
    ]


@pytest.mark.parametrize(
    "turns_before, held_with_stt_turns",
    [
        ((), False),
        (("final_first",), True),
        (("final_late",), False),
        (("final_first", "final_late"), False),
    ],
    ids=["first_turn", "finals_first", "a_final_late", "finals_first_then_one_late"],
)
@pytest.mark.parametrize("turn_detection", ["stt", "vad"])
async def test_an_early_start_written_otherwise_is_held_once_the_calls_finals_came_first(
    monkeypatch: pytest.MonkeyPatch,
    turn_detection: str,
    turns_before: tuple[str, ...],
    held_with_stt_turns: bool,
) -> None:
    # with turns ended by the speech-to-text, LiveKit compares a final as a string only after the
    # speech-to-text's end of speech (audio_recognition: `_stt_turn_ended`); at its commit it keeps
    # the running reply by words (agent_activity: `_transcripts_equivalent`). A speech-to-text that
    # sends its final first (Deepgram Flux, AssemblyAI) has its early start on the guess's words
    # written otherwise held, once the call has shown that order; one that has sent a final after
    # its end of speech (OpenAI's local VAD) never, and neither does any other turn detection
    in_session(
        monkeypatch,
        session_like(
            session_with(turn_detection=turn_detection, preemptive_generation={"max_retries": 4})
        ),
    )
    at = 0.6 * len(turns_before)
    script = [
        *(e for i, order in enumerate(turns_before) for e in a_turn_before(0.6 * i, order)),
        ev(at, T.START_OF_SPEECH),
        ev(at + 0.05, T.INTERIM_TRANSCRIPT, "Yes", 0.95),
        ev(at + 0.40, T.PREFLIGHT_TRANSCRIPT, "Yes, please do.", 0.95),
        ev(at + 0.90, T.FINAL_TRANSCRIPT, "Yes, please do."),
        ev(at + 0.90, T.END_OF_SPEECH),
    ]
    out, counts, _, ends = await wrapped_run(script, FakeAPI(answers={"Yes": "yes please do"}))
    held = held_with_stt_turns and turn_detection == "stt"
    passed = [] if held else [(T.PREFLIGHT_TRANSCRIPT, "Yes, please do.")]
    turn = [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "Yes"),
        (T.PREFLIGHT_TRANSCRIPT, "Yes please do."),
        *passed,
        (T.FINAL_TRANSCRIPT, "Yes, please do."),
        (T.END_OF_SPEECH, None),
    ]
    assert out[-len(turn) :] == turn
    assert counts["guess_sent"] == 1 and counts.get("eager_held_back", 0) == int(held)
    # held, LiveKit keeps the reply started on the guess at its commit, by words
    assert ends[-1]["guess"] == ("kept" if held else "dropped")


@pytest.mark.parametrize(
    "final, re_sent", [("check my balance.", True), ("Check my balance.", False)]
)
@pytest.mark.parametrize("turn_detection", [None, "stt"])
@pytest.mark.usefixtures("four_early_starts")
async def test_final_equal_to_a_cancelled_guess_goes_first_as_an_early_start(
    monkeypatch: pytest.MonkeyPatch, final: str, re_sent: bool, turn_detection: str | None
) -> None:
    # LiveKit remembers the cancelled guess's text and starts no early reply at a final equal to it.
    # With the speech-to-text's own endpointing the final comes before its end of speech (Deepgram
    # Flux), where LiveKit starts no early reply on a final but does on an early start, so the final
    # still goes first as one
    if turn_detection is not None:
        in_session(
            monkeypatch,
            session_with(turn_detection=turn_detection, preemptive_generation={"max_retries": 4}),
        )
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "check my", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "check my bills", 0.95),
        ev(0.50, T.INTERIM_TRANSCRIPT, "check my balance", 0.95),
        ev(0.70, T.FINAL_TRANSCRIPT, final),
        ev(0.70, T.END_OF_SPEECH),
    ]
    out, counts, _, _ = await wrapped_run(script, FakeAPI(answers={"check my": "check my balance"}))
    tail = [(T.PREFLIGHT_TRANSCRIPT, final)] if re_sent else []
    assert out[-(len(tail) + 2) :] == [*tail, (T.FINAL_TRANSCRIPT, final), (T.END_OF_SPEECH, None)]
    assert counts.get("final_sent_as_early_start", 0) == len(tail) and counts["guess_sent"] == 1


# LiveKit starts its own early reply on BEFORE's final, which waits for its end of turn
BEFORE = [
    ev(0.00, T.START_OF_SPEECH),
    ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
    ev(0.30, T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
    ev(0.30, T.END_OF_SPEECH),
]
AFTER = [
    ev(0.60, T.START_OF_SPEECH),
    ev(0.65, T.INTERIM_TRANSCRIPT, "and my", 0.95),
    ev(0.95, T.INTERIM_TRANSCRIPT, "and my savings", 0.95),
    ev(1.20, T.FINAL_TRANSCRIPT, "And my savings please."),
    ev(1.20, T.END_OF_SPEECH),
]


@pytest.mark.parametrize(
    "commit_at, sent, count",
    [
        pytest.param(None, False, "held_guess_not_sent_turn_over", id="livekit-reply-waits"),
        pytest.param(0.80, False, "held_guess_not_sent_commit", id="commit-after-the-guess"),
        pytest.param(0.45, True, None, id="commit-before-the-guess"),
    ],
)
@pytest.mark.usefixtures("four_early_starts")
async def test_guess_held_while_livekits_own_reply_waits(
    commit_at: float | None, sent: bool, count: str | None
) -> None:
    script = [*BEFORE, *AFTER]
    if commit_at is not None:
        script = sorted(
            [*script, ev(commit_at, COMMIT, "I'd like to check my balance.")], key=lambda e: e[0]
        )
    out, counts, _, _ = await wrapped_run(
        script, FakeAPI(answers={"and my": "and my savings please"})
    )
    guesses = [e for e in out if e[0] == T.PREFLIGHT_TRANSCRIPT]
    if sent:
        assert guesses == [(T.PREFLIGHT_TRANSCRIPT, "and my savings please.")]
    else:
        assert guesses == [] and counts["guess_held_while_livekit_waits"] == 1
        assert count is not None and counts[count] == 1
        assert out == [(typ, text) for _, typ, text, _ in [*BEFORE, *AFTER]]


@pytest.mark.usefixtures("four_early_starts")
async def test_a_guess_held_while_livekits_reply_waits_is_not_sent_after_the_stts_early_start() -> (
    None
):
    # the speech-to-text's own early start replaces LiveKit's waiting reply; a guess now would
    # cancel that start (rule 6), so the held guess is dropped and the events pass unchanged
    script = [
        *BEFORE,
        *AFTER[:2],
        ev(0.80, T.PREFLIGHT_TRANSCRIPT, "and my", 0.95),
        *AFTER[2:],
    ]
    out, counts, _, _ = await wrapped_run(
        script, FakeAPI(answers={"and my": "and my savings please"})
    )
    assert out == await plain_run(script)
    assert counts["guess_held_while_livekit_waits"] == 1 and "guess_sent" not in counts
    assert counts["held_guess_not_sent_turn_over"] == 1


@pytest.mark.parametrize("why", ["agent-speaking", "past-the-limit-of-speech"])
async def test_a_final_livekit_starts_no_early_reply_on_holds_no_later_guess(
    monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    # BEFORE's final comes while the agent speaks (a backchannel LiveKit trims, a turn it drops by
    # `min_words`) or past `max_speech_duration`: LiveKit starts no early reply on it, so none
    # waits for a commit, and some such turns are never committed. The next turn's guess is sent
    opts: dict[str, Any] = {"max_retries": 4}
    if why == "past-the-limit-of-speech":
        opts["max_speech_duration"] = 0.2
    session = session_like(session_with(preemptive_generation=opts))
    if why == "agent-speaking":
        session.current_speech = SimpleNamespace(interrupted=False)
        # the agent's reply ends between the turns (0.45 s into the script, which starts 0.2 s in)
        asyncio.get_running_loop().call_later(0.65, setattr, session, "current_speech", None)
    in_session(monkeypatch, session)
    out, counts, _, _ = await wrapped_run(
        [*BEFORE, *AFTER], FakeAPI(answers={"and my": "and my savings please"})
    )
    assert [e for e in out if e[0] == T.PREFLIGHT_TRANSCRIPT] == [
        (T.PREFLIGHT_TRANSCRIPT, "and my savings please.")
    ]
    assert "guess_held_while_livekit_waits" not in counts


@pytest.mark.usefixtures("four_early_starts")
async def test_no_guess_as_third_early_start_and_none_equal_to_the_running_one() -> None:
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.PREFLIGHT_TRANSCRIPT, "yes", 0.95),
        ev(0.20, T.PREFLIGHT_TRANSCRIPT, "yes please", 0.95),
        ev(0.35, T.INTERIM_TRANSCRIPT, "yes please do", 0.95),
        ev(0.70, T.FINAL_TRANSCRIPT, "Yes, please do it."),
        ev(0.70, T.END_OF_SPEECH),
    ]
    api = FakeAPI(answers={"yes please do": "yes please do it", "yes": "yes"})
    out, counts, _, _ = await wrapped_run(script, api)
    # the guess "yes" equals the speech-to-text's own running early start; the later one would take
    # LiveKit's spare
    assert counts["guess_no_spare_start"] == 1 and counts["guess_same_as_running"] == 1
    assert out == await plain_run(script)


# -------------------------------------------------- fails open


@pytest.mark.parametrize(
    "case, lines_expected",
    [
        ("down", 1),
        ("disabled", 0),
        ("no-key", 1),
        ("slow-ready", 0),
        ("slow-guess", 0),
        ("refused-402", 1),
        ("refused-503", 1),
        ("garbage", 2),
    ],
)
@pytest.mark.usefixtures("four_early_starts")
async def test_fails_open(case: str, lines_expected: int, caplog: pytest.LogCaptureFixture) -> None:
    plain = await plain_run(TURN)
    answers = {"I'd like": GUESS_BALANCE, **AT_CHECK}
    api: FakeAPI | None = {
        "down": None,
        "slow-ready": FakeAPI(answers=answers, ready_after=5.0),
        "slow-guess": FakeAPI(answers=answers, delay=2.0),
        "refused-402": FakeAPI(mode="refuse", status=402, error="no_seconds"),
        "refused-503": FakeAPI(mode="refuse", status=503, error="waking", retry_after=60),
        "garbage": FakeAPI(mode="garbage"),
    }.get(case, FakeAPI(answers=answers))
    kw: dict[str, Any] = {"enabled": False} if case == "disabled" else {}
    if case == "no-key":
        kw["api_key"] = ""
    caplog.set_level(logging.WARNING, logger="livekit.plugins.rabel")
    settle = {"slow-guess": 2.5, "down": 3.0}.get(case, 0.5)
    out, *_ = await wrapped_run(TURN, api, settle=settle, **kw)
    assert out == plain, case
    lines = [r.getMessage() for r in caplog.records if r.name == "livekit.plugins.rabel"]
    assert len(lines) == lines_expected, lines


@pytest.mark.usefixtures("four_early_starts")
async def test_a_fault_logs_its_exception_as_exc_info_never_in_the_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # an exception's text can hold the caller's words; it goes in exc_info, where redaction reaches it
    plain = await plain_run(TURN)

    def broken(self: Any, ev: Any) -> Any:
        raise RuntimeError("the caller said 4111 1111")

    monkeypatch.setattr(rabel_stt.SpeechStream, "_apply", broken)
    caplog.set_level(logging.WARNING, logger="livekit.plugins.rabel")
    out, *_ = await wrapped_run(TURN, FakeAPI(answers={"I'd like": GUESS_BALANCE, **AT_CHECK}))
    assert out == plain
    records = [r for r in caplog.records if r.name == "livekit.plugins.rabel"]
    assert len(records) == 1, [r.getMessage() for r in records]
    assert "4111" not in records[0].getMessage()
    assert records[0].exc_info and isinstance(records[0].exc_info[1], RuntimeError)


@pytest.mark.parametrize("has_ws_timeout", [True, False], ids=["aiohttp-3.11", "aiohttp-3.10"])
@pytest.mark.usefixtures("four_early_starts")
async def test_the_close_timeout_is_given_as_the_installed_aiohttp_takes_it(
    monkeypatch: pytest.MonkeyPatch, has_ws_timeout: bool
) -> None:
    # livekit-agents allows aiohttp 3.10, which has no ClientWSTimeout and takes the close
    # handshake's wait as a number of seconds
    want: Any = aiohttp.ClientWSTimeout(ws_close=2.0) if has_ws_timeout else 2.0
    if not has_ws_timeout:
        monkeypatch.delattr(aiohttp, "ClientWSTimeout")
    seen: list[Any] = []

    class Recording(FakeSession):
        async def ws_connect(self, url: str, **kw: Any) -> FakeWS:
            seen.append(kw.get("timeout"))
            return await super().ws_connect(url, **kw)

    w = rabel.STT(
        ScriptedSTT(TURN),
        api_key="test",
        base_url="https://api.example",
        http_session=Recording(FakeAPI(answers=AT_CHECK)),  # type: ignore[arg-type]
    )
    assert await collect(w) != await plain_run(TURN)  # Bell's guess was sent
    assert seen == [want]


@pytest.mark.usefixtures("four_early_starts")
async def test_reopens_after_503_with_backoff_and_not_after_400() -> None:
    api = FakeAPI(plan=["refuse", "ok"], status=503, error="waking", retry_after=0)
    await wrapped_run(TWO_TURNS, api)
    at = [t - api.connected_at[0] for t in api.connected_at]
    assert len(at) == 2 and at[1] == pytest.approx(1.0, abs=0.01), at
    assert ("end_of_turn", "And my savings.") in [(m["type"], m.get("text")) for m in api.received]
    api = FakeAPI(plan=["refuse"], status=400, error="bad_message", retry_after=0)
    await wrapped_run(TWO_TURNS, api)
    assert len(api.connected_at) == 1


@pytest.mark.parametrize("up_for, waits", [(0.0, [1.0, 2.0, 4.0, 8.0]), (31.0, [1.0, 1.0])])
@pytest.mark.usefixtures("four_early_starts")
async def test_an_api_that_closes_after_ready_is_reopened_on_the_growing_back_off(
    up_for: float, waits: list[float]
) -> None:
    # an API that sends ready and closes at once is reopened 1, 2, 4, 8 s later, not every 1 s;
    # the back-off starts again only after a conversation that stayed up 30 s
    api = FakeAPI(plan=["ready-close"], close_after=up_for)
    out, *_ = await wrapped_run(TURN, api, settle=2 * up_for + 15.0)
    assert out == await plain_run(TURN)
    at = api.connected_at
    gaps = [round(b - a - up_for, 2) for a, b in zip(at[:-1], at[1:], strict=True)]
    assert gaps[: len(waits)] == waits, gaps


LATE_TURN = [(at + 20.0, *rest) for at, *rest in TURN]  # a turn after 20 s of a quiet line


@pytest.mark.usefixtures("four_early_starts")
async def test_a_dead_connection_after_ready_is_noticed_and_reopened(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="livekit.plugins.rabel")
    # a healthy line that stays quiet for 20 s answers the pings, stays open and guesses
    api = FakeAPI(answers=AT_CHECK)
    late, *_ = await wrapped_run(LATE_TURN, api)
    assert late != await plain_run(LATE_TURN) and len(api.connected_at) == 1
    assert not [r for r in caplog.records if r.name == "livekit.plugins.rabel"]
    # a half-open one: the first turn (committed) passes through unchanged; no pong within the
    # liveness timeout (15 s after ready) gives one "down" line, and the back-off's first wait
    # (1 s) later a new conversation guesses the late turn as the healthy line did
    api = FakeAPI(plan=["half-open", "ok"], answers=AT_CHECK)
    first = [*TURN, ev(1.20, COMMIT, "I'd like to check my balance.")]
    out, *_, ends = await wrapped_run([*first, *LATE_TURN], api)
    at = [t - api.connected_at[0] for t in api.connected_at]
    assert len(at) == 2 and at[1] == pytest.approx(16.0, abs=0.01), at
    assert [e["text"] for e in ends] == ["I'd like to check my balance."]
    assert out == await plain_run(TURN) + late
    lines = [r.getMessage() for r in caplog.records if r.name == "livekit.plugins.rabel"]
    assert len(lines) == 1 and "APIConnectionError" in lines[0], lines


# -------------------------------------------------- the report and the two log lines


@pytest.mark.parametrize("report", [True, False], ids=["report-on", "report-off"])
@pytest.mark.usefixtures("four_early_starts")
async def test_log_lines_written_with_the_report_on_or_off_and_carry_no_words(
    report: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="livekit.plugins.rabel")
    answers = {**AT_CHECK, "and my": "and my savings please"}
    api = FakeAPI(answers=answers)
    out, _, summary, ends = await wrapped_run(TWO_TURNS_COMMITTED, api, report=report)
    if report:
        assert [m["guess"] for m in ends] == ["kept", "dropped"]
    else:  # the API is told nothing of the guesses
        assert ends == [
            {"type": "end_of_turn", "text": "I'd like to check my balance."},
            {"type": "end_of_turn", "text": "And my savings."},
        ]
    recs = [r for r in caplog.records if r.name == "livekit.plugins.rabel"]
    kept = [r for r in recs if r.getMessage() == "Bell's guess kept"]
    assert len(kept) == 1 and kept[0].levelno == logging.DEBUG and kept[0].head_start_ms == 630
    totals = [r for r in recs if "head start in all" in r.getMessage()]
    assert len(totals) == 1 and totals[0].levelno == logging.INFO
    assert (
        totals[0].getMessage()
        == "Bell: 2 turns, 2 guesses, 1 kept, 1 dropped, 630 ms head start in all"
    )
    assert summary == {"turns": 2, "guesses": 2, "kept": 1, "dropped": 1, "head_start_ms": 630}
    said: set[str] = set()
    for _, _, text, _ in TWO_TURNS:
        said |= set(words_of(text))
    for g in answers.values():
        said |= set(words_of(g))
    base = set(vars(logging.makeLogRecord({})))
    for r in recs:
        assert not set(words_of(r.getMessage())) & said, r.getMessage()
        for k, val in vars(r).items():
            if k not in base and isinstance(val, str):
                assert not set(words_of(val)) & said, (k, val)


@pytest.mark.usefixtures("four_early_starts")
async def test_report_switched_off_at_once() -> None:
    api = FakeAPI(answers=AT_CHECK)
    w = wrapper(TWO_TURNS, api)
    stream = w.stream()
    await asyncio.sleep(0.2)
    stream.push_frame(
        rtc.AudioFrame(
            data=b"\x00\x00" * 160, sample_rate=16000, num_channels=1, samples_per_channel=160
        )
    )

    async def read() -> None:
        async for _ in stream:
            pass

    reader = asyncio.create_task(read())
    await asyncio.sleep(1.2)  # the first turn has ended; the second has not begun
    w.update_options(report=False)
    await asyncio.sleep(1.0)
    stream.end_input()
    await asyncio.wait_for(reader, 5)
    await stream.aclose()
    ends = [m for m in api.received if m["type"] == "end_of_turn"]
    assert [m.get("guess") for m in ends] == ["kept", None]


# -------------------------------------------------- guessing again, and the end bet

# Bell's first guess "...check my balance" is cancelled by the words ("...check my savings"); Bell
# guesses again from those words, and the new guess is the next early start
AGAIN = [
    ev(0.00, T.START_OF_SPEECH),
    ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
    ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check my savings", 0.95),
    ev(0.55, T.INTERIM_TRANSCRIPT, "I'd like to check my savings account", 0.95),
    ev(0.80, T.FINAL_TRANSCRIPT, "I'd like to check my savings account."),
    ev(0.80, T.END_OF_SPEECH),
]
AGAIN_ANSWERS = {
    "I'd like to check": GUESS_BALANCE,
    "I'd like to check my savings": "i'd like to check my savings account",
}


@pytest.mark.usefixtures("four_early_starts")
async def test_an_api_that_answers_a_version_2_ready_leaves_the_events_unchanged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="livekit.plugins.rabel")
    api = FakeAPI(answers={"I'd like": GUESS_BALANCE, **AT_CHECK}, v=2)
    out, counts, _, _ = await wrapped_run(TURN, api, settle=1.5)
    assert out == await plain_run(TURN)
    assert "guess_sent" not in counts
    # no words are sent and no other conversation is opened
    assert api.received == [] and len(api.connected_at) == 1
    lines = [r.getMessage() for r in caplog.records if r.name == "livekit.plugins.rabel"]
    assert len(lines) == 1, lines


@pytest.mark.usefixtures("four_early_starts")
async def test_a_new_guess_after_the_words_cancelled_the_first_is_sent_and_kept() -> None:
    out, counts, summary, ends = await wrapped_run(AGAIN, FakeAPI(answers=AGAIN_ANSWERS))
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, "I'd like to check"),
        (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my balance."),
        (T.INTERIM_TRANSCRIPT, "I'd like to check my savings"),
        (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my savings account."),
        (T.INTERIM_TRANSCRIPT, "I'd like to check my savings account"),
        (T.FINAL_TRANSCRIPT, "I'd like to check my savings account."),
        (T.END_OF_SPEECH, None),
    ]
    assert counts["guess_sent"] == 2 and counts["guess_cancelled_by_words"] == 1
    # the report: the last guess kept, the one before it dropped
    assert ends[-1]["guess"] == "kept" and ends[-1]["dropped_before"] == 1
    assert (summary["guesses"], summary["kept"], summary["dropped"]) == (2, 1, 1)


@pytest.mark.usefixtures("four_early_starts")
async def test_one_guess_alive_and_never_the_last_early_start() -> None:
    # a second guess that comes while the first is the running early start, the words still agreeing
    # with it
    api = FakeAPI(answers={**AT_CHECK, "I'd like to check my": "i'd like to check my card"})
    out, counts, _, _ = await wrapped_run(TURN, api)
    assert [e for e in out if e[0] == T.PREFLIGHT_TRANSCRIPT] == [
        (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my balance.")
    ]
    assert counts["guess_sent"] == 1 and counts["guess_while_live"] == 1
    # two guesses each cancelled by the words have taken two of LiveKit's three early starts: a
    # third is not sent, so LiveKit has one left for the final
    script = [
        *AGAIN[:3],
        ev(0.55, T.INTERIM_TRANSCRIPT, "I'd like to check my savings balance", 0.95),
        ev(0.80, T.FINAL_TRANSCRIPT, "I'd like to check my savings balance today."),
        ev(0.80, T.END_OF_SPEECH),
    ]
    answers = {
        **AGAIN_ANSWERS,
        "I'd like to check my savings balance": "i'd like to check my savings balance today",
    }
    out, counts, _, _ = await wrapped_run(script, FakeAPI(answers=answers))
    assert counts["guess_sent"] == 2 and counts["guess_cancelled_by_words"] == 2
    assert counts["guess_no_spare_start"] == 1
    assert (T.PREFLIGHT_TRANSCRIPT, "I'd like to check my savings balance today.") not in out


async def test_at_livekits_default_bell_guesses_once_a_turn() -> None:
    # LiveKit's default of 3: one guess leaves two starts (the final's and a spare); a second would
    # leave one
    out, counts, _, _ = await wrapped_run(AGAIN, FakeAPI(answers=AGAIN_ANSWERS))
    assert counts["guess_sent"] == 1 and counts["guess_no_spare_start"] == 1


@pytest.mark.parametrize("committed", [False, True], ids=["not-committed", "committed"])
@pytest.mark.usefixtures("four_early_starts")
async def test_the_count_runs_until_livekit_commits(committed: bool) -> None:
    # a wrong guess (start 1) and LiveKit's own start at the first final (start 2); the caller
    # pauses and goes on. Not committed, LiveKit's turn runs on with two starts used and a guess
    # would leave it one; committed, the count starts again
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check my savings", 0.95),
        ev(0.50, T.FINAL_TRANSCRIPT, "I'd like to check my savings."),
        ev(0.50, T.END_OF_SPEECH),
        *([ev(0.70, COMMIT, "I'd like to check my savings.")] if committed else []),
        ev(0.90, T.START_OF_SPEECH),
        ev(0.95, T.INTERIM_TRANSCRIPT, "and my", 0.95),
        ev(1.20, T.INTERIM_TRANSCRIPT, "and my card", 0.95),
        ev(1.40, T.FINAL_TRANSCRIPT, "And my card."),
        ev(1.40, T.END_OF_SPEECH),
    ]
    answers = {"I'd like to check": "i'd like to check my balance", "and my": "and my card"}
    out, counts, _, _ = await wrapped_run(script, FakeAPI(answers=answers))
    if committed:
        assert counts["guess_sent"] == 2 and "guess_no_spare_start" not in counts
    else:
        assert counts["guess_sent"] == 1 and counts["guess_no_spare_start"] == 1


@pytest.mark.parametrize("whose", ["session", "agent", "another_session"])
async def test_the_count_starts_again_at_its_own_sessions_commit_with_the_conversation_not_forwarded(
    monkeypatch: pytest.MonkeyPatch, whose: str
) -> None:
    # with `forward_chat_context` off LiveKit hands the speech-to-text no conversation item
    # (agent_activity), so the commit is seen on the session's own event, which it emits either way.
    # It is heard only when the job's primary session uses this wrapper (its own, or its running
    # agent's): in a job with two sessions, another session's commit must not start this stream's
    # count again, or a guess would take the early start this session's final needs
    said = "I'd like to check my savings."
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check my savings", 0.95),
        ev(0.50, T.FINAL_TRANSCRIPT, said),
        ev(0.50, T.END_OF_SPEECH),
        ev(0.90, T.START_OF_SPEECH),
        ev(0.95, T.INTERIM_TRANSCRIPT, "and my", 0.95),
        ev(1.20, T.INTERIM_TRANSCRIPT, "and my card", 0.95),
        ev(1.40, T.FINAL_TRANSCRIPT, "And my card."),
        ev(1.40, T.END_OF_SPEECH),
    ]
    answers = {"I'd like to check": "i'd like to check my balance", "and my": "and my card"}
    w = wrapper(script, FakeAPI(answers=answers))
    session = AgentSession(
        stt=w if whose == "session" else ScriptedSTT([]),
        turn_handling={"preemptive_generation": {"max_retries": 4}},
        stt_context_options={"forward_chat_context": False},
    )
    if whose == "agent":
        monkeypatch.setattr(session, "_agent", Agent(instructions="x", stt=w))
    in_session(monkeypatch, session)
    # the primary session commits a turn 0.7 s into the script, which starts 0.2 s in
    asyncio.get_running_loop().call_later(
        0.9, session.emit, "conversation_item_added", user_item(said)
    )
    await collect(w)
    counts = next(iter(w._streams)).counts
    if whose == "another_session":
        # the count runs on: a wrong guess and LiveKit's start at the first final leave two, and a
        # guess would leave one
        assert counts["guess_sent"] == 1 and counts["guess_no_spare_start"] == 1
    else:
        assert counts["guess_sent"] == 2 and "guess_no_spare_start" not in counts
        assert "guess_held_while_livekit_waits" not in counts


@pytest.mark.usefixtures("four_early_starts")
async def test_the_end_bet_is_sent_on_the_words_so_far() -> None:
    # a guess equal to the words it was made from: Bell bets the turn is over there. It is sent as
    # the early start on the words exactly as the speech-to-text showed them, and kept when the turn
    # ends on them
    said = "I'd like to check my balance."
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, said, 0.95),
        ev(0.40, T.FINAL_TRANSCRIPT, said),
        ev(0.40, T.END_OF_SPEECH),
    ]
    out, counts, _, ends = await wrapped_run(script, FakeAPI(answers={said: GUESS_BALANCE}))
    assert out == [
        (T.START_OF_SPEECH, None),
        (T.INTERIM_TRANSCRIPT, said),
        (T.PREFLIGHT_TRANSCRIPT, said),
        (T.FINAL_TRANSCRIPT, said),
        (T.END_OF_SPEECH, None),
    ]
    assert counts["end_bet_sent"] == 1 and ends[-1]["guess"] == "kept"


# -------------------------------------------------- the session's own settings (rule 6)


def in_session(monkeypatch: pytest.MonkeyPatch, session: Any) -> None:
    """The job's primary session, as `get_job_context` gives it to the plugin inside a running
    job."""
    monkeypatch.setattr(
        rabel_stt,
        "get_job_context",
        lambda *, required=True: SimpleNamespace(primary_session=session),
    )


def session_with(**turn_handling: Any) -> AgentSession:
    return AgentSession(turn_handling=turn_handling)  # type: ignore[arg-type]


def session_like(session: AgentSession, **kw: Any) -> SimpleNamespace:
    """What the plugin reads of a session, with the parts a test sets (an agent, its reply under
    way)."""
    base: dict[str, Any] = {
        "options": session.options,
        "turn_detection": session.turn_detection,
        "llm": None,
        "current_agent": None,
        "current_speech": None,
    }
    return SimpleNamespace(**{**base, **kw})


async def test_the_sessions_settings_are_read_and_the_agents_come_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits, read = rabel_stt._HostLimits, rabel_stt._host_limits
    defaults = limits(early_replies=True, max_starts=3, max_speech_s=10.0, agent_speaking=False)
    # no job (a developer's own script): LiveKit's defaults
    assert read() == defaults
    in_session(monkeypatch, session_with())
    assert read() == defaults

    in_session(
        monkeypatch,
        session_with(preemptive_generation={"max_retries": 1, "max_speech_duration": 4}),
    )
    assert read() == limits(max_starts=1, max_speech_s=4.0)

    # where LiveKit starts no early reply: preemptive generation off, turns ended by hand, a
    # realtime model
    in_session(monkeypatch, session_with(preemptive_generation={"enabled": False}))
    assert read().early_replies is False
    in_session(monkeypatch, session_with(turn_detection="manual"))
    assert read().early_replies is False
    # turns ended by the speech-to-text
    in_session(monkeypatch, session_with(turn_detection="stt"))
    assert read().stt_turns is True and read().early_replies is True
    not_an_llm = object()  # stands for a realtime model: anything that is not an llm.LLM
    in_session(monkeypatch, session_like(session_with(), llm=not_an_llm))
    assert read().early_replies is False

    # the running agent's own settings come before the session's, as LiveKit resolves them
    agent = Agent(
        instructions="x",
        turn_handling={"preemptive_generation": {"max_retries": 1}, "turn_detection": "manual"},
    )
    session = session_with(preemptive_generation={"max_retries": 2})
    in_session(monkeypatch, session_like(session, current_agent=agent))
    assert read() == limits(early_replies=False, max_starts=1)

    # the agent's reply under way, until the caller interrupts it
    in_session(
        monkeypatch, session_like(session, current_speech=SimpleNamespace(interrupted=False))
    )
    assert read().agent_speaking is True
    in_session(monkeypatch, session_like(session, current_speech=SimpleNamespace(interrupted=True)))
    assert read().agent_speaking is False

    # a job with no session started, or settings that cannot be read: LiveKit's defaults, never an
    # error
    class NoSession:
        @property
        def primary_session(self) -> AgentSession:
            raise RuntimeError("No AgentSession was started for this job")

    monkeypatch.setattr(rabel_stt, "get_job_context", lambda *, required=True: NoSession())
    assert read() == defaults
    in_session(monkeypatch, object())
    assert read() == defaults


@pytest.mark.parametrize("turn_detection", ["stt", "vad"])
async def test_a_final_within_the_turn_holds_a_guess_only_where_livekit_replies_on_it(
    monkeypatch: pytest.MonkeyPatch, turn_detection: str
) -> None:
    in_session(
        monkeypatch,
        session_with(turn_detection=turn_detection, preemptive_generation={"max_retries": 4}),
    )
    # a speech-to-text that finalizes a segment before the turn's end (Deepgram)
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like", 0.95),
        ev(0.30, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
        ev(0.40, T.FINAL_TRANSCRIPT, "I'd like to check."),
        ev(0.55, T.INTERIM_TRANSCRIPT, "my", 0.95),
        ev(0.80, T.FINAL_TRANSCRIPT, "my balance."),
        ev(0.80, T.END_OF_SPEECH),
    ]
    api = FakeAPI(answers={"I'd like to check. my": GUESS_BALANCE})
    out, counts, _, _ = await wrapped_run(script, api)
    guesses = [e for e in out if e[0] == T.PREFLIGHT_TRANSCRIPT]
    if turn_detection == "stt":
        # with the speech-to-text's endpointing LiveKit starts no early reply on that final, so
        # none waits and the guess is sent
        assert guesses == [(T.PREFLIGHT_TRANSCRIPT, "my balance.")]
        assert "guess_held_while_livekit_waits" not in counts
    else:
        # with VAD or the turn detector LiveKit's own early reply on that final waits (rule 8)
        assert guesses == [] and counts["guess_held_while_livekit_waits"] == 1


@pytest.mark.parametrize(
    "session_kw, count",
    [
        ({"preemptive_generation": {"enabled": False}}, "guess_no_early_reply"),
        ({"turn_detection": "manual"}, "guess_no_early_reply"),
        # a guess would take the turn's only early start; were it wrong, LiveKit could start none on
        # the final words
        ({"preemptive_generation": {"max_retries": 1}}, "guess_no_spare_start"),
        ({"preemptive_generation": {"max_speech_duration": 0.2}}, "guess_past_10s"),
    ],
    ids=[
        "early-replies-off",
        "turns-ended-by-hand",
        "one-early-start-a-turn",
        "past-the-limit-of-speech",
    ],
)
@pytest.mark.usefixtures("four_early_starts")
async def test_no_guess_where_livekit_would_start_no_early_reply(
    session_kw: dict, count: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_session(monkeypatch, session_with(**session_kw))
    api = FakeAPI(answers=AT_CHECK)
    out, counts, _, ends = await wrapped_run(TURN, api)
    assert out == await plain_run(TURN)
    assert counts[count] == 1 and "guess_sent" not in counts
    # Bell still hears the turn, and the report says no guess was passed on
    assert [m["type"] for m in api.received].count("heard") == 4
    assert ends == [
        {"type": "end_of_turn", "text": "I'd like to check my balance.", "guess": "none"}
    ]


@pytest.mark.parametrize("interrupted", [False, True], ids=["speaking", "interrupted"])
@pytest.mark.usefixtures("four_early_starts")
async def test_no_guess_while_the_agents_reply_is_under_way(
    interrupted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a guess then would start nothing, and its words would count as the caller's where LiveKit
    # counts the words that interrupt the agent (`min_words`); once the caller has interrupted the
    # reply, a guess is an early start again
    speech = SimpleNamespace(interrupted=interrupted)
    in_session(monkeypatch, session_like(session_with(), current_speech=speech))
    out, counts, _, _ = await wrapped_run(TURN, FakeAPI(answers=AT_CHECK))
    if interrupted:
        assert counts["guess_sent"] == 1 and "guess_while_agent_speaks" not in counts
    else:
        assert out == await plain_run(TURN)
        assert counts["guess_while_agent_speaks"] == 1 and "guess_sent" not in counts


# -------------------------------------------------- in a session: the reply's start
#
# LiveKit's own fakes (the VAD, the LLM, the voice, the audio in and out) with the plugin around a
# scripted speech-to-text, inside a job, as `tests/test_agent_session.py` measures preemptive
# generation. The caller speaks from 0.5 s to 2.0 s; the final transcript comes 0.1 s after; the LLM
# takes 1.0 s and the voice 0.3 s to its first audio; LiveKit ends the turn 0.5 s after the caller
# stops.
# From the caller's last word to the agent's first audio:
#   Without Bell the LLM starts at the final:                 0.1 + 1.0 + 0.3 = 1.4 s.
#   On a right guess the LLM started 0.78 s before that word: 0.5 + 0.3       = 0.8 s.

SAID = "I'd like to check my balance."
SPOKEN = [
    ev(0.50, T.START_OF_SPEECH),
    ev(0.80, T.INTERIM_TRANSCRIPT, "I'd like", 0.95),
    ev(1.20, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
    ev(2.10, T.FINAL_TRANSCRIPT, SAID),
    ev(2.10, T.END_OF_SPEECH),
]
WRONG = "I'd like to check my card."


async def reply_latency(stt_: stt.STT, **turn_handling: Any) -> tuple[float, int]:
    """Seconds from the caller's last word to the agent's first audio, and the LLM requests made."""
    actions = FakeActions()
    actions.add_user_speech(0.5, 2.0, SAID, stt_delay=0.1)
    actions.add_llm("Sure, one moment.", input=SAID, ttft=0.9, duration=1.0)
    actions.add_llm("Which card?", input=WRONG, ttft=0.9, duration=1.0)
    actions.add_tts(1.0, input="Sure, one moment.", ttfb=0.3)
    actions.add_tts(1.0, input="Which card?", ttfb=0.3)
    session = create_session(actions, turn_handling=dict(turn_handling), with_stt=False)
    llm_ = session.llm
    assert isinstance(llm_, FakeLLM)
    requests = 0
    chat = llm_.chat

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal requests
        requests += 1
        return chat(*args, **kwargs)

    llm_.chat = counted  # type: ignore[method-assign]
    agent_states: list[AgentStateChangedEvent] = []
    user_states: list[UserStateChangedEvent] = []
    session.on("agent_state_changed", agent_states.append)
    session.on("user_state_changed", user_states.append)
    with fake_job_context():
        await asyncio.wait_for(
            run_session(session, Agent(instructions="x", stt=stt_)), timeout=SESSION_TIMEOUT
        )
    stopped = next(e for e in user_states if e.new_state == "listening").speech_timestamp
    spoke = next(e for e in agent_states if e.new_state == "speaking").created_at
    assert stopped is not None
    return spoke - stopped, requests


@pytest.mark.no_concurrent
@pytest.mark.usefixtures("four_early_starts")
async def test_in_a_session_a_right_guess_starts_the_reply_sooner_and_a_wrong_one_never_later() -> (
    None
):
    plain, plain_requests = await reply_latency(ScriptedSTT(SPOKEN))
    assert plain == pytest.approx(1.4, abs=0.2) and plain_requests == 1

    right = wrapper(SPOKEN, FakeAPI(answers=AT_CHECK))
    latency, requests = await reply_latency(right)
    assert latency == pytest.approx(0.8, abs=0.2) and requests == 1
    assert next(iter(right._streams)).counts["guess_sent"] == 1

    # a wrong guess: LiveKit drops its reply at the final and starts on the caller's words, as it
    # does without Bell, at the cost of one more LLM request
    wrong = wrapper(SPOKEN, FakeAPI(answers={"I'd like to check": "i'd like to check my card"}))
    latency, requests = await reply_latency(wrong)
    assert latency == pytest.approx(plain, abs=0.05) and requests == 2


@pytest.mark.no_concurrent
@pytest.mark.usefixtures("four_early_starts")
async def test_in_a_session_with_one_early_start_a_turn_a_wrong_guess_costs_nothing() -> None:
    # `max_retries` 1: a guess would take the turn's only early start, and LiveKit could start none
    # on the final words; the reply would start at LiveKit's end of turn (0.5 + 1.0 + 0.3 = 1.8 s).
    # The plugin reads the session's limit through the job and sends no guess.
    one = {"preemptive_generation": {"max_retries": 1}}
    plain, _ = await reply_latency(ScriptedSTT(SPOKEN), **one)
    wrong = wrapper(SPOKEN, FakeAPI(answers={"I'd like to check": "i'd like to check my card"}))
    latency, requests = await reply_latency(wrong, **one)
    assert latency == pytest.approx(plain, abs=0.05) and requests == 1
    counts = next(iter(wrong._streams)).counts
    assert counts["guess_no_spare_start"] == 1 and "guess_sent" not in counts


async def run_in(
    language: str, script: list[tuple], api: FakeAPI
) -> tuple[list[tuple], list[dict]]:
    """wrapped_run with a speech-to-text that says its words are in `language`"""
    w = rabel.STT(
        ScriptedSTT(script, language=language),
        api_key="test",
        base_url="https://api.example",
        http_session=FakeSession(api),  # type: ignore[arg-type]
    )
    out = await collect(w)
    return out, [m for m in api.received if m["type"] == "end_of_turn"]


# -------------------------------------------------- a language other than English
#
# Under LiveKit's default turn detection an early reply is kept only when the final transcript is
# the same string as the early start's, so the guess is written the way the final will be. For
# English that is `final_form`'s rules. For any other language it is the call's own form: how this
# call's final transcripts have been written so far.

FIRST_HI = "\u092e\u0947\u0930\u093e \u0928\u093e\u092e \u0930\u093e\u092e \u0939\u0948\u0964"
HEARD_HI = "\u092e\u0941\u091d\u0947 \u0905\u092a\u0928\u093e \u092c\u0948\u0932\u0947\u0902\u0938"
REST_HI = "\u091a\u0947\u0915 \u0915\u0930\u0928\u093e \u0939\u0948"
SAID_HI = (
    HEARD_HI + " " + REST_HI + "\u0964"
)  # the turn as the speech-to-text writes it, closed with Hindi's own mark
HINDI = [
    ev(0.00, T.START_OF_SPEECH),
    ev(0.05, T.INTERIM_TRANSCRIPT, FIRST_HI[:8], 0.95),
    ev(0.30, T.FINAL_TRANSCRIPT, FIRST_HI),
    ev(0.30, T.END_OF_SPEECH),
    ev(0.45, COMMIT, FIRST_HI),
    ev(0.60, T.START_OF_SPEECH),
    ev(0.65, T.INTERIM_TRANSCRIPT, HEARD_HI, 0.95),
    ev(1.10, T.FINAL_TRANSCRIPT, SAID_HI),
    ev(1.10, T.END_OF_SPEECH),
]


@pytest.mark.parametrize("language, kept", [("hi", True), ("en", False), ("multi", False)])
@pytest.mark.usefixtures("four_early_starts")
async def test_another_language_is_written_as_the_calls_own_finals_were(language, kept) -> None:
    api = FakeAPI(answers={HEARD_HI: HEARD_HI + " " + REST_HI})
    out, ends = await run_in(language, HINDI, api)
    guess = [text for typ, text in out if typ == T.PREFLIGHT_TRANSCRIPT]
    if kept:
        # the call's first final closed with Hindi's own mark, so the guess does, and it is the
        # final's string
        assert guess == [SAID_HI] and ends[-1]["guess"] == "kept"
    else:
        # English, or a speech-to-text that names no one language: the English rules, as before
        assert guess == [HEARD_HI + " " + REST_HI + "."] and ends[-1]["guess"] == "dropped"


def test_the_calls_own_form() -> None:
    from livekit.plugins.rabel._form import CallForm, final_form, written

    form = CallForm()
    # before any final transcript there is nothing to copy: the guess is written as `final_form`
    # writes it
    assert written("Je voudrais", ("un", "billet"), form) == final_form(
        "Je voudrais", ("un", "billet")
    )
    form.final("Je voudrais v\u00e9rifier mon solde.")
    form.final("Pouvez-vous l'emmener \u00e0 l'h\u00f4tel ?")
    # a word as this call wrote it (its apostrophe back), and the turn closed as it closed after the
    # same opening word
    assert written("Pouvez-vous", ("lemmener",), form) == "Pouvez-vous l'emmener ?"
    assert written("Je voudrais", ("un", "billet"), form) == "Je voudrais un billet."
    # an opening word not heard yet: the way most of the call's turns have closed
    form.final("Combien co\u00fbte le billet ?")
    assert written("Quel est", ("le", "prix"), form) == "Quel est le prix ?"
    # a guess that adds nothing (the end bet) is the speech-to-text's own text
    assert written("Je voudrais un billet", (), form) == "Je voudrais un billet"
    # a speech-to-text that writes no capitals and no marks is copied as it is
    plain = CallForm()
    plain.final("mera naam ram hai")
    assert written("", ("mujhe", "balance"), plain) == "mujhe balance"


def test_a_script_without_spaces_gets_none_between_the_added_words() -> None:
    from livekit.plugins.rabel._form import CallForm, written

    # LiveKit's comparison takes kana and ideographs one character at a time, so Bell's added words
    # are single characters; they are written as the call's finals are, with no space between
    ja = CallForm()
    ja.final("\u6b8b\u9ad8\u3092\u78ba\u8a8d\u3057\u305f\u3044\u3067\u3059\u3002")
    # the shown words and the added ones: the final's string exactly
    said = "\u6b8b\u9ad8\u3092\u78ba\u8a8d\u3002"
    assert written("\u6b8b\u9ad8", ("\u3092", "\u78ba", "\u8a8d"), ja) == said
    assert words_of(said) == ("\u6b8b", "\u9ad8", "\u3092", "\u78ba", "\u8a8d")
    # an added word of such a script gets no space after a word of a spaced script either, as
    # Japanese writes it; between two words of a spaced script the space stays
    assert written("ATM", ("\u3067",), ja) == "ATM\u3067\u3002"
    zh = CallForm()
    zh.final("\u6211\u60f3\u67e5\u4f59\u989d\u3002")
    assert written("\u6211\u60f3", ("\u67e5", "\u4f59", "\u989d"), zh) == (
        "\u6211\u60f3\u67e5\u4f59\u989d\u3002"
    )
    fr = CallForm()
    fr.final("Je voudrais un billet.")
    assert written("Je voudrais", ("un", "billet"), fr) == "Je voudrais un billet."


JA_SHOWN = "残高を"
JA_SAID = "残高を確認。"


@pytest.mark.parametrize("language", ["ja", "", "multi"])
@pytest.mark.usefixtures("four_early_starts")
async def test_a_script_without_spaces_is_written_without_them_before_any_final(
    language: str,
) -> None:
    # in the call's first turn there is no final to copy, and a speech-to-text that names no one
    # language is written by the English rules; Bell's added words of a script written without
    # spaces are still joined without them, and closed with the ideographic full stop, not "."
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.05, T.INTERIM_TRANSCRIPT, JA_SHOWN, 0.95),
        ev(0.40, T.FINAL_TRANSCRIPT, JA_SAID),
        ev(0.40, T.END_OF_SPEECH),
    ]
    out, ends = await run_in(language, script, FakeAPI(answers={JA_SHOWN: JA_SAID[:-1]}))
    assert [text for typ, text in out if typ == T.PREFLIGHT_TRANSCRIPT] == [JA_SAID]
    assert ends[-1]["guess"] == "kept"


@pytest.mark.parametrize("language", ["ja", "", "multi"])
@pytest.mark.usefixtures("four_early_starts")
async def test_a_script_without_spaces_is_written_as_the_calls_finals_whatever_language_is_named(
    language: str,
) -> None:
    # a speech-to-text that closes its turns with no mark: from the call's first final on, Bell's
    # added words of a script written without spaces are written as the call's finals are, also
    # where the speech-to-text names no one language
    shown, said = "口座を", "口座を開設"
    script = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.30, T.FINAL_TRANSCRIPT, JA_SAID[:-1]),
        ev(0.30, T.END_OF_SPEECH),
        ev(0.45, COMMIT, JA_SAID[:-1]),
        ev(0.60, T.START_OF_SPEECH),
        ev(0.65, T.INTERIM_TRANSCRIPT, shown, 0.95),
        ev(1.00, T.FINAL_TRANSCRIPT, said),
        ev(1.00, T.END_OF_SPEECH),
    ]
    out, ends = await run_in(language, script, FakeAPI(answers={shown: said}))
    assert [text for typ, text in out if typ == T.PREFLIGHT_TRANSCRIPT] == [said]
    assert ends[-1]["guess"] == "kept"


def test_a_script_without_spaces_before_any_final_and_english_as_before() -> None:
    from livekit.plugins.rabel._form import CallForm, final_form, written

    zh = ("我想", ("查", "余", "额"))
    assert final_form(*zh) == written(*zh, CallForm()) == "我想查余额。"
    # Thai closes a turn with no mark
    th = ("ผม", ("อ", "ย", "า", "ก"))
    assert final_form(*th) == "ผมอยาก"
    # English guesses are written byte for byte as before (the public benchmark is English)
    english = {
        ("I'd like to check", ("my", "balance")): "I'd like to check my balance.",
        ("Can I pay at", ("five", "pm")): "Can I pay at five PM?",
        ("Yes.", ("im", "done")): "Yes. I'm done.",
        ("what's", ("the", "time")): "what's the time?",
        (
            "Yes, and",
            ("i", "want", "to", "pay", "at", "3", "pm"),
        ): "Yes, and I want to pay at 3 PM.",
        ("My card number is 4", ("2", "7")): "My card number is 4 2 7.",
        ("I want", ()): "I want",
        # a name of a script written without spaces in an English sentence: the added words and
        # the shown text they join are not all of that script, so the English rules, as before
        ("I'd like to speak to", ("王", "please")): "I'd like to speak to 王 please.",
        ("My name is", ("田", "中")): "My name is 田 中.",
        ("Is", ("東", "京", "open")): "Is 東 京 open?",
    }
    for (shown, added), said in english.items():
        assert final_form(shown, added) == written(shown, added, CallForm()) == said


@pytest.mark.parametrize("after_a_final", [False, True], ids=["first_turn", "after_a_final"])
@pytest.mark.parametrize("language", ["en", "multi"])
@pytest.mark.usefixtures("four_early_starts")
async def test_english_with_a_name_of_a_script_without_spaces_is_written_by_the_english_rules(
    language: str, after_a_final: bool
) -> None:
    # Bell adds a name of a script written without spaces to an English sentence: the guess is
    # written by the English rules as before, in the call's first turn and after its first final
    said = "I'd like to speak to 王 please."
    first = [
        ev(0.00, T.START_OF_SPEECH),
        ev(0.30, T.FINAL_TRANSCRIPT, "Hello."),
        ev(0.30, T.END_OF_SPEECH),
        ev(0.45, COMMIT, "Hello."),
    ]
    script = [
        *(first if after_a_final else []),
        ev(0.60, T.START_OF_SPEECH),
        ev(0.65, T.INTERIM_TRANSCRIPT, "I'd like to speak to", 0.95),
        ev(1.00, T.FINAL_TRANSCRIPT, said),
        ev(1.00, T.END_OF_SPEECH),
    ]
    api = FakeAPI(answers={"I'd like to speak to": "i'd like to speak to 王 please"})
    out, ends = await run_in(language, script, api)
    assert [text for typ, text in out if typ == T.PREFLIGHT_TRANSCRIPT] == [said]
    assert ends[-1]["guess"] == "kept"


@pytest.mark.parametrize("gap", [" ", ""], ids=["spaced", "unspaced"])
def test_where_two_scripts_meet_the_space_is_written_as_the_calls_finals_write_it(
    gap: str,
) -> None:
    from livekit.plugins.rabel._form import CallForm, written

    # a speech-to-text may or may not put a space where a script without spaces meets a spaced one
    # ("\u6211\u5728\u7528 iphone" or "\u6211\u5728\u7528iphone"); LiveKit compares the final's
    # string, so the guess has the space exactly where this call's finals have had it
    zh = CallForm()
    zh.final(f"\u6211\u5728\u7528{gap}iphone\u3002")
    shown = "\u6211\u60f3\u7528"
    assert written(shown, ("chatgpt",), zh) == f"{shown}{gap}chatgpt\u3002"
    # and from the spaced script back to the one without spaces
    said = f"{shown}{gap}chatgpt{gap}\u5199\u3002"
    assert written(f"{shown}{gap}chatgpt", ("\u5199",), zh) == said


# -------------------------------------------------- the wrapped stream's flush


class FlushedStream(ScriptedStream):
    """A stream that needs a flush to finalize the turn while its STT's capability says none is
    needed, as a FallbackAdapter's stream does when its live provider needs one and another in the
    list does not."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.flushes = 0

    @property
    def manual_flush(self) -> bool:
        return True

    async def _run(self) -> None:
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                self.flushes += 1


class FlushedSTT(ScriptedSTT):
    def __init__(self) -> None:
        super().__init__([])
        self.made: list[FlushedStream] = []

    def stream(
        self, *, language: Any = NOT_GIVEN, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS
    ) -> FlushedStream:
        s = FlushedStream(stt=self, conn_options=conn_options)
        self.made.append(s)
        return s


async def test_the_wrapped_streams_flush_need_is_reported_and_its_flush_passed_on() -> None:
    inner = FlushedSTT()
    assert inner.capabilities.manual_flush is False
    w = rabel.STT(
        inner,
        api_key="test",
        base_url="https://api.example",
        http_session=FakeSession(None),  # type: ignore[arg-type]
    )
    stream = w.stream()
    stream.push_frame(
        rtc.AudioFrame(
            data=b"\x00\x00" * 160, sample_rate=16000, num_channels=1, samples_per_channel=160
        )
    )
    await asyncio.sleep(0.05)
    # LiveKit reads the stream's need before it flushes at the end of a turn
    # (audio_recognition's manual_flush)
    assert stream.manual_flush is True
    stream.flush()
    await asyncio.sleep(0.05)
    assert [s.flushes for s in inner.made] == [1]
    await stream.aclose()


# -------------------------------------------------- the code audit's L4 to L7 and min_chance (1.9.0.4)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10**400], ids=["nan", "inf", "huge"])
async def test_min_chance_not_finite_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        rabel.STT(ScriptedSTT(TURN), api_key="test", min_chance=bad)


@pytest.mark.parametrize("status", [[400], {"a": 1}, "400", None, True])
async def test_an_error_status_that_is_not_an_integer_never_raises(status: Any) -> None:
    from livekit.plugins.rabel import _bell

    c = _bell.BellConnection(url="https://x", api_key="k", hello={}, on_guess=lambda m: None)
    wait = c._wait_after(1, None, {"type": "error", "status": status, "error": "x"}, False)
    assert isinstance(wait, float) and wait > 0
    for i in range(200):
        c._log_refusal({"status": [i] * 50, "error": ["y"] * 50, "message": "m"})
    assert len(c._logged) <= 64 and all(len(k) <= 80 for k in c._logged)


@pytest.mark.usefixtures("four_early_starts")
async def test_a_guess_over_1000_characters_is_dropped_unread() -> None:
    long = "i'd like " + "very " * 250 + "much"
    _, counts, _, _ = await wrapped_run(TURN, FakeAPI(answers={"I'd like": long}))
    assert counts.get("guess_too_long") == 1 and "guess_sent" not in counts


@pytest.mark.usefixtures("four_early_starts")
async def test_livekits_commit_ends_bells_turn_when_the_stt_sends_no_speech_events() -> None:
    # Google's speech-to-text sends no start or end of speech by default
    script = [
        ev(0.05, T.INTERIM_TRANSCRIPT, "I'd like to check", 0.95),
        ev(0.30, T.FINAL_TRANSCRIPT, "I'd like to check my balance."),
        ev(0.40, COMMIT, "I'd like to check my balance."),
        ev(0.65, T.INTERIM_TRANSCRIPT, "and my", 0.95),
        ev(1.20, T.FINAL_TRANSCRIPT, "And my savings please."),
        ev(1.30, COMMIT, "And my savings please."),
    ]
    api = FakeAPI()
    await wrapped_run(script, api)
    kinds = [
        (m["type"], m.get("text")) for m in api.received if m["type"] in ("heard", "end_of_turn")
    ]
    ends = [i for i, k in enumerate(kinds) if k[0] == "end_of_turn"]
    assert len(ends) == 2 and ends[0] < kinds.index(("heard", "and my")), kinds


@pytest.mark.usefixtures("four_early_starts")
async def test_a_reply_livekit_never_committed_stops_holding_guesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the agent's on_user_turn_completed raised StopResponse: LiveKit returned before it added the
    # caller's message, so no commit comes for BEFORE's final
    monkeypatch.setattr(rabel_stt, "_max_endpointing_s", lambda: 0.1)
    monkeypatch.setattr(rabel_stt, "_WAIT_MARGIN_S", 0.0)
    out, counts, _, _ = await wrapped_run(
        [*BEFORE, *AFTER], FakeAPI(answers={"and my": "and my savings please"})
    )
    assert counts.get("livekit_wait_let_go") == 1
    assert "guess_held_while_livekit_waits" not in counts and counts.get("guess_sent") == 1


class _FlakyStream(ScriptedStream):
    # each connection up to the STT's `fails` fails before the stream reads any audio, as
    # Deepgram's does (it connects first, then starts its sender)
    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.attempts = 0

    async def _run(self) -> None:
        self.attempts += 1
        if self.attempts <= self._stt.fails:  # type: ignore[attr-defined]
            await asyncio.sleep(0.05)  # connecting, while the caller's audio queues
            raise APIConnectionError("the provider is down")
        await super()._run()


class _RecordingSTT(ScriptedSTT):
    def __init__(self, script: list[tuple], fails: int = 0) -> None:
        super().__init__(script)
        self.opened: list[Any] = []
        self.fails = fails

    def stream(
        self, *, language: Any = NOT_GIVEN, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS
    ) -> ScriptedStream:
        self.opened.append(conn_options)
        return _FlakyStream(stt=self, conn_options=conn_options)


def _wrapped(inner: stt.STT) -> rabel.STT:
    return rabel.STT(
        inner,
        api_key="test",
        base_url="https://api.example",
        http_session=FakeSession(FakeAPI()),  # type: ignore[arg-type]
    )


@pytest.mark.usefixtures("four_early_starts")
async def test_the_inner_stream_retries_in_place_and_each_error_reaches_livekit() -> None:
    # the inner stream retries under the session's conn_options, on the audio it has queued; its
    # error reaches LiveKit (and a FallbackAdapter around the wrapper) on the wrapper, once
    inner = _RecordingSTT(TURN, fails=1)
    w = _wrapped(inner)
    errors: list[Any] = []
    w.on("error", errors.append)
    out = await collect(w, settle=3.5)
    assert len(inner.opened) == 1
    assert inner.opened[0].max_retry == DEFAULT_API_CONNECT_OPTIONS.max_retry
    assert inner.opened[0].timeout == DEFAULT_API_CONNECT_OPTIONS.timeout
    assert len(errors) == 1 and errors[0].recoverable
    # the one audio frame was queued in the inner stream while its first connection failed
    assert (T.FINAL_TRANSCRIPT, "I'd like to check my balance.") in out


class _CountingStream(stt.RecognizeStream):
    # fails its first connection before reading any audio, then counts the frames it gets
    received = 0
    attempts = 0

    async def _run(self) -> None:
        _CountingStream.attempts += 1
        if _CountingStream.attempts == 1:
            await asyncio.sleep(0.1)
            raise APIConnectionError("timed out connecting")
        async for f in self._input_ch:
            if isinstance(f, rtc.AudioFrame):
                _CountingStream.received += 1
                if _CountingStream.received == 5:
                    data = stt.SpeechData(language=LanguageCode("en"), text="check my balance")
                    self._event_ch.send_nowait(
                        stt.SpeechEvent(type=T.FINAL_TRANSCRIPT, alternatives=[data])
                    )


class _CountingSTT(ScriptedSTT):
    def stream(
        self, *, language: Any = NOT_GIVEN, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS
    ) -> stt.RecognizeStream:
        return _CountingStream(stt=self, conn_options=conn_options)


def _frame() -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=bytes(320), sample_rate=16000, num_channels=1, samples_per_channel=160
    )


async def test_audio_sent_while_the_connection_fails_reaches_the_retry() -> None:
    # the caller says "check my balance" while the provider's connection opens; that attempt
    # fails and the retry succeeds: every frame sent before the failure reaches the retry
    _CountingStream.received = _CountingStream.attempts = 0
    w = _wrapped(_CountingSTT(TURN))
    s = w.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.05, timeout=5))
    for _ in range(5):  # all queued before the first connection fails
        s.push_frame(_frame())
    out: list[tuple] = []

    async def read() -> None:
        async for e in s:
            out.append((e.type, e.alternatives[0].text if e.alternatives else None))
            if e.type == T.FINAL_TRANSCRIPT:
                return

    await asyncio.wait_for(read(), 5)
    await s.aclose()
    assert _CountingStream.attempts == 2 and _CountingStream.received == 5
    assert out[-1] == (T.FINAL_TRANSCRIPT, "check my balance")


async def test_when_every_retry_fails_livekit_hears_each_once_and_the_stream_ends() -> None:
    inner = _RecordingSTT(TURN, fails=10)
    w = _wrapped(inner)
    errors: list[Any] = []
    w.on("error", errors.append)
    s = w.stream(conn_options=APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5))
    s.push_frame(_frame())
    with pytest.raises(APIConnectionError):
        async for _ in s:
            pass
    await s.aclose()
    assert len(inner.opened) == 1
    assert [e.recoverable for e in errors] == [True, True, False]  # two retried, one final


class _SingleAttemptSTT(_RecordingSTT):
    # a provider that makes one attempt whatever the session asks, as Sarvam's realtime stream and
    # Gnani's do (`max_retry` forced to 0: a retry would open a new session and lose the audio sent)
    def stream(
        self, *, language: Any = NOT_GIVEN, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS
    ) -> ScriptedStream:
        return super().stream(
            language=language, conn_options=dataclasses.replace(conn_options, max_retry=0)
        )


async def _fail_once_through(s: stt.RecognizeStream) -> None:
    s.push_frame(_frame())
    with pytest.raises(APIConnectionError):
        async for _ in s:
            pass
    await s.aclose()


async def test_a_single_attempt_provider_fails_as_it_does_without_the_wrapper() -> None:
    # the wrapper keeps the provider's own choice of attempts: the session's max_retry=2 gives one
    # attempt and one final error, as the provider alone gives, and no retry of the wrapper's
    opts = APIConnectOptions(max_retry=2, retry_interval=0.01, timeout=5)

    alone = _SingleAttemptSTT(TURN, fails=10)
    alone_errors: list[Any] = []
    alone.on("error", alone_errors.append)
    await _fail_once_through(alone.stream(conn_options=opts))

    inner = _SingleAttemptSTT(TURN, fails=10)
    w = _wrapped(inner)
    errors: list[Any] = []
    w.on("error", errors.append)
    await _fail_once_through(w.stream(conn_options=opts))

    assert [e.recoverable for e in alone_errors] == [False]
    assert [e.recoverable for e in errors] == [False]
    assert len(inner.opened) == 1 and inner.opened[0].max_retry == 0
