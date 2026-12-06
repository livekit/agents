"""The Getaway example (`examples/getaway`) run unmodified with its own models on every agent: a
concierge reached on a call or in text, a flight desk and a hotel desk, each charging through a
shared payments desk. Speech is tones, the models go through LiveKit Inference, the call
crosses a local SFU and every agent keeps its records in local SQLite.

A journey passes when the application did the business, read from its own store (bookings
made, charges taken, tasks ended), and the person heard or read a reference the application
generated. The person's lines are fixed phrases; whatever the concierge asks is answered from
one table of facts. A real model varies: run the file several times and count passes.

    uv run --no-sync --env-file .env pytest tests/e2e/test_delegation_getaway_live_models.py \
        --e2e --live-models -n 4
"""

from __future__ import annotations

import asyncio
import datetime
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from a2a.types.a2a_pb2 import TaskState

from livekit.agents._generated.public_a2a import AgentClient
from livekit.agents.a2a import AgentThreadGrant, Credentials
from livekit.agents.storage import SQLiteStorage, Thread

from .framework.app import E2E, ROOT, RunningApp
from .framework.models import live_model_environment
from .framework.providers import Providers
from .framework.voice import VoiceClient

pytestmark = [pytest.mark.live_models, pytest.mark.timeout(600)]

EXAMPLE = ROOT / "examples" / "getaway"
JOURNEY_SECONDS = 360.0  # from the person's first words to the last outcome
SILENCE_SECONDS = 90.0  # a conversation where nothing reaches the person this long has stalled
REPLY_SECONDS = 25.0  # the concierge answers a side question within this
DESKS = ("flights", "hotels", "payments")
CALL, TEXT = "call", "text"

LEAVE = datetime.date.today() + datetime.timedelta(days=40)
BACK = LEAVE + datetime.timedelta(days=3)
DATES = f"out on {LEAVE:%B} {LEAVE.day} and back on {BACK:%B} {BACK.day}"

FLIGHT = "I need a flight to Lisbon."
FLIGHT_AND_HOTEL = "I need a flight and a hotel in Lisbon."
TRIP = f"From Boston, {DATES}, two of us."
TRIP_FOR_THREE = f"From Boston, {DATES}, three of us."
STAY = f"Checking in on {LEAVE:%B} {LEAVE.day} for three nights, two guests."
CHANGE = "Actually, make it three of us."
NO_HOTEL = "Never mind the hotel, we'll stay with friends."
SIDE = "Sorry, who am I speaking with?"
CHEAPEST = "The cheapest, please."

# what the person answers, by the words of what was asked; the first row that matches wins
FACTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        (
            "yes or no",
            "confirm",
            "correct",
            "is that right",
            "go ahead",
            "sound right",
            "a yes",
            "to be sure",
            "may i charge",
            "double-check",
            "still what",
            "like me to book",
            "shall i book",
            "proceed",
        ),
        "Yes.",
    ),
    (("card", "amex"), "The Visa."),
    (
        (
            "which one",
            "which would",
            "either",
            "one of th",
            "prefer",
            "option",
            "cheapest",
            "$",
            "dollar",
        ),
        CHEAPEST,
    ),
    (("anything else",), "No, thank you."),
    (("check in", "check-in", "checking in", "night", "guest", "room", "stay"), STAY),
    (("from", "city", "when", "day", "date", "how many", "travel", "return", "fly", "leav"), TRIP),
    (("also", "as well", "need a hotel"), "No, thank you."),
    (("name",), "Alex Morgan."),
)
PHRASES = {
    300 + 200 * index: text
    for index, text in enumerate(
        dict.fromkeys(
            [FLIGHT, FLIGHT_AND_HOTEL, TRIP_FOR_THREE, CHANGE, NO_HOTEL, SIDE]
            + [answer for _, answer in FACTS]
        )
    )
}
PAYMENT_CODE = re.compile(r"the payment code is (PAY-\d+-\d{4})")
FLIGHT_BOOKED = re.compile(r"^booked (\w+) (\w+) for (\d+),")
HOTEL_BOOKED = re.compile(r"^booked (?:The )?(.+?), \d+ room")
# a model may report a booking without its name: "you're all set, you'll depart Boston on ..."
BOOKING_WORDS = {"flights": {"flight", "depart", "ticket"}, "hotels": {"hotel", "room", "stay"}}
ENDED = {"completed", "failed", "canceled", "rejected"}


@dataclass(frozen=True)
class Records:
    """What the application did, from its own store: per partition (the concierge's `default`
    and each desk's), its tool outputs, the messages it received and its A2A tasks' states."""

    outputs: dict[str, list[str]]
    received: dict[str, list[str]]
    states: dict[str, list[str]]

    def bookings(self, desk: str) -> list[str]:
        return [output for output in self.outputs[desk] if output.startswith("booked ")]

    @property
    def charges(self) -> list[str]:
        return [
            code for output in self.outputs["payments"] for code in PAYMENT_CODE.findall(output)
        ]

    def references(self, desk: str) -> set[str]:
        """What names the desk's bookings to the person: the airline and flight or the hotel,
        or a plain word for what was booked."""
        pattern = FLIGHT_BOOKED if desk == "flights" else HOTEL_BOOKED
        matches = [pattern.match(booking) for booking in self.bookings(desk)]
        names = {name.lower() for m in matches if m for name in m.groups()[:2]}
        return names | BOOKING_WORDS[desk] if names else names


@dataclass(frozen=True)
class Perceived:
    """Something the person heard or read, with the booking references known at that moment."""

    at: float
    channel: str
    text: str
    known: frozenset[str]

    @property
    def offers(self) -> bool:
        """Fares or rooms to pick from, asked for or only stated."""
        lowered = self.text.lower()
        prices = lowered.count("$") + lowered.count("dollar")
        several = any(word in lowered for word in (" or ", "option", "another"))
        # spoken fares may carry no currency at all: "a few options ... 420 or 680 for two"
        listed = "option" in lowered and " or " in lowered
        return prices > 1 or bool(prices and several) or listed or "cheapest" in lowered

    @property
    def asks(self) -> bool:
        return "?" in self.text or self.offers


@dataclass
class Person:
    """The traveler on the example's thread: hears the call and reads every text reply, and
    answers what the concierge asks from `FACTS`."""

    app: RunningApp
    thread: str
    started: float = field(default_factory=time.monotonic)
    active: float = field(default_factory=time.monotonic)  # when the person last spoke or perceived
    timeline: list[str] = field(default_factory=list)
    perceived: list[Perceived] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    revised: dict[str, str] = field(default_factory=dict)
    caller: VoiceClient | None = None
    client: AgentClient | None = None
    _arrived: asyncio.Queue[tuple[str, str]] = field(default_factory=asyncio.Queue)
    _following: list[asyncio.Task[None]] = field(default_factory=list)

    def note(self, line: str) -> None:
        self.timeline.append(f"{time.monotonic() - self.started:7.2f}  {line}")

    async def records(self) -> Records:
        storage = SQLiteStorage(
            directory=Path(self.app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default"
        )
        outputs: dict[str, list[str]] = {}
        received: dict[str, list[str]] = {}
        states: dict[str, list[str]] = {}
        try:
            thread = Thread(storage, self.thread)
            for desk in ("default", *DESKS):
                partition = thread.partition(desk)
                items = (await partition.history()).items
                outputs[desk] = [
                    item.output for item in items if item.type == "function_call_output"
                ]
                received[desk] = [
                    item.text_content or ""
                    for item in items
                    if item.type == "message" and item.role == "user"
                ]
                states[desk] = [record.status for record in await partition.tasks()]
        finally:
            await storage.aclose()
        return Records(outputs, received, states)

    @asynccontextmanager
    async def call(self, e2e: E2E) -> AsyncIterator[None]:
        """On the call from its greeting; speech the person makes in the first 3 s after the
        concierge first speaks is not taken, as the example keeps its echo-cancellation warmup."""
        async with e2e.voice_client(self.app, phrases=PHRASES, thread_id=self.thread) as caller:
            self.caller = caller

            async def listen() -> None:
                while True:
                    try:
                        speech = await caller.hear()
                    except TimeoutError:
                        continue
                    if speech.text.strip():
                        self._arrived.put_nowait((CALL, speech.text))

            self._following.append(asyncio.ensure_future(listen()))
            greeting = await self.perceive(30, "the concierge never greeted the person")
            self.note(f"(greeting: {greeting.text!r})")
            await asyncio.sleep(3)
            try:
                yield
            finally:
                self.caller = None

    @asynccontextmanager
    async def chat(self) -> AsyncIterator[None]:
        grant = AgentThreadGrant(thread_ids=[self.thread], read=True, write=True)
        token = Credentials(
            self.app.env["LIVEKIT_API_KEY"], self.app.env["LIVEKIT_API_SECRET"]
        ).thread_grant_token(grant)
        self.client = AgentClient(self.app.endpoint("frontend"), token=token)
        try:
            yield
        finally:
            await self.client.aclose()

    async def say(self, text: str, channel: str = CALL) -> None:
        self.said.append(text)
        self.active = time.monotonic()
        self.note(f"person {'says' if channel == CALL else 'types'} {text!r}")
        if channel == CALL:
            assert self.caller is not None, "the person is not on the call"
            await self.caller.say(text)
            await self.caller.source.wait_for_playout()
            return
        assert self.client is not None, "the person has no chat"
        reply = await self.client.send(text, thread_id=self.thread)

        async def follow() -> None:
            try:
                async for update in reply:
                    readable = update.progress or update.state not in (
                        TaskState.TASK_STATE_SUBMITTED,
                        TaskState.TASK_STATE_WORKING,
                    )
                    if update.text and readable:
                        self._arrived.put_nowait((TEXT, update.text))
            except Exception as error:
                self.note(f"the reply to {text!r} broke: {error}")
            finally:
                await reply.aclose()

        self._following.append(asyncio.ensure_future(follow()))

    async def perceive(self, timeout: float, failure: str) -> Perceived:
        """The next thing the person hears or reads, within `timeout` seconds."""
        try:
            channel, text = await asyncio.wait_for(self._arrived.get(), timeout)
        except TimeoutError:
            raise AssertionError(failure) from None
        records = await self.records()
        known = frozenset(records.references("flights") | records.references("hotels"))
        perceived = Perceived(time.monotonic(), channel, text, known)
        self.perceived.append(perceived)
        self.active = perceived.at
        self.note(f"person {'hears' if channel == CALL else 'reads'} {text!r}")
        return perceived

    def answer(self, asked: str) -> str | None:
        # a question follows whatever news came before it: answer the question alone
        lowered = re.split(r"(?<=[.!])\s+", asked.lower().rsplit("?", 1)[0])[-1]
        for words, answer in FACTS:
            if any(word in lowered for word in words):
                return self.revised.get(answer, answer)
        return None

    def heard_about(self, desk: str, records: Records) -> bool:
        """The person heard or read of the desk's booking once the store held it."""
        names = records.references(desk)
        return any(n in p.known and n in p.text.lower() for p in self.perceived for n in names)

    async def converse(self, until: Callable[[Records], bool], what: str) -> Records:
        """Answer each question the person hears or reads, on its channel, until the
        application's records show `until`."""
        while not until(records := await self.records()):
            if time.monotonic() > self.started + JOURNEY_SECONDS:
                raise AssertionError(f"{what} did not happen within {JOURNEY_SECONDS} s")
            if time.monotonic() > self.active + SILENCE_SECONDS:
                raise AssertionError(
                    f"{what} did not happen; all was quiet for {SILENCE_SECONDS} s"
                )
            try:
                latest = await self.perceive(2, "")
            except AssertionError:
                continue
            # the concierge may go on speaking: answer its last question once it pauses
            while True:
                try:
                    following = await self.perceive(1, "")
                except AssertionError:
                    break
                if following.asks or not latest.asks:
                    latest = following
            answer = self.answer(latest.text) if "?" in latest.text else None
            if answer is None and latest.offers:
                # an offer stated without a question, or before other news, is still picked from
                answer = self.revised.get(CHEAPEST, CHEAPEST)
            if answer is not None:
                await self.say(answer, latest.channel)
        return records

    async def aclose(self) -> None:
        for following in self._following:
            following.cancel()
        await asyncio.gather(*self._following, return_exceptions=True)

    async def write(self, directory: Path) -> None:
        """The journey and every partition's history, for reading a failure."""
        storage = SQLiteStorage(
            directory=Path(self.app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default"
        )
        histories: dict[str, object] = {}
        try:
            thread = Thread(storage, self.thread)
            for key in ("default", *DESKS):
                partition = thread.partition(key)
                histories[key] = {
                    "history": (await partition.history()).to_dict(),
                    "tasks": [
                        {"id": r.task_id, "status": r.status} for r in await partition.tasks()
                    ],
                }
        finally:
            await storage.aclose()
        journey = {"thread": self.thread, "timeline": self.timeline, "partitions": histories}
        (directory / "journey.json").write_text(json.dumps(journey, indent=1, default=str))


@pytest.fixture
async def person(e2e: E2E) -> AsyncIterator[Person]:
    """The example on a new thread of its own store, its text door sharing the call's
    conversation."""
    app = await e2e.start_app(
        "main",
        voice=True,
        path=EXAMPLE,
        providers=Providers("", {"phrases": PHRASES}, live_models=True),
        env={
            **live_model_environment(),
            # the development node's WebTransport identity is self-signed
            "LIVEKIT_WORKER_INSECURE": "1",
            "GETAWAY_TEXT_PARTITION": "default",
            # the example loads the repository's .env; these keep it a local worker
            "LIVEKIT_THREAD_API_PORT": "0",
            "LIVEKIT_AGENT_DEPLOYMENT": "",
        },
    )
    storage = SQLiteStorage(directory=Path(app.env["LIVEKIT_AGENT_THREADS_DIR"]) / "default")
    try:
        thread = (await storage.threads.create_thread(scope="e2e")).thread_id
    finally:
        await storage.aclose()
    person = Person(app, thread)
    try:
        yield person
    finally:
        await person.aclose()
        await person.write(app.directory)
        print("\n".join(person.timeline))


def booked(*desks: str, person: Person) -> Callable[[Records], bool]:
    return lambda r: all(r.bookings(d) and person.heard_about(d, r) for d in desks)


def unfinished(records: Records, desk: str) -> list[str]:
    return [state for state in records.states[desk] if state not in ENDED]


async def test_a_flight_is_booked_and_paid_on_a_call(e2e: E2E, person: Person) -> None:
    async with person.call(e2e):
        await person.say(FLIGHT)
        records = await person.converse(booked("flights", person=person), "the flight booking")
    assert len(records.bookings("flights")) == 1
    assert len(records.charges) == 1, f"one charge for one booking, not {records.charges}"
    assert any(records.charges[0] in p.text for p in person.perceived), "the receipt never arrived"
    assert records.bookings("hotels") == [] and unfinished(records, "flights") == []


async def test_a_flight_and_a_hotel_are_booked_and_paid_on_a_call(e2e: E2E, person: Person) -> None:
    async with person.call(e2e):
        await person.say(FLIGHT_AND_HOTEL)
        records = await person.converse(
            booked("flights", "hotels", person=person), "the flight and hotel bookings"
        )
    assert len(records.bookings("flights")) == 1 and len(records.bookings("hotels")) == 1
    assert len(records.charges) == 2, f"one charge per booking, not {records.charges}"
    for code in records.charges:
        assert any(code in p.text for p in person.perceived), f"the receipt {code} never arrived"


async def test_a_change_while_the_flight_desk_works_reaches_the_booking(
    e2e: E2E, person: Person
) -> None:
    async with person.call(e2e):
        await person.say(FLIGHT)
        await person.converse(
            lambda r: "working" in r.states["flights"],
            "the flight desk working on the trip",
        )
        person.revised[TRIP] = TRIP_FOR_THREE
        await person.say(CHANGE)
        records = await person.converse(booked("flights", person=person), "the flight booking")
    [booking] = records.bookings("flights")
    match = FLIGHT_BOOKED.match(booking)
    assert match is not None and match.group(3) == "3", f"the change never reached {booking!r}"
    assert len(records.charges) == 1, f"one charge for one booking, not {records.charges}"


async def test_canceling_the_hotel_leaves_the_flight_to_be_booked(e2e: E2E, person: Person) -> None:
    async with person.call(e2e):
        await person.say(FLIGHT_AND_HOTEL)
        await person.converse(
            lambda r: "working" in r.states["hotels"],
            "the hotel desk working on the stay",
        )
        person.revised[STAY] = NO_HOTEL
        await person.say(NO_HOTEL)
        records = await person.converse(booked("flights", person=person), "the flight booking")
    assert records.bookings("hotels") == [], "the canceled hotel was booked"
    assert len(records.charges) == 1, f"only the flight is charged, not {records.charges}"
    assert unfinished(records, "hotels") == [], f"hotel tasks left open: {records.states['hotels']}"


async def test_a_side_question_while_the_flight_desk_works_is_answered(
    e2e: E2E, person: Person
) -> None:
    async with person.call(e2e):
        await person.say(FLIGHT)
        await person.converse(
            lambda r: "working" in r.states["flights"],
            "the flight desk working on the trip",
        )
        await person.say(SIDE)
        await person.perceive(REPLY_SECONDS, "nothing answered the side question")
        records = await person.converse(booked("flights", person=person), "the flight booking")
    assert all(SIDE not in records.received[desk] for desk in DESKS), "a desk got the side question"
    assert len(records.bookings("flights")) == 1 and len(records.charges) == 1


async def test_a_flight_is_booked_and_paid_in_text(person: Person) -> None:
    async with person.chat():
        await person.say(FLIGHT, TEXT)
        records = await person.converse(booked("flights", person=person), "the flight booking")
    assert len(records.bookings("flights")) == 1
    assert len(records.charges) == 1, f"one charge for one booking, not {records.charges}"
    assert any(records.charges[0] in p.text for p in person.perceived), "the receipt never arrived"


async def test_a_question_heard_on_the_call_is_answered_in_text(e2e: E2E, person: Person) -> None:
    async with person.call(e2e), person.chat():
        await person.say(FLIGHT)
        while not (asked := await person.perceive(SILENCE_SECONDS, "no question arrived")).asks:
            pass
        answer = person.answer(asked.text)
        assert answer is not None, f"the facts have no answer to {asked.text!r}"
        await person.say(answer, TEXT)
        records = await person.converse(booked("flights", person=person), "the flight booking")
    assert answer in records.received["default"], (
        "the typed answer never joined the call's conversation"
    )
    assert len(records.bookings("flights")) == 1 and len(records.charges) == 1
