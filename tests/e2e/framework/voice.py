"""A real room caller. The providers are deterministic; audio still crosses the SFU."""

from __future__ import annotations

import asyncio
import bisect
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from livekit import api, rtc
from livekit.agents._generated.types import ATTRIBUTE_AGENT_NAME, ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID

from ..resources import finish_cleanup
from .app import WAIT_SECONDS, ActorFailure, RunningApp, Timeline
from .media import PHRASES, Heard, hearing, next_transcription, read_transcriptions, speak

SPEECH_SECONDS = 0.8  # how long the person's tone for any words plays (`media.speak`)


@dataclass(frozen=True)
class ReceivedSpeech:
    """An utterance as the person received it: its transcript, how many seconds of its audio
    arrived, when its first audio frame arrived and when the step that read it ended (monotonic
    seconds), and its segment ID. The receiver cannot tell whether it was cut: the transcript
    stream closes final either way."""

    text: str
    audio_seconds: float
    ended_at: float
    segment_id: str
    started_at: float


class VoiceClient:
    """The person on a call. Each step waits on the test's timeline, at most 20 s and no longer
    than an actor's failure, and writes what the person heard to it."""

    def __init__(
        self,
        room: rtc.Room,
        source: rtc.AudioSource,
        agent: rtc.RemoteParticipant,
        audio: Heard,
        phrases: Mapping[int, str],
        timeline: Timeline,
    ) -> None:
        self.room, self.source, self.agent = room, source, agent
        self.audio, self.phrases, self.timeline = audio, phrases, timeline
        # every utterance the person received, in order: whole once `hear` read it, or as far as
        # a `Hearing` read it, including one a step passed over
        self.heard: list[ReceivedSpeech] = []
        self.spoke: list[tuple[float, float]] = []  # when each of the person's tones played
        self._transcriptions = read_transcriptions(room)
        self._audio_position = 0

    def passes_over(self, words: str) -> bool:
        """Whether an utterance whose words so far are `words` is one the person passes over:
        `hear` and `hearing` skip it, and `heard` keeps it."""
        return False

    async def say(self, text: str) -> None:
        """Speak `text` and return once its audio played."""
        started = time.monotonic()
        self.spoke.append((started, started + SPEECH_SECONDS))
        await speak(self.source, text, phrases=self.phrases)
        await self.source.wait_for_playout()

    @asynccontextmanager
    async def speaking(self, text: str) -> AsyncIterator[None]:
        """The block runs while the person says `text`, from a quarter into their words."""
        saying = asyncio.ensure_future(VoiceClient.say(self, text))
        try:
            await asyncio.sleep(SPEECH_SECONDS / 4)
            yield
        finally:
            await saying

    async def speech_started(self) -> float:
        """The next unconsumed utterance's first actual audio frame at the receiver."""

        async def started() -> None:
            while len(self.audio.tone_at) == self._audio_position:
                await asyncio.sleep(0.01)

        await self.timeline.bounded(started(), "no audio of the agent arrived")
        return self.audio.tone_at[self._audio_position]

    async def hear(self) -> str:
        """The next utterance's text, once the person read all of it and received its audio;
        the details are in `heard`."""
        while True:
            hearing = await self.timeline.bounded(self._opened(), "the person heard nothing")
            await self.timeline.bounded(hearing._read(lambda: False), "the person heard nothing")
            await hearing._received()
            if hearing.text.strip() and self.passes_over(hearing.text.strip()):
                self.timeline.add("person", f"hears {hearing.text!r} (passed over)")
                continue
            self.timeline.add("person", f"hears {hearing.text!r}")
            return hearing.text

    async def hearing(self, *, within: float = WAIT_SECONDS) -> Hearing:
        """The next utterance as its first words arrive, which must start within `within`
        seconds; `heard(words)` reads on."""
        deadline = time.monotonic() + within
        while True:
            hearing = await self.timeline.bounded(
                self._opened(),
                "the person heard nothing start",
                timeout=round(max(0.0, deadline - time.monotonic()), 1),
            )
            if not await hearing._passed_over():
                self.timeline.add("person", f"starts hearing {hearing.text!r}")
                return hearing
            self.timeline.add("person", f"hears {hearing.text!r} (passed over)")

    async def hears_nothing(self, seconds: float) -> None:
        """Nothing plays that the person has not read yet, up to `seconds` from now: the window a
        negative assertion needs. Speech that started earlier counts, so none goes unnoticed."""
        try:
            hearing = await self.timeline.bounded(self._opened(), "", timeout=seconds)
        except ActorFailure:
            raise
        except AssertionError:
            self.timeline.add("person", f"heard nothing for {seconds} s")
            return
        await hearing._passed_over()
        raise AssertionError(f"the person heard {hearing.text!r} within {seconds} s")

    def talked_over(self) -> list[float]:
        """When the person heard the agent while one of their own tones played."""
        return [at for at in self.audio.tone_at for start, end in self.spoke if start < at < end]

    async def _opened(self) -> Hearing:
        attributes, reader = await next_transcription(
            self._transcriptions, self.agent.identity, timeout=None
        )
        return Hearing(self, reader, attributes.get(ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID, ""))

    async def _received(self, reader: rtc.TextStreamReader) -> tuple[float, float]:
        """Waits until the person received audio of this utterance; returns how many seconds of
        it, and when its first frame arrived."""
        # a transcript alone proves nothing: audio must arrive after the utterance's stream opened
        began = reader.info.timestamp / 1000 - (time.time() - time.monotonic())
        tone_at = self.audio.tone_at
        while not tone_at or tone_at[-1] < began:
            await asyncio.sleep(0.01)
        self._audio_position = len(tone_at)
        first = bisect.bisect_left(tone_at, began)
        return (len(tone_at) - first) / 100, tone_at[first]


class Hearing:
    """An utterance as it plays: its transcript is paced to the audio the person receives."""

    def __init__(self, client: VoiceClient, reader: rtc.TextStreamReader, segment_id: str) -> None:
        self.client, self.reader, self.segment_id = client, reader, segment_id
        self.text = ""
        self._recorded: int | None = None  # its entry in the client's `heard`

    async def heard(self, words: str) -> None:
        """Returns once the person has heard `words` of it: the moment to cut in."""
        await self.client.timeline.bounded(
            self._read(lambda: words in self.text), f"the person never heard {words!r}"
        )
        if words not in self.text:
            raise AssertionError(f"the utterance ended at {self.text!r} before {words!r}")
        await self._received()
        self.client.timeline.add("person", f"has heard {self.text!r}")

    async def _passed_over(self) -> bool:
        """Reads it while it could be one the person passes over, and says whether it is."""
        await self.client.timeline.bounded(
            self._read(
                lambda: bool(self.text.strip()) and not self.client.passes_over(self.text.strip())
            ),
            "the person heard nothing",
        )
        await self._received()
        return bool(self.text.strip()) and self.client.passes_over(self.text.strip())

    async def _read(self, enough: Callable[[], bool]) -> None:
        """Reads its transcript until `enough()` or its end."""
        if enough():
            return
        async for chunk in self.reader:
            self.text += chunk
            if enough():
                return

    async def _received(self) -> None:
        """Waits for its audio, and records it in the client's `heard` as far as it was read."""
        seconds, started = await self.client.timeline.bounded(
            self.client._received(self.reader),
            f"the person heard {self.text!r} but none of its audio",
        )
        speech = ReceivedSpeech(self.text, seconds, time.monotonic(), self.segment_id, started)
        if self._recorded is None:
            self._recorded = len(self.client.heard)
            self.client.heard.append(speech)
        else:
            self.client.heard[self._recorded] = speech


@asynccontextmanager
async def connected_voice(
    app: RunningApp,
    timeline: Timeline,
    *,
    phrases: Mapping[int, str] = PHRASES,
    thread_id: str = "",
    client: Callable[..., VoiceClient] = VoiceClient,
) -> AsyncIterator[VoiceClient]:
    if not app.voice:
        raise ValueError("start the application with voice=True")
    name = "e2e-" + uuid.uuid4().hex
    token = (
        api.AccessToken(app.env["LIVEKIT_API_KEY"], app.env["LIVEKIT_API_SECRET"])
        .with_identity("caller")
        .with_grants(api.VideoGrants(room_join=True, room=name))
        .with_room_config(
            api.RoomConfiguration(
                agents=[api.RoomAgentDispatch(agent_name=app.agent_name, thread_id=thread_id)]
            )
        )
        .to_jwt()
    )
    room = rtc.Room()
    stack = AsyncExitStack()
    try:
        await room.connect(app.env["LIVEKIT_URL"], token)
        # Own the source before the next await, including failed publication or registration.
        source = rtc.AudioSource(48000, 1)
        stack.push_async_callback(source.aclose)
        track = rtc.LocalAudioTrack.create_audio_track("microphone", source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        async with asyncio.timeout(20):
            while not (
                agents := [
                    p
                    for p in room.remote_participants.values()
                    # a project may dispatch other agents into every room
                    if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_AGENT
                    and p.attributes.get(ATTRIBUTE_AGENT_NAME) == app.agent_name
                    and "lk.publish_on_behalf" not in p.attributes
                    and p.state == rtc.ParticipantState.PARTICIPANT_STATE_ACTIVE
                ]
            ):
                await asyncio.sleep(0.01)
        agent = agents[0]
        audio = await stack.enter_async_context(hearing(agent))
        caller = client(room, source, agent, audio, phrases, timeline)
        async with asyncio.timeout(20):
            while agent.attributes.get("lk.agent.state") != "listening":
                await asyncio.sleep(0.01)
        yield caller
    finally:

        async def close() -> None:
            try:
                await stack.aclose()
            finally:
                await room.disconnect()

        await finish_cleanup(close())
