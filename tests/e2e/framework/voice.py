"""A real room caller. The providers are deterministic; audio still crosses the SFU."""

from __future__ import annotations

import asyncio
import bisect
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from livekit import api, rtc
from livekit.agents._generated.types import ATTRIBUTE_AGENT_NAME, ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID

from ..resources import finish_cleanup
from .app import RunningApp
from .media import PHRASES, Heard, hearing, next_transcription, read_transcriptions, speak


@dataclass(frozen=True)
class ReceivedSpeech:
    text: str
    audio_seconds: float
    ended_at: float
    segment_id: str


class VoiceClient:
    def __init__(
        self,
        room: rtc.Room,
        source: rtc.AudioSource,
        agent: rtc.RemoteParticipant,
        heard: Heard,
        phrases: Mapping[int, str],
    ) -> None:
        self.room, self.source, self.agent = room, source, agent
        self.heard, self.phrases = heard, phrases
        self._transcriptions = read_transcriptions(room)
        self._audio_position = 0

    async def say(self, text: str) -> None:
        await speak(self.source, text, phrases=self.phrases)

    async def speech_started(self) -> float:
        """The next unconsumed utterance's first actual audio frame at the receiver."""
        async with asyncio.timeout(15):
            while len(self.heard.tone_at) == self._audio_position:
                await asyncio.sleep(0.01)
        return self.heard.tone_at[self._audio_position]

    async def hearing(self) -> Hearing:
        """The next utterance while it plays, so the person can cut in partway."""
        _, reader = await next_transcription(self._transcriptions, self.agent.identity)
        return Hearing(self, reader)

    async def hear(self) -> ReceivedSpeech:
        attributes, reader = await next_transcription(self._transcriptions, self.agent.identity)
        text = await reader.read_all()
        seconds = await self._received(reader)
        return ReceivedSpeech(
            text, seconds, time.monotonic(), attributes.get(ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID, "")
        )

    async def _received(self, reader: rtc.TextStreamReader) -> float:
        """Waits until the person received audio of this utterance, and returns how many seconds."""
        # a transcript alone proves nothing: audio must arrive after the utterance's stream opened
        began = reader.info.timestamp / 1000 - (time.time() - time.monotonic())
        tone_at = self.heard.tone_at
        async with asyncio.timeout(15):
            while not tone_at or tone_at[-1] < began:
                await asyncio.sleep(0.01)
        self._audio_position = len(tone_at)
        return (len(tone_at) - bisect.bisect_left(tone_at, began)) / 100


class Hearing:
    """An utterance as it plays: its transcript is paced to the audio the person receives."""

    def __init__(self, client: VoiceClient, reader: rtc.TextStreamReader) -> None:
        self.client, self.reader = client, reader
        self.text = ""

    async def heard(self, words: str) -> None:
        """Returns once the person has heard `words` of it; the next utterance comes after."""
        async with asyncio.timeout(15):
            if words not in self.text:
                async for chunk in self.reader:
                    self.text += chunk
                    if words in self.text:
                        break
            if words not in self.text:
                raise AssertionError(f"the utterance ended at {self.text!r} before {words!r}")
        await self.client._received(self.reader)

    async def is_part_of(self, text: str) -> bool:
        """Reads it while it could still be `text`: whether all of it was `text` or its start."""
        async with asyncio.timeout(15):
            async for chunk in self.reader:
                self.text += chunk
                if not text.startswith(self.text.strip()):
                    break
        await self.client._received(self.reader)
        return bool(self.text.strip()) and text.startswith(self.text.strip())


@asynccontextmanager
async def connected_voice(
    app: RunningApp, *, phrases: Mapping[int, str] = PHRASES, thread_id: str = ""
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
        heard = await stack.enter_async_context(hearing(agent))
        caller = VoiceClient(room, source, agent, heard, phrases)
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
