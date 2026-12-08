from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Literal

from livekit import rtc

MeetingEventTypes = Literal["participant_joined", "participant_left", "chat_message", "ended"]


@dataclass(frozen=True)
class MeetingParticipant:
    """Someone in the meeting, as the provider identifies them."""

    id: str
    name: str | None = None


@dataclass(frozen=True)
class MeetingChatMessage:
    """A chat message sent in the meeting."""

    text: str
    sender: MeetingParticipant | None = None
    timestamp: float | None = None


@dataclass(frozen=True)
class MeetingEndedEvent:
    """The connection to the meeting is gone for good: the meeting ended or the app was removed."""

    reason: str | None = None


@dataclass(frozen=True)
class MeetingAudioFormat:
    sample_rate: int
    num_channels: int = 1


@dataclass(frozen=True)
class ParticipantAudio:
    """One participant's audio, as the provider delivers it.

    A provider that only offers the meeting's mix yields a single ``ParticipantAudio`` for it.
    """

    participant: MeetingParticipant
    frames: AsyncIterable[rtc.AudioFrame]


class MeetingConnection(ABC, rtc.EventEmitter[MeetingEventTypes]):
    """A live connection to a third-party meeting (Zoom RTMS, Recall.ai, ...).

    Providers only move media and chat. Pacing, mixing and the agent session wiring live in
    :class:`MeetingIO`, so every provider behaves the same under interruptions.

    How a connection is created is up to the provider: RTMS starts from a webhook, Recall from a
    meeting URL.

    Events:
        - ``participant_joined`` (:class:`MeetingParticipant`)
        - ``participant_left`` (:class:`MeetingParticipant`)
        - ``chat_message`` (:class:`MeetingChatMessage`)
        - ``ended`` (:class:`MeetingEndedEvent`)
    """

    def __init__(self) -> None:
        super().__init__()

    @property
    @abstractmethod
    def output_format(self) -> MeetingAudioFormat:
        """The format :meth:`play_audio` accepts."""

    @property
    def self_participant_id(self) -> str | None:
        """Id of the app's own audio when the provider echoes it back in
        :meth:`participant_audio`, so it can be left out of what the agent hears."""
        return None

    @abstractmethod
    async def connect(self) -> None:
        """Join the meeting's media. Raises if the meeting can't be reached."""

    @abstractmethod
    def participant_audio(self) -> AsyncIterator[ParticipantAudio]:
        """Yield each participant's audio as they first appear.

        Each participant's ``frames`` ends when they leave. The iterator ends when the
        connection closes.
        """

    @abstractmethod
    async def play_audio(self, frame: rtc.AudioFrame) -> None:
        """Send audio into the meeting, in :attr:`output_format`.

        The caller paces frames in real time, so this should send right away.
        """

    async def clear_audio(self) -> None:
        """Drop audio queued on the provider's side, if it supports that."""
        return None

    @abstractmethod
    async def send_chat(self, text: str, *, to: MeetingParticipant | None = None) -> None:
        """Send a chat message to everyone, or to one participant."""

    @abstractmethod
    async def aclose(self) -> None:
        """Leave the meeting's media and release resources."""
