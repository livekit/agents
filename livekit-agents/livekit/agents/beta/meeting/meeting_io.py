from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ...log import logger
from ...voice.agent_session import AgentSession
from ...voice.events import CloseEvent
from ._audio import _MeetingAudioInput, _MeetingAudioOutput
from .connection import (
    MeetingChatMessage,
    MeetingConnection,
    MeetingEndedEvent,
    MeetingParticipant,
)


@dataclass
class MeetingIOOptions:
    sample_rate: int = 16000
    """Sample rate of the audio the agent hears."""
    exclude_participants: frozenset[str] = field(default_factory=frozenset)
    """Participant ids left out of what the agent hears. The connection's own
    ``self_participant_id`` is always left out."""
    chat_input: bool = True
    """Answer meeting chat messages as user turns."""
    playout_lead: float = 0.2
    """How far ahead of the playhead the agent's audio is sent. The most the agent can keep
    talking after an interruption when the provider can't drop queued audio."""
    close_on_end: bool = True
    """Close the session when the meeting ends."""


class MeetingIO:
    """Connects an :class:`AgentSession` to a third-party meeting.

    The meeting's counterpart of ``RoomIO``: the agent hears every participant (mixed) and
    speaks into the meeting, without a LiveKit room.

    Example:
        ```python
        meeting_io = MeetingIO(session, connection)
        await meeting_io.start()
        await session.start(agent=MyAgent())
        ```
    """

    def __init__(
        self,
        agent_session: AgentSession,
        connection: MeetingConnection,
        *,
        options: MeetingIOOptions | None = None,
    ) -> None:
        self._session = agent_session
        self._conn = connection
        self._opts = options or MeetingIOOptions()
        self._audio_input: _MeetingAudioInput | None = None
        self._audio_output: _MeetingAudioOutput | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._started = False
        self._closed = False

    @property
    def connection(self) -> MeetingConnection:
        return self._conn

    async def start(self) -> None:
        """Connect to the meeting and attach it to the session's audio input and output."""
        if self._started:
            return
        self._started = True

        await self._conn.connect()

        exclude = set(self._opts.exclude_participants)
        if self._conn.self_participant_id is not None:
            exclude.add(self._conn.self_participant_id)

        self._audio_input = _MeetingAudioInput(
            self._conn, sample_rate=self._opts.sample_rate, exclude=exclude
        )
        self._audio_output = _MeetingAudioOutput(self._conn, lead=self._opts.playout_lead)
        self._audio_input.start()
        self._audio_output.start()

        self._session.input.audio = self._audio_input
        self._session.output.audio = self._audio_output

        self._conn.on("chat_message", self._on_chat_message)
        self._conn.on("ended", self._on_ended)
        self._session.on("close", self._on_session_close)

    async def aclose(self) -> None:
        if self._closed or not self._started:
            return
        self._closed = True

        self._conn.off("chat_message", self._on_chat_message)
        self._conn.off("ended", self._on_ended)
        self._session.off("close", self._on_session_close)

        if self._session.input.audio is self._audio_input:
            self._session.input.audio = None
        if self._session.output.audio is self._audio_output:
            self._session.output.audio = None

        for task in list(self._tasks):
            task.cancel()
        if self._audio_input is not None:
            await self._audio_input.aclose()
        if self._audio_output is not None:
            await self._audio_output.aclose()
        await self._conn.aclose()

    async def send_chat(self, text: str, *, to: MeetingParticipant | None = None) -> None:
        """Send a chat message into the meeting."""
        await self._conn.send_chat(text, to=to)

    def _on_chat_message(self, msg: MeetingChatMessage) -> None:
        if not self._opts.chat_input or not msg.text.strip():
            return
        name = (msg.sender.name or msg.sender.id) if msg.sender else None
        text = f"{name}: {msg.text}" if name else msg.text
        self._session.generate_reply(user_input=text)

    def _on_ended(self, ev: MeetingEndedEvent) -> None:
        logger.info("meeting ended", extra={"reason": ev.reason})
        if self._opts.close_on_end:
            self._session.shutdown(drain=False)

    def _on_session_close(self, ev: CloseEvent) -> None:
        task = asyncio.create_task(self.aclose(), name="MeetingIO.aclose")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
