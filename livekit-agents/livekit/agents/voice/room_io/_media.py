from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from livekit import rtc

from ...types import ATTRIBUTE_PUBLISH_ON_BEHALF

_TRACK_EVENTS: tuple[rtc.room.EventTypes, ...] = (
    "track_published",
    "track_unpublished",
    "track_muted",
    "track_unmuted",
    "track_subscribed",
    "participant_disconnected",
)
_MIC = rtc.TrackSource.SOURCE_MICROPHONE
_CAMERA = rtc.TrackSource.SOURCE_CAMERA
_SCREEN = rtc.TrackSource.SOURCE_SCREENSHARE


@dataclass(frozen=True)
class RoomMediaState:
    """What a model gets from the room, and whether the room hears it."""

    audio: str = ""
    """SID of the caller's microphone track; empty for none."""
    video: str = ""
    """SID of the caller's camera or screen share track; empty for none."""
    output_enabled: bool = True


class RoomMedia(rtc.EventEmitter[Literal["changed"]]):
    """Says which of the caller's tracks a model gets when the room supplies them directly.

    The media itself never reaches this process, so this also drops the subscriptions that
    would bring it here.
    """

    def __init__(
        self,
        room: rtc.Room,
        *,
        caller: Callable[[], rtc.RemoteParticipant | None],
        wait_for_caller: Callable[[], Awaitable[rtc.RemoteParticipant]],
        takes_video: bool = False,
        audio_enabled: bool = True,
        video_enabled: bool = True,
        output_enabled: bool = True,
    ) -> None:
        """``takes_video`` is the room's own setting; the others can change during the call."""
        super().__init__()
        self._room = room
        self._caller = caller
        self._wait_for_caller = wait_for_caller
        self._audio_enabled = audio_enabled
        self._takes_video = takes_video
        self._video_enabled = video_enabled
        self._output_enabled = output_enabled
        self._state = RoomMediaState(output_enabled=output_enabled)
        for event in _TRACK_EVENTS:
            room.on(event, self._on_room_event)

    @property
    def room_name(self) -> str:
        return self._room.name

    @property
    def agent_identity(self) -> str:
        return self._room.local_participant.identity

    @property
    def state(self) -> RoomMediaState:
        return self._state

    @property
    def takes_video(self) -> bool:
        return self._takes_video

    async def wait_for_caller(self) -> None:
        await self._wait_for_caller()
        self.refresh()

    def set_audio_enabled(self, enabled: bool) -> None:
        self._audio_enabled = enabled
        self.refresh()

    def set_video_enabled(self, enabled: bool) -> None:
        self._video_enabled = enabled
        self.refresh()

    def set_output_enabled(self, enabled: bool) -> None:
        self._output_enabled = enabled
        self.refresh()

    def refresh(self) -> None:
        """Pick the tracks again, telling the model only when something changed."""
        self._drop_subscriptions()
        state = self._pick()
        if state != self._state:
            self._state = state
            self.emit("changed", state)

    def close(self) -> None:
        for event in _TRACK_EVENTS:
            self._room.off(event, self._on_room_event)

    def _on_room_event(self, *_: object) -> None:
        self.refresh()

    def _pick(self) -> RoomMediaState:
        if (caller := self._caller()) is None:
            return RoomMediaState(output_enabled=self._output_enabled)
        # a muted microphone keeps its place: the model hears silence, as it would today
        audio = _find(caller, _MIC) if self._audio_enabled else ""
        video = ""
        if self._takes_video and self._video_enabled:
            video = _find(caller, _SCREEN, live=True) or _find(caller, _CAMERA, live=True)
        return RoomMediaState(audio=audio, video=video, output_enabled=self._output_enabled)

    def _drop_subscriptions(self) -> None:
        caller = self._caller()
        me = self._room.local_participant.identity if self._room.isconnected() else None
        for p in self._room.remote_participants.values():
            is_caller = caller is not None and p.identity == caller.identity
            if not is_caller and (
                me is None or p.attributes.get(ATTRIBUTE_PUBLISH_ON_BEHALF) != me
            ):
                continue
            for pub in p.track_publications.values():
                if pub.subscribed and pub.source in (_MIC, _CAMERA, _SCREEN):
                    pub.set_subscribed(False)


def _find(p: rtc.RemoteParticipant, source: rtc.TrackSource.ValueType, live: bool = False) -> str:
    for pub in p.track_publications.values():
        if pub.source == source and not (live and pub.muted):
            return pub.sid
    return ""
