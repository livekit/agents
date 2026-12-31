"""What duplex sessions share when LiveKit Inference takes the caller's media from the room."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from ... import utils
from ...job import get_job_context
from ...log import logger
from .._utils import create_access_token

if TYPE_CHECKING:
    from ...voice.room_io._media import RoomMedia, RoomMediaState

# the model can't use one of the caller's tracks, and the call goes on without it
_TRACK_ERROR_CODES = frozenset(
    {"track_not_found", "unsupported_video_codec", "subscribe_failed", "tracks_failed"}
)


def can_join_room(api_key: str, api_secret: str) -> bool:
    """Whether the gateway can join this job's room.

    A job's own token opens no room, and only LiveKit Cloud's rooms are in reach.
    """
    job = get_job_context(required=False)
    url = job._info.url if job is not None else os.getenv("LIVEKIT_URL", "")
    in_cloud = (urlparse(url).hostname or "").endswith(".livekit.cloud")
    return bool(in_cloud and api_key and api_secret)


class RoomLink:
    """Keeps the gateway told which of the caller's tracks one session gets."""

    def __init__(
        self, media: RoomMedia, *, send: Callable[[dict[str, Any]], None], type_field: str
    ) -> None:
        self._media = media
        self._send = send
        self._type_field = type_field
        self._opened = False
        self._waiting: asyncio.Future[None] | None = None
        media.on("changed", self._on_changed)

    async def wait_for_caller(self) -> None:
        """Models bill from the moment they start, so nothing connects to an empty room."""
        self._waiting = asyncio.ensure_future(self._media.wait_for_caller())
        try:
            await self._waiting
        finally:
            self._waiting = None

    def access_token(self, api_key: str, api_secret: str) -> str:
        return create_access_token(
            api_key,
            api_secret,
            room=self._media.room_name,
            identity=self._media.agent_identity,
        )

    def opening(self) -> dict[str, Any]:
        """What the event that starts the session says about the room."""
        self._opened = True
        return {"livekit": _fields(self._media.state)}

    def close(self) -> None:
        self._media.off("changed", self._on_changed)
        if self._waiting is not None:
            # no caller came; the connection ends here rather than wait for one
            self._waiting.cancel()

    def _on_changed(self, state: RoomMediaState) -> None:
        if self._opened:
            self._send(
                {
                    self._type_field: "livekit.tracks.update",
                    "event_id": utils.shortuuid("tracks_"),
                    **_fields(state),
                }
            )


def report_track_error(code: str | None, message: str) -> bool:
    """Log an error about one of the caller's tracks; False if it is about something else."""
    if code == "video_not_supported":
        logger.info("%s; it only hears the caller", message)
        return True
    if code in _TRACK_ERROR_CODES:
        logger.warning("the model can't use one of the caller's tracks: %s", message)
        return True
    return False


def _fields(state: RoomMediaState) -> dict[str, Any]:
    return {
        "audio_track_sid": state.audio,
        "video_track_sid": state.video,
        "output_audio_enabled": state.output_enabled,
    }
