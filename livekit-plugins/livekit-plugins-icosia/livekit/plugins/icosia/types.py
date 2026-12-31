# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SessionQuality = Literal["720p", "1080p"]
SessionProfile = Literal["interactive_stream", "buffered_timeline"]
IdleMode = Literal["silent_listen", "script_loop"]
AspectRatio = Literal["9:16", "16:9", "1:1", "3:4", "4:3"]
ConversationalState = Literal[
    "listening",
    "thinking",
    "warm",
    "empathetic",
    "excited",
    "calm",
    "idle",
]
InterruptMode = Literal["hard", "soft"]
CameraMode = Literal["locked", "free"]
Intensity = Literal["normal", "subtle"]


def _parse_dimensions(value: Any, default: tuple[int, int] = (720, 1280)) -> tuple[int, int]:
    if isinstance(value, str) and "x" in value.lower():
        parts = value.lower().split("x", 1)
        try:
            return (int(parts[0].strip()), int(parts[1].strip()))
        except ValueError:
            return default
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return (int(value[0]), int(value[1]))
        except (TypeError, ValueError):
            return default
    return default


@dataclass(slots=True)
class SessionInfo:
    """Metadata describing an ICOSIA rendering session."""

    id: str
    state: str
    quality: str = "720p"
    avatar: str | None = None
    stream_token: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionInfo:
        """Create a ``SessionInfo`` from a raw API JSON dictionary."""
        return cls(
            id=str(data.get("id", "")),
            state=str(data.get("state", "")),
            quality=str(data.get("quality", "720p")),
            avatar=data.get("avatar"),
            stream_token=data.get("stream_token"),
            raw=data,
        )


@dataclass(slots=True)
class SessionReadyInfo:
    """Parsed payload from the ``session.ready`` WebSocket event."""

    avatar: str
    resolution: tuple[int, int]
    output: tuple[int, int]
    fps: int
    cut_insert: bool = True
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionReadyInfo:
        """Create a ``SessionReadyInfo`` from a ``session.ready`` event dictionary."""
        resolution = _parse_dimensions(data.get("resolution"), default=(720, 1280))
        output = _parse_dimensions(data.get("output"), default=resolution)
        return cls(
            avatar=str(data.get("avatar", "")),
            resolution=resolution,
            output=output,
            fps=int(data.get("fps", 24)),
            cut_insert=bool(data.get("cut_insert", True)),
            raw=data,
        )


@dataclass(slots=True)
class CommandReceipt:
    """Lifecycle receipt returned for an ICOSIA control command."""

    id: str
    accepted: dict[str, Any]
    on_air: dict[str, Any] | None = None
    done: dict[str, Any] | None = None
