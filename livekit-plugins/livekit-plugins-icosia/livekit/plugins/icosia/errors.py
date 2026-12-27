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

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AvatarErrorReason = Literal["websocket_disconnected", "participant_disconnected"]


class IcosiaError(Exception):
    """Base exception for ICOSIA LiveKit plugin errors."""


class AvatarError(BaseModel):
    """Emitted when an active ICOSIA avatar fails and falls back to room audio."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    type: Literal["avatar_error"] = "avatar_error"
    timestamp: float
    label: str
    error: Exception = Field(..., exclude=True)
    recoverable: bool
    reason: AvatarErrorReason


class IcosiaAPIError(IcosiaError):
    """Raised when an ICOSIA REST API request fails."""

    def __init__(
        self,
        *,
        status: int,
        code: str,
        message: str,
        request_id: str = "",
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.error_type = error_type


class IcosiaCommandError(IcosiaError):
    """Raised when an ICOSIA realtime control command is rejected or errors."""

    def __init__(self, *, command_id: str, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}" if code else message)
        self.command_id = command_id
        self.code = code
