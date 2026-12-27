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

"""ICOSIA (ICO-1) real-time interactive avatar plugin for LiveKit Agents."""

from livekit.agents import Plugin

from .audio import ICOSIA_SAMPLE_RATE, Pcm24kMonoResampler, downmix_int16_to_mono
from .avatar import AvatarSession, IcosiaAudioOutput
from .client import IcosiaAPIClient
from .errors import (
    AvatarError,
    AvatarErrorReason,
    IcosiaAPIError,
    IcosiaCommandError,
    IcosiaError,
)
from .log import logger
from .realtime import IcosiaRealtimeController
from .types import CommandReceipt, SessionInfo, SessionReadyInfo
from .version import __version__

__all__ = [
    "AvatarError",
    "AvatarErrorReason",
    "AvatarSession",
    "CommandReceipt",
    "ICOSIA_SAMPLE_RATE",
    "IcosiaAPIClient",
    "IcosiaAPIError",
    "IcosiaAudioOutput",
    "IcosiaCommandError",
    "IcosiaError",
    "IcosiaRealtimeController",
    "Pcm24kMonoResampler",
    "SessionInfo",
    "SessionReadyInfo",
    "__version__",
    "downmix_int16_to_mono",
]


class IcosiaPlugin(Plugin):
    """LiveKit plugin registration entry point for ICOSIA."""

    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(IcosiaPlugin())
