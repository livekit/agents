# Copyright 2026 Klyvo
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

"""Klyvo talking avatar plugin for LiveKit Agents."""

from livekit.agents import Plugin

from .avatar import ATTRIBUTES, AvatarSession, KlyvoException, KlyvoSession
from .log import logger
from .version import __version__

__all__ = ["ATTRIBUTES", "AvatarSession", "KlyvoException", "KlyvoSession", "__version__"]


class KlyvoPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(KlyvoPlugin())
