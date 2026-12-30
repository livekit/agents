# Copyright 2026 Selvia AI Inc.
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

"""Selvia AI plugin for LiveKit Agents: a realistic 3D avatar that speaks for your agent.

See https://docs.livekit.io/agents/models/avatar/plugins/selviaai/ for more information.
"""

from .avatar import AvatarSession
from .errors import SelviaAIException
from .types import EXPRESSIONS, Expression
from .version import __version__

__all__ = ["EXPRESSIONS", "AvatarSession", "Expression", "SelviaAIException", "__version__"]

from livekit.agents import Plugin

from .log import logger


class SelviaAIPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(SelviaAIPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
