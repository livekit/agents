# Copyright 2023 LiveKit, Inc.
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

from .decision_model import DecisionModel
from .models import DecisionModels, OpenRouterDecisionModels
from .version import __version__

__all__ = ["DecisionModel", "DecisionModels", "OpenRouterDecisionModels", "__version__"]

from livekit.agents import Plugin

from .log import logger


class TypeSafePlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __name__, logger)


Plugin.register_plugin(TypeSafePlugin())

__pdoc__ = {name: False for name in dir() if name not in __all__}
