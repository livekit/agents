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

"""Murf AI plugin for LiveKit Agents

Background voice cancellation (`murf.BVC`, `murf.prewarm_bvc`) is optional: install it with
`pip install "livekit-plugins-murf[bvc]"`. It is only imported when first accessed, so TTS-only
agents never load it.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .tts import TTS, ChunkedStream
from .version import __version__

if TYPE_CHECKING:
    from livekit.plugins.murf_bvc import BVC, prewarm as prewarm_bvc

__all__ = [
    "TTS",
    "ChunkedStream",
    "BVC",
    "prewarm_bvc",
    "__version__",
]

from livekit.agents import Plugin

from .log import logger


class MurfPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(MurfPlugin())

# Cleanup docs of unexported modules
_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False


# Optional BVC exports, resolved lazily from the livekit-plugins-murf-bvc package.
_BVC_EXPORTS = {"BVC": "BVC", "prewarm_bvc": "prewarm"}


def __getattr__(name: str) -> Any:
    if name in _BVC_EXPORTS:
        try:
            module = import_module("livekit.plugins.murf_bvc")
        except ImportError as error:
            raise ImportError(
                f"murf.{name} requires Murf background voice cancellation. Install it with "
                '`pip install "livekit-agents[murf-bvc]"` or '
                '`pip install "livekit-plugins-murf[bvc]"` (Linux glibc 2.28+ or macOS).'
            ) from error
        value = getattr(module, _BVC_EXPORTS[name])
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
