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
`pip install "livekit-plugins-murf[bvc]"`. Without that extra, only TTS is loaded.
"""

import os
from importlib import import_module
from typing import Any

from .tts import TTS, ChunkedStream
from .version import __version__

# Plugins must register on the main thread, so import BVC here rather than on first use, which may
# happen on a job thread (e.g. the setup function in console mode). This doesn't load the models.
#
# By default murf_bvc also registers its native audio filter on import, which starts the RTC runtime.
# The forkserver preloads plugins, and that runtime can't be used across fork(), so jobs couldn't
# connect to a room. "0" only defers this: BVC() and prewarm_bvc() register the filter in the job.
os.environ.setdefault("MURF_BVC_NATIVE_FILTER", "0")
try:
    from livekit.plugins.murf_bvc import BVC, prewarm as prewarm_bvc
except ImportError:
    pass  # the bvc extra isn't installed; __getattr__ below raises the install hint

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


# Only reached when the import above failed: retry it to raise the install hint with its cause.
_BVC_EXPORTS = {"BVC": "BVC", "prewarm_bvc": "prewarm"}


def __getattr__(name: str) -> Any:
    if name in _BVC_EXPORTS:
        try:
            module = import_module("livekit.plugins.murf_bvc")
        except ImportError as error:
            raise ImportError(
                f"murf.{name} requires Murf background voice cancellation. Install it with "
                '`pip install "livekit-plugins-murf[bvc]"` (Linux glibc 2.28+ or macOS).'
            ) from error
        value = getattr(module, _BVC_EXPORTS[name])
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
