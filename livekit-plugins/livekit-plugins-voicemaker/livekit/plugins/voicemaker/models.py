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

from typing import Literal

TTSEngines = Literal["neural", "standard"]

# Which of these a voice offers depends on its family, see ``TTS(model=...)``.
TTSModels = Literal[
    # ProPlus
    "highres",
    "turbo",
    "expressive",
    "expressive-v2",
    # Pro2
    "static",
    "dynamic",
    "dynamic-v2",
    # Aura
    "aura-flash",
    "aura-prime",
    # AI1
    "neural",
    "generative",
]

TTSEncoding = Literal["pcm", "mp3", "wav"]

TTSMasterSettings = Literal["advanced_v1", "advanced_v2"]
