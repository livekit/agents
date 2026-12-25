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

"""Direct-provider Meta Muse Realtime Voice.

The protocol engine lives in :mod:`livekit.agents.llm._realtime.meta` so hosted
and direct-provider clients share one implementation.
"""

from livekit.agents.llm._realtime.meta import (
    DEFAULT_MODEL as DEFAULT_MODEL,
    DEFAULT_URL as DEFAULT_URL,
    Delegation as Delegation,
    RealtimeModel as RealtimeModel,
    RealtimeSession as RealtimeSession,
    TurnDetection as TurnDetection,
    Voice as Voice,
)
