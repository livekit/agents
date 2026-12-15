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

from livekit.plugins.openai.models import VLMRunChatModels

# The same list as openai.LLM.with_vlmrun(), so the two cannot drift.
ChatModels = VLMRunChatModels

# System One decision models on the VLM Run gateway
# (GET https://gateway.vlm.run/typesafe/v1/models).
DecisionModels = Literal[
    "qwen/qwen3.8-27b",
    "qwen/qwen3.5-0.8b",
    "google/gemma-4-26b-a4b-it",
    "google/diffusiongemma-26b-a4b-it",
]

# Models on the gateway's realtime WebSocket (https://docs.vlm.run/gateway/realtime) that answer
# a prompt with text and can hear audio. google/gemma4-e2b-it is the model's id, and
# google/gemma4-e2b-it:realtime and vlm-run/live-preview are aliases of it
# (GET https://gateway.vlm.run/openai/models).
RealtimeModels = Literal[
    "google/gemma4-e2b-it:realtime",
    "vlm-run/live-preview",
    "google/gemma4-e2b-it",
]
