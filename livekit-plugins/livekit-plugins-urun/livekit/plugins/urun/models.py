# Copyright 2026 Urun Platform, Inc.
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

DEFAULT_BASE_URL = "https://inference.urun.sh/v1"
"""The HTTP API root; WebSocket URLs are derived from it."""

RealtimeModels = Literal["voice-agent"]

STTModels = Literal["nemotron-3.5-asr:fp16"]
