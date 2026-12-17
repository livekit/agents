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

"""Muse Realtime Voice provider tools."""

from __future__ import annotations

from livekit.agents import ProviderTool


class WebSearch(ProviderTool):
    """Let the delegation backend answer from the web.

    The backend searches the web itself, with no tool calls to the agent, and the server adds
    web lookup to the delegation instructions it writes. It needs RESPONSES delegation, the
    default when the agent has tools; add it to the agent's tools::

        Agent(instructions="...", tools=[meta.realtime.WebSearch()])
    """

    def __init__(self) -> None:
        super().__init__(id="meta_web_search")
