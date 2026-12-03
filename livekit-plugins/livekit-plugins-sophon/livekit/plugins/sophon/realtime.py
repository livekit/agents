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

"""Sophon-Realtime as a LiveKit realtime model.

Sophon-Realtime is a self-hosted, full-duplex speech-to-speech model. Its Live gateway speaks the
OpenAI Realtime protocol, so this plugin reuses the OpenAI realtime client and only fills in the
right defaults (your server's address, the model name and a Sophon voice). Turn-taking runs on the
server: the model listens while it talks and decides when to answer, so no local VAD or turn
detector is needed.
"""

from __future__ import annotations

import os
from typing import Any

from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.plugins import openai

DEFAULT_MODEL = "sophon-realtime"
DEFAULT_VOICE = "chelsie"


class RealtimeModel(openai.realtime.RealtimeModel):
    """Self-hosted Sophon-Realtime model, ready to pass to ``AgentSession(llm=)``.

    Args:
        base_url: HTTP base URL of your Sophon Live gateway, for example ``http://HOST:8780/v1``.
            Falls back to ``SOPHON_BASE_URL``.
        api_key: A key from the gateway's ``SOPHON_LIVE_REALTIME_KEYS_FILE``, if you set one.
            Falls back to ``SOPHON_API_KEY``; a gateway without keys accepts any value.
        model: Model name the gateway serves. Defaults to ``sophon-realtime``.
        voice: A built-in voice (``chelsie``) or the name of a voice you cloned on the server.
        **kwargs: Passed to :class:`livekit.plugins.openai.realtime.RealtimeModel`
            (``http_session``, ``conn_options``, ``max_session_duration``, ...).
    """

    def __init__(
        self,
        *,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        **kwargs: Any,
    ) -> None:
        url = base_url if is_given(base_url) else os.environ.get("SOPHON_BASE_URL")
        if not url:
            raise ValueError(
                "Sophon-Realtime is self-hosted: pass base_url='http://YOUR_SERVER:8780/v1' "
                "or set SOPHON_BASE_URL (the Live gateway, not the engine port)."
            )
        key = api_key or os.environ.get("SOPHON_API_KEY") or "sophon"
        super().__init__(model=model, voice=voice, base_url=url, api_key=key, **kwargs)


class LiveModel(openai.realtime.GPTLiveModel):
    """Self-hosted Sophon-Realtime behind the GPT-Live protocol (``/v1/live/sessions``).

    Code written for OpenAI GPT-Live with client delegation runs unchanged against your own server:
    the model talks, and hands work it cannot do itself to your application as
    ``delegation_created`` events, which you answer with ``session.append_commentary``.
    Delegation is always ``client``: Sophon's gateway does not host a backend model.

    Args:
        base_url: HTTP base URL of your Sophon Live gateway (``http://HOST:8780/v1``).
            Falls back to ``SOPHON_BASE_URL``.
        api_key: Gateway key if you set one; falls back to ``SOPHON_API_KEY``.
        voice: A built-in voice or the name of a voice you cloned on the server.
        **kwargs: Passed to :class:`livekit.plugins.openai.realtime.GPTLiveModel`.
    """

    def __init__(
        self,
        *,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        api_key: str | None = None,
        voice: str = DEFAULT_VOICE,
        **kwargs: Any,
    ) -> None:
        url = base_url if is_given(base_url) else os.environ.get("SOPHON_BASE_URL")
        if not url:
            raise ValueError(
                "Sophon-Realtime is self-hosted: pass base_url='http://YOUR_SERVER:8780/v1' "
                "or set SOPHON_BASE_URL (the Live gateway, not the engine port)."
            )
        # Only client delegation is available; accept it explicitly so code written for
        # GPT-Live with delegation="client" keeps working.
        if kwargs.pop("delegation", "client") != "client":
            raise ValueError("Sophon's Live gateway supports delegation='client' only")
        key = api_key or os.environ.get("SOPHON_API_KEY") or "sophon"
        super().__init__(voice=voice, delegation="client", base_url=url, api_key=key, **kwargs)
