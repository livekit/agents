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

"""PolyAI Dialog-RSN-1 as a LiveKit realtime model.

Dialog-RSN-1's realtime API is wire-compatible with the OpenAI Realtime protocol, so this plugin
is a thin layer over ``livekit.plugins.openai.realtime`` that knows the PolyAI-specific parts:

* the endpoint, the ``POLY_API_KEY`` key and the ``dialog-rsn-1`` model;
* PolyAI's session extensions (``poly_knowledge``, ``poly_response_language``,
  ``poly_first_assistant_message``) and tool extensions (``poly_speech``, ``poly_spoken``);
* the options Dialog-RSN-1 rejects (a ``tool_choice`` other than ``"auto"``, tools on a single
  ``response.create``, ``interrupt_response=False``), handled here before the server drops the
  whole session update.

``response.done`` can carry ``poly_cited_topics`` and ``poly_out_of_domain``; they reach the
session's ``openai_server_event_received`` event unchanged.

Reference: https://docs.poly.ai/dialog-rsn-1/reference
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import aiohttp
from openai.types.realtime import RealtimeClientEvent

from livekit.agents import llm
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.plugins.openai.realtime import realtime_model as _openai

from ..log import logger

DEFAULT_BASE_URL = "wss://api.studio.poly.ai/v1/realtime"
"""The endpoint for keys made at https://studio.poly.ai."""

DEFAULT_MODEL = "dialog-rsn-1"
API_KEY_ENV = "POLY_API_KEY"
BASE_URL_ENV = "DIALOG_REALTIME_URL"

ToolSpeech = Literal["none", "required"]


@dataclass
class KnowledgeTopic:
    """One topic Dialog-RSN-1 can answer from and cite.

    Args:
        name: The topic's name. ``response.done`` cites topics by this name.
        content: What the model should know about the topic.
        actions: Optional instructions for what to do when the topic comes up.
    """

    name: str
    content: str
    actions: str | None = None

    def to_dict(self) -> dict[str, str]:
        topic = {"name": self.name, "content": self.content}
        if self.actions is not None:
            topic["actions"] = self.actions
        return topic


def _check_turn_detection(turn_detection: Any) -> None:
    if getattr(turn_detection, "interrupt_response", None) is False:
        raise ValueError(
            "Dialog-RSN-1 doesn't support interrupt_response=False: the server rejects it "
            "and drops the rest of the session update."
        )


class RealtimeModel(_openai.RealtimeModel):
    """PolyAI Dialog-RSN-1, ready to pass to ``AgentSession(llm=)``.

    Dialog-RSN-1 is a speech-to-text model: it hears the caller, confirms when their turn is
    over, calls your tools and writes the reply. By default PolyAI's realtime API speaks the
    reply; pass ``modalities=["text"]`` to speak it with a TTS plugin instead.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        voice: str | None = None,
        modalities: NotGivenOr[list[Literal["text", "audio"]]] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        turn_detection: NotGivenOr[Any] = NOT_GIVEN,
        knowledge: Sequence[KnowledgeTopic | Mapping[str, str]] | None = None,
        response_language: str | None = None,
        first_message: str | None = None,
        tool_speech: Mapping[str, ToolSpeech] | None = None,
        spoken_arguments: Mapping[str, str] | None = None,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a Dialog-RSN-1 realtime model.

        Args:
            model: The model name. Defaults to ``"dialog-rsn-1"``.
            voice: A Cartesia voice id for replies the API speaks. Unset, the deployment's
                default voice speaks.
            modalities: ``["audio"]`` (the default) for replies the API speaks, or ``["text"]``
                to speak them with a TTS plugin.
            api_key: A Dialog-RSN-1 API key. Defaults to the ``POLY_API_KEY`` environment
                variable. Create one at https://studio.poly.ai (API Keys tab).
            base_url: The realtime endpoint. Defaults to ``DIALOG_REALTIME_URL``, then
                ``wss://api.studio.poly.ai/v1/realtime``. A key from a regional Studio only
                works on that region's host, for example ``wss://api.us.poly.ai/v1/realtime``.
            turn_detection: Server turn detection, as for the OpenAI plugin. Only
                ``create_response`` is read; timing fields are accepted and ignored.
                ``interrupt_response=False`` is not supported.
            knowledge: Topics the model answers from and cites, sent as ``poly_knowledge``.
            response_language: The language to answer in, as an ISO 639 tag (``"es"``,
                ``"pt-BR"``), sent as ``poly_response_language``.
            first_message: What the assistant says first, word for word, sent as
                ``poly_first_assistant_message``. The server says it as soon as the session is
                configured, so don't also call ``generate_reply()`` to greet.
            tool_speech: Per tool name, ``"none"`` to keep the tool silent or ``"required"`` for a
                spoken line on every call.
            spoken_arguments: Per tool name, one string argument the model says to the caller
                while the tool runs, such as a hold line.
            http_session: Optional shared HTTP session.
            max_session_duration: Seconds before the connection is recycled.
            conn_options: Retry and connection settings.

        Raises:
            ValueError: If no API key is given or set, or an option Dialog-RSN-1 rejects is set.
        """
        api_key = (api_key or os.environ.get(API_KEY_ENV) or "").strip()
        if not api_key:
            raise ValueError(
                f"Dialog-RSN-1 needs an API key: pass api_key or set {API_KEY_ENV}. "
                "Create one at https://studio.poly.ai (API Keys tab)."
            )
        _check_turn_detection(turn_detection)
        conflicting = sorted(set(tool_speech or {}) & set(spoken_arguments or {}))
        if conflicting:
            raise ValueError(
                "A tool takes tool_speech or a spoken argument, not both: the server rejects "
                f"poly_speech on a tool with a poly_spoken parameter ({', '.join(conflicting)})."
            )
        resolved_base_url = (
            base_url if is_given(base_url) else os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL
        )

        init_kwargs: dict[str, Any] = {
            "model": model,
            "modalities": modalities if is_given(modalities) else ["audio"],
            "api_key": api_key,
            "base_url": resolved_base_url,
            "http_session": http_session,
            "conn_options": conn_options,
        }
        if voice is not None:
            init_kwargs["voice"] = voice
        if is_given(turn_detection):
            init_kwargs["turn_detection"] = turn_detection
        if is_given(max_session_duration):
            init_kwargs["max_session_duration"] = max_session_duration
        super().__init__(**init_kwargs)

        # The OpenAI base class switches to Azure mode (an `api-key` header, the old session
        # format) when OPENAI_API_VERSION is set. PolyAI is never Azure.
        self._opts.is_azure = False
        self._opts.api_version = None

        # Dialog-RSN-1 takes tools and tool_choice on the session only, not per reply.
        self._capabilities.per_response_tool_choice = False
        self._provider_label = "PolyAI Dialog-RSN-1"

        self._poly_session: dict[str, Any] = {}
        if knowledge is not None:
            self._poly_session["poly_knowledge"] = [
                t.to_dict() if isinstance(t, KnowledgeTopic) else dict(t) for t in knowledge
            ]
        if response_language is not None:
            self._poly_session["poly_response_language"] = response_language
        if first_message is not None:
            self._poly_session["poly_first_assistant_message"] = first_message
        self._tool_speech = dict(tool_speech or {})
        self._spoken_arguments = dict(spoken_arguments or {})

    @property
    def provider(self) -> str:
        return "PolyAI"

    def update_options(self, **kwargs: Any) -> None:
        # before the base stores the options and passes them to every live session
        _check_turn_detection(kwargs.get("turn_detection"))
        super().update_options(**kwargs)

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        sess = RealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess


class RealtimeSession(_openai.RealtimeSession):
    """A Dialog-RSN-1 session: PolyAI's extensions on the OpenAI Realtime session."""

    # Class-level defaults: the base class sends the first session.update from inside its
    # __init__, before this class's own __init__ body runs.
    _polyai_first_message_sent: bool = False
    _polyai_tools_hidden: bool = False

    # Set by the base class's __init__, which also sends the first session.update.
    _realtime_model: RealtimeModel

    def __init__(
        self, realtime_model: RealtimeModel, *, turn_detection_disabled: bool = False
    ) -> None:
        self._polyai_tools_hidden = realtime_model._opts.tool_choice == "none"
        super().__init__(realtime_model, turn_detection_disabled=turn_detection_disabled)
        self.on("session_reconnected", self._polyai_on_reconnected)

    def _create_session_update_event(self) -> dict[str, Any]:
        event = _as_dict(super()._create_session_update_event())
        session = event.setdefault("session", {})
        if self._opts.voice == _openai.DEFAULT_VOICE:
            # No voice was given, at creation or through update_options, so the base filled in
            # OpenAI's default. Leave it unset so the deployment's default voice speaks.
            output = session.get("audio", {}).get("output")
            if isinstance(output, dict):
                output.pop("voice", None)
        if session.get("tool_choice") not in (None, "auto"):
            # Only "auto" is accepted; anything else drops the whole update.
            session.pop("tool_choice")
        extensions = dict(self._realtime_model._poly_session)
        if self._polyai_first_message_sent:
            # The server says the first message on every update that carries it, so a
            # reconnect (the connection is recycled every 20 minutes by default) must not
            # greet the caller again.
            extensions.pop("poly_first_assistant_message", None)
        elif "poly_first_assistant_message" in extensions:
            self._polyai_first_message_sent = True
        session.update(extensions)
        return event

    def update_options(
        self,
        *,
        tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN,
        **kwargs: Any,
    ) -> None:
        _check_turn_detection(kwargs.get("turn_detection"))
        # Dialog-RSN-1 takes tool_choice "auto" only, and rejects the whole session.update for
        # anything else. LiveKit asks for "none" when an agent reaches its tool-call limit and
        # wants a final spoken answer, so hide the tools for that reply instead, and put them
        # back when the choice returns to "auto".
        if is_given(tool_choice):
            self._polyai_apply_tool_choice(tool_choice)
        if kwargs:
            super().update_options(**kwargs)

    def _polyai_apply_tool_choice(self, tool_choice: llm.ToolChoice | None) -> None:
        if tool_choice is None:
            # AgentActivity restores None after overriding the choice for a reply: that means
            # the model's configured choice, not "auto"
            tool_choice = self._realtime_model._opts.tool_choice
        if tool_choice == "none":
            if not self._polyai_tools_hidden:
                self._polyai_tools_hidden = True
                self.send_event(self._create_tools_update_event([]))
            return
        if tool_choice is not None and tool_choice != "auto":
            logger.warning(
                "Dialog-RSN-1 takes tool_choice 'auto' only; using 'auto'",
                extra={"tool_choice": tool_choice},
            )
        if self._polyai_tools_hidden:
            self._polyai_tools_hidden = False
            self.send_event(self._create_tools_update_event(self._tools.flatten()))

    def send_event(self, event: RealtimeClientEvent | dict[str, Any]) -> None:
        if self._polyai_tools_hidden and isinstance(event, dict):
            session = event.get("session")
            if event.get("type") == "session.update" and isinstance(session, dict):
                if session.get("tools"):
                    # A tools update while the tools are hidden, such as the per-reply tools
                    # AgentActivity sets for a reply with tool_choice "none". The base keeps the
                    # list from the event it built; the server sees none until the choice is
                    # back to "auto".
                    event = {**event, "session": {**session, "tools": []}}
        super().send_event(event)

    def _polyai_on_reconnected(self, _: llm.RealtimeSessionReconnectedEvent) -> None:
        if self._polyai_tools_hidden:
            # The reconnect replayed the full tool list straight to the socket, past send_event.
            self.send_event(self._create_tools_update_event([]))

    def _create_tools_update_event(self, tools: list[llm.Tool]) -> dict[str, Any]:
        event = super()._create_tools_update_event(tools)
        model = self._realtime_model
        for tool in event.get("session", {}).get("tools") or []:
            name = tool.get("name")
            speech = model._tool_speech.get(name)
            if speech:
                tool["poly_speech"] = speech
            argument = model._spoken_arguments.get(name)
            if argument:
                prop = tool.get("parameters", {}).get("properties", {}).get(argument)
                if prop is None:
                    logger.warning(
                        "spoken argument not found on tool",
                        extra={"tool": name, "argument": argument},
                    )
                else:
                    prop["poly_spoken"] = True
        return event

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        # A response.create may carry only instructions; tools and tool_choice on it are
        # rejected, so they're dropped here. AgentActivity doesn't pass them (the model reports
        # per_response_tool_choice=False): it sets them on the session around the reply.
        if is_given(tool_choice) or is_given(tools):
            logger.warning(
                "Dialog-RSN-1 doesn't take tools or tool_choice per reply; using the session's"
            )
        return super().generate_reply(instructions=instructions)


def _as_dict(event: Any) -> dict[str, Any]:
    if isinstance(event, dict):
        return event
    dumped: dict[str, Any] = event.model_dump(
        by_alias=True, exclude_unset=True, exclude_defaults=False
    )
    return dumped
