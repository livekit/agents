"""Gemini Live Duplex, a full-duplex voice model on the Live Interactions API.

The protocol engine lives in :mod:`livekit.agents.llm._realtime.gemini_live_duplex`, so this
plugin and LiveKit Inference share one implementation.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import aiohttp

from livekit.agents import llm
from livekit.agents.llm._realtime import gemini_live_duplex as _impl
from livekit.agents.llm._realtime.gemini_live_duplex import (
    DEFAULT_IMAGE_ENCODE_OPTIONS as DEFAULT_IMAGE_ENCODE_OPTIONS,
    INPUT_SAMPLE_RATE as INPUT_SAMPLE_RATE,
    NUM_CHANNELS as NUM_CHANNELS,
    OUTPUT_SAMPLE_RATE as OUTPUT_SAMPLE_RATE,
    ThinkingLevel as ThinkingLevel,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import images, is_given

from ..log import logger
from ..tools import GoogleSearch

DEFAULT_MODEL = "gemini-live-duplex-1"
DEFAULT_BASE_URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"

GeminiLiveDuplexModels = Literal["gemini-live-duplex-1"]


class GeminiLiveDuplexModel(_impl.GeminiLiveDuplexModel):
    """Gemini Live Duplex full-duplex voice model, ready to pass to ``AgentSession(llm=)``."""

    def __init__(
        self,
        *,
        model: GeminiLiveDuplexModels | str = DEFAULT_MODEL,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        thinking_level: NotGivenOr[ThinkingLevel | str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Instructions, voice and provider tools are fixed once the session starts; function tools
        can change. The model takes no text mid-session: the conversation so far is seeded when an
        interaction is created, and the model greets the caller only if its instructions say to.

        Args:
            model: Model name, sent as ``models/<model>``.
            voice: Prebuilt voice such as ``Kore`` or ``Puck``. The server default is ``Fola``.
            language: Spoken language; only ``en-US`` is supported.
            thinking_level: Depth of the bundled background reasoning model. The server default
                is ``medium``.
            api_key: Gemini API key. Falls back to ``GOOGLE_API_KEY``, then ``GEMINI_API_KEY``.
            base_url: WebSocket URL of the Live Interactions endpoint.
            image_encode_options: How video frames are encoded to JPEG before sending.
            http_session: Optional shared HTTP session.
            conn_options: Retry/backoff and connection settings.
        """
        resolved_key = (
            api_key
            if is_given(api_key)
            else os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "API key is required for Gemini Live Duplex, either via api_key or the "
                "GOOGLE_API_KEY or GEMINI_API_KEY environment variable"
            )
        super().__init__(
            model=model,
            base_url=base_url if is_given(base_url) else DEFAULT_BASE_URL,
            api_key=resolved_key,
            voice=voice,
            language=language,
            thinking_level=thinking_level,
            image_encode_options=image_encode_options,
            http_session=http_session,
            conn_options=conn_options,
        )
        self._capabilities.supports_inactivity_pause = True

    def session(self) -> GeminiLiveDuplexSession:
        return GeminiLiveDuplexSession(self)


class GeminiLiveDuplexSession(_impl.GeminiLiveDuplexSession):
    def _provider_tool_schema(self, tool: llm.ProviderTool, warn: bool) -> dict[str, Any] | None:
        if not isinstance(tool, GoogleSearch):
            return None
        if warn and (
            tool.exclude_domains is not None
            or tool.blocking_confidence is not None
            or tool.time_range_filter is not None
        ):
            logger.warning(
                "Gemini Live Duplex sends GoogleSearch without its options; "
                "exclude_domains, blocking_confidence and time_range_filter are ignored"
            )
        return {"type": "google_search"}
