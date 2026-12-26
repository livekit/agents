"""Realtime model for the Fish Audio Realtime API.

The session engine lives in :mod:`livekit.agents.llm._realtime.fishaudio` so the plugin
and LiveKit Inference share one implementation.
"""

from __future__ import annotations

import os

import aiohttp
from openai.types.realtime.realtime_audio_input_turn_detection import SemanticVad

from livekit.agents import APIConnectionError, APIStatusError, LanguageCode
from livekit.agents.llm._realtime import fishaudio as _impl
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given
from livekit.plugins import openai

from ..models import RealtimeClock, RealtimeModels
from ..tts import USER_AGENT

FISH_REALTIME_BASE_URL = "wss://api.fish.audio/v1/realtime"

DEFAULT_MODEL: RealtimeModels = "realtime-1-mini"

# the handshake answers that are the same on every attempt
_REFUSALS = {
    401: "the API key is missing or invalid",
    402: "not enough API credit, or the API key reached its spend limit",
    403: "the API key does not have access",
}


class RealtimeModel(openai.realtime.RealtimeModel):
    """Fish Audio Realtime API model, ready to pass to ``AgentSession(llm=)``."""

    def __init__(
        self,
        *,
        model: RealtimeModels | str = DEFAULT_MODEL,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        clock: RealtimeClock = "wall",
        input_transcription: bool = True,
        turn_detection: NotGivenOr[SemanticVad | None] = NOT_GIVEN,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Initialize a Fish Audio Realtime API client.

        Args:
            model (RealtimeModels | str): Realtime model ID. Defaults to "realtime-1-mini".
            voice (str | NotGiven): Fish Audio voice ID. Uses the server's default voice when
                not given.
            language (str | NotGiven): BCP-47 tag of the language the model speaks in, such
                as "en", "ja" or "es-MX". When not given, the language of each sentence is
                detected as it is spoken.
            clock (RealtimeClock): What paces the reply audio. "wall" follows the wall clock.
                "input" follows the caller's audio, so it needs audio pushed without pauses.
                Defaults to "wall".
            input_transcription (bool): Whether to transcribe the user's speech. Defaults to
                True.
            turn_detection (SemanticVad | None | NotGiven): How the user's turns end. The
                model takes turns by itself by default; of the settings, the server reads
                ``eagerness``, ``create_response`` and ``interrupt_response``. None turns
                it off, for turns the client ends itself.
            api_key (str | None): Fish Audio API key. If None, read from FISH_API_KEY.
            base_url (str | NotGiven): URL of the Realtime API. Defaults to
                "wss://api.fish.audio/v1/realtime".
            http_session (aiohttp.ClientSession | None): Optional shared HTTP session.
            max_session_duration (float | None | NotGiven): Seconds before recycling the
                connection. Defaults to None (no recycling).
            conn_options (APIConnectOptions): Retry/backoff and connection settings.

        Raises:
            ValueError: If api_key is not provided and FISH_API_KEY is not set.

        Examples:
            ```python
            from livekit.agents import AgentSession
            from livekit.plugins import fishaudio

            session = AgentSession(
                llm=fishaudio.realtime.RealtimeModel(),
            )
            ```
        """
        api_key = api_key or os.environ.get("FISH_API_KEY")
        if not api_key:
            # an empty key would make the base fall back to OPENAI_API_KEY and send it here
            raise ValueError(
                "The api_key client option must be set either by passing api_key "
                "to the client or by setting the FISH_API_KEY environment variable"
            )

        resolved_base_url = base_url if is_given(base_url) else FISH_REALTIME_BASE_URL
        resolved_voice = voice if is_given(voice) else _impl.FISH_DEFAULT_VOICE
        resolved_max_session_duration = (
            max_session_duration if is_given(max_session_duration) else None
        )
        transcription = _impl.fish_input_transcription(input_transcription)
        resolved_turn_detection: SemanticVad | None = (
            turn_detection if is_given(turn_detection) else _impl.fish_default_turn_detection()
        )

        super().__init__(
            base_url=resolved_base_url,
            model=model,
            voice=resolved_voice,
            api_key=api_key,
            modalities=["audio", "text"],
            input_audio_transcription=transcription,
            turn_detection=resolved_turn_detection,
            http_session=http_session,
            max_session_duration=resolved_max_session_duration,
            conn_options=conn_options,
        )
        _impl.apply_fish_capabilities(self, turn_detection_given=is_given(turn_detection))
        # fish ignores a tag it can't read, so "en_us" or "english" would be dropped silently
        self._language: NotGivenOr[LanguageCode] = (
            LanguageCode(language) if is_given(language) else NOT_GIVEN
        )
        self._clock: RealtimeClock = clock
        self._provider_label = "Fish Audio Realtime API"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        sess = RealtimeSession(self, turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess


class RealtimeSession(_impl.FishRealtimeSession):
    """A session on the Fish Audio Realtime API."""

    def __init__(
        self, realtime_model: RealtimeModel, *, turn_detection_disabled: bool = False
    ) -> None:
        super().__init__(
            realtime_model,
            clock=realtime_model._clock,
            language=realtime_model._language,
            turn_detection_disabled=turn_detection_disabled,
        )

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        url, headers = super()._create_ws_url_and_headers()
        headers["User-Agent"] = USER_AGENT
        return url, headers

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        try:
            return await super()._create_ws_conn()
        except APIConnectionError as e:
            handshake_error = e.__cause__
            if not isinstance(handshake_error, aiohttp.WSServerHandshakeError):
                raise
            reason = _REFUSALS.get(handshake_error.status)
            if reason is None:
                raise
            error_code = None
            if handshake_error.headers is not None:
                error_code = handshake_error.headers.get("x-fish-error-code")
            raise APIStatusError(
                f"Fish Audio Realtime API refused the connection: {reason} ({error_code})",
                status_code=handshake_error.status,
                body={"code": error_code},
                retryable=False,
            ) from e
