# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Speech-to-text for NVIDIA Nemotron Transcribe over HTTP.

Nemotron Transcribe is served as an offline HTTP API: it transcribes one whole
recording per request and does not stream. The server may be the Nemotron
Transcribe NIM or any other server that offers the same OpenAI-style
``/v1/chat/completions`` route with an audio input.
"""

from __future__ import annotations

import asyncio
import base64
import os
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from .log import logger

DEFAULT_MODEL = "nvidia-nemotron-3p5-transcribe"


@dataclass
class _TranscribeOptions:
    base_url: str
    model: str
    language: str | None
    prompt: str | None


class TranscribeSTT(stt.STT):
    """Transcribe finished audio segments with NVIDIA Nemotron Transcribe.

    The service is offline: it returns one final transcript per request and has
    no interim results. Use it with a VAD so the agent session sends complete
    speech segments, for example ``AgentSession(stt=TranscribeSTT(...), vad=...)``.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str = DEFAULT_MODEL,
        language: NotGivenOr[str] = NOT_GIVEN,
        prompt: NotGivenOr[str] = NOT_GIVEN,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Nemotron Transcribe client.

        Args:
            base_url: Server URL that includes the API version, for example
                ``"http://localhost:9000/v1"``.
            model: Model name sent in the request.
            language: Language hint, such as ``"en"``. The hint can change the
                transcript text. ``SpeechData.language`` is this hint, or an empty
                string when no hint is set, because the server does not report a
                detected language.
            prompt: Optional instruction sent with the audio. Use a template from the
                NIM documentation, for example :meth:`contextual_prompt`. Free text can
                make the model answer the speech instead of transcribing it.
            api_key: Optional key for deployments that require one. A key passed
                here is always sent. An empty string sends no key. When omitted, the
                plugin reads ``NVIDIA_API_KEY``, but only for an ``https://``
                ``base_url``, so a hosted key does not go over plain ``http``. An
                ``https`` server that you do not trust still receives it, so pass
                ``api_key=""`` in that case. With no key, no authorization header
                is sent.
            http_session: Optional ``aiohttp`` session to reuse.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False,
                interim_results=False,
                offline_recognize=True,
            )
        )
        self._opts = _TranscribeOptions(
            base_url=base_url.rstrip("/"),
            model=model,
            language=language if is_given(language) else None,
            prompt=prompt if is_given(prompt) else None,
        )
        self._api_key = self._resolve_api_key(api_key, self._opts.base_url)
        self._session = http_session

    @staticmethod
    def _resolve_api_key(api_key: NotGivenOr[str], base_url: str) -> str:
        if is_given(api_key):
            return api_key
        env_key = os.environ.get("NVIDIA_API_KEY", "")
        if not env_key:
            return ""
        if urlparse(base_url).scheme == "https":
            return env_key
        logger.info(
            "NVIDIA_API_KEY is set but is not sent to a non-https URL. "
            "Pass api_key to send a key to this server."
        )
        return ""

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "NVIDIA"

    @staticmethod
    def contextual_prompt(terms: Sequence[str], domain: str = "technical") -> str:
        """Return the contextual prompt from the NVIDIA NIM documentation.

        The text follows the "Contextual Transcription" example in the Nemotron
        Transcribe NIM documentation. The terms are hints in the instruction, not a
        word-boosting field.

        Args:
            terms: Words or phrases the audio can contain. List only terms that are
                likely to be spoken.
            domain: Word that describes the discussion. The documentation example
                uses ``"technical"``.
        """
        if len(terms) > 2:
            listed = f"{', '.join(terms[:-1])}, and {terms[-1]}"
        else:
            listed = " and ".join(terms)
        return (
            f"Transcribe this English {domain} discussion with punctuation and capitalization. "
            f"Vocabulary hints: {listed}. Use these spellings only when supported by the "
            "speech; do not add a term merely because it appears in this list. "
            "Return only the transcript."
        )

    def update_options(
        self,
        *,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        prompt: NotGivenOr[str | None] = NOT_GIVEN,
    ) -> None:
        """Change the language hint or the prompt. ``None`` clears a value."""
        if is_given(language):
            self._opts.language = language
        if is_given(prompt):
            self._opts.prompt = prompt

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        lang = language if is_given(language) else self._opts.language
        wav = base64.b64encode(rtc.combine_audio_frames(buffer).to_wav_bytes()).decode("ascii")

        content: list[dict] = [
            {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}
        ]
        if self._opts.prompt:
            content.append({"type": "text", "text": self._opts.prompt})

        body: dict = {
            "model": self._opts.model,
            "messages": [{"role": "user", "content": content}],
            "stream": False,
        }
        if lang:
            body["language"] = lang

        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        url = f"{self._opts.base_url}/chat/completions"

        try:
            async with self._ensure_session().post(
                url,
                json=body,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
                raise_for_status=False,
            ) as resp:
                if resp.status >= 400:
                    raise APIStatusError(
                        f"Nemotron Transcribe request failed: {(await resp.text())[:300]}",
                        status_code=resp.status,
                        request_id=resp.headers.get("x-request-id"),
                    )
                data = await resp.json()
        except APIStatusError:
            raise
        except asyncio.TimeoutError:
            raise APITimeoutError("Nemotron Transcribe request timed out") from None
        except aiohttp.ClientError as e:
            raise APIConnectionError(f"Nemotron Transcribe request failed: {e}") from e
        except ValueError as e:
            raise APIConnectionError("Nemotron Transcribe returned invalid JSON") from e

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise APIConnectionError("Nemotron Transcribe returned an unexpected response") from e
        if content is not None and not isinstance(content, str):
            raise APIConnectionError("Nemotron Transcribe returned a transcript that is not text")
        text = (content or "").strip()

        if not text:
            logger.debug("Nemotron Transcribe returned an empty transcript")

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=LanguageCode(lang or ""), text=text)],
        )
