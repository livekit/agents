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

"""Helpers shared by the speech-to-text and text-to-speech clients."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError

from .models import (
    DEFAULT_BASE_URL,
    MAX_KEYWORD_BLOCKED,
    MAX_KEYWORD_CHARACTERS,
    MAX_KEYWORD_CONTEXT_WORDS,
    MAX_KEYWORD_VARIANTS,
    MAX_KEYWORDS,
    MAX_TERMINOLOGY_MESSAGE_BYTES,
    Keyword,
)

API_KEY_ENV = "ECHONOVA_API_KEY"
BASE_URL_ENV = "ECHONOVA_BASE_URL"

# WebSocket close codes from https://echonova.ai/docs/developers/errors
CLOSE_NORMAL = 1000
CLOSE_GOING_AWAY = 1001  # the server is restarting: reconnect
CLOSE_POLICY_VIOLATION = 1008  # invalid message or frame
CLOSE_TOO_BIG = 1009  # frame over 1 MiB
CLOSE_UPSTREAM_ERROR = 1011  # transcription failed: reconnect after a short wait
CLOSE_INSUFFICIENT_BALANCE = 4002
CLOSE_SESSION_EXPIRED = 4008  # idle timeout or maximum session length: reconnect
CLOSE_SPENDING_LIMIT = 4029

# Error codes sent in {"type": "error", "code": ...} messages, as HTTP statuses
_ERROR_CODE_STATUS = {
    "invalid_message": 400,
    "validation_failed": 400,
    "voice_not_found": 404,
    "frame_too_large": 413,
    "insufficient_balance": 402,
    "spending_limit": 402,
    "upstream_error": 502,
}

_HARD_BREAKS = frozenset(".!?؟…")
_SOFT_BREAKS = frozenset("،,؛;:")
_TERMINOLOGY_FIELDS = frozenset(("term", "variants", "blocked", "context_words", "needs_context"))


def resolve_api_key(api_key: str | None) -> str:
    """Return the API key, falling back to ``ECHONOVA_API_KEY``.

    Raises:
        ValueError: If no key is given or set in the environment.
    """
    key = api_key or os.environ.get(API_KEY_ENV)
    if not key:
        raise ValueError(
            "EchoNova API key is required, either as argument or by setting the "
            f"{API_KEY_ENV} environment variable"
        )
    return key


def resolve_base_url(base_url: str | None) -> str:
    """Return the API base URL, falling back to ``ECHONOVA_BASE_URL`` and the default."""
    return (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")


def http_url(base_url: str, path: str) -> str:
    """Build an HTTP(S) URL from a base URL given as ``http(s)://`` or ``ws(s)://``."""
    if base_url.startswith("wss://"):
        base_url = "https://" + base_url[len("wss://") :]
    elif base_url.startswith("ws://"):
        base_url = "http://" + base_url[len("ws://") :]
    return base_url + path


def ws_url(base_url: str, path: str) -> str:
    """Build a WebSocket URL from a base URL given as ``http(s)://`` or ``ws(s)://``."""
    if base_url.startswith("https://"):
        base_url = "wss://" + base_url[len("https://") :]
    elif base_url.startswith("http://"):
        base_url = "ws://" + base_url[len("http://") :]
    return base_url + path


def to_mono(frame: rtc.AudioFrame) -> rtc.AudioFrame:
    """Average the channels of a multichannel frame; mono frames are returned as is."""
    if frame.num_channels == 1:
        return frame
    samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
    # average in floating point so loud channels do not overflow
    mono = samples.mean(axis=1).astype(np.int16)
    return rtc.AudioFrame(
        data=mono.tobytes(),
        sample_rate=frame.sample_rate,
        num_channels=1,
        samples_per_channel=frame.samples_per_channel,
    )


def auth_headers(api_key: str) -> dict[str, str]:
    """The bearer authorization header, used on REST calls and WebSocket upgrades."""
    return {"Authorization": f"Bearer {api_key}"}


def error_status(code: object) -> int:
    """The HTTP status that matches an EchoNova error code, 500 when unknown."""
    return _ERROR_CODE_STATUS.get(code, 500) if isinstance(code, str) else 500


_HANDSHAKE_REASONS = {
    401: "invalid API key",
    402: "insufficient balance or spending limit reached",
    403: "the API key has no access to this service",
    429: "rate limited or all of the workspace's concurrent streams in use",
}


def handshake_error(service: str, status: int) -> APIStatusError:
    """Map a refused WebSocket upgrade to an API error.

    Only the status is kept: the handshake error's request info carries the
    authorization header. 429 is retryable and other 4xx statuses are final, by
    :class:`APIStatusError`'s rule.
    """
    reason = _HANDSHAKE_REASONS.get(status, "connection refused")
    return APIStatusError(f"EchoNova {service}: {reason}", status_code=status)


def close_error(service: str, close_code: int | None, error_code: str | None = None) -> APIError:
    """Map a close the client did not ask for to an API error.

    Only the close code and the documented error code are used: the provider's
    message can echo customer content, so it stays out of the error.

    Args:
        service: ``"STT"`` or ``"TTS"``, for the message.
        close_code: The WebSocket close code, if any.
        error_code: The ``code`` of an ``error`` message received before the close.
    """
    if close_code == CLOSE_INSUFFICIENT_BALANCE:
        return APIStatusError(
            f"EchoNova {service}: insufficient balance",
            status_code=402,
            body=error_code,
            retryable=False,
        )
    if close_code == CLOSE_SPENDING_LIMIT:
        return APIStatusError(
            f"EchoNova {service}: spending limit reached",
            status_code=402,
            body=error_code,
            retryable=False,
        )
    if close_code in (CLOSE_POLICY_VIOLATION, CLOSE_TOO_BIG):
        return APIStatusError(
            f"EchoNova {service} rejected a message (close code {close_code})",
            status_code=error_status(error_code) if error_code else 400,
            body=error_code,
            retryable=False,
        )
    return APIConnectionError(
        f"EchoNova {service} connection closed unexpectedly (close code {close_code})"
    )


def error_from_response(service: str, status: int, body: str) -> APIStatusError:
    """Build an error from a REST error envelope.

    The envelope is ``{"success": false, "statusCode": ..., "errorMessage": "..."}``;
    ``errorMessage`` describes a rejected parameter, never the submitted content.
    """
    message: str | None = None
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("errorMessage"), str):
        message = data["errorMessage"]
    return APIStatusError(
        f"EchoNova {service} request failed" + (f": {message}" if message else ""),
        status_code=status,
        body=message,
    )


def unwrap_envelope(payload: object) -> dict[str, Any]:
    """Return the ``data`` object of a successful response envelope.

    Raises:
        APIError: If the payload is not an envelope with an object ``data``.
    """
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict):
            return data
    raise APIError("EchoNova returned an unexpected response", retryable=False)


def terminology_payload(keywords: Sequence[Keyword] | None) -> dict[str, Any] | None:
    """Validate keywords and build the ``terminology`` object the API takes.

    Args:
        keywords: Plain terms or :class:`~livekit.plugins.echonova.TerminologyKeyword`
            entries. ``None`` or an empty list means no terminology.

    Returns:
        ``{"keywords": [...]}``, or ``None`` when there are no keywords.

    Raises:
        ValueError: If the list breaks one of the documented limits.
    """
    if keywords is None:
        return None
    if isinstance(keywords, (str, dict)):
        raise ValueError("keywords must be a list of terms, not a single term")
    if len(keywords) > MAX_KEYWORDS:
        raise ValueError(f"at most {MAX_KEYWORDS} keywords are allowed, got {len(keywords)}")
    if not keywords:
        return None

    entries: list[str | dict[str, Any]] = []
    for keyword in keywords:
        if isinstance(keyword, str):
            entries.append(_check_term(keyword, "keyword"))
            continue
        if not isinstance(keyword, dict):
            raise ValueError("each keyword must be a string or a TerminologyKeyword dict")
        unknown = set(keyword) - _TERMINOLOGY_FIELDS
        if unknown:
            raise ValueError(f"unknown keyword fields: {', '.join(sorted(unknown))}")
        entry: dict[str, Any] = {"term": _check_term(keyword.get("term"), "term")}
        for field, limit in (
            ("variants", MAX_KEYWORD_VARIANTS),
            ("blocked", MAX_KEYWORD_BLOCKED),
            ("context_words", MAX_KEYWORD_CONTEXT_WORDS),
        ):
            if field in keyword:
                values = keyword[field]  # type: ignore[literal-required]
                if not isinstance(values, list) or len(values) > limit:
                    raise ValueError(f"{field} must be a list of at most {limit} strings")
                entry[field] = [_check_term(v, field) for v in values]
        if "needs_context" in keyword:
            if not isinstance(keyword["needs_context"], bool):
                raise ValueError("needs_context must be a bool")
            entry["needs_context"] = keyword["needs_context"]
        entries.append(entry)

    payload = {"keywords": entries}
    message = json.dumps({"type": "terminology", "terminology": payload}, ensure_ascii=False)
    if len(message.encode("utf-8")) > MAX_TERMINOLOGY_MESSAGE_BYTES:
        raise ValueError(
            f"the terminology list is over {MAX_TERMINOLOGY_MESSAGE_BYTES // 1024} KiB when sent"
        )
    return payload


def _check_term(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} entries must be non-empty strings")
    if len(value) > MAX_KEYWORD_CHARACTERS:
        raise ValueError(f"{field} entries must be at most {MAX_KEYWORD_CHARACTERS} characters")
    return value


def merge_keywords(user: Sequence[Keyword] | None, session: Sequence[str]) -> list[Keyword]:
    """Combine user keywords with framework-managed session keyterms.

    User entries come first and win; session terms already present are skipped, and
    the result is capped at the API's keyword limit.
    """
    merged: list[Keyword] = list(user or [])
    seen = {k if isinstance(k, str) else k.get("term", "") for k in merged}
    for term in session:
        if term and term not in seen:
            seen.add(term)
            merged.append(term)
    return merged[:MAX_KEYWORDS]


def split_text(text: str, *, max_characters: int) -> list[str]:
    """Split text into pieces of at most ``max_characters`` for the synthesis API.

    Text that fits is returned as one piece. Longer text is cut after the last
    sentence mark that fits (``. ! ? ؟ …``), else after a clause mark (``، , ؛ ; :``),
    else at the last whitespace, and only as a last resort mid-word. Whitespace at a
    cut is dropped; everything else is kept verbatim.

    Returns:
        The pieces in order; empty when the text has no non-whitespace characters.
    """
    if max_characters <= 0:
        raise ValueError("max_characters must be positive")

    text = text.strip()
    chunks: list[str] = []
    while len(text) > max_characters:
        cut = _find_cut(text, max_characters)
        chunk = text[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks


def _find_cut(text: str, limit: int) -> int:
    # a mark counts as a boundary only when whitespace (or the cut) follows it
    for marks in (_HARD_BREAKS, _SOFT_BREAKS):
        for i in range(limit - 1, 0, -1):
            if text[i] in marks and (i + 1 >= len(text) or text[i + 1].isspace()):
                return i + 1
    for i in range(limit, 0, -1):
        if text[i].isspace():
            return i
    return limit
