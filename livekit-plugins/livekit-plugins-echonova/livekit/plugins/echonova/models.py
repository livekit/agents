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

"""Types and constants for the EchoNova API.

See https://echonova.ai/docs/developers for the API reference.
"""

from __future__ import annotations

from typing import Literal, TypedDict, Union

STTLanguages = Literal["auto", "ar", "en"]
"""Languages the speech-to-text models accept. ``"auto"`` detects Arabic or English per
segment and handles code-switching between them."""

TTSNumSteps = Literal[16, 32, 48, 64, 128]
"""Diffusion steps per synthesis. More steps are slower and smoother."""

TTSExpressiveness = Literal[0, 1, 2, 3]
"""How strongly emotions tagged in the text are performed."""


class _TerminologyKeywordBase(TypedDict):
    term: str
    """The term as it should be written in the transcript."""


class TerminologyKeyword(_TerminologyKeywordBase, total=False):
    """A custom terminology entry with optional matching hints.

    Only ``term`` is required. See
    https://echonova.ai/docs/developers/stt-terminology for how each field is used.
    """

    variants: list[str]
    """Other ways the term is heard or written that should map to it (at most 10)."""
    blocked: list[str]
    """Words that must never be replaced by the term (at most 20)."""
    context_words: list[str]
    """Words that make the term more likely when they occur nearby (at most 20)."""
    needs_context: bool
    """Only apply the term when one of ``context_words`` occurs nearby."""


Keyword = Union[str, TerminologyKeyword]
"""A terminology entry: a plain term, or a :class:`TerminologyKeyword` with hints."""

DEFAULT_BASE_URL = "https://api.echonova.ai"
DEFAULT_STT_SAMPLE_RATE = 16000
DEFAULT_TTS_SAMPLE_RATE = 24000
"""The rate the text-to-speech stream currently returns. The plugin always uses the rate
the server reports in each ``start`` message, so this only seeds ``TTS.sample_rate``."""

# TODO(echonova): replace with the Fusha (MSA) voice id from GET /v1/text-to-speech/voices.
DEFAULT_VOICE_ID = "66e5ef3a9c1d2b4f8a7e6c01"

STT_MODEL = "sada-asr"
TTS_MODEL = "echonova-tts"

MIN_STT_SAMPLE_RATE = 8000
MAX_STT_SAMPLE_RATE = 48000
MAX_TTS_TEXT_CHARACTERS = 500
MAX_KEYWORDS = 500
MAX_KEYWORD_CHARACTERS = 100
MAX_KEYWORD_VARIANTS = 10
MAX_KEYWORD_BLOCKED = 20
MAX_KEYWORD_CONTEXT_WORDS = 20
MAX_TERMINOLOGY_MESSAGE_BYTES = 64 * 1024
