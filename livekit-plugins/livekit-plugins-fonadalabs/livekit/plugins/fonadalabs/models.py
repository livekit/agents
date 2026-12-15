"""FonadaLabs model and language definitions.

Language lists are taken from the FonadaLabs API docs:

- Klone V3 Flash: https://fonadalabs.ai/docs/text-to-speech/klone-v3-flash
- Kapture 3.1:    https://fonadalabs.ai/docs/speech-to-text/kapture-v3-1

Klone voices are selected only by their 8-character Voice Arena ``share_id``.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from livekit.agents.language import LanguageCode

# ---------------------------------------------------------------------------
# Text-to-Speech
# ---------------------------------------------------------------------------

TTSModels = Literal["klone_v3_flash"]
"""``klone_v3_flash`` streams over a WebSocket."""

KLONE_V3_FLASH_LANGUAGES: dict[str, str] = {
    "bn": "Bengali",
    "en": "English",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}

TTSFlashLanguages = Literal[
    "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te", "ur",
    "Bengali", "English", "Gujarati", "Hindi", "Kannada", "Malayalam",
    "Marathi", "Odia", "Punjabi", "Tamil", "Telugu", "Urdu",
]  # fmt: skip
"""Languages accepted by Klone V3 Flash (ISO code or display name)."""

# ---------------------------------------------------------------------------
# Speech-to-Text
# ---------------------------------------------------------------------------

STTModels = Literal["kapture_v3_1"]
"""``kapture_v3_1`` = Kapture 3.1, the current FonadaLabs ASR model."""

KAPTURE_LANGUAGES: dict[str, str] = {
    "en": "English",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}

STTLanguages = Literal["auto", "en", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
"""Language codes accepted by Kapture 3.1; ``auto`` detects the spoken language."""

STTModes = Literal["native", "codemix"]
"""``native`` writes every word in the language's own script; ``codemix`` keeps
English words in Latin script (Hindi, Tamil, Telugu and ``auto`` only)."""

CODEMIX_LANGUAGES = frozenset({"auto", "hi", "ta", "te"})


# LanguageCode doesn't know Odia by its name or as "ory"; FonadaLabs uses "or".
_LANGUAGE_ALIASES: dict[str, str] = {"odia": "or", "ory": "or"}


def resolve_language(language: str, supported: Collection[str]) -> LanguageCode | None:
    """Return the API language code for *language* (code, display name or tag such as
    ``"hi-IN"``), or ``None`` if *supported* doesn't include it."""
    code = LanguageCode(language).language
    code = _LANGUAGE_ALIASES.get(code, code)
    return LanguageCode(code) if code in supported else None
