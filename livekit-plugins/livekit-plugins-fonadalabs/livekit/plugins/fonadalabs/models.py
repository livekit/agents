"""FonadaLabs model and language definitions.

Language lists are taken from the FonadaLabs API docs:

- Klone V3 Flash: https://fonadalabs.ai/docs/text-to-speech/klone-v3-flash
- Kapture 3.1:    https://fonadalabs.ai/docs/speech-to-text/kapture-v3-1

Klone voices are selected only by their 8-character Voice Arena ``share_id``.
"""

from __future__ import annotations

from typing import Literal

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


def resolve_language(
    language: str, supported: dict[str, str], aliases: dict[str, str] | None = None
) -> str | None:
    """Return the API language code for *language* (code, display name or tag such as
    ``"hi-IN"``), or ``None``."""
    value = language.strip()
    if value in supported:
        return value
    lowered = value.lower()
    if aliases and lowered in aliases and aliases[lowered] in supported:
        return aliases[lowered]
    for code, name in supported.items():
        if lowered == code.lower() or lowered == name.lower():
            return code
    # Tags like "hi-IN" / "hi_IN": match on the language part.
    base = lowered.replace("_", "-").split("-", 1)[0]
    if base != lowered:
        return resolve_language(base, supported, aliases)
    return None


# Odia is "or" on Flash; also accept "ory", the code FonadaLabs uses elsewhere.
FLASH_LANGUAGE_ALIASES: dict[str, str] = {"ory": "or"}
