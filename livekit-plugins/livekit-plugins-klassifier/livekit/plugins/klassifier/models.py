from typing import Literal

DEFAULT_BASE_URL = "https://api.klassifier.com/klassifier"
"""REST base of the Klassifier API (file transcription, text to speech)."""

DEFAULT_STREAM_URL = "https://api.klassifier.com:9092"
"""Socket.IO server for live transcription."""

API_KEY_ENV = "KLASSIFIER_API_KEY"


def is_retryable_status(status_code: int) -> bool:
    """Client errors (bad key, no credit, bad request) are final; server errors are retried."""
    return not (400 <= status_code < 500 and status_code not in (408, 429))


STT_SAMPLE_RATE = 16000
"""Live transcription takes 16 kHz, mono, 16-bit little-endian PCM."""

STTModels = Literal["large-v2", "large-v3", "medium", "small"]

# Spoken language codes, e.g. "en" or "tr". Any other code the account supports is accepted too.
STTLanguages = Literal[
    "ar",
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "ru",
    "sv",
    "tr",
    "uk",
    "zh",
]

TTSEngines = Literal["voicifier"]
"""tts_type of the voice. "voicifier" serves the standard voices."""

TTSVoices = Literal["sarah", "john", "emily"]
"""A few common voices; any voice name listed for the language works."""

# Target language codes of text to speech, e.g. "en-US" or "tr-TR".
TTSLanguages = Literal[
    "ar-SA",
    "de-DE",
    "en-GB",
    "en-US",
    "es-ES",
    "fr-FR",
    "it-IT",
    "ja-JP",
    "ko-KR",
    "nl-NL",
    "pt-BR",
    "ru-RU",
    "tr-TR",
    "zh-CN",
]
