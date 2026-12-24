from typing import Literal

###############################################################################
#                                    TTS                                      #
###############################################################################

TTSEncoding = Literal["pcm_s16le"]
"""
.. deprecated::
    1.5.5 Encoding should not be parameterized.
    Only `pcm_s16le`is allowed. Prefer using `AUDIO_ENCODING` from constants.py.
"""

TTSModels = Literal[
    "sonic-3.6", "sonic-3.6-2026-08-27", "sonic-3.5", "sonic-3", "sonic-lite", "sonic-preview"
]
"""See [the docs](https://docs.cartesia.ai/build-with-cartesia/tts-models/latest) for all options."""

TTSLanguages = Literal[
    "en",
    "es",
    "fr",
    "de",
    "pt",
    "zh",
    "ja",
    "hi",
    "ko",
    "it",
    "nl",
    "pl",
    "ru",
    "sv",
    "tr",
    "tl",
    "bg",
    "ro",
    "ar",
    "cs",
    "el",
    "fi",
    "hr",
    "ms",
    "sk",
    "da",
    "ta",
    "uk",
    "hu",
    "no",
    "vi",
    "bn",
    "th",
    "he",
    "ka",
    "id",
    "te",
    "gu",
    "kn",
    "ml",
    "mr",
    "or",
    "pa",
    "ur",
]
"""See [the docs](https://docs.cartesia.ai/build-with-cartesia/tts-models/latest) for all options."""

TTSDefaultVoiceId = "f786b574-daa5-4673-aa0c-cbe3e8534c02"  # Katie - Friendly Fixer
TTSVoiceSpeed = Literal["fastest", "fast", "normal", "slow", "slowest"]

# up to date as of 2025-10-24, refer to https://docs.cartesia.ai/api-reference/tts/bytes#body-generation-config-emotion
TTSVoiceEmotion = Literal[
    "Happy",
    "Excited",
    "Enthusiastic",
    "Elated",
    "Euphoric",
    "Triumphant",
    "Amazed",
    "Surprised",
    "Flirtatious",
    "Joking/Comedic",
    "Curious",
    "Content",
    "Peaceful",
    "Serene",
    "Calm",
    "Grateful",
    "Affectionate",
    "Trust",
    "Sympathetic",
    "Anticipation",
    "Mysterious",
    "Angry",
    "Mad",
    "Outraged",
    "Frustrated",
    "Agitated",
    "Threatened",
    "Disgusted",
    "Contempt",
    "Envious",
    "Sarcastic",
    "Ironic",
    "Sad",
    "Dejected",
    "Melancholic",
    "Disappointed",
    "Hurt",
    "Guilty",
    "Bored",
    "Tired",
    "Rejected",
    "Nostalgic",
    "Wistful",
    "Apologetic",
    "Hesitant",
    "Insecure",
    "Confused",
    "Resigned",
    "Anxious",
    "Panicked",
    "Alarmed",
    "Scared",
    "Neutral",
    "Proud",
    "Confident",
    "Distant",
    "Skeptical",
    "Contemplative",
    "Determined",
]


def _is_sonic_3(model: str) -> bool:
    return model.startswith("sonic-3")


###############################################################################
#                                    STT                                      #
###############################################################################

STTEncoding = Literal["pcm_s16le"]
"""
.. deprecated::
    1.5.5 Encoding should not be parameterized.
    Only `pcm_s16le`is allowed. Prefer using `AUDIO_ENCODING` from constants.py.
"""

TurnDetectingSTTModel = Literal["ink-2", "ink-preview"]
"""
STT models that support turn detection.

``ink-2`` transcribes English, French, Hindi, Japanese, and Spanish.
``ink-preview`` transcribes 44 languages and also accepts language hints and returns
detected languages and word timestamps.

See [the docs](https://docs.cartesia.ai/build-with-cartesia/stt-models/latest) for all options.
"""

STTModels = Literal["ink-whisper"] | TurnDetectingSTTModel
"""See [the docs](https://docs.cartesia.ai/build-with-cartesia/stt-models/latest) for all options."""

STTLanguages = Literal[
    "en",
    "de",
    "es",
    "fr",
    "ja",
    "pt",
    "zh",
    "hi",
    "ko",
    "it",
    "nl",
    "pl",
    "ru",
    "sv",
    "tr",
    "tl",
    "bg",
    "ro",
    "ar",
    "cs",
    "el",
    "fi",
    "hr",
    "ms",
    "sk",
    "da",
    "ta",
    "uk",
    "hu",
    "no",
    "vi",
    "bn",
    "th",
    "he",
    "ka",
    "id",
    "te",
    "gu",
    "kn",
    "ml",
    "mr",
    "or",
    "pa",
    "ur",
    "yue",
]
"""See [the docs](https://docs.cartesia.ai/build-with-cartesia/stt-models/latest) for all options."""
