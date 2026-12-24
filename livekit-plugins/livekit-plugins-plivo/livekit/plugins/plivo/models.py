from typing import Literal

TTSModels = Literal["koyal-v1"]

TTSLanguages = Literal["hi", "bn", "ta", "te", "mr", "gu", "kn", "en-IN", "en-US", "en-GB", "en-AU"]
"""Language codes sent to the TTS API."""

TTSSampleRates = Literal[8000, 16000, 22050, 24000, 32000, 44100, 48000]
"""Sample rates, in Hz, of the 16-bit PCM audio."""

TTSDefaultVoiceId = "lC7qzMoRE7SSjaNCVeff"  # Hailey, a US English voice

STTModels = Literal["mayna-v1", "mayna"]

STTLanguages = Literal[
    "as",
    "bn",
    "en",
    "en-IN",
    "en-US",
    "es",
    "gu",
    "hi",
    "kn",
    "ml",
    "mr",
    "ne",
    "or",
    "pa",
    "ta",
    "te",
]
"""Language codes sent to the STT API."""
