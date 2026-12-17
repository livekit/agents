# Copyright 2023 LiveKit, Inc.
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

from dataclasses import dataclass, field
from typing import Literal

# Typecast TTS models. Keep str accepted by TTS for models added by Typecast.
TTSModels = Literal["ssfm-v21", "ssfm-v30", "ssfm-v31"]

# Default voice ID (Olivia - supports multiple emotions)
DEFAULT_VOICE_ID = "tc_62a8975e695ad26f7fb514d1"

# Audio format options
AudioFormat = Literal["wav", "mp3"]

# Timestamp alignment granularity supported by the timestamp API.
TimestampGranularity = Literal["word", "character"]

# Supported languages (ISO 639-3 codes)
TTSLanguages = Literal[
    "eng",  # English
    "kor",  # Korean
    "jpn",  # Japanese
    "zho",  # Chinese
    "spa",  # Spanish
    "deu",  # German
    "fra",  # French
    "ita",  # Italian
    "rus",  # Russian
    "ara",  # Arabic
    "por",  # Portuguese
    "nld",  # Dutch
    "pol",  # Polish
    "swe",  # Swedish
    "tur",  # Turkish
    "hin",  # Hindi
    "tha",  # Thai
    "vie",  # Vietnamese
    "ind",  # Indonesian
    "ell",  # Greek
    "tam",  # Tamil
    "tgl",  # Tagalog
    "fin",  # Finnish
    "slk",  # Slovak
    "hrv",  # Croatian
    "ukr",  # Ukrainian
    "dan",  # Danish
    "msa",  # Malay
    "ces",  # Czech
    "bul",  # Bulgarian
    "ron",  # Romanian
    "ben",  # Bengali
    "hun",  # Hungarian
    "nan",  # Min Nan
    "nor",  # Norwegian
    "pan",  # Punjabi
    "yue",  # Cantonese
]


@dataclass
class Voice:
    """Typecast voice returned by the voices API."""

    id: str
    name: dict[str, str]
    models: list[str] = field(default_factory=list)
    metadata: dict[str, object] | None = None


@dataclass
class PromptOptions:
    """Preset or context-aware controls for voice expression."""

    emotion_type: Literal["preset", "smart"] = "preset"
    emotion_preset: str = "normal"
    emotion_intensity: float = 1.0
    previous_text: str | None = None
    next_text: str | None = None

    def to_dict(self) -> dict[str, object]:
        if self.emotion_type == "smart":
            values: dict[str, object | None] = {
                "emotion_type": "smart",
                "previous_text": self.previous_text,
                "next_text": self.next_text,
            }
            return {key: value for key, value in values.items() if value is not None}
        if self.emotion_type != "preset":
            raise ValueError("emotion_type must be 'preset' or 'smart'")
        if self.previous_text is not None or self.next_text is not None:
            raise ValueError("previous_text and next_text require smart emotion")
        return {
            "emotion_type": "preset",
            "emotion_preset": self.emotion_preset,
            "emotion_intensity": self.emotion_intensity,
        }


@dataclass
class OutputOptions:
    """Controls the generated audio format and sound characteristics."""

    volume: int | None = None
    audio_pitch: int = 0
    audio_tempo: float = 1.0
    audio_format: AudioFormat = "wav"
    target_lufs: float | None = None
    remove_silence_ms: int | None = None

    def to_dict(self) -> dict[str, object]:
        if self.volume is not None and self.target_lufs is not None:
            raise ValueError("volume and target_lufs cannot be used together")
        values: dict[str, object | None] = {
            "volume": self.volume,
            "audio_pitch": self.audio_pitch,
            "audio_tempo": self.audio_tempo,
            "audio_format": self.audio_format,
            "target_lufs": self.target_lufs,
            "remove_silence_ms": self.remove_silence_ms,
        }
        return {key: value for key, value in values.items() if value is not None}
