from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

TTSEncoding = Literal["pcm_s16le",]
STTEncoding = Literal["pcm_s16le",]
# Lowest level of the server's log messages a session asks for.
LogLevel = Literal["debug", "info", "warning", "error"]


def _without_none(fields: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


@dataclass
class FullDuplexTTSJsonConfig:
    """Session tuning for `FullDuplexTTS`, sent to the server as `json_config`.

    A field left at `None` is not sent. See
    https://docs.gradium.ai/guides/full-duplex-tts#control-the-pace
    """

    turn_gap: int | None = None
    """The longest a speaker may wait before starting a turn, in steps of 80 ms, from 0 to 250.
    Unset, turns are about 0.55 s apart; 4 gives quick replies, 20 a calm exchange. Values above
    about 20 do not lengthen the silences."""

    rewrite_rules: str | None = None
    """Text rewriting rules, as a language or locale such as "en" or "fr", or "none". Defaults to
    the voice's language."""

    temp: float | None = None
    """Sampling temperature, from 0 to 1.4."""

    padding_bonus: float | None = None
    """Pauses inside a speaker's turn, from -2 to 5: negative shortens them, positive adds
    pauses. -0.75 suits dialogue; keep it between -0.75 and 0 for long sessions."""

    def to_dict(self) -> dict[str, Any]:
        """The fields that are set, keyed by their `json_config` name."""
        return _without_none(asdict(self))


@dataclass
class _FullDuplexSetup:
    """The `setup` message that opens a full-duplex session."""

    model_name: str
    output_format: str
    json_config: dict[str, Any]
    voice_id: str | None = None
    additional_voice_ids: list[str] | None = None
    pronunciation_id: str | None = None
    log_level: LogLevel | None = None
    type: Literal["setup"] = "setup"

    def to_json(self) -> str:
        message = _without_none(asdict(self))
        # the server takes json_config as a JSON string
        message["json_config"] = json.dumps(self.json_config)
        return json.dumps(message)
