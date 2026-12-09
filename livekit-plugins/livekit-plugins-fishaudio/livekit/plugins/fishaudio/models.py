from typing import Literal

TTSModels = Literal["s1", "s2-pro", "s2.1-pro", "s3-pro", "drama-3"]

STTModels = Literal["transcribe-stream-1", "transcribe-stream-2"]

TurnDetectionMode = Literal["auto", "vad", "manual"]

ConverseLanguages = Literal["en", "zh", "ja", "es", "pt", "fr", "de", "ko"]
"""Languages the agent can speak in a Converse (Duplex API) conversation."""

RealtimeModels = Literal["fish-realtime-v1-mini"]

RealtimeLanguages = Literal["en", "zh"]

RealtimeClock = Literal["input", "wall"]
"""What paces the Realtime API's reply audio: the caller's audio or the wall clock."""

OutputFormat = Literal["wav", "pcm", "mp3", "opus"]

LatencyMode = Literal["normal", "balanced", "low"]

MP3Bitrate = Literal[64, 128, 192]
"""MP3 bitrate in kbps."""

OpusBitrate = Literal[-1000, 24000, 32000, 48000, 64000]
"""Opus bitrate in bps. ``-1000`` selects Fish Audio's automatic bitrate."""
