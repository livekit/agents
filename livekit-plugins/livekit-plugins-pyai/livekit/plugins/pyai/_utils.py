"""Shared configuration for PyAI speech requests."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlencode

from livekit.agents import NotGivenOr


@dataclass(frozen=True)
class Connection:
    """Server-side API credentials and endpoint origin."""

    base_url: str
    api_key: str = field(repr=False)

    @classmethod
    def create(cls, base_url: str, api_key: NotGivenOr[str]) -> Connection:
        key = api_key if isinstance(api_key, str) else os.environ.get("PYAI_API_KEY")
        if not key:
            raise ValueError("A PyAI API key is required (pass api_key= or set PYAI_API_KEY).")
        return cls(base_url.rstrip("/"), key)

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def hear_stream_url(self, *, model: str, sample_rate: int, language: str) -> str:
        """Build the streaming URL without putting credentials in the query string."""
        base = self.base_url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
        params = {
            "protocol": "pyai-hear-v1",
            "model": model,
            "sample_rate": str(sample_rate),
            "encoding": "pcm16",
            "interim_results": "true",
        }
        if language:
            params["language"] = language
        return f"{base}/v1/audio/transcriptions/stream?{urlencode(params)}"
