import time
from collections.abc import Callable
from typing import Generic, TypeVar
from urllib.parse import urlencode

from livekit.agents import tokenize

T = TypeVar("T")


class PeriodicCollector(Generic[T]):
    def __init__(self, callback: Callable[[T], None], *, duration: float) -> None:
        """
        Create a new periodic collector that accumulates values and calls the callback
        after the specified duration if there are values to report.

        Args:
            duration: Time in seconds between callback invocations
            callback: Function to call with accumulated value when duration expires
        """
        self._duration = duration
        self._callback = callback
        self._last_flush_time = time.monotonic()
        self._total: T | None = None

    def push(self, value: T) -> None:
        """Add a value to the accumulator"""
        if self._total is None:
            self._total = value
        else:
            self._total += value  # type: ignore
        if time.monotonic() - self._last_flush_time >= self._duration:
            self.flush()

    def flush(self) -> None:
        """Force callback to be called with current total if non-zero"""
        if self._total is not None:
            self._callback(self._total)
            self._total = None
        self._last_flush_time = time.monotonic()


def _to_deepgram_url(opts: dict, base_url: str, *, websocket: bool) -> str:
    # don't modify the original opts
    opts = opts.copy()
    if opts.get("keywords"):
        # convert keywords to a list of "keyword:intensifier"
        opts["keywords"] = [
            f"{keyword}:{intensifier}" for (keyword, intensifier) in opts["keywords"]
        ]
    if opts.get("replace"):
        # convert replace dict to a list of "term:replacement"
        # https://developers.deepgram.com/reference/speech-to-text/listen-streaming#query-replace
        opts["replace"] = [f"{term}:{replacement}" for term, replacement in opts["replace"].items()]

    # lowercase bools
    opts = {k: str(v).lower() if isinstance(v, bool) else v for k, v in opts.items()}

    if websocket and base_url.startswith("http"):
        base_url = base_url.replace("http", "ws", 1)

    elif not websocket and base_url.startswith("ws"):
        base_url = base_url.replace("ws", "http", 1)
    return f"{base_url}?{urlencode(opts, doseq=True)}"


def _format_speak_text(
    token: str, tokenizer: tokenize.WordTokenizer | tokenize.SentenceTokenizer
) -> str:
    """Build the ``Speak`` payload for one token.

    Word tokens are always space-suffixed so the server re-joins them into a phrase.
    Sentence tokens already carry their own internal spacing, so only add a separator
    when one is missing.
    """
    if isinstance(tokenizer, tokenize.WordTokenizer):
        return f"{token} "
    return token if token.endswith(" ") else f"{token} "
