"""Unit tests for the Smallest AI TTS auto_mode chunker (no network)."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace

import pytest

from livekit.agents import tokenize
from livekit.agents.utils import aio
from livekit.plugins.smallestai import tts as smallestai_tts
from livekit.plugins.smallestai.tts import (
    TTS as SmallestTTS,
    _drain_wait_timeout,
    _EagerChunker,
    _is_drained,
    _resolve_max_buffer_delay_ms,
)

pytestmark = pytest.mark.plugin("smallestai")


def _chunks(text: str, **kw: int) -> list[str]:
    chunker = _EagerChunker(first_chunk_min_chars=kw.pop("first_chunk_min_chars", 25), **kw)
    out: list[str] = []
    for token in re.findall(r"\S+\s*", text):  # word-sized deltas, like an LLM stream
        out += chunker.push(token)
    tail = chunker.flush()
    return out + ([tail] if tail else [])


def test_first_sentence_released_then_whole_sentences() -> None:
    assert _chunks(
        "Sure, I can help you with that. Could you please confirm your account number?"
    ) == [
        "Sure, I can help you with that.",
        "Could you please confirm your account number?",
    ]


def test_short_first_sentence_goes_out_alone() -> None:
    assert _chunks("Hello! Thanks for calling. How can I help you today?") == [
        "Hello!",
        "Thanks for calling.",
        "How can I help you today?",
    ]


def test_first_chunk_cut_at_clause_once_long_enough() -> None:
    chunks = _chunks(
        "I have gone ahead and checked the details on your account, and it looks like "
        "your last payment was received. Thanks!"
    )
    assert chunks[0] == "I have gone ahead and checked the details on your account,"
    assert chunks[1] == "and it looks like your last payment was received."


def test_numbers_are_not_split() -> None:
    chunks = _chunks("Your balance is $1,250.50 today. The rate is 3.5 percent.")
    assert "".join(chunks).replace(" ", "") == "Yourbalanceis$1,250.50today.Therateis3.5percent."
    assert all(not c.endswith(("1,", "3.")) for c in chunks)


def test_unpunctuated_first_sentence_is_capped() -> None:
    chunks = _chunks(
        "Just to make sure I have everything right you would like to move your delivery "
        "from Tuesday to Friday afternoon and keep the same address on file."
    )
    assert len(chunks[0]) <= 60
    assert " ".join(chunks) == (
        "Just to make sure I have everything right you would like to move your delivery "
        "from Tuesday to Friday afternoon and keep the same address on file."
    )


def test_no_text_is_lost() -> None:
    text = "One. Two three, four five six seven eight nine ten. Eleven? Twelve!"
    assert " ".join(_chunks(text)) == text


def test_auto_mode_defaults_to_false() -> None:
    """Regression: auto_mode must default to False (opt-in) so upgrading the plugin
    doesn't silently change synthesis behavior for existing callers."""
    provider = SmallestTTS(api_key="test-key")
    assert provider._opts.auto_mode is False
    assert _resolve_max_buffer_delay_ms(provider._opts) == 3000


def test_max_buffer_delay_resolves_per_mode_and_survives_toggle() -> None:
    """Regression: update_options(auto_mode=...) must re-resolve the mode-dependent
    default on each toggle, not freeze whichever default applied at construction time."""
    provider = SmallestTTS(api_key="test-key")  # auto_mode=False by default
    assert _resolve_max_buffer_delay_ms(provider._opts) == 3000

    provider.update_options(auto_mode=True)
    assert _resolve_max_buffer_delay_ms(provider._opts) == 0

    provider.update_options(auto_mode=False)
    assert _resolve_max_buffer_delay_ms(provider._opts) == 3000


def test_explicit_max_buffer_delay_is_not_overridden_by_auto_mode_toggle() -> None:
    provider = SmallestTTS(api_key="test-key", max_buffer_delay_ms=1500)
    assert _resolve_max_buffer_delay_ms(provider._opts) == 1500

    provider.update_options(auto_mode=True)
    assert _resolve_max_buffer_delay_ms(provider._opts) == 1500


def test_is_drained_requires_full_idle_window_measured_from_finalize() -> None:
    """Regression: an audio frame for an earlier clause landing just before finalization
    must not let a short post-finalize timeout alone count as drained."""
    # last_event_time predates finalized_at; only 0.5s of real post-finalize silence.
    assert not _is_drained(received_chunk=True, finalized_at=0.1, last_event_time=0.05, now=0.6)
    # A full idle window measured from finalize_at (not the earlier frame) passes.
    assert _is_drained(received_chunk=True, finalized_at=0.1, last_event_time=0.05, now=1.2)


def test_is_drained_false_before_finalize() -> None:
    assert not _is_drained(received_chunk=True, finalized_at=None, last_event_time=0.0, now=10.0)


def test_is_drained_false_without_any_chunk() -> None:
    assert not _is_drained(received_chunk=False, finalized_at=0.0, last_event_time=0.0, now=10.0)


def test_drain_wait_timeout_uses_full_window_before_eligible() -> None:
    # Not finalized yet, or finalized but no chunk has ever arrived: no deadline to cap to.
    assert _drain_wait_timeout(
        received_chunk=False, finalized_at=None, last_event_time=0.0, now=0.0
    ) == pytest.approx(0.6)
    assert _drain_wait_timeout(
        received_chunk=False, finalized_at=0.0, last_event_time=0.0, now=0.0
    ) == pytest.approx(0.6)


def test_drain_wait_timeout_caps_to_remaining_drain_window() -> None:
    """Regression: finalizing mid-poll must not add an extra idle-window-sized pause -
    the next wait should be capped at whatever's left until the drain deadline."""
    # finalized_at=0.1, last frame at 0.05, now=0.5 -> deadline is 0.1+0.6=0.7, 0.2s left.
    assert _drain_wait_timeout(
        received_chunk=True, finalized_at=0.1, last_event_time=0.05, now=0.5
    ) == pytest.approx(0.2)
    # Right at the deadline: nothing left to wait for.
    assert _drain_wait_timeout(
        received_chunk=True, finalized_at=0.1, last_event_time=0.05, now=0.7
    ) == pytest.approx(0.0)
    # Past the deadline: clamped to zero, never negative.
    assert _drain_wait_timeout(
        received_chunk=True, finalized_at=0.1, last_event_time=0.05, now=5.0
    ) == pytest.approx(0.0)


class _FailingSentenceStream(tokenize.SentenceStream):
    def push_text(self, text: str) -> None:
        raise ValueError("tokenizer exploded")

    def flush(self) -> None:
        pass

    def end_input(self) -> None:
        self._do_close()

    async def aclose(self) -> None:
        self._do_close()


class _FailingSentenceTokenizer(tokenize.SentenceTokenizer):
    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        raise NotImplementedError

    def stream(self, *, language: str | None = None) -> tokenize.SentenceStream:
        return _FailingSentenceStream()


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_str(self, data: str) -> None:
        self.sent.append(data)


def _bare_stream(provider: SmallestTTS) -> smallestai_tts.SynthesizeStream:
    # Bypass SynthesizeStream.__init__ (it spawns a background task that drives _run(),
    # which would try to open a real websocket) so _send_task can be exercised directly.
    stream = object.__new__(smallestai_tts.SynthesizeStream)
    stream._tts = provider
    stream._opts = replace(provider._opts)
    stream._input_ch = aio.Chan()
    stream._started_time = 0.0
    return stream


async def test_sentence_tokenizer_failure_propagates_instead_of_hanging() -> None:
    """Regression: a push_text()/end_input() failure in the tokenizer feeder must cancel
    the consumer and raise, not leave _send_task waiting on the tokenizer forever."""
    provider = SmallestTTS(
        api_key="test-key", auto_mode=True, sentence_tokenizer=_FailingSentenceTokenizer()
    )
    try:
        stream = _bare_stream(provider)
        stream._input_ch.send_nowait("Hello there, this text never reaches the chunker cleanly.")
        stream._input_ch.close()
        ctx_state = {"opened": False, "finalized": False, "finalized_at": None}
        with pytest.raises(ValueError, match="tokenizer exploded"):
            await asyncio.wait_for(stream._send_task(_FakeWS(), "ctx-1", ctx_state), timeout=1.0)
    finally:
        await provider.aclose()
