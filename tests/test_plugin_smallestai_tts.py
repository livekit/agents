"""Unit tests for the Smallest AI TTS plugin's auto_mode streaming and continuations
drain-timing logic (no network)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from livekit.agents import APIConnectOptions, tokenize
from livekit.agents.utils import aio
from livekit.plugins.smallestai import tts as smallestai_tts
from livekit.plugins.smallestai.tts import (
    TTS as SmallestTTS,
    _drain_wait_timeout,
    _is_drained,
    _resolve_max_buffer_delay_ms,
)

pytestmark = pytest.mark.plugin("smallestai")


def test_auto_mode_defaults_to_false() -> None:
    """Regression: auto_mode must default to False (opt-in) so upgrading the plugin
    doesn't silently change synthesis behavior for existing callers."""
    provider = SmallestTTS(api_key="test-key")
    assert provider._opts.auto_mode is False
    assert _resolve_max_buffer_delay_ms(provider._opts) == 3000


def test_tokenizer_defaults_to_blingfire() -> None:
    """auto_mode's default tokenizer should match what Cartesia and ElevenLabs's
    auto_mode already use, instead of a plugin-specific chunker."""
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    assert isinstance(provider._opts.tokenizer, tokenize.blingfire.SentenceTokenizer)


def test_custom_tokenizer_is_preserved() -> None:
    custom = tokenize.blingfire.SentenceTokenizer(min_sentence_len=5)
    provider = SmallestTTS(api_key="test-key", auto_mode=True, tokenizer=custom)
    assert provider._opts.tokenizer is custom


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


async def test_recv_task_never_passes_a_zero_timeout_to_ws_receive(monkeypatch) -> None:
    """Regression: `_drain_wait_timeout` and `_is_drained` are each computed with their
    own floating-point subtraction, so right at the drain deadline they can disagree -
    `_drain_wait_timeout` saying "nothing left" while `_is_drained` hasn't quite agreed
    yet. aiohttp's `ws.receive()` treats a falsy `timeout` as *no* timeout at all
    (`timeout or self._timeout.ws_receive`), so a `wait_timeout` of exactly 0 reaching
    `_recv_one` would hang forever instead of ending the segment."""
    monkeypatch.setattr(smallestai_tts, "_drain_wait_timeout", lambda **_: 0.0)
    monkeypatch.setattr(smallestai_tts, "_is_drained", lambda **_: False)

    class _NeverReceivedWS:
        async def receive(self, timeout: float) -> None:
            raise AssertionError(f"ws.receive() must not be called once drained ({timeout=})")

    provider = SmallestTTS(api_key="test-key")
    try:
        stream = _bare_stream(provider)
        ctx_state = {"opened": True, "finalized": True, "finalized_at": 0.0}
        drained_confidently = await asyncio.wait_for(
            stream._recv_task(_NeverReceivedWS(), None, ctx_state), timeout=1.0
        )
        assert drained_confidently is False
    finally:
        await provider.aclose()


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
    stream._conn_options = APIConnectOptions()
    stream._input_ch = aio.Chan()
    stream._started_time = 0.0
    return stream


async def _send_via_auto_mode(provider: SmallestTTS, deltas: list[str]) -> list[str]:
    stream = _bare_stream(provider)
    for delta in deltas:
        stream._input_ch.send_nowait(delta)
    stream._input_ch.close()
    ws = _FakeWS()
    ctx_state = {"opened": False, "finalized": False, "finalized_at": None}
    await asyncio.wait_for(stream._send_task(ws, "ctx-1", ctx_state), timeout=2.0)
    return [text for p in ws.sent if (text := json.loads(p)["text"].strip())]


async def test_auto_mode_does_not_split_mid_abbreviation() -> None:
    """Regression: the default auto_mode tokenizer (blingfire) must not end a chunk at
    an abbreviation like "Dr." the way a bare punctuation+whitespace regex chunker would."""
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        texts = await _send_via_auto_mode(
            provider, ["Dr. Smith will see you now. Please take a seat."]
        )
        assert texts == ["Dr. Smith will see you now.", "Please take a seat."]
    finally:
        await provider.aclose()


async def test_auto_mode_splits_unspaced_cjk_sentences() -> None:
    """Regression: CJK text with no latin-style spaces must still stream sentence by
    sentence instead of waiting for the whole reply, as a whitespace-driven chunker would."""
    cjk = "你好这是中文句子没有任何空格而且非常长" * 13 + "。完。"
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        texts = await _send_via_auto_mode(provider, [cjk])
        assert len(texts) == 2
        assert "".join(texts) == cjk
    finally:
        await provider.aclose()


_LONG_RUN_ON_WORDS = (
    "this reply just keeps going with no sentence ending punctuation "
    "whatsoever and it is going to run on for quite a long while yet"
).split()


def _leading_space_deltas(words: list[str]) -> list[str]:
    """Simulate realistic LLM token streaming: the first delta is bare, every one after
    carries its own leading space (as most LLM APIs stream tokens)."""
    return [words[0]] + [" " + w for w in words[1:]]


async def test_auto_mode_streams_long_single_sentence_before_it_ends() -> None:
    """Regression: BufferedTokenStream (what the default blingfire tokenizer streams
    through) withholds a sentence until a second one starts, so it can confirm the first
    one actually ended. A single long run-on sentence with no boundary never provides
    that confirmation, so auto_mode would otherwise stay silent until the whole reply
    finishes generating. The fallback must force an early release once the unconfirmed
    sentence grows past the threshold, so a long single-sentence reply still streams
    mid-generation instead of only at the very end."""
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        stream = _bare_stream(provider)
        ws = _FakeWS()
        ctx_state = {"opened": False, "finalized": False, "finalized_at": None}
        send_task = asyncio.create_task(stream._send_task(ws, "ctx-1", ctx_state))
        try:
            deltas = _leading_space_deltas(_LONG_RUN_ON_WORDS)
            assert sum(len(d) for d in deltas) > smallestai_tts._DEFAULT_TOKENIZER_FALLBACK_CHARS
            # Fed in small deltas and never finalized - if nothing streams before we
            # close the channel below, the fallback isn't working.
            for delta in deltas:
                stream._input_ch.send_nowait(delta)
                for _ in range(10):
                    await asyncio.sleep(0)
                    if ws.sent:
                        break
                if ws.sent:
                    break
            assert ws.sent, "expected an early fragment before the run-on sentence ended"
        finally:
            stream._input_ch.close()
            await asyncio.wait_for(send_task, timeout=1.0)
    finally:
        await provider.aclose()


async def test_auto_mode_fallback_never_splits_a_word() -> None:
    """Regression: a forced release must only ever happen at a word boundary. Checking
    the fallback's length threshold right when the delta that crosses it arrives - with
    no regard for whether that delta itself ends mid-word - can cut a word in half across
    two WebSocket fragments. Realistic sub-word streaming can deliver a single word as two
    back-to-back deltas with no whitespace on either edge ("wh" then "ile"), so the
    threshold can be crossed by the first half alone, before the rest of the word arrives."""
    words = _LONG_RUN_ON_WORDS
    split_at = words.index("while")
    deltas = _leading_space_deltas(words[:split_at])
    deltas.append(" wh")  # first half of "while": leading space, no trailing space
    deltas.append("ile")  # second half: neither edge is whitespace
    deltas += [" " + w for w in words[split_at + 1 :]]

    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        texts = await _send_via_auto_mode(provider, deltas)
        assert len(texts) > 1, "expected the fallback to have fired at least once"
        assert " ".join(texts) == " ".join(words)
    finally:
        await provider.aclose()


async def test_auto_mode_fallback_checks_boundaries_inside_a_multiword_delta() -> None:
    """Regression: a single delta isn't always one word - upstream text processing (e.g.
    a markdown filter that defers a split comma to the next chunk) can hand over several
    words at once with no whitespace at either edge. Checking only a delta's own edges
    misses the safe boundaries inside it, so a long multiword delta like this would never
    trigger the fallback and the reply would go silent until it fully finishes."""
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        stream = _bare_stream(provider)
        ws = _FakeWS()
        ctx_state = {"opened": False, "finalized": False, "finalized_at": None}
        send_task = asyncio.create_task(stream._send_task(ws, "ctx-1", ctx_state))
        try:
            delta = (
                "The new schedule gives everyone more time to review the proposal and "
                "share feedback with the team before we decide how to proceed"
            )
            assert not delta[:1].isspace() and not delta[-1:].isspace()
            assert len(delta) > smallestai_tts._DEFAULT_TOKENIZER_FALLBACK_CHARS
            stream._input_ch.send_nowait(delta)
            for _ in range(20):
                await asyncio.sleep(0)
                if ws.sent:
                    break
            assert ws.sent, "expected an early fragment before the delta's own input ends"
        finally:
            stream._input_ch.close()
            await asyncio.wait_for(send_task, timeout=1.0)
    finally:
        await provider.aclose()


async def test_auto_mode_fallback_does_not_flush_an_already_confirmed_remainder() -> None:
    """Regression: `push_text` can synchronously confirm and queue a sentence (once a
    second one starts) before the fallback's threshold check runs. Counting pushed
    characters by hand - instead of reading the tokenizer's own remaining buffer -
    keeps counting that already-queued text, so a short delta arriving right after a
    confirmed sentence gets force-flushed by itself as an undersized fragment, before the
    rest of its own (still-forming) sentence has even arrived."""
    first_line = "x" * 117 + "\n"
    provider = SmallestTTS(api_key="test-key", auto_mode=True)
    try:
        stream = _bare_stream(provider)
        ws = _FakeWS()
        ctx_state = {"opened": False, "finalized": False, "finalized_at": None}
        send_task = asyncio.create_task(stream._send_task(ws, "ctx-1", ctx_state))

        def _sent_texts() -> list[str]:
            return [text for p in ws.sent if (text := json.loads(p)["text"].strip())]

        try:
            stream._input_ch.send_nowait(first_line)
            stream._input_ch.send_nowait(" The")
            for _ in range(20):
                await asyncio.sleep(0)
            # "The" is the start of a new, still-unfinished sentence - it must still be
            # buffered, not force-flushed by itself just because the total pushed so far
            # crossed the threshold.
            assert _sent_texts() == ["x" * 117]

            stream._input_ch.send_nowait(" continues normally.")
        finally:
            stream._input_ch.close()
            await asyncio.wait_for(send_task, timeout=1.0)

        assert _sent_texts() == ["x" * 117, "The continues normally."]
    finally:
        await provider.aclose()


async def test_tokenizer_failure_propagates_instead_of_hanging() -> None:
    """Regression: a push_text()/end_input() failure in the tokenizer feeder must cancel
    the consumer and raise, not leave _send_task waiting on the tokenizer forever."""
    provider = SmallestTTS(
        api_key="test-key", auto_mode=True, tokenizer=_FailingSentenceTokenizer()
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
