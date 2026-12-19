"""Recovery-probe backoff for the fallback adapters.

A failed provider used to be re-probed after every failed turn. With
``recovery_backoff`` set, consecutive probe failures space the next probe out
exponentially (capped, with jitter), and a provider's ``Retry-After`` hint wins.
"""

from __future__ import annotations

import asyncio
import email.utils
import math
import time
from collections.abc import Callable

import pytest

from livekit.agents import APIConnectionError, APIStatusError
from livekit.agents.llm import ChatContext, FallbackAdapter as LLMFallbackAdapter, LLMStream, Tool
from livekit.agents.stt import FallbackAdapter as STTFallbackAdapter
from livekit.agents.tts import FallbackAdapter as TTSFallbackAdapter
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.utils.aio.channel import ChanEmpty
from livekit.agents.utils.backoff import (
    RecoveryBackoff,
    RecoveryTracker,
    parse_retry_after,
    retry_after_from_exception,
)

from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_stt import FakeSTT
from .fake_tts import FakeTTS

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# unit: RecoveryTracker / parse_retry_after
# ---------------------------------------------------------------------------


def test_backoff_disabled_allows_probes() -> None:
    tracker = RecoveryTracker(None)
    tracker.record_failure(0)
    assert tracker.ready(0)


def test_backoff_grows_and_caps() -> None:
    now = [1000.0]
    backoff = RecoveryBackoff(base_delay=1.0, factor=2.0, max_delay=10.0, jitter=0.0)
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])

    tracker.record_failure(0)  # delay 1
    assert not tracker.ready(0)
    now[0] += 1.0
    assert tracker.ready(0)

    tracker.record_failure(0)  # delay 2
    now[0] += 1.9
    assert not tracker.ready(0)
    now[0] += 0.1
    assert tracker.ready(0)

    tracker.record_failure(0)  # delay 4
    now[0] += 4.0
    assert tracker.ready(0)

    tracker.record_failure(0)  # delay 8
    tracker.record_failure(0)  # capped at 10
    assert not tracker.ready(0)
    now[0] += 10.0
    assert tracker.ready(0)


def test_backoff_jitter_stays_within_bounds() -> None:
    backoff = RecoveryBackoff(base_delay=10.0, factor=1.0, max_delay=10.0, jitter=0.5)
    tracker = RecoveryTracker(backoff)
    for _ in range(50):
        tracker.record_failure(0)
        # jitter of ±50% on a 10s delay lands in [5, 15]
        assert 5.0 <= tracker._not_before[0] - time.monotonic() <= 15.0


def test_backoff_retry_after_overrides_delay_and_is_capped() -> None:
    now = [1000.0]
    backoff = RecoveryBackoff(base_delay=1.0, factor=2.0, max_delay=60.0, jitter=0.0)
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])

    tracker.record_failure(0, retry_after=30.0)
    assert not tracker.ready(0)
    now[0] += 30.0
    assert tracker.ready(0)

    tracker.record_failure(0, retry_after=10_000.0)  # clamped to max_delay
    now[0] += 60.0
    assert tracker.ready(0)


def test_record_failure_survives_many_failures() -> None:
    # the exponent must saturate instead of overflowing: without saturation
    # `factor ** n` raises OverflowError after ~1024 consecutive failures and the
    # failure is silently swallowed by the recovery task (and then no cooldown applies)
    backoff = RecoveryBackoff(base_delay=1.0, factor=2.0, max_delay=60.0, jitter=0.0)
    now = [1000.0]
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])
    for _ in range(2000):
        tracker.record_failure(0)
    assert not tracker.ready(0)
    now[0] += 60.0
    assert tracker.ready(0)


def test_backoff_unbounded_max_delay_never_raises() -> None:
    # with no cap, the delay still can't overflow a float; the probe simply stays blocked
    backoff = RecoveryBackoff(base_delay=1.0, factor=2.0, max_delay=math.inf, jitter=0.0)
    now = [1000.0]
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])
    for _ in range(2000):
        tracker.record_failure(0)  # must not raise OverflowError
    assert not tracker.ready(0)


def test_backoff_factor_one_keeps_constant_delay() -> None:
    backoff = RecoveryBackoff(base_delay=5.0, factor=1.0, max_delay=60.0, jitter=0.0)
    now = [1000.0]
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])
    tracker.record_failure(0)
    tracker.record_failure(0)
    tracker.record_failure(0)
    assert not tracker.ready(0)
    now[0] += 5.0
    assert tracker.ready(0)


def test_backoff_success_resets() -> None:
    now = [1000.0]
    backoff = RecoveryBackoff(base_delay=100.0, factor=2.0, max_delay=1000.0, jitter=0.0)
    tracker = RecoveryTracker(backoff, clock=lambda: now[0])
    tracker.record_failure(0)
    assert not tracker.ready(0)
    tracker.record_success(0)
    assert tracker.ready(0)
    tracker.record_failure(0)
    now[0] += 100.0  # back to the base delay, not backoff^1
    assert tracker.ready(0)


def test_backoff_validates_arguments() -> None:
    with pytest.raises(ValueError):
        RecoveryBackoff(base_delay=-1.0)
    with pytest.raises(ValueError):
        RecoveryBackoff(factor=0.5)
    with pytest.raises(ValueError):
        RecoveryBackoff(base_delay=10.0, max_delay=1.0)
    with pytest.raises(ValueError):
        RecoveryBackoff(jitter=1.0)
    with pytest.raises(ValueError):
        RecoveryBackoff(jitter=-0.1)


def test_parse_retry_after() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("garbage") is None
    assert parse_retry_after("120") == 120.0
    assert parse_retry_after("0") == 0.0
    assert parse_retry_after("-5") == 0.0
    http_date = email.utils.formatdate(time.time() + 60, usegmt=True)
    parsed = parse_retry_after(http_date)
    assert parsed is not None and 0.0 < parsed <= 60.0


def test_retry_after_from_exception() -> None:
    class _Resp:
        headers = {"retry-after": "30"}

    class _HTTPError(Exception):
        response = _Resp()

    class _StatusError(Exception):
        pass

    assert retry_after_from_exception(APIStatusError("boom", retry_after=42.0)) == 42.0
    assert retry_after_from_exception(_HTTPError()) == 30.0
    assert retry_after_from_exception(_StatusError()) is None


def test_retry_after_from_exception_chain() -> None:
    # the SDK wraps an exhausted 429 in APIConnectionError("...") from APIStatusError,
    # so the hint only shows up in the cause chain
    inner = APIStatusError("rate limited", status_code=429, retry_after=30.0)
    wrapped = APIConnectionError("failed to generate LLM completion after 3 attempts")
    wrapped.__cause__ = inner
    assert retry_after_from_exception(wrapped) == 30.0

    # implicit chaining (context, not cause) must surface the hint too
    implicit = APIConnectionError("wrapped")
    implicit.__context__ = APIStatusError("rate limited", status_code=429, retry_after=23.0)
    assert retry_after_from_exception(implicit) == 23.0


# ---------------------------------------------------------------------------
# LLM adapter
# ---------------------------------------------------------------------------


class _DownLLMStream(LLMStream):
    def __init__(self, llm, *, chat_ctx, tools: list[Tool], conn_options) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)

    async def _run(self) -> None:
        raise self._llm.error_factory()


class _DownLLM(FakeLLM):
    def __init__(self, error_factory: Callable[[], Exception] | None = None) -> None:
        super().__init__()
        self.attempts = 0
        self.error_factory = error_factory or (lambda: APIConnectionError("provider is down"))

    def chat(self, *, chat_ctx, tools=None, conn_options=DEFAULT_API_CONNECT_OPTIONS, **kwargs):  # type: ignore[no-untyped-def]
        self.attempts += 1
        return _DownLLMStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


def _ctx() -> ChatContext:
    ctx = ChatContext()
    ctx.add_message(role="user", content="hi")
    return ctx


async def _settle(task: asyncio.Task[None] | None) -> None:
    """Wait for a recovery-probe task, if one is pending."""
    if task is None:
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
    except Exception:
        pass


async def _run_turns(adapter: LLMFallbackAdapter, turns: int) -> None:
    for _ in range(turns):
        async with adapter.chat(
            chat_ctx=_ctx(),
            conn_options=APIConnectOptions(max_retry=0, retry_interval=0.0, timeout=1.0),
        ) as stream:
            async for _ in stream:
                pass
        await _settle(adapter._status[0].recovering_task)


@pytest.mark.parametrize(
    ("recovery_backoff", "expected_attempts"),
    [
        # 1 failed attempt + 3 probes (one per turn, today's behavior)
        (None, 4),
        # 1 failed attempt + 1 probe; later probes suppressed by the backoff
        (RecoveryBackoff(base_delay=3600.0, max_delay=3600.0, jitter=0.0), 2),
    ],
)
async def test_llm_recovery_probe_backoff(
    recovery_backoff: RecoveryBackoff | None, expected_attempts: int
) -> None:
    primary = _DownLLM()
    secondary = FakeLLM(
        fake_responses=[FakeLLMResponse(input="hi", content="hello", ttft=0, duration=0)]
    )
    adapter = LLMFallbackAdapter([primary, secondary], recovery_backoff=recovery_backoff)

    await _run_turns(adapter, 3)

    # the first probe is always allowed; later ones are suppressed by the backoff
    assert primary.attempts == expected_attempts


# ---------------------------------------------------------------------------
# STT adapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("recovery_backoff", "expected_calls"),
    [
        (None, 4),  # 1 failed attempt + 3 probes
        (RecoveryBackoff(base_delay=3600.0, max_delay=3600.0, jitter=0.0), 2),
    ],
)
async def test_stt_recovery_probe_backoff(
    recovery_backoff: RecoveryBackoff | None, expected_calls: int
) -> None:
    primary = FakeSTT(fake_exception=APIConnectionError("down"))
    secondary = FakeSTT(fake_transcript="ok")
    adapter = STTFallbackAdapter(
        [primary, secondary],
        recovery_backoff=recovery_backoff,
        max_retry_per_stt=0,
        retry_interval=0,
    )

    for _ in range(3):
        await adapter.recognize([])
        await _settle(adapter._status[0].recovering_recognize_task)

    def _drain_stt(stt):  # type: ignore[no-untyped-def]
        count = 0
        while True:
            try:
                stt.recognize_ch.recv_nowait()
                count += 1
            except ChanEmpty:
                break
        return count

    assert _drain_stt(primary) == expected_calls


# ---------------------------------------------------------------------------
# TTS adapter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("recovery_backoff", "expected_calls"),
    [
        (None, 4),  # 1 failed attempt + 3 probes
        (RecoveryBackoff(base_delay=3600.0, max_delay=3600.0, jitter=0.0), 2),
    ],
)
async def test_tts_recovery_probe_backoff(
    recovery_backoff: RecoveryBackoff | None, expected_calls: int
) -> None:
    primary = FakeTTS(fake_exception=APIConnectionError("down"))
    secondary = FakeTTS(fake_audio_duration=0.01)
    adapter = TTSFallbackAdapter(
        [primary, secondary],
        max_retry_per_tts=0,
        recovery_backoff=recovery_backoff,
    )

    for _ in range(3):
        async with adapter.synthesize("hello") as stream:
            async for _ in stream:
                pass
        await _settle(adapter._status[0].recovering_synthesize_task)

    def _drain_tts(tts) -> int:  # type: ignore[no-untyped-def]
        count = 0
        while True:
            try:
                tts.synthesize_ch.recv_nowait()
                count += 1
            except ChanEmpty:
                break
        return count

    assert _drain_tts(primary) == expected_calls


async def test_probe_honors_retry_after_from_error_chain() -> None:
    # the wrapping APIConnectionError carries no hint itself; the hint lives on the
    # chained APIStatusError. With a zero computed delay, only the hint can suppress probes.
    def _rate_limited() -> Exception:
        # mirrors the SDK wrapping an exhausted 429 in APIConnectionError from APIStatusError
        cause = APIStatusError("rate limited", status_code=429, retry_after=3600.0)
        exc = APIConnectionError("failed to generate LLM completion after 3 attempts")
        exc.__cause__ = cause
        return exc

    primary = _DownLLM(error_factory=_rate_limited)
    secondary = FakeLLM(
        fake_responses=[FakeLLMResponse(input="hi", content="hello", ttft=0, duration=0)]
    )
    adapter = LLMFallbackAdapter(
        [primary, secondary],
        recovery_backoff=RecoveryBackoff(base_delay=0.0, factor=1.0, max_delay=10.0, jitter=0.0),
    )

    await _run_turns(adapter, 3)

    # one turn + one probe; later probes suppressed by the provider's Retry-After
    assert primary.attempts == 2


async def test_probe_without_hint_probes_every_turn() -> None:
    # with no Retry-After anywhere, a zero computed delay lets every probe through
    primary = _DownLLM()
    secondary = FakeLLM(
        fake_responses=[FakeLLMResponse(input="hi", content="hello", ttft=0, duration=0)]
    )
    adapter = LLMFallbackAdapter(
        [primary, secondary],
        recovery_backoff=RecoveryBackoff(base_delay=0.0, factor=1.0, max_delay=10.0, jitter=0.0),
    )

    await _run_turns(adapter, 3)

    # one turn + one probe per turn
    assert primary.attempts == 4
