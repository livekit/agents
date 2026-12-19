from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import socket
import sys
from unittest.mock import AsyncMock, patch

import psutil
import pytest

from livekit.agents.ipc import proto
from livekit.agents.ipc.supervised_proc import (
    _MEMORY_WARN_COOLDOWN,
    _MEMORY_WARN_RESET_DELTA_MB,
    SupervisedProc,
    SupervisedProcKind,
)

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


class _FakeProc(SupervisedProc):
    """Minimal concrete SupervisedProc for testing the memory-warning bookkeeping.

    The process is never actually started; we only exercise the pure helpers that
    decide whether/what to log.
    """

    @property
    def process_kind(self) -> SupervisedProcKind:
        return SupervisedProcKind.JOB

    def _create_process(self, cch: socket.socket, log_cch: socket.socket):  # pragma: no cover
        raise NotImplementedError

    async def _main_task(self, ipc_ch):  # pragma: no cover
        raise NotImplementedError


def _make_proc(*, memory_warn_mb: float = 500, memory_limit_mb: float = 0) -> _FakeProc:
    return _FakeProc(
        initialize_timeout=10.0,
        close_timeout=10.0,
        memory_warn_mb=memory_warn_mb,
        memory_limit_mb=memory_limit_mb,
        ping_interval=2.5,
        ping_timeout=60.0,
        high_ping_threshold=0.5,
        http_proxy=None,
        mp_ctx=mp.get_context("spawn"),
        loop=asyncio.get_event_loop(),
    )


async def test_memory_warning_is_rate_limited() -> None:
    proc = _make_proc()

    # first time over the threshold fires immediately
    assert proc._should_emit_memory_warning(520.0, now=1000.0) is True
    # a sample right after, still above the threshold, is suppressed
    assert proc._should_emit_memory_warning(521.0, now=1005.0) is False
    assert proc._should_emit_memory_warning(522.0, now=1010.0) is False
    # once the cooldown elapses it fires again
    assert proc._should_emit_memory_warning(522.0, now=1000.0 + _MEMORY_WARN_COOLDOWN + 1) is True


async def test_memory_warning_reemits_on_significant_growth() -> None:
    proc = _make_proc()

    assert proc._should_emit_memory_warning(520.0, now=1000.0) is True
    # well within the cooldown, but usage jumped: re-emit so a real leak surfaces
    grown = 520.0 + _MEMORY_WARN_RESET_DELTA_MB + 1
    assert proc._should_emit_memory_warning(grown, now=1005.0) is True


async def test_memory_logging_extra_reports_baseline_and_growth() -> None:
    proc = _make_proc()

    # before a baseline is captured, only the basic fields are present
    extra = proc._memory_logging_extra(520.0, "pss")
    assert extra["memory_usage_mb"] == 520.0
    assert extra["memory_warn_mb"] == 500
    assert extra["has_running_job"] is False
    assert "uptime" in extra
    assert "baseline_memory_mb" not in extra

    # once a baseline is set, growth-since-startup is reported
    proc._memory_baseline_mb = 300.0
    extra = proc._memory_logging_extra(520.0, "pss")
    assert extra["baseline_memory_mb"] == 300.0
    assert extra["growth_memory_mb"] == 220.0


async def test_uptime_is_zero_before_start() -> None:
    proc = _make_proc()
    assert proc.uptime == 0.0


async def test_supervise_teardown_resolves_futures_and_marks_prometheus_process_dead() -> None:
    """Regressions for #5929 and #7006.

    When the child is killed externally, the join thread resolves _join_fut and
    _supervise_task cancels _read_ipc_task. If that cancellation wins the race
    against the read task observing the closed channel, the shutdown futures must
    still be resolved (by the read task's done callback) — otherwise aclose()
    blocks waiting for an ack that can never arrive. Once the child is joined, its
    Prometheus multiprocess metrics must also be marked dead before teardown ends.
    """
    from livekit.agents.ipc.supervised_proc import channel  # noqa: F401
    from livekit.agents.utils.aio import duplex_unix

    proc = _make_proc()

    # a live socket pair whose peer stays open: _read_ipc_task blocks in
    # arecv_message and never observes EOF, guaranteeing it is suspended there when
    # cancel_and_wait() cancels it — exactly the lost-race ordering from the bug.
    a, b = socket.socketpair()
    proc._pch = await duplex_unix._AsyncDuplex.open(a)

    async def _idle_main(ipc_ch) -> None:
        async for _ in ipc_ch:
            pass

    proc._main_task = _idle_main  # type: ignore[method-assign]

    class _FakeMpProc:
        exitcode = 0

        def close(self) -> None: ...

    proc._proc = _FakeMpProc()  # type: ignore[assignment]
    proc._pid = 1234
    proc._join_fut = asyncio.Future()
    proc._initialize_fut.set_result(None)

    with (
        patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": "metrics"}),
        patch("prometheus_client.multiprocess.mark_process_dead") as mark_process_dead,
    ):
        supervise = asyncio.create_task(proc._supervise_task())
        await asyncio.sleep(0)  # let _supervise_task reach `await self._join_fut`

        assert not proc._shutdown_ack_fut.done()
        proc._join_fut.set_result(None)  # join thread signals the child has exited
        await asyncio.wait_for(supervise, timeout=5)

        assert proc._shutdown_ack_fut.done()
        assert proc._shutting_down_fut.done()
        mark_process_dead.assert_called_once_with(proc._pid)

    b.close()


def test_process_kind_renders_as_plain_string() -> None:
    # the log message interpolates `f"{self.process_kind} process …"`, so the enum
    # must stringify to its value (not "SupervisedProcKind.JOB")
    assert f"{SupervisedProcKind.JOB} process" == "job process"
    assert f"{SupervisedProcKind.INFERENCE} process" == "inference process"


def test_subclassing_without_process_kind_is_rejected() -> None:
    class _MissingKind(SupervisedProc):
        def _create_process(self, cch, log_cch):  # pragma: no cover
            raise NotImplementedError

        async def _main_task(self, ipc_ch):  # pragma: no cover
            raise NotImplementedError

    with pytest.raises(TypeError, match="process_kind"):
        _MissingKind(
            initialize_timeout=1.0,
            close_timeout=1.0,
            memory_warn_mb=0.0,
            memory_limit_mb=0.0,
            ping_interval=1.0,
            ping_timeout=1.0,
            high_ping_threshold=1.0,
            http_proxy=None,
            mp_ctx=mp.get_context("spawn"),
            loop=asyncio.get_event_loop(),
        )


def test_sample_memory_picks_metric_psutil_actually_exposes() -> None:
    proc = _make_proc()
    proc._pid = os.getpid()

    value_mb, metric = proc._sample_memory_mb()

    assert metric in ("pss", "uss", "rss")
    assert value_mb > 0

    # must select the highest-priority field psutil reports nonzero on this host
    info = psutil.Process(os.getpid()).memory_full_info()
    expected_metric = next(m for m in ("pss", "uss", "rss") if getattr(info, m, 0))
    assert metric == expected_metric


@pytest.mark.skipif(sys.platform != "linux", reason="PSS is only exposed on Linux")
def test_sample_memory_reports_pss_on_linux() -> None:
    proc = _make_proc()
    proc._pid = os.getpid()

    value_mb, metric = proc._sample_memory_mb()

    assert metric == "pss"
    assert value_mb > 0


@pytest.mark.skipif(
    sys.platform not in ("darwin", "win32"),
    reason="USS-without-PSS path applies to macOS and Windows",
)
def test_sample_memory_reports_uss_on_macos_and_windows() -> None:
    proc = _make_proc()
    proc._pid = os.getpid()

    value_mb, metric = proc._sample_memory_mb()

    assert metric == "uss"
    assert value_mb > 0


def test_sample_memory_falls_back_to_rss_when_full_info_unavailable() -> None:
    # AccessDenied/NotImplementedError can't be provoked on one's own process, so
    # only the trigger is faked: memory_full_info is shadowed on a real Process
    # instance (instance attribute, so no global/class state leaks across the
    # concurrent suite) while memory_info().rss stays a genuine psutil read.
    proc = _make_proc()
    real = psutil.Process(os.getpid())

    def _unavailable():
        raise NotImplementedError

    real.memory_full_info = _unavailable  # type: ignore[method-assign]
    proc._psutil_process = real

    value_mb, metric = proc._sample_memory_mb()

    assert metric == "rss"
    assert value_mb > 0


@pytest.mark.parametrize("case", ["success", "timeout", "error"])
async def test_initialize_does_not_overwrite_completed_future(case: str) -> None:
    proc = _make_proc()
    proc._pch = object()  # type: ignore[assignment]
    # Simulate kill() completing _initialize_fut while initialize() is awaiting the response.
    proc._initialize_fut.set_exception(
        RuntimeError("process killed before initialization completed")
    )

    if case == "success":
        side_effect: object = [proto.InitializeResponse()]
    elif case == "timeout":
        side_effect = asyncio.TimeoutError()
    else:
        side_effect = RuntimeError("channel closed")

    dump = AsyncMock()
    kill = AsyncMock()
    with (
        patch("livekit.agents.ipc.supervised_proc.channel.asend_message", new=AsyncMock()),
        patch(
            "livekit.agents.ipc.supervised_proc.channel.arecv_message",
            new=AsyncMock(side_effect=side_effect),
        ),
        patch.object(proc, "_send_dump_signal", new=dump),
        patch.object(proc, "_send_kill_signal", new=kill),
    ):
        if case == "success":
            await proc.initialize()
        elif case == "timeout":
            with pytest.raises(asyncio.TimeoutError):
                await proc.initialize()
            dump.assert_awaited_once()
            kill.assert_awaited_once()
        else:
            with pytest.raises(RuntimeError, match="channel closed"):
                await proc.initialize()

    assert isinstance(proc._initialize_fut.exception(), RuntimeError)
    assert str(proc._initialize_fut.exception()) == (
        "process killed before initialization completed"
    )
