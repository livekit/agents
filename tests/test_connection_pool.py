import asyncio
import time
from types import SimpleNamespace

import pytest
from aiohttp import RequestInfo, WSServerHandshakeError
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from livekit.agents.utils import ConnectionPool

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


class DummyConnection:
    def __init__(self, id):
        self.id = id

    def __repr__(self):
        return f"DummyConnection({self.id})"


def dummy_connect_factory():
    counter = 0

    async def dummy_connect(timeout: float):
        nonlocal counter
        counter += 1
        return DummyConnection(counter)

    return dummy_connect


def _handshake_error_with_api_key(api_key: str) -> WSServerHandshakeError:
    url = URL("wss://api.cartesia.ai/tts/websocket")
    headers = CIMultiDict({"Host": "api.cartesia.ai", "X-API-Key": api_key})
    request_info = RequestInfo(
        url=url, method="GET", headers=CIMultiDictProxy(headers), real_url=url
    )
    return WSServerHandshakeError(request_info, (), status=401, message="Unauthorized")


@pytest.mark.asyncio
async def test_get_reuses_connection():
    dummy_connect = dummy_connect_factory()
    pool = ConnectionPool(max_session_duration=60, connect_cb=dummy_connect)

    conn1 = await pool.get(timeout=10.0)
    # Return the connection to the pool
    pool.put(conn1)

    async with pool.connection(timeout=10.0) as conn:
        assert conn is conn1, "Expected conn to be the same connection as conn1"

    conn2 = await pool.get(timeout=10.0)
    assert conn1 is conn2, "Expected the same connection to be reused when it hasn't expired."


@pytest.mark.asyncio
async def test_get_creates_new_connection_when_none_available():
    dummy_connect = dummy_connect_factory()
    pool = ConnectionPool(max_session_duration=60, connect_cb=dummy_connect)

    conn1 = await pool.get(timeout=10.0)
    # Not putting conn1 back means the available pool is empty,
    # so calling get() again should create a new connection.
    conn2 = await pool.get(timeout=10.0)
    assert conn1 is not conn2, "Expected a new connection when no available connection exists."


@pytest.mark.asyncio
async def test_remove_connection():
    dummy_connect = dummy_connect_factory()
    pool = ConnectionPool(max_session_duration=60, connect_cb=dummy_connect)

    conn = await pool.get(timeout=10.0)
    pool.put(conn)
    # Reset the connection which should remove it from the pool.
    pool.remove(conn)

    # Even if we try to put it back, it won't be added because it's not tracked anymore.
    pool.put(conn)
    new_conn = await pool.get(timeout=10.0)
    assert new_conn is not conn, "Expected a removed connection to not be reused."


@pytest.mark.asyncio
async def test_get_expired():
    # Use a short max duration to simulate expiration.
    dummy_connect = dummy_connect_factory()
    pool = ConnectionPool(max_session_duration=1, connect_cb=dummy_connect)

    conn = await pool.get(timeout=10.0)
    pool.put(conn)
    # Artificially set the connection's timestamp in the past to simulate expiration.
    pool._connections[conn] = time.time() - 2  # 2 seconds ago (max_session_duration is 1)

    conn2 = await pool.get(timeout=10.0)
    assert conn2 is not conn, "Expected a new connection to be returned."


@pytest.mark.asyncio
async def test_prewarm_failure_does_not_leak_api_key_in_logs(caplog):
    secret = "cartesia-secret-api-key-do-not-log"

    async def failing_connect(timeout: float):
        raise _handshake_error_with_api_key(secret)

    pool = ConnectionPool(connect_cb=failing_connect)
    with caplog.at_level("WARNING"):
        pool.prewarm()
        task = pool._prewarm_task()
        assert task is not None
        await task

    assert secret not in repr(task)
    assert all(secret not in record.getMessage() for record in caplog.records)
    warning_records = [
        r for r in caplog.records if "failed to prewarm connection pool" in r.getMessage()
    ]
    assert warning_records
    assert warning_records[0].exception_type == "WSServerHandshakeError"


@pytest.mark.asyncio
async def test_prewarm_failure_does_not_leak_url_credentials_in_logs(caplog):
    secret_key = "url-secret-api-key-do-not-log"
    secret_jwt = "url-secret-jwt-token-do-not-log"

    async def failing_connect(timeout: float):
        raise ConnectionError(f"wss://example.com/ws?api_key={secret_key}&jwt_token={secret_jwt}")

    pool = ConnectionPool(connect_cb=failing_connect)
    with caplog.at_level("WARNING"):
        pool.prewarm()
        task = pool._prewarm_task()
        assert task is not None
        await task

    assert all(secret_key not in record.getMessage() for record in caplog.records)
    assert all(secret_jwt not in record.getMessage() for record in caplog.records)
    warning_records = [
        r for r in caplog.records if "failed to prewarm connection pool" in r.getMessage()
    ]
    assert warning_records
    assert warning_records[0].exception_type == "ConnectionError"


@pytest.mark.asyncio
async def test_prewarm_retries_after_failure():
    attempts = 0

    async def flaky_connect(timeout: float):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary prewarm failure")
        return DummyConnection(attempts)

    pool = ConnectionPool(connect_cb=flaky_connect)
    pool.prewarm()
    task = pool._prewarm_task()
    assert task is not None
    await task

    assert attempts == 1
    assert not pool._connections

    pool.prewarm()
    task = pool._prewarm_task()
    assert task is not None
    await task

    assert attempts == 2
    assert len(pool._available) == 1


def test_prewarm_without_running_loop_warns_instead_of_raising(caplog):
    # e.g. TTS.prewarm() called from an AgentServer setup_fnc, which has no running loop
    async def connect(timeout: float):
        raise AssertionError("must not connect without a running loop")

    pool = ConnectionPool(connect_cb=connect)
    with caplog.at_level("WARNING"):
        pool.prewarm()

    assert pool._prewarm_task is None
    assert "needs a running event loop" in caplog.text


def _closing_pool(max_session_duration: float | None = 60):
    """A pool that records every connection handed to its close callback."""
    closed: list[DummyConnection] = []

    async def close_cb(conn: DummyConnection) -> None:
        closed.append(conn)

    pool = ConnectionPool(
        max_session_duration=max_session_duration,
        connect_cb=dummy_connect_factory(),
        close_cb=close_cb,
    )
    return pool, closed


@pytest.mark.asyncio
async def test_invalidate_does_not_close_a_connection_still_in_use():
    pool, closed = _closing_pool()

    # checked out and never returned: something is streaming on it right now
    in_use = await pool.get(timeout=10.0)
    pool.invalidate()

    # a second acquisition drains the close queue; the in-flight connection must survive
    other = await pool.get(timeout=10.0)
    assert other is not in_use, "Expected a fresh connection after invalidate()."
    assert in_use not in closed, "invalidate() closed a connection that was still checked out."


@pytest.mark.asyncio
async def test_invalidate_closes_idle_connections_immediately():
    pool, closed = _closing_pool()

    idle = await pool.get(timeout=10.0)
    pool.put(idle)
    pool.invalidate()

    await pool.get(timeout=10.0)
    assert idle in closed, "Expected an idle connection to be closed by the next drain."


@pytest.mark.asyncio
async def test_retired_connection_is_closed_once_returned():
    pool, closed = _closing_pool()

    in_use = await pool.get(timeout=10.0)
    pool.invalidate()
    pool.put(in_use)  # the stream finished with it

    assert in_use not in pool._available, "A retired connection must not be reused."
    await pool.get(timeout=10.0)
    assert in_use in closed, "Expected a retired connection to be closed once returned."


@pytest.mark.asyncio
async def test_retired_connection_is_closed_when_removed_after_an_error():
    pool, closed = _closing_pool()

    in_use = await pool.get(timeout=10.0)
    pool.invalidate()
    pool.remove(in_use)  # the stream raised; connection() calls remove()

    await pool.get(timeout=10.0)
    assert in_use in closed, "Expected a retired connection to be closed when removed."


@pytest.mark.asyncio
async def test_aclose_closes_retired_connections_never_returned():
    pool, closed = _closing_pool()

    leaked = await pool.get(timeout=10.0)
    pool.invalidate()
    await pool.aclose()

    assert leaked in closed, "aclose() must close retired connections that were never returned."


@pytest.mark.asyncio
async def test_invalidate_mid_stream_lets_the_stream_finish_then_reconnects():
    """The update_options case: options change while one stream is speaking."""
    pool, closed = _closing_pool()

    speaking = await pool.get(timeout=10.0)
    pool.invalidate()  # e.g. update_options(voice=...) on the TTS

    # a new stream starts and must not reuse the old settings
    fresh = await pool.get(timeout=10.0)
    assert fresh is not speaking
    assert speaking not in closed, "The speaking connection was cut off mid-utterance."

    # the first stream finishes normally and its connection retires
    pool.put(speaking)
    pool.put(fresh)
    reused = await pool.get(timeout=10.0)
    assert reused is fresh, "Expected the post-invalidate connection to be the reusable one."
    assert speaking in closed


@pytest.mark.asyncio
async def test_invalidate_during_a_handshake_discards_the_stale_connection():
    """A socket negotiated with the old options is never handed to a caller."""
    started = asyncio.Event()
    release = asyncio.Event()
    counter = 0
    closed: list[DummyConnection] = []

    async def slow_connect(timeout: float):
        nonlocal counter
        counter += 1
        started.set()
        await release.wait()
        return DummyConnection(counter)

    async def close_cb(conn: DummyConnection) -> None:
        closed.append(conn)

    pool = ConnectionPool(connect_cb=slow_connect, close_cb=close_cb)

    acquiring = asyncio.create_task(pool.get(timeout=10.0))
    await started.wait()
    pool.invalidate()  # options changed while the socket was still being negotiated
    release.set()
    conn = await acquiring

    assert conn.id == 2, "Expected the caller to get a connection negotiated after the change."
    assert all(c.id != 1 for c in pool._available), "The stale connection was pooled."
    assert conn in pool._connections

    # closed on the way out of _connect, not left queued until some later acquisition
    assert [c.id for c in closed] == [1], "The discarded socket was left open."
    assert not pool._to_close, "The discarded socket is still queued rather than closed."


@pytest.mark.asyncio
async def test_prewarm_discards_a_connection_invalidated_mid_handshake():
    started = asyncio.Event()
    release = asyncio.Event()
    counter = 0
    closed: list[DummyConnection] = []

    async def slow_connect(timeout: float):
        nonlocal counter
        counter += 1
        started.set()
        await release.wait()
        return DummyConnection(counter)

    async def close_cb(conn: DummyConnection) -> None:
        closed.append(conn)

    pool = ConnectionPool(connect_cb=slow_connect, close_cb=close_cb)

    pool.prewarm()
    await started.wait()
    pool.invalidate()
    release.set()
    task = pool._prewarm_task()
    assert task is not None
    await task

    # the discarded attempt must not leave the pool cold, and must not be reusable
    assert len(pool._available) == 1, "Expected prewarm to end with a usable connection."
    assert next(iter(pool._available)).id == 2

    await pool.aclose()
    assert sorted(c.id for c in closed) == [1, 2], (
        "Expected both the discarded and the replacement connection to be closed."
    )


@pytest.mark.asyncio
async def test_cancelling_a_drain_leaves_the_connection_queued_for_a_later_close():
    """A cancelled close must not strand a connection nothing else owns."""
    closing = asyncio.Event()
    finish = asyncio.Event()
    closed: list[DummyConnection] = []

    async def close_cb(conn: DummyConnection) -> None:
        closing.set()
        await finish.wait()
        closed.append(conn)

    pool = ConnectionPool(connect_cb=dummy_connect_factory(), close_cb=close_cb)

    doomed = await pool.get(timeout=10.0)
    pool.put(doomed)
    pool.invalidate()  # idle, so it goes straight to the close queue

    acquiring = asyncio.create_task(pool.get(timeout=10.0))
    await closing.wait()  # inside _maybe_close_connection, popped from _to_close
    acquiring.cancel()
    with pytest.raises(asyncio.CancelledError):
        await acquiring

    assert doomed in pool._to_close, "A cancelled drain dropped the connection entirely."
    assert doomed not in closed

    finish.set()
    await pool.aclose()
    assert doomed in closed, "Expected the requeued connection to be closed later."


@pytest.mark.parametrize("expired, fail_replacement", [(False, False), (True, False), (True, True)])
async def test_get_closes_expired_connection_before_replacement(
    monkeypatch, expired: bool, fail_replacement: bool
):
    now = 0.0
    monkeypatch.setattr(
        "livekit.agents.utils.connection_pool.time",
        SimpleNamespace(time=lambda: now, perf_counter=time.perf_counter),
    )
    events = []
    connect = dummy_connect_factory()

    async def connect_cb(timeout: float):
        conn = await connect(timeout)
        events.append(("connect", conn.id))
        if fail_replacement and conn.id == 2:
            raise ConnectionError("replacement failed")
        return conn

    async def close_cb(conn: DummyConnection):
        events.append(("close", conn.id))

    pool = ConnectionPool(max_session_duration=60, connect_cb=connect_cb, close_cb=close_cb)
    try:
        original = await pool.get(timeout=10.0)
        pool.put(original)
        now = 61.0 if expired else 30.0

        if fail_replacement:
            with pytest.raises(ConnectionError, match="replacement failed"):
                await pool.get(timeout=10.0)
        else:
            acquired = await pool.get(timeout=10.0)
            if expired:
                assert acquired is not original
            else:
                assert acquired is original

        if expired:
            assert events == [("connect", 1), ("close", 1), ("connect", 2)]
        else:
            assert events == [("connect", 1)]
    finally:
        await pool.aclose()


async def test_cancelling_an_expired_connection_close_allows_cleanup_to_retry(monkeypatch):
    now = 0.0
    monkeypatch.setattr(
        "livekit.agents.utils.connection_pool.time",
        SimpleNamespace(time=lambda: now, perf_counter=time.perf_counter),
    )
    closing = asyncio.Event()
    finish = asyncio.Event()
    closed = []

    async def close_cb(conn: DummyConnection):
        closing.set()
        await finish.wait()
        closed.append(conn)

    pool = ConnectionPool(
        max_session_duration=60,
        connect_cb=dummy_connect_factory(),
        close_cb=close_cb,
    )
    original = await pool.get(timeout=10.0)
    pool.put(original)
    now = 61.0
    acquiring = asyncio.create_task(pool.get(timeout=10.0))
    try:
        await asyncio.wait_for(closing.wait(), timeout=1.0)
        acquiring.cancel()
        with pytest.raises(asyncio.CancelledError):
            await acquiring
        assert closed == []

        finish.set()
        replacement = await pool.get(timeout=10.0)
        assert closed == [original]
        assert replacement.id == 2
    finally:
        finish.set()
        acquiring.cancel()
        await asyncio.gather(acquiring, return_exceptions=True)
        await pool.aclose()


@pytest.mark.parametrize("expires_during_close", [False, True])
async def test_get_rechecks_expiry_after_closing_another_connection(
    monkeypatch, expires_during_close: bool
):
    now = 0.0
    monkeypatch.setattr(
        "livekit.agents.utils.connection_pool.time",
        SimpleNamespace(time=lambda: now, perf_counter=time.perf_counter),
    )
    connections = iter([1, 2, 3])
    closed = []

    async def connect_cb(timeout: float):
        return next(connections)

    async def close_cb(conn: int):
        nonlocal now
        closed.append(conn)
        if conn == 1:
            await asyncio.sleep(0)
            now = 80.0 if expires_during_close else 65.0

    pool = ConnectionPool(max_session_duration=60, connect_cb=connect_cb, close_cb=close_cb)
    try:
        first = await pool.get(timeout=10.0)
        now = 10.0
        second = await pool.get(timeout=10.0)
        pool.put(first)
        pool.put(second)
        now = 61.0

        acquired = await pool.get(timeout=10.0)

        if expires_during_close:
            assert closed == [first, second]
            assert acquired == 3
        else:
            assert closed == [first]
            assert acquired == second
    finally:
        await pool.aclose()
