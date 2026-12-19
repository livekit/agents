import time

import pytest

from livekit.agents.utils import ConnectionPool

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


@pytest.mark.asyncio
async def test_expired_idle_connection_closes_before_replacement() -> None:
    expired, replacement = object(), object()
    created: list[object] = []
    closed: list[object] = []

    async def connect(timeout: float) -> object:
        if created:
            assert closed == [expired]
            conn = replacement
        else:
            conn = expired
        created.append(conn)
        return conn

    async def close(conn: object) -> None:
        closed.append(conn)

    pool = ConnectionPool(
        max_session_duration=60.0, connect_cb=connect, close_cb=close
    )
    try:
        assert await pool.get(timeout=10.0) is expired
        pool.put(expired)
        pool._connections[expired] = time.time() - 120.0
        assert await pool.get(timeout=10.0) is replacement
        assert closed == [expired]
    finally:
        await pool.aclose()
