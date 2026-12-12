import pytest

from livekit.agents.utils import ConnectionPool

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_connection_pool_diagnostics_lifecycle():
    async def connect(timeout):
        return object()

    pool = ConnectionPool(connect_cb=connect)
    try:
        conn = await pool.get(timeout=1)
        assert pool.diagnostics()["checked_out"] == 1
        pool.put(conn)
        assert pool.diagnostics()["available"] == 1
        assert await pool.get(timeout=1) is conn
        assert pool.diagnostics()["reuse_count"] == 1
        pool.invalidate()
        assert pool.diagnostics()["retired"] == 1
        pool.put(conn)
        assert pool.diagnostics()["pending_close"] == 1
        assert pool.diagnostics()["handshake_attempts"] == 1
        assert pool.diagnostics()["handshake_successes"] == 1
        assert all(type(v) is int for v in pool.diagnostics().values())
    finally:
        await pool.aclose()
    assert pool.diagnostics()["pending_close"] == 0
