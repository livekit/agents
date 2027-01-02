from unittest.mock import patch

import pytest

from livekit.agents.utils import http_context

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_close_http_ctx_does_not_create_session_when_unused() -> None:
    with patch.object(
        http_context, "_create_session", wraps=http_context._create_session
    ) as create_mock:
        http_context._new_session_ctx()
        await http_context._close_http_ctx()
        create_mock.assert_not_called()

    with pytest.raises(RuntimeError):
        http_context.http_session()


@pytest.mark.asyncio
async def test_close_http_ctx_does_not_recreate_already_closed_session() -> None:
    with patch.object(
        http_context, "_create_session", wraps=http_context._create_session
    ) as create_mock:
        http_context._new_session_ctx()
        session = http_context.http_session()
        assert create_mock.call_count == 1
        await session.close()
        assert session.closed

        await http_context._close_http_ctx()
        assert create_mock.call_count == 1


@pytest.mark.asyncio
async def test_open_closes_session_and_resets_context() -> None:
    async with http_context.open() as session:
        assert not session.closed
        assert http_context.http_session() is session

    assert session.closed
    with pytest.raises(RuntimeError):
        http_context.http_session()
