import inspect

import pytest

from livekit.agents.utils.deprecation import deprecate_params

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


@pytest.mark.asyncio
async def test_deprecated_async_callable_retains_identity(caplog) -> None:
    @deprecate_params({"old": "Use new instead"})
    async def call(old: int = 0) -> int:
        return old

    assert inspect.iscoroutinefunction(call)
    assert await call(old=5) == 5
    assert "old is deprecated" in caplog.text
