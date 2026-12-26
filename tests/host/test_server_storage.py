"""Server storage follows the worker's hosting environment, not the project URL."""

import pytest

from livekit.agents import AgentServer
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.storage import AgentDBStorage, SQLiteStorage, Storage, StorageError


@pytest.mark.parametrize(
    ("hosted", "explicit", "expected"),
    [
        (True, None, AgentDBStorage),
        (False, None, SQLiteStorage),
        (True, SQLiteStorage, SQLiteStorage),
        (False, AgentDBStorage, AgentDBStorage),
    ],
)
async def test_server_storage(
    monkeypatch: pytest.MonkeyPatch,
    no_project_env: None,
    hosted: bool,
    explicit: type[AgentDBStorage] | type[SQLiteStorage] | None,
    expected: type[Storage],
) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://project.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    monkeypatch.setenv("LIVEKIT_WORKER_TOKEN", "hosted" if hosted else "")
    supplied = explicit() if explicit else None
    server = AgentServer(storage=supplied)

    @server.a2a_session(endpoint="desk", description="Front desk")
    async def desk(ctx: A2ASessionContext) -> str:
        return "ok"

    assert isinstance(server.storage, expected)
    if supplied is not None:
        assert server.storage is supplied
    await server.storage.aclose()


async def test_dev_token_and_cloud_url_still_use_local_storage(
    monkeypatch: pytest.MonkeyPatch, no_project_env: None, no_livekit_credentials: None
) -> None:
    monkeypatch.delenv("LIVEKIT_WORKER_TOKEN", raising=False)
    monkeypatch.setenv("LIVEKIT_URL", "wss://project.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_TOKEN", "dev-token")
    server = AgentServer()
    storage = server._ensure_storage()
    assert isinstance(storage, SQLiteStorage)
    assert server._ensure_storage() is storage
    await storage.aclose()


async def test_hosted_worker_token_does_not_authorize_jobless_agentdb(
    monkeypatch: pytest.MonkeyPatch, no_project_env: None, no_livekit_credentials: None
) -> None:
    monkeypatch.setenv("LIVEKIT_WORKER_TOKEN", "hosted")
    monkeypatch.setenv("LIVEKIT_URL", "wss://project.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    storage = AgentServer()._ensure_storage()
    assert isinstance(storage, AgentDBStorage)
    try:
        with pytest.raises(StorageError, match="requires a running RTC job"):
            await storage.threads.get_thread("AT_one")
    finally:
        await storage.aclose()
