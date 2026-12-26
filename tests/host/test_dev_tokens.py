"""Worker registration and inference grants never authorize thread operations."""

import os

import pytest

from livekit.agents import Agent, JobContext, TextSession, _core
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import AgentDBStorage, ContextStore, StorageError
from livekit.protocol import agent as protocol_agent
from tests.fakes import FakeLLM, tool_call

from .a2a_peer import Peer
from .conftest import RunJob


@pytest.fixture
def token_mode(no_project_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_TOKEN", "worker-token")
    monkeypatch.setenv("LIVEKIT_URL", "wss://project.test")


async def test_jobless_worker_has_no_automatic_delegation_grant(token_mode: None) -> None:
    url = "https://project.test/agents/desk/dev/office"
    assert not _core._core_dev_delegation(url, "wss://project.test", "", "")
    assert await _core._core_dev_card_token(url, "wss://project.test", "", "") is None


async def test_jobless_worker_can_use_an_explicit_token(
    token_mode: None, peer: Peer, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + "/agents/desk/dev/expert"
    remote = RemoteAgent(peer.url, name="office", token="provided")
    agent = Agent(
        name="desk",
        instructions="Help",
        tools=[remote.as_tool()],
        llm=FakeLLM([tool_call("office", request="Help"), "done"]),
    )
    await TextSession(agent=agent).run("Help", context=ContextStore().bind())
    assert len(peer.messages) == 1
    assert peer.authorization == ["Bearer provided"]


@pytest.mark.parametrize("thread_id", ["", "AT_assigned"])
async def test_rtc_job_can_only_access_its_assigned_thread(
    run_job: RunJob, token_mode: None, thread_id: str
) -> None:
    storage = AgentDBStorage()
    denied: list[str] = []

    async def entrypoint(ctx: JobContext) -> None:
        try:
            for db in (storage, AgentDBStorage()):
                try:
                    await db.threads.get_thread("AT_one")
                except StorageError as error:
                    denied.append(str(error))
        finally:
            ctx.shutdown("done")

    try:
        job = protocol_agent.Job(id="AJ_scoped", thread_id=thread_id)
        env = {name: os.environ[name] for name in ("LIVEKIT_TOKEN", "LIVEKIT_URL")}
        await run_job(entrypoint, job, env=env, fake_job=False)
        assert len(denied) == 2 and all("assigned thread" in error for error in denied)
        with pytest.raises(StorageError, match="requires a running RTC job"):
            await storage.threads.get_thread("AT_one")
    finally:
        await storage.aclose()
