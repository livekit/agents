"""Signed-in dev mode uses the launcher's grants even outside an RTC job."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from typing import Any

import jwt
import pytest
from aiohttp import web

from livekit.agents import Agent, JobContext, TextSession, VoiceSession, _core, inference
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import AgentDBStorage, ContextStore, Storage, StorageError, Thread
from livekit.protocol import agent as protocol_agent
from tests.fakes import FakeLLM, tool_call, until

from .a2a_peer import Peer
from .conftest import RunJob


@pytest.fixture
def broker_responses() -> list[web.Response | int]:
    """HTTP errors or token lifetimes in seconds, in order."""
    return []


@pytest.fixture
async def broker(
    broker_responses: list[web.Response | int],
    no_project_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    async def mint(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer local"
        body = await request.json()
        requests.append(body)
        reply = broker_responses.pop(0) if broker_responses else 60
        if isinstance(reply, web.Response):
            return reply
        claims: dict[str, Any] = {"iss": "dev", "sub": "delegate", "exp": int(time.time()) + reply}
        if body.get("inference"):
            claims.update(sub="agent", inference={"perform": True})
        elif d := body.get("delegate"):
            claims["agentEndpoint"] = {
                "call": True,
                "agentName": d["agent"],
                "deployment": "" if d["deployment"] == "_" else d["deployment"],
            }
            if not d.get("card"):
                selector = (
                    {"threadIds": [d["threadId"]]}
                    if d["threadId"]
                    else {"scope": d["scope"], "create": True}
                )
                claims["agentThread"] = {**selector, "read": True, "write": True}
        else:
            claims["agentThread"] = body["thread"]
        return web.Response(
            text=jwt.encode(claims, "a" * 32), headers={"X-LiveKit-Broker": "proof"}
        )

    async def get(request: web.Request) -> web.Response:
        token = request.headers["Authorization"].removeprefix("Bearer ")
        assert jwt.decode(token, "a" * 32, algorithms=["HS256"])["agentThread"] == {
            "threadIds": ["AT_one"],
            "read": True,
        }
        return web.json_response({"thread": {"threadId": "AT_one", "scope": "demo"}})

    async def complete(request: web.Request) -> web.Response:
        await request.read()
        token = request.headers["Authorization"].removeprefix("Bearer ")
        key = "a" * 32 if requests else "b" * 32
        claims = jwt.decode(token, key, algorithms=["HS256"])
        assert claims["sub"] == "agent" and claims["inference"]["perform"]
        return web.Response(
            text='data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", complete)
    app.router.add_post("/v1/token", mint)
    app.router.add_get("/v0/projects/p_/threads/AT_one", get)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    port = runner.addresses[0][1]
    monkeypatch.setenv("LIVEKIT_TOKEN", "registration-only")
    monkeypatch.setenv("LIVEKIT_URL", f"ws://127.0.0.1:{port}")
    monkeypatch.setenv("LIVEKIT_DEV_TOKEN_BROKER", f"{port}:local:proof")
    try:
        yield requests
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("explicit", [False, True])
async def test_jobless_inference_uses_broker_only_without_keys(
    broker: list[dict[str, Any]], explicit: bool
) -> None:
    project = os.environ["LIVEKIT_URL"]
    url = project.replace("ws://", "http://") + "/v1"
    async with inference.LLM(
        "google/gemma-4-31b-it",
        base_url=url,
        api_key="key" if explicit else "",
        api_secret="b" * 32 if explicit else "",
    ) as model:
        result = await Agent(instructions="Help.", llm=model).run("hi")
        assert result.output == "ok"
    assert broker == ([] if explicit else [{"project": project, "inference": True}])


async def test_storage_requests_only_the_named_thread(broker: list[dict[str, Any]]) -> None:
    storage = AgentDBStorage()
    try:
        assert (await storage.threads.get_thread("AT_one")).scope == "demo"
        assert [r["thread"] for r in broker] == [{"read": True, "threadIds": ["AT_one"]}]
    finally:
        await storage.aclose()


async def test_threadless_delegation_and_card_discovery(
    broker: list[dict[str, Any]], peer: Peer, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + "/agents/desk/dev/expert"
    remote = RemoteAgent(peer.url, name="office")
    model = FakeLLM([tool_call("office", request="Find a slot"), "done"])
    agent = Agent(name="desk", instructions="Help", tools=[remote.as_tool()], llm=model)
    session = TextSession(agent=agent)
    store = ContextStore()
    await session.run("Find a slot", context=store.bind())
    peer.new_task_id = "another-task"
    model.extend([tool_call("office", request="Next slot"), "done"])
    await session.run("Next slot", context=store.bind())
    assert len(peer.messages) == 2
    assert "contextId" not in peer.messages[0]
    assert peer.messages[1]["contextId"] == "remote-context"
    card, call, followup = [r["delegate"] for r in broker]
    assert followup == call
    assert card == {"agent": "desk", "deployment": "dev", "card": True}
    assert call["scope"] and not call["threadId"]
    assert call["agent"] == "desk" and call["deployment"] == "dev"


async def test_no_broker_credentials_for_other_origins_or_explicit_keys(
    broker: list[dict[str, Any]],
) -> None:
    url = "https://project.test/agents/desk/dev/office"
    assert _core._core_dev_delegation(url, "wss://project.test", "", "")
    assert not _core._core_dev_delegation(url, "wss://other.test", "", "")
    assert not _core._core_dev_delegation(url, "wss://project.test", "key", "secret")
    assert await _core._core_dev_card_token(url, "wss://other.test", "", "") is None
    assert await _core._core_dev_card_token(url, "wss://project.test", "key", "secret") is None
    assert broker == []


@pytest.mark.parametrize("renew", [False, True])
async def test_shared_thread_grant_uses_the_caller_thread(
    renew: bool,
    broker_responses: list[web.Response | int],
    broker: list[dict[str, Any]],
    peer: Peer,
    monkeypatch: pytest.MonkeyPatch,
    thread_storage: Storage,
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + "/agents/desk/dev/expert"
    remote = RemoteAgent(peer.url, name="office", description="Office")
    model = FakeLLM([tool_call("office", request="Find a slot"), "done", "ok"])
    agent = Agent(name="desk", instructions="Help", tools=[remote.as_tool()], llm=model)
    if renew:
        broker_responses.append(0)
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    async with VoiceSession(
        thread=Thread(thread_storage, thread_id, partition_key="desk"), vad=None
    ) as session:
        await session.start(agent)
        await session.generate_reply(user_input="Find a slot")
        await until(lambda: bool(peer.messages), "the peer did not receive the call")
    assert peer.messages[0]["contextId"] == thread_id
    assert [r["delegate"] for r in broker] == [
        {"agent": "desk", "deployment": "dev", "threadId": thread_id, "scope": ""}
    ] * (2 if renew else 1)


async def test_explicit_token_skips_the_broker(
    broker: list[dict[str, Any]], peer: Peer, monkeypatch: pytest.MonkeyPatch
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
    assert broker == []


async def test_stale_broker_cannot_supply_a_card_token(
    broker: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:

    port = os.environ["LIVEKIT_DEV_TOKEN_BROKER"].split(":")[0]
    monkeypatch.setenv("LIVEKIT_DEV_TOKEN_BROKER", f"{port}:local:stale")
    with pytest.raises(RuntimeError, match="unrecognized lk token broker"):
        await _core._core_dev_card_token(
            "https://project.test/agents/desk/dev/office", "wss://project.test", "", ""
        )
    assert len(broker) == 1


def test_registration_token_alone_does_not_authorize_storage(
    no_project_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVEKIT_TOKEN", "registration-only")
    monkeypatch.setenv("LIVEKIT_URL", "wss://project.test")
    monkeypatch.delenv("LIVEKIT_DEV_TOKEN_BROKER", raising=False)
    with pytest.raises(ValueError, match="AgentDBStorage needs"):
        AgentDBStorage()


async def test_storage_retries_transient_broker_failure_only(
    broker: list[dict[str, Any]],
    broker_responses: list[web.Response | int],
) -> None:
    storage = AgentDBStorage()
    try:
        broker_responses.append(web.Response(status=502))
        assert (await storage.threads.get_thread("AT_one")).scope == "demo"
        assert len(broker) == 2
        broker_responses.append(web.Response(status=403))
        with pytest.raises(StorageError, match="unauthorized: .*403"):
            await storage.threads.get_thread("AT_one")
        assert len(broker) == 3
    finally:
        await storage.aclose()


@pytest.mark.parametrize("fail_renewal", [False, True])
async def test_threadless_cancel_after_input_required(
    fail_renewal: bool,
    broker_responses: list[web.Response | int],
    broker: list[dict[str, Any]],
    peer: Peer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + "/agents/desk/dev/expert"
    peer.question = "When?"
    remote = RemoteAgent(peer.url, name="office", description="Office")
    model = FakeLLM(
        [
            tool_call("office", request="Find a slot"),
            "When?",
            tool_call("cancel_office", task_id="remote-task"),
            "done",
        ]
    )
    session = TextSession(
        agent=Agent(name="desk", instructions="Help", tools=[remote.as_tool()], llm=model)
    )
    store = ContextStore()
    assert (await session.run("Find a slot", context=store.bind())).status == "input_required"
    if fail_renewal:
        # Both tokens need renewal before CancelTask. The broker fails twice.
        broker_responses.extend([5, 5, web.Response(status=502), web.Response(status=502)])
        peer.task_snapshot = {
            "id": "remote-task",
            "contextId": "remote-context",
            "status": {"state": "TASK_STATE_INPUT_REQUIRED"},
        }
        await session.run("Cancel that", context=store.bind())
        assert not peer.cancelled
        model.extend([tool_call("cancel_office", task_id="remote-task"), "done"])
    await session.run("Cancel that", context=store.bind())
    assert peer.cancelled == ["remote-task"]
    call, cancel = broker[0]["delegate"], broker[-1]["delegate"]
    assert call == cancel
    assert cancel["scope"] and not cancel["threadId"]


async def test_threadless_scope_is_per_remote_id(
    broker: list[dict[str, Any]],
    peer: Peer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    url = project + "/agents/desk/dev/expert"
    tools = [
        RemoteAgent(url, id=name, name=name, description=name).as_tool()
        for name in ("office", "billing")
    ]
    model = FakeLLM(
        [
            tool_call("office", request="Find a slot"),
            "done",
            tool_call("billing", request="Check balance"),
            "done",
        ]
    )
    session = TextSession(agent=Agent(name="desk", instructions="Help", tools=tools, llm=model))
    store = ContextStore()
    await session.run("Find a slot", context=store.bind())
    peer.new_task_id = "other-task"
    await session.run("Check balance", context=store.bind())
    first, second = [r["delegate"]["scope"] for r in broker]
    assert first and second and first != second


async def test_delegation_renews_a_nearly_expired_grant(
    broker: list[dict[str, Any]],
    broker_responses: list[web.Response | int],
    peer: Peer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + "/agents/desk/dev/expert"
    remote = RemoteAgent(peer.url, name="office", description="Office")
    model = FakeLLM([tool_call("office", request="Find a slot"), "done"])
    session = TextSession(
        agent=Agent(name="desk", instructions="Help", tools=[remote.as_tool()], llm=model)
    )
    broker_responses.extend([web.Response(status=502), 5, web.Response(status=502)])
    await session.run("Find a slot", context=ContextStore().bind())
    assert len(broker) == 4
    assert all(r == broker[0] for r in broker)
    token = peer.authorization[-1].removeprefix("Bearer ")
    assert jwt.decode(token, "a" * 32, algorithms=["HS256"])["exp"] > time.time() + 30


async def test_sql_grant_retries_a_gateway_error_but_stops_at_refusal(
    broker: list[dict[str, Any]],
    broker_responses: list[web.Response | int],
) -> None:
    storage = AgentDBStorage()
    try:
        broker_responses.extend([web.Response(status=502), web.Response(status=403)])
        with pytest.raises(StorageError, match="unauthorized: .*403"):
            await _core._core_ContextStores(storage.threads).bound("AT_one", "desk")
        assert [r["thread"] for r in broker] == [{"threadIds": ["AT_one"], "sql": True}] * 2
    finally:
        await storage.aclose()


@pytest.mark.parametrize(
    ("segment", "deployment"), [("_", "_"), ("%5F", "_"), ("d%C3%A9mo", "démo")]
)
async def test_broker_uses_decoded_endpoint_names(
    broker: list[dict[str, Any]],
    peer: Peer,
    monkeypatch: pytest.MonkeyPatch,
    segment: str,
    deployment: str,
) -> None:
    project = peer.url.removesuffix("/expert")
    monkeypatch.setenv("LIVEKIT_URL", project)
    peer.url = project + f"/agents/front%20desk/{segment}/expert"
    remote = RemoteAgent(peer.url, name="office", description="Office")
    model = FakeLLM([tool_call("office", request="Find a slot"), "done"])
    session = TextSession(
        agent=Agent(name="desk", instructions="Help", tools=[remote.as_tool()], llm=model)
    )
    await session.run("Find a slot", context=ContextStore().bind())
    assert peer.messages
    assert broker[0]["delegate"]["agent"] == "front desk"
    assert broker[0]["delegate"]["deployment"] == deployment


@pytest.mark.parametrize("thread_id", ["", "AT_assigned"])
async def test_rtc_job_cannot_use_the_workers_broker(
    run_job: RunJob, broker: list[dict[str, Any]], thread_id: str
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
        assert broker == []
        # The same handle outside the job still serves jobless callers.
        assert (await storage.threads.get_thread("AT_one")).scope == "demo"
        assert len(broker) == 1
    finally:
        await storage.aclose()
