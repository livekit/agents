"""The CLI entry, run as users run it: ``python agent.py <command>``."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import certifi
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from livekit.agents import Agent, VoiceSession
from livekit.agents.storage import SQLiteStorage
from livekit.protocol.agent_pb.agent_session import SessionRequest
from tests.fakes import FakeLLM

from .conftest import ConsolePeer

AGENT_MODULE = """
from livekit.agents import AgentServer, cli

server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx):
    pass

if __name__ == "__main__":
    cli.run_app(server)
"""

GREETING_AGENT_MODULE = """
from livekit.agents import Agent, AgentServer, VoiceSession, cli
from tests.fakes import FakeTTS

server = AgentServer()

@server.rtc_session()
async def entrypoint(ctx):
    session = VoiceSession(tts=FakeTTS(streaming=False))
    await session.start(Agent(instructions="Greet."))
    await session.say("Hello from the console.")
    await session.aclose()
    ctx.shutdown()

if __name__ == "__main__":
    cli.run_app(server)
"""

DELEGATING_AGENT_MODULE = """
from pathlib import Path
from livekit.agents import Agent, AgentServer, VoiceSession, cli
from livekit.agents.a2a import AgentClient
from livekit.agents.storage import SQLiteStorage
from tests.fakes import FakeTTS

server = AgentServer(agent_name="desk", storage=SQLiteStorage(directory=Path(__file__).parent))

@server.a2a_session(endpoint="backend", description="Check availability")
async def backend(ctx):
    return "Monday at two."

@server.rtc_session()
async def entrypoint(ctx):
    session = VoiceSession(tts=FakeTTS(streaming=False))
    await session.start(Agent(instructions="Help with bookings."))
    client = AgentClient(backend.delegation_url())
    try:
        updates = [update async for update in await client.send("Any openings?")]
        await session.say(updates[-1].text)
    finally:
        await client.aclose()
        await session.aclose()
        ctx.shutdown()

if __name__ == "__main__":
    cli.run_app(server)
"""

NO_EVENT_LOOP = """
import asyncio

asyncio.set_event_loop(None)  # as on Python 3.14's main thread
"""

LOGGING_SCRIPT = """
import logging, sys

from livekit.agents import cli

logging.getLogger("customer.chatty").setLevel(logging.DEBUG)
cli.setup_logging("info", sys.argv[1])
logging.getLogger().info("root says hello")
logging.getLogger("httpx").info("httpx request line")
logging.getLogger("httpx").warning("httpx warning")
logging.getLogger("customer.chatty").debug("chatty detail")
"""


NO_TRUST_STORE_SCRIPT = """
import os, ssl
from livekit.agents import AgentServer, cli

# a container image without a system trust store
ssl.get_default_verify_paths = lambda: ssl.DefaultVerifyPaths(None, None, "", "", "", "")
try:
    cli.run_app(AgentServer())
except SystemExit:
    pass
print(os.environ.get("SSL_CERT_FILE"))
"""


async def run_console(agent: Path, console: ConsolePeer, env: dict[str, str]) -> int:
    process = await asyncio.create_subprocess_exec(
        sys.executable, agent, "console", "--connect-addr", console.addr, env=env
    )
    return await process.wait()


async def test_console_runs_without_livekit_credentials(
    console: ConsolePeer, no_livekit_credentials: None
) -> None:
    """A console call needs no LiveKit URL or keys. https://github.com/livekit/agents/pull/3920"""
    session = VoiceSession(llm=FakeLLM(["Hi!"]))
    await session.start(Agent(instructions="Answer."))
    await session.generate_reply(user_input="hello")
    await session.aclose()

    assert "Hi!" in console.assistant_texts()


async def test_console_command_runs_a_call_and_exits(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    agent_env: dict[str, str],
    no_livekit_credentials: None,
) -> None:
    """``python agent.py console`` runs one call without LiveKit credentials, then exits 0.
    https://github.com/livekit/agents/pull/1826"""
    agent = agent_module(GREETING_AGENT_MODULE)

    status = await run_console(agent, console, agent_env)

    assert status == 0
    assert console.assistant_texts() == ["Hello from the console."]


async def test_console_voice_job_can_call_an_endpoint_on_its_worker(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    no_livekit_credentials: None,
    agent_env: dict[str, str],
) -> None:
    agent = agent_module(DELEGATING_AGENT_MODULE)

    status = await run_console(agent, console, agent_env)

    assert status == 0
    assert console.assistant_texts() == ["Monday at two."]


CONSOLE_KEYS = {"LIVEKIT_API_KEY": "console-key", "LIVEKIT_API_SECRET": "console-secret-" * 3}

BOUND_CONSOLE_AGENT_MODULE = """
from pathlib import Path

from livekit.agents import APIConnectOptions, Agent, AgentServer, VoiceSession, cli
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import SQLiteStorage
from tests.fakes import FakeLLM, last_input, tool_call, until

storage = SQLiteStorage(directory=Path(__file__).with_name("threads"))
server = AgentServer(agent_name="desk", storage=storage)

@server.a2a_session(endpoint="weather", description="Look up the weather.", partition_key="weather")
async def weather(ctx):
    return "Sunny in " + ctx.message.text_content

def reply(history):
    if last_input(history) == "Weather?":
        return tool_call("weather", request="Paris")
    for item in history.items:
        if item.type == "function_call_output" and "Sunny" in item.output:
            return item.output
    return "Checking."

@server.rtc_session()
async def entrypoint(ctx):
    remote = RemoteAgent(weather, conn_options=APIConnectOptions(max_retry=0))
    session = VoiceSession(context=ctx.store.bind(), llm=FakeLLM(reply))
    await session.start(Agent(instructions="Check the weather.", tools=[remote.as_tool()]))
    await session.generate_reply(user_input="Weather?")
    await until(
        lambda: any(i.type == "message" and i.text_content == "Sunny in Paris" for i in session.history.items),
        "no delegated answer",
    )
    await session.aclose()
    ctx.shutdown()

if __name__ == "__main__":
    cli.run_app(server)
"""


@pytest.mark.parametrize("with_keys", [False, True], ids=["offline", "signed"])
async def test_console_thread_is_shared_only_with_a_signed_delegate(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    no_livekit_credentials: None,
    agent_env: dict[str, str],
    with_keys: bool,
) -> None:
    """A local delegate can answer with or without keys. Sharing the call's thread needs a grant."""
    agent = agent_module(BOUND_CONSOLE_AGENT_MODULE)
    if with_keys:
        agent_env.update(CONSOLE_KEYS, LIVEKIT_URL="ws://127.0.0.1:7880")
    assert await run_console(agent, console, agent_env) == 0
    assert "Sunny in Paris" in console.assistant_texts()

    storage = SQLiteStorage(directory=agent.with_name("threads"))
    try:
        threads = (await storage.threads.list_threads()).threads
        assert {thread.scope for thread in threads} == {"console"}
        partitions = []
        for thread in threads:
            page = await storage.threads.get_thread_items(thread.thread_id)
            partitions.append({item.agent for item in page.items})
        if with_keys:
            assert partitions == [{"default", "weather"}]
        else:
            assert len(partitions) == 2
            assert {"default"} in partitions and {"weather"} in partitions
    finally:
        await storage.aclose()


AGENTDB_AGENT_MODULE = """
from livekit.agents import AgentServer, cli
from livekit.agents.storage import AgentDBStorage

server = AgentServer(storage=AgentDBStorage())

@server.rtc_session()
async def entrypoint(ctx):
    ctx.shutdown()

if __name__ == "__main__":
    cli.run_app(server)
"""


@pytest.mark.parametrize("status", [403, 200], ids=["refused", "missing-thread"])
async def test_console_fails_if_it_cannot_create_the_call_thread(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    no_livekit_credentials: None,
    agent_env: dict[str, str],
    status: int,
) -> None:
    """An unsuccessful create must not silently start a threadless job or fall back to SQLite."""
    scopes: list[str] = []

    async def create(request: web.Request) -> web.Response:
        scopes.append((await request.json())["scope"])
        return web.json_response({}, status=status)

    app = web.Application()
    app.router.add_post("/v0/projects/p_/threads", create)
    async with TestServer(app) as server:
        agent_env.update(CONSOLE_KEYS, LIVEKIT_URL=str(server.make_url("/")))
        assert await run_console(agent_module(AGENTDB_AGENT_MODULE), console, agent_env) == 1
    assert scopes == ["console"]


async def test_console_runs_where_the_main_thread_has_no_event_loop(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    agent_env: dict[str, str],
) -> None:
    """The CLI creates the loop it runs on, as Python 3.14's main thread has none.
    https://github.com/livekit/agents/issues/4755"""
    agent = agent_module(NO_EVENT_LOOP + GREETING_AGENT_MODULE)

    status = await run_console(agent, console, agent_env)

    assert status == 0
    assert console.assistant_texts() == ["Hello from the console."]


def test_start_without_credentials_names_the_missing_setting(
    agent_module: Callable[[str], Path], no_livekit_credentials: None
) -> None:
    """`start` without LiveKit credentials exits naming LIVEKIT_URL. https://github.com/livekit/agents/pull/1826"""
    agent = agent_module(AGENT_MODULE)

    run = subprocess.run([sys.executable, agent, "start"], capture_output=True, text=True)

    assert run.returncode != 0
    assert "LIVEKIT_URL" in run.stdout + run.stderr


def test_without_a_system_trust_store_every_client_trusts_certifi() -> None:
    """With no system CA paths, `run_app` points every client at certifi's bundle.

    https://github.com/livekit/agents/pull/6231
    """
    env = {k: v for k, v in os.environ.items() if k not in ("SSL_CERT_FILE", "SSL_CERT_DIR")}

    run = subprocess.run(
        [sys.executable, "-c", NO_TRUST_STORE_SCRIPT, "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    assert run.stdout.splitlines()[-1] == certifi.where()


def logged(style: str) -> str:
    run = subprocess.run(
        [sys.executable, "-c", LOGGING_SCRIPT, style], capture_output=True, text=True, check=True
    )
    return run.stdout


@pytest.mark.xfail(
    strict=True,
    reason="https://github.com/livekit/agents/issues/4056 reproduces: dev log lines print "
    "%H:%M:%S, without the milliseconds",
)
def test_dev_log_lines_carry_milliseconds() -> None:
    """Development log lines time records to the millisecond.
    https://github.com/livekit/agents/issues/4056"""
    line = logged("dev").splitlines()[0]

    assert line[8] in ".," and line[9:12].isdigit(), line


def test_cli_logging_shows_root_info_and_keeps_application_levels() -> None:
    """At INFO the root logger's records show and a level the application set is kept.
    https://github.com/livekit/agents/pull/768"""
    out = logged("json")

    assert "root says hello" in out
    assert "chatty detail" in out


def test_cli_logging_quiets_noisy_libraries_below_warning() -> None:
    """A noisy library's INFO lines are dropped while its warnings show."""
    out = logged("json")

    assert "httpx request line" not in out
    assert "httpx warning" in out


@pytest.mark.parametrize(
    ("flag", "module"),
    [
        ("LIVEKIT_EVALS_VERBOSE", "livekit.agents"),
        ("LK_OPENAI_DEBUG", "livekit.plugins.openai.realtime.gpt_live_model"),
        ("LK_BEDROCK_DEBUG", "livekit.plugins.aws.experimental.realtime"),
        ("LK_SESSION_MAX_DURATION", "livekit.plugins.aws.experimental.realtime"),
    ],
)
@pytest.mark.parametrize("value", ["", "yes"], ids=["blank", "non_numeric"])
def test_a_debug_flag_value_cannot_break_an_import(flag: str, module: str, value: str) -> None:
    """Importing the package or a plugin succeeds whatever a numeric debug flag holds.
    https://github.com/livekit/agents/pull/7470"""
    run = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        env={**os.environ, flag: value},
        capture_output=True,
        text=True,
    )

    assert run.returncode == 0, run.stderr.splitlines()[-1]


TEXT_AGENT_MODULE = """
from livekit.agents import AgentServer, cli

server = AgentServer(agent_name="console-test")

@server.a2a_session(endpoint="other", description="Wrong endpoint")
async def other(ctx):
    return "wrong"

@server.a2a_session(endpoint="chat", description="History size")
async def chat(ctx):
    if ctx.message.text_content == "fail":
        raise RuntimeError("test failure")
    return f"seen {len(ctx.message_history.items)}"

if __name__ == "__main__":
    cli.run_app(server)
"""


async def test_console_without_a_voice_entrypoint_exits_nonzero(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    no_livekit_credentials: None,
    agent_env: dict[str, str],
) -> None:
    status = await run_console(agent_module(TEXT_AGENT_MODULE), console, agent_env)

    assert status == 1
    assert not console.connected.is_set()


async def test_console_endpoint_keeps_one_thread_without_a_voice_job(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    agent_env: dict[str, str],
    no_livekit_credentials: None,
) -> None:
    agent = agent_module(TEXT_AGENT_MODULE)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        agent,
        "console",
        "--connect-addr",
        console.addr,
        "--endpoint",
        "chat",
        env=agent_env,
        cwd=agent.parent,
    )
    try:
        async with asyncio.timeout(20):
            info = await console.request(
                SessionRequest(request_id="info", get_agent_info=SessionRequest.GetAgentInfo())
            )
            assert info.get_agent_info.id == "console-test"
            for text, expected in [("first", "seen 0"), ("again", "seen 2")]:
                response = await console.request(
                    SessionRequest(request_id=text, run_input=SessionRequest.RunInput(text=text))
                )
                assert not response.error
                assert response.run_input.items[-1].message.content[0].text == expected
            history = await console.request(
                SessionRequest(
                    request_id="history", get_chat_history=SessionRequest.GetChatHistory()
                )
            )
            assert [i.message.content[0].text for i in history.get_chat_history.items] == [
                "first",
                "seen 0",
                "again",
                "seen 2",
            ]
            assert console.assistant_texts() == ["seen 0", "seen 2"]
            assert "audio_output" not in console.kinds()
            failure = await console.request(
                SessionRequest(request_id="fail", run_input=SessionRequest.RunInput(text="fail"))
            )
            assert "TASK_STATE_FAILED" in failure.error
            assert failure.HasField("run_input")
            pong = await console.request(
                SessionRequest(request_id="ping", ping=SessionRequest.Ping())
            )
            assert pong.HasField("pong")
            await console.aclose()
            assert await process.wait() == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def test_console_rejects_an_unknown_endpoint(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    agent_env: dict[str, str],
) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        agent_module(TEXT_AGENT_MODULE),
        "console",
        "--connect-addr",
        console.addr,
        "--endpoint",
        "missing",
        env=agent_env,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await process.communicate()
    assert process.returncode == 2
    assert b"unknown text endpoint 'missing'" in stderr
    assert b"chat, other" in stderr
    assert not console.connected.is_set()


TOOL_AGENT_MODULE = """
from livekit.agents import Agent, AgentServer, ToolError, cli, function_tool
from tests.fakes import FakeLLM, tool_call

@function_tool
async def lookup(city: str) -> str:
    "Look up a city."
    if city == "unknown":
        raise ToolError("City not found")
    return "sunny in " + city

agent = Agent(
    instructions="Check the weather.",
    tools=[lookup],
    llm=FakeLLM([
        [tool_call("lookup", call_id="a", city="Paris"),
         tool_call("lookup", call_id="b", city="unknown")],
        "One result",
        "No more calls",
    ]),
)
server = AgentServer(agent_name="console-tools")

@server.a2a_session(endpoint="chat", description="Weather")
async def chat(ctx):
    async with agent.run_stream(ctx.message, message_history=ctx.message_history) as stream:
        async for delta in stream.stream_text(delta=True):
            yield delta

if __name__ == "__main__":
    cli.run_app(server)
"""


async def test_console_endpoint_completed_tools(
    console: ConsolePeer,
    agent_module: Callable[[str], Path],
    agent_env: dict[str, str],
    no_livekit_credentials: None,
) -> None:
    agent = agent_module(TOOL_AGENT_MODULE)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        agent,
        "console",
        "--connect-addr",
        console.addr,
        "--endpoint",
        "chat",
        env=agent_env,
        cwd=agent.parent,
    )
    try:
        async with asyncio.timeout(20):
            first = await console.request(
                SessionRequest(
                    request_id="first", run_input=SessionRequest.RunInput(text="weather")
                )
            )
            assert not first.error
            second = await console.request(
                SessionRequest(request_id="again", run_input=SessionRequest.RunInput(text="again"))
            )
            assert not second.error
            assert len(second.run_input.items) == 2
            history = await console.request(
                SessionRequest(
                    request_id="history", get_chat_history=SessionRequest.GetChatHistory()
                )
            )
            assert list(history.get_chat_history.items) == [
                *first.run_input.items,
                *second.run_input.items,
            ]
            items = first.run_input.items
            assert [item.WhichOneof("item") for item in items] == [
                "message",
                "function_call",
                "function_call_output",
                "function_call",
                "function_call_output",
                "message",
            ]
            events = [
                m.event for m in console.messages if m.event.HasField("function_tools_executed")
            ]
            steps = [event.function_tools_executed for event in events]
            for event in events:
                assert (
                    event.created_at
                    == event.function_tools_executed.function_call_outputs[0].created_at
                )
            assert [c for step in steps for c in step.function_calls] == [
                items[1].function_call,
                items[3].function_call,
            ]
            assert [o for step in steps for o in step.function_call_outputs] == [
                items[2].function_call_output,
                items[4].function_call_output,
            ]
            for i in (1, 3):
                call, output = items[i].function_call, items[i + 1].function_call_output
                assert call.name == "lookup"
                assert call.call_id == output.call_id
                assert call.id and output.id
                assert call.created_at.seconds > 0 and output.created_at.seconds > 0
                if call.call_id == "a":
                    assert "Paris" in call.arguments
                    assert "sunny in Paris" in output.output
                    assert not output.is_error
                else:
                    assert call.call_id == "b"
                    assert "unknown" in call.arguments
                    assert "City not found" in output.output
                    assert output.is_error
            assert console.assistant_texts() == ["One result", "No more calls"]
            await console.aclose()
            assert await process.wait() == 0
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def test_console_endpoint_connection_failure_exits_nonzero(
    agent_module: Callable[[str], Path], agent_env: dict[str, str], no_livekit_credentials: None
) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        agent_module(TEXT_AGENT_MODULE),
        "console",
        "--connect-addr",
        "127.0.0.1:0",
        "--endpoint",
        "chat",
        env=agent_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    output, _ = await process.communicate()
    assert process.returncode == 1
    assert b"console endpoint 'chat' failed" in output
