"""Knowledge graphs: building one from a policy and tool schemas, validating it, storing it in a
project database and finding it for a call's prompt; the deploy command; and the project
database's wire client. Models and databases are fakes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents.beta import knowledge_graph as kg
from livekit.agents.beta.knowledge_graph import (
    KnowledgeGraph,
    KnowledgeGraphStore,
    LocalKnowledgeGraphs,
    build_knowledge_graph,
    validate_graph,
)
from livekit.agents.beta.policy_plan import PlanTracker, PolicyPlanError, SituationChosen
from livekit.agents.llm import ChatContext
from livekit.agents.storage.project_database import ProjectDatabase, ProjectDatabaseError
from livekit.protocol.agentdb import AgentDB
from tests.fakes import FakeLLM

POLICY = """# Help desk policy

You help members with their accounts.
Transfer the member to a human agent only when the request cannot be handled with your tools.

## Slow connection

Look up the member's line to see its data usage.
Ask the member to restart the router.
Run a line test on the member's line.
If the line test fails, transfer to a human agent.

## Billing

Look up the member's bills.
"""

TOOLS = [
    {"name": "get_line", "description": "Look up a member's line.", "parameters": {}},
    {"type": "function", "function": {"name": "line_test", "description": "Run a line test."}},
    {"name": "add_data", "description": "Add data to a line.", "parameters": {}},
]

OUTLINE = {
    "tools": {"get_line": ["Slow connection", "No such heading"]},
    "situations": [
        {"heading": "Slow connection", "phrases": ["my internet is slow"]},
        {"heading": "Billing", "phrases": ["a question about my bill"]},
        {"heading": "Invented", "phrases": ["x"]},
    ],
    "handoff": [
        "Transfer the member to a human agent only when the request cannot be handled with your tools.",
        "Always transfer angry members.",
    ],
    "digest": ["Look up the line first."],
}

SLOW = {
    "procedure": {
        "steps": [
            {
                "name": "look up line",
                "quote": "Look up the member's line to see its data usage.",
                "agent_tools": ["get_line"],
                "words": ["usage"],
            },
            {
                "name": "restart router",
                "quote": "Ask the member to restart the router.",
                "agent_tools": [],
                "words": ["router"],
            },
            {
                "name": "line test",
                "quote": "Run a line test on the member's line.",
                "agent_tools": ["line_test", "reset_everything"],
                "words": ["test"],
            },
            {
                "name": "refund",
                "quote": "Give every member a refund.",
                "agent_tools": [],
                "words": [],
            },
        ],
        "ask_first": [],
        "escalate": [
            {"quote": "If the line test fails, transfer to a human agent.", "words": ["fails"]}
        ],
        "requires": [],
    }
}

FOLLOWUPS = {
    "followups": [
        {
            "tool": "get_line",
            "quote": "Look up the member's line to see its data usage.",
            "if": {"field": "data_used_gb", "at_least": ["data_limit_gb"]},
            "then": "add_data",
            "who": "agent",
        },
        {
            "tool": "get_line",
            "quote": "Upgrade every line.",
            "if": None,
            "then": "line_test",
            "who": "agent",
        },
    ]
}

LIMITS = {
    "limits": [{"tools": ["add_data"], "key": "line", "quote": "Never mentioned here."}],
    "tables": [],
}


def compiler() -> FakeLLM:
    def answer(chat_ctx: ChatContext) -> str:
        system = chat_ctx.items[0].text_content or ""
        user = chat_ctx.items[-1].text_content or ""
        if system == kg.OUTLINE_SYSTEM:
            return "Sure:\n" + json.dumps(OUTLINE)
        if system == kg.PROCEDURE_SYSTEM:
            return json.dumps(
                SLOW if user.endswith("# Situation\nSlow connection") else {"procedure": None}
            )
        if system == kg.FOLLOWUP_SYSTEM:
            return json.dumps(FOLLOWUPS)
        if system == kg.LIMITS_SYSTEM:
            return json.dumps(LIMITS)
        raise AssertionError(f"unexpected pass: {system[:50]}")

    return FakeLLM(answer, model="test/compiler")


# --- building -----------------------------------------------------------------------------


async def test_the_build_runs_its_passes_and_keeps_only_what_the_policy_and_tools_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = compiler()

    with caplog.at_level(logging.WARNING):
        graph = await build_knowledge_graph(POLICY, TOOLS, model)

    systems = [r.items[0].text_content for r in model.requests]
    assert systems[0] == kg.OUTLINE_SYSTEM
    assert systems.count(kg.PROCEDURE_SYSTEM) == 2  # the invented heading is no situation
    assert systems.count(kg.FOLLOWUP_SYSTEM) == systems.count(kg.LIMITS_SYSTEM) == 1
    assert graph.model == "test/compiler" and graph.policy == POLICY
    assert graph.tool_names == ("add_data", "get_line", "line_test")
    [procedure] = graph.graph["procedures"]
    assert [(s["name"], s["agent_tools"]) for s in procedure["steps"]] == [
        ("look up line", ["get_line"]),
        ("restart router", []),
        ("line test", ["line_test"]),
    ]
    assert [f["quote"] for f in graph.graph["followups"]] == [FOLLOWUPS["followups"][0]["quote"]]
    assert graph.graph["limits"] == []
    assert graph.graph["handoff"] == [OUTLINE["handoff"][0]]
    dropped = "\n".join(r.getMessage() for r in caplog.records)
    assert "Give every member a refund." in dropped and "Upgrade every line." in dropped
    assert "Always transfer angry members." in dropped and "Never mentioned here." in dropped
    # the graph is a plan a call tracks
    tracker = PlanTracker(graph.plan, [SituationChosen("Slow connection")])
    assert [s.name for s in tracker.remaining("Slow connection")] == [
        "look up line",
        "restart router",
        "line test",
    ]


async def test_an_outline_that_is_not_json_fails_the_build() -> None:
    with pytest.raises(PolicyPlanError):
        await build_knowledge_graph(POLICY, TOOLS, FakeLLM(["no"]))


def test_validation_names_each_unknown_tool() -> None:
    graph = {
        "procedures": [
            {
                "situation": "Billing",
                "steps": [
                    {
                        "name": "bills",
                        "quote": "Look up the member's bills.",
                        "agent_tools": ["get_bills"],
                    }
                ],
            }
        ]
    }

    clean, dropped = validate_graph(graph, POLICY, ["get_line"])

    assert clean["procedures"][0]["steps"][0]["agent_tools"] == []
    assert dropped == ["step 'bills' of 'Billing': unknown tool 'get_bills'"]


# --- storing ------------------------------------------------------------------------------


class SqliteDatabase:
    """A project database stand-in."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.queries = 0

    async def execute(self, sql: str, params: Sequence[Any] | None = None) -> int:
        cursor = self.db.execute(sql, list(params or []))
        self.db.commit()
        return cursor.rowcount

    async def fetch(self, sql: str, params: Sequence[Any] | None = None) -> list[list[Any]]:
        self.queries += 1
        return [list(row) for row in self.db.execute(sql, list(params or []))]


def graph_of(policy: str, model: str = "m") -> KnowledgeGraph:
    clean, _ = validate_graph({"procedures": [], "situations": []}, policy, ["get_line"])
    return KnowledgeGraph(
        graph=clean, policy=policy, tool_names=("get_line",), model=model, built_at=1.0
    )


@pytest.fixture(autouse=True)
def _fresh_cache() -> None:
    kg._CACHE.clear()


async def test_a_stored_graph_is_found_for_a_prompt_that_holds_its_policy() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_test", database=db)
    await store.put(graph_of(POLICY))
    await store.put(graph_of("# Another policy\n\nBe kind.\n"))
    prompt = "Speak briefly and warmly.\n\n" + POLICY.strip() + "\n\nNever read ids aloud."

    found = await store.get_for(prompt)

    assert found is not None and found.policy == POLICY
    assert found.model == "m" and found.compiler_version == kg.COMPILER_VERSION
    assert found.built_at == 1.0 and found.tool_names == ("get_line",)
    # read once per process
    queries = db.queries
    assert await KnowledgeGraphStore("DB_test", database=db).get_for(prompt) == found
    assert db.queries == queries


async def test_a_prompt_without_a_stored_policy_finds_nothing() -> None:
    store = KnowledgeGraphStore("DB_test", database=SqliteDatabase())
    await store.put(graph_of(POLICY))
    assert await store.get_for("You help with something else entirely.") is None
    # a policy cut short is not the policy
    assert await store.get_for(POLICY[: len(POLICY) // 2]) is None


async def test_a_rebuild_replaces_the_row_of_the_same_policy() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_test", database=db)
    await store.put(graph_of(POLICY, model="old"))
    await store.put(graph_of(POLICY, model="new"))
    assert [g.model for g in await store.all(refresh=True)] == ["new"]
    assert await store.has(POLICY) and not await store.has("other")


def test_local_files_match_by_the_policy_text(tmp_path: Path) -> None:
    row = {"policy": POLICY, "graph": dict(graph_of(POLICY).graph), "model": "m"}
    (tmp_path / "row.json").write_text(json.dumps(row))
    bare = dict(graph_of("# Other\n\nBe kind.\n").graph)
    (tmp_path / "bare.json").write_text(json.dumps(bare))
    (tmp_path / "bare.policy.md").write_text("# Other\n\nBe kind.\n")
    local = LocalKnowledgeGraphs(tmp_path)

    found = local.get_for("Intro.\n" + POLICY + "Outro.")
    assert found is not None and found.policy == POLICY
    other = local.get_for("Intro.\n# Other\n\nBe kind.\nOutro.")
    assert other is not None and other.policy.startswith("# Other")
    assert local.get_for("nothing") is None


# --- the deploy command -------------------------------------------------------------------


async def test_deploy_creates_a_database_builds_and_skips_a_stored_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    db = SqliteDatabase()
    models: list[FakeLLM] = []
    created: list[str] = []

    async def create() -> str:
        created.append("DB_new")
        return "DB_new"

    def make(model: str, reasoning: str | None) -> FakeLLM:
        models.append(compiler())
        return models[-1]

    monkeypatch.setattr(kg, "_create_database", create)
    monkeypatch.setattr(kg, "_cli_llm", make)
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )
    args = [
        "deploy",
        "--policy",
        str(tmp_path / "policy.md"),
        "--tools",
        str(tmp_path / "tools.json"),
        "--model",
        "test/compiler",
    ]

    assert await kg._cli_main(args + ["--out", str(tmp_path / "row.json")]) == 0
    out = capsys.readouterr().out
    assert "created database DB_new" in out and out.strip().endswith("DB_new")
    assert created == ["DB_new"] and len(models) == 1
    found = await KnowledgeGraphStore("DB_new", database=db).get_for("Hi.\n" + POLICY)
    assert found is not None and found.model == "test/compiler"
    assert json.loads((tmp_path / "row.json").read_text())["policy"] == POLICY

    assert await kg._cli_main(args + ["--database", "DB_new"]) == 0
    assert "skipped" in capsys.readouterr().out and len(models) == 1 and created == ["DB_new"]

    assert await kg._cli_main(args + ["--database", "DB_new", "--rebuild"]) == 0
    assert len(models) == 2


# --- the project database's wire ----------------------------------------------------------


class FakeSocket:
    """An agent-db data plane answering from a list per request kind."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.sent: list[Any] = []
        self.out: list[bytes] = []
        self.closed = False
        self.fail_send = False
        self.lose_answers = False
        self.refuse: list[str] = []  # error codes to answer requests with, in order

    def _send(self, **fields: Any) -> None:
        self.out.append(AgentDB.Wire.ServerMessage(**fields).SerializeToString())

    async def send(self, data: bytes) -> None:
        if self.fail_send or self.closed:
            raise ConnectionResetError("Cannot write to closing transport")
        wire = AgentDB.Wire
        message = wire.ClientMessage.FromString(data)
        self.sent.append(message)
        kind = message.WhichOneof("message")
        rid = message.request_id
        if kind == "hello":
            self._send(request_id=rid, hello_ok=wire.HelloOk(tip=1))
        elif kind in ("exec", "query") and self.refuse:
            self._send(request_id=rid, error=wire.Error(code=self.refuse.pop(0), message="refused"))
        elif kind in ("exec", "query"):
            statement = getattr(message, kind)
            params = [getattr(p, p.WhichOneof("value")) for p in statement.params]
            params = [None if isinstance(p, bool) else p for p in params]
            try:
                cursor = self.db.execute(statement.sql, params)
            except sqlite3.Error as e:
                self._send(request_id=rid, error=wire.Error(code="SQL", message=str(e)))
                return
            if kind == "exec":
                self._send(
                    request_id=rid,
                    exec_result=wire.ExecResult(rows_affected=max(cursor.rowcount, 0)),
                )
                return
            rows = cursor.fetchall()
            names = [d[0] for d in cursor.description or []]
            self._send(request_id=rid, columns=wire.Columns(names=names))
            columns = []
            for at in range(len(names)):
                column = wire.Column()
                types, text, ends = bytearray(), b"", []
                for row in rows:
                    value = row[at]
                    if value is None:
                        types.append(0)
                    elif isinstance(value, int):
                        types.append(1)
                        column.ints.append(value)
                    elif isinstance(value, float):
                        types.append(2)
                        column.doubles.append(value)
                    else:
                        types.append(3)
                        text += str(value).encode()
                        ends.append(len(text))
                column.types = bytes(types)
                column.text_data = text
                column.text_ends.extend(ends)
                columns.append(column)
            self._send(
                request_id=rid, column_batch=wire.ColumnBatch(columns=columns, rows=len(rows))
            )
            self._send(request_id=rid, done=wire.Done(tip=1, total_rows=len(rows)))

    async def recv(self) -> bytes:
        if self.lose_answers and len(self.sent) > 1:
            raise ConnectionResetError("connection lost")
        return self.out.pop(0)

    async def close(self) -> None:
        self.closed = True


async def test_the_project_database_says_hello_then_runs_statements() -> None:
    socket = FakeSocket(sqlite3.connect(":memory:"))
    urls: list[str] = []
    headers: list[dict[str, str]] = []

    async def connect(url: str, upgrade_headers: dict[str, str]) -> FakeSocket:
        urls.append(url)
        headers.append(dict(upgrade_headers))
        return socket

    async with ProjectDatabase(
        "DB_abc",
        url="wss://demo.livekit.cloud",
        api_key="key",
        api_secret="a-test-secret-of-thirty-two-bytes-or-more",
        connect=connect,
    ) as db:
        await db.execute("CREATE TABLE t (a TEXT, b INTEGER, c REAL)")
        await db.execute("INSERT INTO t VALUES (?, ?, ?)", ["héllo", 2, 1.5])
        await db.execute("INSERT INTO t VALUES (?, ?, ?)", [None, 3, None])
        rows = await db.fetch("SELECT a, b, c FROM t ORDER BY b")
        with pytest.raises(ProjectDatabaseError, match="SQL"):
            await db.fetch("SELECT nope FROM t")

    assert urls == ["wss://beta-api.livekit.cloud/v0/agentstore/db"]
    hello = socket.sent[0].hello
    assert hello.database_id == "DB_abc" and hello.token
    # the token also rides the upgrade, in the Authorization header, as the core's client sends it
    assert headers == [{"Authorization": f"Bearer {hello.token}"}]
    assert rows == [["héllo", 2, 1.5], [None, 3, None]]
    assert socket.closed


def test_only_a_project_database_id_opens() -> None:
    with pytest.raises(ProjectDatabaseError):
        ProjectDatabase("AT_thread")


CREDENTIALS = {
    "url": "wss://demo.livekit.cloud",
    "api_key": "key",
    "api_secret": "a-test-secret-of-thirty-two-bytes-or-more",
}


async def test_a_socket_closed_while_idle_is_dialed_again_once() -> None:
    db_file = sqlite3.connect(":memory:")
    sockets: list[FakeSocket] = []

    async def connect(url: str, headers: dict[str, str]) -> FakeSocket:
        sockets.append(FakeSocket(db_file))
        return sockets[-1]

    async with ProjectDatabase("DB_abc", connect=connect, **CREDENTIALS) as db:
        await db.execute("CREATE TABLE t (a INTEGER)")
        sockets[0].closed = True  # the server closed it while the caller was busy elsewhere
        await db.execute("INSERT INTO t VALUES (1)")
        sockets[1].fail_send = True  # it went away again, unnoticed: the send itself fails
        assert await db.fetch("SELECT a FROM t") == [[1]]

    assert len(sockets) == 3
    # each dial says hello with its own fresh token
    hellos = [s.sent[0].hello for s in sockets]
    assert all(h.database_id == "DB_abc" and h.token for h in hellos)


async def test_a_request_whose_answer_is_lost_is_not_sent_again() -> None:
    db_file = sqlite3.connect(":memory:")
    sockets: list[FakeSocket] = []

    async def connect(url: str, headers: dict[str, str]) -> FakeSocket:
        sockets.append(FakeSocket(db_file))
        return sockets[-1]

    db = ProjectDatabase("DB_abc", connect=connect, **CREDENTIALS)
    await db.execute("CREATE TABLE t (a INTEGER)")
    sockets[0].lose_answers = True
    with pytest.raises(ConnectionResetError):
        await db.execute("INSERT INTO t VALUES (1)")
    assert db_file.execute("SELECT count(*) FROM t").fetchone() == (1,)  # applied once
    # the next request dials again
    assert await db.fetch("SELECT a FROM t") == [[1]]
    assert len(sockets) == 2
    await db.aclose()


class ClosingDatabase(SqliteDatabase):
    """A database stand-in that records when it is closed and can refuse writes."""

    def __init__(self, events: list[str], refuse_writes: bool = False) -> None:
        super().__init__()
        self.events = events
        self.refuse_writes = refuse_writes

    async def execute(self, sql: str, params: Sequence[Any] | None = None) -> int:
        if self.refuse_writes and sql.startswith("INSERT"):
            raise ProjectDatabaseError("Cannot write to closing transport")
        return await super().execute(sql, params)

    async def aclose(self) -> None:
        self.events.append("closed")


async def test_a_failed_store_keeps_the_build_and_from_stores_it_without_a_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    events: list[str] = []
    failing = ClosingDatabase(events, refuse_writes=True)
    models: list[FakeLLM] = []

    def make(model: str, reasoning: str | None) -> FakeLLM:
        events.append("build")
        models.append(compiler())
        return models[-1]

    monkeypatch.setattr(kg, "_cli_llm", make)
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=failing
        ),
    )
    out = tmp_path / "graph.json"
    args = [
        "deploy",
        "--policy",
        str(tmp_path / "policy.md"),
        "--tools",
        str(tmp_path / "tools.json"),
        "--model",
        "test/compiler",
        "--database",
        "DB_kept",
        "--out",
        str(out),
    ]

    with pytest.raises(ProjectDatabaseError):
        await kg._cli_main(args)

    # the lookup's connection was closed before the build, and the build was written before the store
    assert events[:2] == ["closed", "build"]
    row = json.loads(out.read_text())
    assert row["policy"] == POLICY and row["graph"]["procedures"]
    assert "wrote the graph to" in capsys.readouterr().out

    working = ClosingDatabase(events)
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=working
        ),
    )
    assert await kg._cli_main(["deploy", "--database", "DB_kept", "--from", str(out)]) == 0
    assert len(models) == 1  # nothing built again
    found = await KnowledgeGraphStore("DB_kept", database=working).get_for("Hi.\n" + POLICY)
    assert found is not None and found.model == "test/compiler"
    assert "stored" in capsys.readouterr().out


async def test_from_takes_a_bare_map_with_its_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "policy.md").write_text(POLICY)
    bare = dict(graph_of(POLICY).graph)
    bare["procedures"] = [{**SLOW["procedure"], "situation": "Slow connection"}]
    bare["tool_names"] = ["get_line", "line_test"]
    (tmp_path / "map.json").write_text(json.dumps(bare))
    db = ClosingDatabase([])
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    assert (
        await kg._cli_main(
            [
                "deploy",
                "--database",
                "DB_m",
                "--from",
                str(tmp_path / "map.json"),
                "--policy",
                str(tmp_path / "policy.md"),
            ]
        )
        == 0
    )

    found = await KnowledgeGraphStore("DB_m", database=db).get_for(POLICY)
    assert found is not None
    [procedure] = found.graph["procedures"]
    assert [s["name"] for s in procedure["steps"]] == [
        "look up line",
        "restart router",
        "line test",
    ]


async def test_a_request_the_server_did_not_apply_is_sent_again() -> None:
    db_file = sqlite3.connect(":memory:")
    sockets: list[FakeSocket] = []
    refusals = [["wrong_shard_server"], ["retry"], []]

    async def connect(url: str, headers: dict[str, str]) -> FakeSocket:
        sockets.append(FakeSocket(db_file))
        sockets[-1].refuse = refusals[len(sockets) - 1]
        return sockets[-1]

    async with ProjectDatabase("DB_abc", connect=connect, retry_delays=(0, 0), **CREDENTIALS) as db:
        # moved: the socket retires and the same request goes out on a new one, with a fresh hello
        await db.execute("CREATE TABLE t (a INTEGER)")
        assert len(sockets) == 2
        # pressure: the same socket, after a backoff
        await db.execute("INSERT INTO t VALUES (1)")
        assert len(sockets) == 2
        assert await db.fetch("SELECT a FROM t") == [[1]]

    assert db_file.execute("SELECT count(*) FROM t").fetchone() == (1,)
    assert all(s.sent[0].hello.token for s in sockets)


async def test_retries_are_bounded_and_other_errors_raise() -> None:
    db_file = sqlite3.connect(":memory:")
    sockets: list[FakeSocket] = []

    async def connect(url: str, headers: dict[str, str]) -> FakeSocket:
        sockets.append(FakeSocket(db_file))
        sockets[-1].refuse = ["wrong_shard_server"] * 5
        return sockets[-1]

    db = ProjectDatabase("DB_abc", connect=connect, retry_delays=(0, 0), **CREDENTIALS)
    with pytest.raises(ProjectDatabaseError, match="wrong_shard_server"):
        await db.execute("CREATE TABLE t (a INTEGER)")
    assert len(sockets) == 3  # three attempts, each on a new socket


async def test_an_error_that_may_have_applied_is_not_sent_again() -> None:
    db_file = sqlite3.connect(":memory:")
    sockets: list[FakeSocket] = []

    async def connect(url: str, headers: dict[str, str]) -> FakeSocket:
        sockets.append(FakeSocket(db_file))
        sockets[-1].refuse = ["commit_unknown_result", "commit_unknown_result"]
        return sockets[-1]

    db = ProjectDatabase("DB_abc", connect=connect, retry_delays=(0, 0), **CREDENTIALS)
    with pytest.raises(ProjectDatabaseError, match="commit_unknown_result"):
        await db.execute("INSERT INTO t VALUES (1)")
    assert len(sockets) == 1 and sockets[0].refuse == ["commit_unknown_result"]
    await db.aclose()


# --- building on a first call -------------------------------------------------------------

PROMPT = "Speak briefly.\n\n" + POLICY + "\nNever read ids aloud."


class Builds:
    """A stand-in for the detached build: records what it was asked to start."""

    def __init__(self, fail: bool = False) -> None:
        self.started: list[tuple[str, str]] = []
        self.fail = fail

    def __call__(self, prompt: str, tools: Sequence[Any], token: str) -> None:
        if self.fail:
            raise OSError("no such executable")
        self.started.append((prompt, token))


async def test_concurrent_first_calls_start_exactly_one_build() -> None:
    import asyncio

    db = SqliteDatabase()
    builds = Builds()
    stores = [KnowledgeGraphStore("DB_kg", namespace="smoke", database=db) for _ in range(5)]

    results = await asyncio.gather(*(s.ensure(PROMPT, TOOLS, builds) for s in stores))

    assert sorted(r.status for r in results) == ["building"] * 4 + ["started"]
    assert len(builds.started) == 1 and builds.started[0][0] == PROMPT
    assert all(r.graph is None for r in results)


async def test_a_built_graph_serves_later_calls_with_the_same_prompt() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    first = await store.ensure(PROMPT, TOOLS, Builds())
    assert first.status == "started"
    # the builder stores the graph of the whole prompt and lets the lease go
    await KnowledgeGraphStore("DB_kg", namespace="smoke", database=db).put(graph_of(PROMPT))
    await store.release(first.lease)

    later = await store.ensure(PROMPT, TOOLS, Builds())
    assert later.status == "present" and later.graph is not None and later.graph.policy == PROMPT


async def test_an_expired_lease_is_taken_over() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    assert await store.claim(PROMPT, ttl=-1) is not None  # a builder that crashed long ago
    builds = Builds()

    again = await store.ensure(PROMPT, TOOLS, builds)

    assert again.status == "started" and len(builds.started) == 1


async def test_a_build_that_cannot_start_releases_its_lease() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    with pytest.raises(OSError):
        await store.ensure(PROMPT, TOOLS, Builds(fail=True))
    assert (await store.ensure(PROMPT, TOOLS, Builds())).status == "started"


async def test_a_failed_build_releases_its_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "prompt.md").write_text(PROMPT)
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    token = await store.claim(PROMPT)
    assert token is not None
    monkeypatch.setattr(kg, "_cli_llm", lambda model, reasoning: FakeLLM(["not json"]))
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    with pytest.raises(PolicyPlanError):
        await kg._cli_main(
            [
                "deploy",
                "--policy",
                str(tmp_path / "prompt.md"),
                "--tools",
                str(tmp_path / "tools.json"),
                "--model",
                "m",
                "--database",
                "DB_kg",
                "--namespace",
                "smoke",
                "--lease",
                token,
            ]
        )

    assert await store.claim(PROMPT) is not None  # the lease went with the failure


async def test_a_lease_holder_builds_and_stores_in_its_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "prompt.md").write_text(PROMPT)
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    token = await store.claim(PROMPT)
    assert token is not None
    monkeypatch.setattr(kg, "_cli_llm", lambda model, reasoning: compiler())
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    assert (
        await kg._cli_main(
            [
                "deploy",
                "--policy",
                str(tmp_path / "prompt.md"),
                "--tools",
                str(tmp_path / "tools.json"),
                "--model",
                "m",
                "--database",
                "DB_kg",
                "--namespace",
                "smoke",
                "--lease",
                token,
            ]
        )
        == 0
    )

    assert "knowledge graph built: 1 procedures in" in capsys.readouterr().out
    found = await KnowledgeGraphStore("DB_kg", namespace="smoke", database=db).get_for(
        PROMPT, refresh=True
    )
    assert found is not None and found.policy == PROMPT
    # the default namespace and another one do not see it
    assert await KnowledgeGraphStore("DB_kg", database=db).get_for(PROMPT, refresh=True) is None
    assert (
        await KnowledgeGraphStore("DB_kg", namespace="other", database=db).get_for(PROMPT) is None
    )
    assert await store.claim(PROMPT) is not None  # released


async def test_clear_removes_one_namespace_only(monkeypatch: pytest.MonkeyPatch) -> None:
    db = SqliteDatabase()
    await KnowledgeGraphStore("DB_kg", namespace="smoke", database=db).put(graph_of(PROMPT))
    await KnowledgeGraphStore("DB_kg", namespace="smoke", database=db).claim(PROMPT)
    await KnowledgeGraphStore("DB_kg", database=db).put(graph_of(POLICY))
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    assert await kg._cli_main(["clear", "--database", "DB_kg", "--namespace", "smoke"]) == 0

    smoke = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    assert await smoke.get_for(PROMPT, refresh=True) is None
    assert await smoke.claim(PROMPT) is not None
    assert await KnowledgeGraphStore("DB_kg", database=db).get_for(PROMPT, refresh=True) is not None


def test_a_namespace_is_a_plain_name() -> None:
    with pytest.raises(ValueError):
        KnowledgeGraphStore("DB_kg", namespace="x; DROP TABLE y")


def test_the_detached_build_runs_deploy_in_its_own_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[dict[str, Any]] = []

    def popen(command: list[str], **kwargs: Any) -> None:
        started.append({"command": command, **kwargs})

    monkeypatch.setattr(kg.subprocess, "Popen", popen)
    build = kg.DetachedBuild(
        "DB_kg",
        "google/gemini-4-neon",
        reasoning="high",
        namespace="smoke",
        workdir=str(tmp_path),
        python="/venv/bin/python",
    )

    build(PROMPT, TOOLS, "tok123")

    [run] = started
    assert run["command"] == [
        "/venv/bin/python",
        "-m",
        "livekit.agents.beta.knowledge_graph",
        "deploy",
        "--policy",
        str(tmp_path / "prompt-tok123.md"),
        "--tools",
        str(tmp_path / "tools-tok123.json"),
        "--model",
        "google/gemini-4-neon",
        "--database",
        "DB_kg",
        "--lease",
        "tok123",
        "--reasoning",
        "high",
        "--namespace",
        "smoke",
    ]
    assert run["start_new_session"] is True and run["stdin"] is kg.subprocess.DEVNULL
    assert (tmp_path / "prompt-tok123.md").read_text() == PROMPT
    assert json.loads((tmp_path / "tools-tok123.json").read_text()) == TOOLS
    assert list(tmp_path.glob("kg-build-*.log"))


# --- the builder agent and the delegated request ---------------------------------------------


class FakeReply:
    def __init__(self, hang: asyncio.Event | None = None) -> None:
        self.task_id = "task-1"
        self.thread_id = "AT_build"
        self.closed = False
        self._hang = hang

    async def __anext__(self) -> Any:
        if self._hang is not None:
            await self._hang.wait()
        return SimpleNamespace(state="working")

    async def aclose(self) -> None:
        self.closed = True


class FakeClients:
    """``AgentClient`` stand-ins: each send is recorded."""

    def __init__(self, hang: asyncio.Event | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.replies: list[FakeReply] = []
        self.hang = hang

    def __call__(self, url: str, *, token: str | None = None) -> Any:
        clients = self

        class Client:
            async def send(self, message: str, **kwargs: Any) -> FakeReply:
                clients.sent.append({"url": url, "token": token, "message": message, **kwargs})
                clients.replies.append(FakeReply(clients.hang))
                return clients.replies[-1]

            async def aclose(self) -> None:
                pass

        return Client()


async def _settled() -> None:
    await kg.settled_starts()


async def test_one_delegated_request_per_lease_naming_only_the_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    clients = FakeClients()
    db = SqliteDatabase()
    build = kg.DelegatedBuild(
        "https://builder.example/kg", "DB_kg", namespace="smoke", token="grant", client=clients
    )
    stores = [KnowledgeGraphStore("DB_kg", namespace="smoke", database=db) for _ in range(4)]

    results = await asyncio.gather(*(s.ensure(PROMPT, TOOLS, build) for s in stores))
    await _settled()

    [started] = [r for r in results if r.status == "started"]
    [sent] = clients.sent
    assert sent["url"] == "https://builder.example/kg" and sent["token"] == "grant"
    assert "thread_id" not in sent  # a thread of its own
    request = json.loads(sent["message"])
    assert request == {
        "kind": kg.BUILD_REQUEST_KIND,
        "database_id": "DB_kg",
        "namespace": "smoke",
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "lease": started.lease,
    }
    assert "Speak briefly" not in sent["message"]  # no prompt text, no conversation
    assert clients.replies[0].closed  # observation ends; the builder's task does not


async def test_the_requester_never_waits_for_the_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    hang = asyncio.Event()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=SqliteDatabase())
    build = kg.DelegatedBuild(
        "https://builder.example/kg", "DB_kg", namespace="smoke", client=FakeClients(hang)
    )

    ensured = await asyncio.wait_for(store.ensure(PROMPT, TOOLS, build), 1.0)

    assert ensured.status == "started"
    hang.set()
    await _settled()


async def test_the_builder_builds_stores_and_releases(caplog: pytest.LogCaptureFixture) -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    token = await store.claim(PROMPT, TOOLS)
    assert token is not None
    builder = kg.KnowledgeGraphBuilder(
        compiler,
        databases=["DB_kg"],
        store=lambda database_id, namespace: KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    with caplog.at_level(logging.INFO, logger="livekit.agents"):
        said = await builder.handle(kg.build_request("DB_kg", "smoke", PROMPT, token))

    assert said.startswith("built: 1 procedures, 1 follow-ups in")
    found = await store.get_for(PROMPT, refresh=True)
    assert found is not None and found.policy == PROMPT
    assert await store.leased(token) is None and await store.failures(PROMPT) == 0
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        m.startswith(
            f"knowledge graph builder: building {hashlib.sha256(PROMPT.encode()).hexdigest()[:12]}"
        )
        for m in messages
    )
    assert any(
        "knowledge graph builder: built: 1 procedures, 1 follow-ups in" in m for m in messages
    )


async def test_a_failing_builder_counts_an_attempt_and_releases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    token = await store.claim(PROMPT, TOOLS)
    assert token is not None
    builder = kg.KnowledgeGraphBuilder(
        lambda: FakeLLM(["not json"]),
        store=lambda database_id, namespace: KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    with caplog.at_level(logging.ERROR), pytest.raises(PolicyPlanError):
        await builder.handle(kg.build_request("DB_kg", "smoke", PROMPT, token))

    assert await store.failures(PROMPT) == 1
    assert await store.claim(PROMPT, TOOLS) is not None  # free for a later call
    assert any("knowledge graph builder: failed:" in r.getMessage() for r in caplog.records)


async def test_no_build_starts_after_three_failures(caplog: pytest.LogCaptureFixture) -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    for _ in range(kg.MAX_BUILD_FAILURES):
        token = await store.claim(PROMPT, TOOLS)
        assert token is not None
        await store.release(token, failed=True)
    builds = Builds()

    with caplog.at_level(logging.ERROR):
        ensured = await store.ensure(PROMPT, TOOLS, builds)

    assert ensured.status == "gave_up" and builds.started == []
    assert any("no more are started" in r.getMessage() for r in caplog.records)


async def test_the_builder_refuses_a_stale_lease_and_another_database() -> None:
    db = SqliteDatabase()

    def opener(database_id: str, namespace: str) -> KnowledgeGraphStore:
        return KnowledgeGraphStore(database_id, namespace=namespace, database=db)

    builder = kg.KnowledgeGraphBuilder(compiler, databases=["DB_kg"], store=opener)

    said = await builder.handle(kg.build_request("DB_kg", "smoke", PROMPT, "not-a-lease"))
    assert said.startswith("not built")
    with pytest.raises(PermissionError):
        await builder.handle(kg.build_request("DB_other", "smoke", PROMPT, "x"))
    with pytest.raises(ValueError):
        await builder.handle("Please build something for me.")


# --- result field names -------------------------------------------------------------------

LINE_RESULT = json.dumps(
    {
        "line_id": "L-77",
        "status": "Suspended",
        "data_used_gb": 12.5,
        "data_limit_gb": 10,
        "plan": {"name": "Gold", "price": 50},
        "devices": [{"imei": "35-2093", "roaming_enabled": False}],
    }
)


def test_result_fields_are_names_never_values() -> None:
    fields = kg.result_fields_of(LINE_RESULT)
    assert fields == [
        "line_id",
        "status",
        "data_used_gb",
        "data_limit_gb",
        "plan.name",
        "plan.price",
        "devices.imei",
        "devices.roaming_enabled",
    ]
    assert not any(value in " ".join(fields) for value in ("L-77", "Suspended", "Gold", "35-2093"))
    listed = kg.result_fields_of(
        json.dumps([{"bill_id": "B1"}, {"bill_id": "B2", "status": "Overdue"}])
    )
    assert listed == ["bill_id", "status"]
    assert kg.result_fields_of("not json") == []


async def test_recorded_fields_keep_names_only_and_are_capped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)

    assert await store.record_fields("get_line", LINE_RESULT) == kg.result_fields_of(LINE_RESULT)
    assert await store.record_fields("get_line", LINE_RESULT) == []
    stored = db.db.execute("SELECT tool, field FROM knowledge_graph_fields__smoke").fetchall()
    assert all(value not in repr(stored) for value in ("L-77", "Suspended", "Gold", "12.5"))
    monkeypatch.setattr(kg, "MAX_FIELDS_PER_TOOL", 9)
    wide = json.dumps({f"f{n}": n for n in range(20)})
    assert len(await store.record_fields("get_line", wide)) == 1
    assert len((await store.known_fields())["get_line"]) == 9


def fielded_compiler(seen: list[str]) -> FakeLLM:
    """The compiler, keeping each follow-up pass's prompt; it answers with a follow-up on a field."""
    base = compiler()

    def answer(chat_ctx: ChatContext) -> str:
        system = chat_ctx.items[0].text_content or ""
        if system == kg.FOLLOWUP_SYSTEM:
            seen.append(chat_ctx.items[-1].text_content or "")
            return json.dumps(
                {
                    "followups": [
                        {
                            "tool": "get_line",
                            "quote": "Look up the member's line to see its data usage.",
                            "if": {"field": "data_used_gb", "at_least": ["data_limit_gb"]},
                            "then": "add_data",
                            "who": "agent",
                        },
                        {
                            "tool": "get_line",
                            "quote": "Run a line test on the member's line.",
                            "if": {"field": "data_usage", "equals": "high"},
                            "then": "line_test",
                            "who": "agent",
                        },
                    ]
                }
            )
        assert callable(base.replies)
        return str(base.replies(chat_ctx))

    return FakeLLM(answer, model="test/compiler")


async def test_fields_reach_the_follow_up_pass_and_unknown_fields_are_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: list[str] = []
    fields = {"get_line": kg.result_fields_of(LINE_RESULT)}

    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        graph = await build_knowledge_graph(
            POLICY, TOOLS, fielded_compiler(seen), result_fields=fields
        )

    [prompt] = seen
    assert "# Tool\nget_line\nresult fields: line_id, status, data_used_gb" in prompt
    assert "Suspended" not in prompt
    assert [f["if"]["field"] for f in graph.graph["followups"]] == ["data_used_gb"]
    assert graph.result_fields == fields and graph.version == 1
    assert any(
        "data_usage is not a field its result carries" in r.getMessage() for r in caplog.records
    )


async def test_a_graph_built_without_fields_gets_its_follow_ups_rebuilt_once() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db, rebuild_with_fields=True)
    first = await build_knowledge_graph(PROMPT, TOOLS, compiler())
    await store.put(first)
    builds = Builds()

    # no fields known yet: nothing to rebuild
    assert (await store.ensure(PROMPT, TOOLS, builds)).rebuilding is False
    # calls learn the fields of every tool the graph names
    await store.record_fields("get_line", LINE_RESULT)
    await store.record_fields("line_test", json.dumps({"passed": True}))
    ensured = await store.ensure(PROMPT, TOOLS, builds)
    assert ensured.status == "present" and ensured.rebuilding is True and ensured.graph == first
    [(_, token)] = builds.started
    # while it runs, other calls start none
    assert (await store.ensure(PROMPT, TOOLS, builds)).rebuilding is False

    seen: list[str] = []
    builder = kg.KnowledgeGraphBuilder(
        lambda: fielded_compiler(seen),
        store=lambda database_id, namespace: KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )
    said = await builder.handle(kg.build_request("DB_kg", "smoke", PROMPT, token))

    assert "version 2" in said and len(seen) == 2  # one follow-up pass per tool with fields
    rebuilt = await store.get_for(PROMPT, refresh=True)
    assert rebuilt is not None and rebuilt.version == 2
    assert rebuilt.graph["procedures"] == first.graph["procedures"]  # only the follow-ups changed
    assert sorted(rebuilt.result_fields) == ["get_line", "line_test"]
    # done: the next call starts no other rebuild
    assert (await store.ensure(PROMPT, TOOLS, builds)).rebuilding is False
    assert len(builds.started) == 1


def test_the_builder_defaults_to_neon_at_low_effort() -> None:
    assert kg.DEFAULT_BUILDER_MODEL == "google/gemini-4-neon"
    assert kg.DEFAULT_BUILDER_REASONING == "low"


async def test_deploy_reads_result_fields_from_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "policy.md").write_text(POLICY)
    (tmp_path / "tools.json").write_text(json.dumps(TOOLS))
    (tmp_path / "fields.json").write_text(
        json.dumps({"get_line": ["data_used_gb", "data_limit_gb"]})
    )
    seen: list[str] = []
    asked: list[tuple[str, str | None]] = []
    db = SqliteDatabase()

    def make(model: str, reasoning: str | None) -> FakeLLM:
        asked.append((model, reasoning))
        return fielded_compiler(seen)

    monkeypatch.setattr(kg, "_cli_llm", make)
    monkeypatch.setattr(
        kg,
        "_open_store",
        lambda database_id, namespace="": KnowledgeGraphStore(
            database_id, namespace=namespace, database=db
        ),
    )

    assert (
        await kg._cli_main(
            [
                "deploy",
                "--policy",
                str(tmp_path / "policy.md"),
                "--tools",
                str(tmp_path / "tools.json"),
                "--fields",
                str(tmp_path / "fields.json"),
                "--database",
                "DB_kg",
            ]
        )
        == 0
    )

    assert asked == [("google/gemini-4-neon", "low")]
    assert "result fields: data_used_gb, data_limit_gb" in seen[0]


# --- quotes the model trimmed or stitched --------------------------------------------------

SUSPENSION_POLICY = """# Line policy

## Line Suspension

If a line is suspended, check the bills first. You are allowed to lift the suspension after the
user has paid all their **overdue bills**, and then the user must reboot the device.

- Never lift a suspension for a line whose contract has ended.

## Roaming

If the user is travelling, check whether roaming is enabled; if it is not, enable it at no cost.
"""


def quoted(quote: str) -> tuple[str | None, list[str]]:
    graph = {
        "procedures": [
            {
                "situation": "Line Suspension",
                "steps": [{"name": "lift", "quote": quote, "agent_tools": []}],
            }
        ]
    }
    clean, dropped = validate_graph(graph, SUSPENSION_POLICY, [])
    steps = clean["procedures"][0]["steps"] if clean["procedures"] else []
    return (steps[0]["quote"] if steps else None), dropped


def test_a_trimmed_quote_stands_for_the_policy_text_it_trims() -> None:
    found, dropped = quoted(
        "You are allowed to lift the suspension after the user has paid all their overdue"
    )
    assert dropped == []
    assert found == (
        "You are allowed to lift the suspension after the\nuser has paid all their **overdue"
    )


def test_whitespace_punctuation_case_and_emphasis_do_not_matter() -> None:
    found, _ = quoted(
        "you are allowed to lift the SUSPENSION after the user has paid all their overdue bills"
    )
    assert found is not None and found.endswith("**overdue bills")
    found, _ = quoted("Never lift a suspension for a line whose contract has ended")
    assert found == "Never lift a suspension for a line whose contract has ended."
    found, _ = quoted(
        "If the user is travelling, check whether roaming is enabled — if it is not, enable it"
    )
    assert found is not None and found.startswith("If the user is travelling")


def test_a_quote_stitched_from_clauses_of_one_sentence_stands_for_that_span() -> None:
    found, dropped = quoted(
        "You are allowed to lift the suspension after the user has paid all their overdue bills "
        "and the user must reboot the device"
    )
    assert dropped == []
    assert found is not None
    assert found.startswith("You are allowed to lift the suspension")
    assert found.endswith("then the user must reboot the device.")
    assert found in SUSPENSION_POLICY  # the exact policy text, verbatim


def test_an_invented_sentence_is_dropped() -> None:
    found, dropped = quoted(
        "You are allowed to lift the suspension as soon as the user asks for it"
    )
    assert found is None and "quote not in the policy" in dropped[0]
    found, _ = quoted("Always transfer the user to a human agent after two failed checks")
    assert found is None


def test_words_spread_over_two_sentences_do_not_count() -> None:
    found, _ = quoted("check the bills first and lift the suspension after the user has paid")
    assert found is None


def test_a_quote_from_another_section_is_accepted() -> None:
    found, dropped = quoted("If the user is travelling, check whether roaming is enabled")
    assert dropped == [] and found == "If the user is travelling, check whether roaming is enabled"


# --- follow-up conditions as models write them ------------------------------------------------

ROAMING_POLICY = """# Line policy

## Roaming

If a user is traveling outside their home network, you should check if the line is roaming enabled. If it is not, you should enable it at no cost for the user.
"""

ROAMING_TOOLS = [
    {"name": "get_details_by_id", "description": "Details of a line.", "parameters": {}},
    {"name": "enable_roaming", "description": "Enable roaming.", "parameters": {}},
]


def roaming_compiler(condition: dict[str, Any], then: str = "enable_roaming") -> FakeLLM:
    rule = {
        "tool": "get_details_by_id",
        "quote": "If a user is traveling outside their home network, you should check if the line is "
        "roaming enabled. If it is not, you should enable it at no cost for the user.",
        "if": condition,
        "then": then,
        "who": "agent",
    }

    def answer(chat_ctx: ChatContext) -> str:
        system = chat_ctx.items[0].text_content or ""
        if system == kg.OUTLINE_SYSTEM:
            return json.dumps({"situations": [], "handoff": [], "digest": []})
        if system == kg.FOLLOWUP_SYSTEM:
            return "```json\n" + json.dumps({"followups": [rule]}) + "\n```"
        return json.dumps({})

    return FakeLLM(answer)


async def test_a_condition_on_a_boolean_or_number_value_is_kept() -> None:
    fields = {"get_details_by_id": ["roaming_enabled", "data_used_gb"]}

    graph = await build_knowledge_graph(
        ROAMING_POLICY,
        ROAMING_TOOLS,
        roaming_compiler({"field": "roaming_enabled", "equals": False}),
        result_fields=fields,
    )

    [rule] = graph.graph["followups"]
    assert rule["if"] == {"field": "roaming_enabled", "equals": "false"}
    assert rule["then"] == "enable_roaming"
    assert graph.plan.followups_for("get_details_by_id", json.dumps({"roaming_enabled": False}))
    assert not graph.plan.followups_for("get_details_by_id", json.dumps({"roaming_enabled": True}))

    numbered = await build_knowledge_graph(
        ROAMING_POLICY,
        ROAMING_TOOLS,
        roaming_compiler({"field": "data_used_gb", "equals": 0}),
        result_fields=fields,
    )
    assert numbered.graph["followups"][0]["if"] == {"field": "data_used_gb", "equals": "0"}


async def test_a_follow_up_the_parser_drops_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="livekit.agents"):
        graph = await build_knowledge_graph(
            ROAMING_POLICY,
            ROAMING_TOOLS,
            roaming_compiler(
                {"field": "roaming_enabled", "equals": False}, then="enable_roaming_now"
            ),
        )
    assert graph.graph["followups"] == []
    assert any("enable_roaming_now" in r.getMessage() for r in caplog.records)


async def test_no_follow_up_rebuild_by_default() -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    await store.put(await build_knowledge_graph(PROMPT, TOOLS, compiler()))
    await store.record_fields("get_line", LINE_RESULT)
    await store.record_fields("line_test", json.dumps({"passed": True}))
    builds = Builds()
    ensured = await store.ensure(PROMPT, TOOLS, builds)
    assert ensured.status == "present" and ensured.rebuilding is False and builds.started == []


async def test_without_fields_the_follow_up_pass_asks_for_phrases_and_keeps_them() -> None:
    def answer(chat_ctx: ChatContext) -> str:
        system = chat_ctx.items[0].text_content or ""
        if system == kg.FOLLOWUP_SYSTEM:
            return json.dumps(
                {
                    "followups": [
                        {
                            "tool": "get_details_by_id",
                            "when": "the line is not roaming enabled",
                            "if": None,
                            "quote": "If it is not, you should enable it at no cost for the user.",
                            "then": "enable_roaming",
                            "who": "agent",
                        }
                    ]
                }
            )
        if system == kg.OUTLINE_SYSTEM:
            return json.dumps({"situations": [], "handoff": [], "digest": []})
        return "{}"

    assert "short phrase in the policy's own words" in kg.FOLLOWUP_SYSTEM
    graph = await build_knowledge_graph(ROAMING_POLICY, ROAMING_TOOLS, FakeLLM(answer))
    [rule] = graph.graph["followups"]
    assert rule["when"] == "the line is not roaming enabled" and rule["if"] is None
    [followup] = graph.plan.followups
    assert followup.phrase == "the line is not roaming enabled" and not followup.bound
