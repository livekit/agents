"""Knowledge graphs: building one from a policy and tool schemas, validating it, storing it in a
project database and finding it for a call's prompt; the deploy command; and the project
database's wire client. Models and databases are fakes."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path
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
            "then": "add_data",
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
        kg, "_open_store", lambda database_id: KnowledgeGraphStore(database_id, database=db)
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
        kg, "_open_store", lambda database_id: KnowledgeGraphStore(database_id, database=failing)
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
        kg, "_open_store", lambda database_id: KnowledgeGraphStore(database_id, database=working)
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
        kg, "_open_store", lambda database_id: KnowledgeGraphStore(database_id, database=db)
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
