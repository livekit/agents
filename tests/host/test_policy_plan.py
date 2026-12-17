"""Policy plans: compiling a policy into procedures, loading a compiled map, tracking a call's
steps, per-situation compiles on demand, and what the ledger, the approval check and tool
results read from the plan."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from livekit.agents import Agent, DelegationOptions, RunContext, function_tool
from livekit.agents.beta import policy_plan
from livekit.agents.beta.policy_plan import (
    PersonStepDone,
    PlanProgress,
    PlanTracker,
    PlanWritten,
    PolicyPlan,
    PolicyPlanError,
    SituationChosen,
    ToolSucceeded,
)
from livekit.agents.beta.task_ledger import TaskLedger
from livekit.agents.llm import (
    ApprovalCheck,
    ChatContext,
    ChatMessage,
    FunctionCallOutput,
    ToolError,
)
from livekit.agents.storage import ContextStore, Storage, Thread
from livekit.agents.types import NOT_GIVEN
from livekit.agents.voice import ModelSettings
from tests.fakes import FakeLLM, tool_call

POLICY = """# Help desk policy

You help members with their accounts.

## Transfers

Transfer the member to a human agent only when the request cannot be handled with your tools.
If the account is locked by the security team, transfer to a human agent.

## Slow connection

Ask whether the member is at home or travelling.

### Checks

Look up the member's line to see its data usage.
Ask the member to restart the router.
Run a line test on the member's line.
If the line test fails, transfer to a human agent.

## Billing

Look up the member's bills.
"""

TOOLS = [
    {"name": "get_line", "description": "Look up a member's line.", "parameters": {}},
    {"name": "line_test", "description": "Run a line test.", "parameters": {}},
    {"name": "add_data", "description": "Add data to a line.", "parameters": {}},
    {"name": "transfer_to_human", "description": "Transfer to a person.", "parameters": {}},
]

OUTLINE = {
    "tools": {"get_line": ["Slow connection"]},
    "situations": [
        {"heading": "Slow connection", "phrases": ["my internet is slow", "pages load slowly"]},
        {"heading": "Billing", "phrases": ["question about my bill"]},
    ],
    "handoff": [
        "Transfer the member to a human agent only when the request cannot be handled with "
        "your tools."
    ],
    "digest": ["Look up the line before any change."],
}

SLOW_PROCEDURE = {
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
                "words": ["restart", "router"],
            },
            {
                "name": "line test",
                "quote": "Run a line test on the member's line.",
                "agent_tools": ["line_test", "no_such_tool"],
                "words": ["test"],
            },
            {"name": "invented", "quote": "Promise a refund.", "agent_tools": [], "words": []},
        ],
        "ask_first": ["Ask whether the member is at home or travelling."],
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
            "quote": "Ask the member to restart the router.",
            "if": {"field": "status", "equals": "Degraded"},
            "then": "restart the router",
            "who": "caller",
        },
    ]
}


# --- the map format -----------------------------------------------------------------------


def sample_map() -> dict[str, Any]:
    return {
        "tools": {"get_line": ["Slow connection"]},
        "situations": OUTLINE["situations"],
        "handoff": OUTLINE["handoff"],
        "digest": OUTLINE["digest"],
        "procedures": [{**SLOW_PROCEDURE["procedure"], "situation": "Slow connection"}],
        "followups": FOLLOWUPS["followups"],
        "limits": [{"tools": ["add_data"], "key": "line", "quote": "x"}],
        "tool_names": sorted(t["name"] for t in TOOLS),
        "policy_sha256": hashlib.sha256(POLICY.encode()).hexdigest(),
        "model": "some/model",
    }


def test_a_map_loads_from_its_json_text_and_keeps_what_the_policy_holds(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(sample_map(), indent=2))

    plan = PolicyPlan.from_map_json(path, policy=POLICY)

    slow = plan.procedure("Slow connection")
    assert slow is not None
    assert [s.name for s in slow.steps] == ["look up line", "restart router", "line test"]
    assert plan.model == "some/model"
    # what the plan does not read rides along, so the map writes back with it
    assert plan.to_map_json()["limits"] == sample_map()["limits"]


def test_a_map_finds_its_policy_inside_a_longer_prompt() -> None:
    prompt = "Speak briefly.\n\n\n" + POLICY.rstrip("\n")

    plan = PolicyPlan.from_map_json(json.dumps(sample_map()), policy=prompt)

    assert plan.procedure("Slow connection") is not None


def test_a_map_of_another_policy_is_refused() -> None:
    with pytest.raises(PolicyPlanError, match="policy"):
        PolicyPlan.from_map_json(sample_map(), policy="# Another policy\n\nBe kind.\n")


def test_a_label_maps_to_its_situation_by_heading() -> None:
    plan = PolicyPlan.from_map_json(sample_map())
    assert plan.situation_for("Slow connection") == "Slow connection"
    assert plan.situation_for("Help desk policy > Slow connection > Checks") == "Slow connection"
    assert plan.situation_for("... > slow  connection") == "Slow connection"
    assert plan.situation_for("Help desk policy > Transfers") is None


# --- follow-ups ---------------------------------------------------------------------------


def test_follow_ups_whose_conditions_hold_on_a_result() -> None:
    plan = PolicyPlan.from_map_json(sample_map())

    over = json.dumps({"data_used_gb": 12, "data_limit_gb": 10, "status": "Active"})
    under = json.dumps({"data_used_gb": 2, "data_limit_gb": 10, "status": "Degraded"})
    listed = json.dumps(
        [{"data_used_gb": 1, "data_limit_gb": 10}, {"data_used_gb": 11, "data_limit_gb": 10}]
    )

    [over_note] = plan.followups_for("get_line", over)
    assert "add_data" in over_note and "data usage" in over_note
    [under_note] = plan.followups_for("get_line", under)
    assert "restart the router" in under_note and "the person does this" in under_note
    assert len(plan.followups_for("get_line", listed)) == 1
    # fields the result does not carry, text that is not JSON, and other tools say nothing
    assert plan.followups_for("get_line", json.dumps({"other": 1})) == []
    assert plan.followups_for("get_line", "not json") == []
    assert plan.followups_for("line_test", over) == []


# --- the tracker --------------------------------------------------------------------------


def slow_plan() -> PolicyPlan:
    return PolicyPlan.from_map_json(sample_map(), policy=POLICY)


def test_the_tracker_marks_steps_done_by_their_tools_in_order() -> None:
    tracker = PlanTracker(slow_plan())
    tracker.apply(SituationChosen("Slow connection"))
    assert [s.name for s in tracker.remaining("Slow connection")] == [
        "look up line",
        "restart router",
        "line test",
    ]

    assert tracker.tool_result("get_line", ok=True) == ToolSucceeded("get_line")
    assert tracker.tool_result("line_test", ok=False) is None
    assert [s.name for s in tracker.done("Slow connection")] == ["look up line"]
    assert [s.name for s in tracker.remaining("Slow connection")] == ["restart router", "line test"]

    tracker.tool_result("line_test", ok=True)
    assert [s.name for s in tracker.remaining("Slow connection")] == ["restart router"]


def test_a_tool_that_ran_before_the_situation_was_chosen_counts() -> None:
    tracker = PlanTracker(slow_plan(), [ToolSucceeded("get_line")])
    tracker.apply(SituationChosen("Slow connection"))
    assert tracker.active == ["Slow connection"]
    assert [s.name for s in tracker.done("Slow connection")] == ["look up line"]


def test_the_person_marks_their_own_steps_only() -> None:
    tracker = PlanTracker(slow_plan(), [SituationChosen("Slow connection")])

    assert tracker.person_done("Restart router") == PersonStepDone(
        "Slow connection", "restart router"
    )
    # an agent step needs its tool, and an unknown step is nothing
    assert tracker.person_done("line test") is None
    assert tracker.person_done("dance") is None
    assert [s.name for s in tracker.remaining("Slow connection")] == ["look up line", "line test"]


def test_the_tracker_replays_its_events() -> None:
    first = PlanTracker(slow_plan())
    first.apply(SituationChosen("Slow connection"))
    first.tool_result("get_line", ok=True)
    first.person_done("restart router")

    again = PlanTracker(slow_plan(), first.events)

    assert again.remaining("Slow connection") == first.remaining("Slow connection")
    assert [s.name for s in again.remaining("Slow connection")] == ["line test"]


def test_the_approval_context_lists_remaining_steps_and_transfer_conditions() -> None:
    tracker = PlanTracker(
        slow_plan(), [SituationChosen("Slow connection"), ToolSucceeded("get_line")]
    )

    context = tracker.approval_context()

    assert "Slow connection" in context
    assert "Done:\n- look up line" in context
    remaining = context.split("Remaining, in order:")[1]
    assert remaining.index("restart router") < remaining.index("line test")
    assert "the person does this on their side" in remaining
    assert "If the line test fails, transfer to a human agent." in context
    assert OUTLINE["handoff"][0] in context


def test_without_a_situation_the_context_says_so() -> None:
    assert "No procedure" in PlanTracker(slow_plan()).approval_context()
    assert PlanTracker(slow_plan()).render() == ""


# --- shared progress over the thread's store -------------------------------------------------

OpenStore = Callable[[str], Awaitable[ContextStore]]


@pytest.fixture
async def open_store(thread_storage: Storage) -> AsyncIterator[OpenStore]:
    thread_id = (await thread_storage.threads.create_thread()).thread_id
    stores: list[ContextStore] = []

    async def open_partition(partition: str) -> ContextStore:
        activation = await thread_storage.threads._core_context_store(thread_id, partition)
        store = ContextStore(activation=activation, thread=Thread(thread_storage, thread_id))
        stores.append(store)
        return store

    yield open_partition
    for store in stores:
        store._close()


async def test_progress_is_shared_by_both_sides_of_a_thread(open_store: OpenStore) -> None:
    back = PlanProgress(await open_store("back"))
    await back.record(SituationChosen("Slow connection"))
    await back.record(ToolSucceeded("get_line"))
    front = PlanProgress(await open_store("default"))
    await front.record(PersonStepDone("Slow connection", "restart router"))

    tracker = PlanTracker(slow_plan(), await back.events())

    assert [s.name for s in tracker.remaining("Slow connection")] == ["line test"]


async def test_the_person_step_tool_records_a_step_and_lists_what_remains(
    open_store: OpenStore,
) -> None:
    store = await open_store("default")
    await PlanProgress(store).record(SituationChosen("Slow connection"))
    progress = PlanProgress(store, slow_plan())
    tool = progress.person_step_tool()

    said = await tool({"step": "restart router"})

    assert "recorded" in said and "line test" in said
    events = await progress.events()
    assert events[-1] == PersonStepDone("Slow connection", "restart router")
    with pytest.raises(ToolError, match="not recorded") as refused:
        await tool({"step": "line test"})
    assert "Those are: none" in str(refused.value)
    assert len(await progress.events()) == len(events)


class FakeSession:
    def __init__(self) -> None:
        self.node: Any = None
        self.notes: list[list[str]] = []
        self.default = SimpleNamespace(llm_node=self._default)

    def llm_node(self, f: Any) -> Any:
        self.node = f
        return f

    async def _default(
        self, ctx: Any, chat_ctx: ChatContext, tools: list[Any], model_settings: ModelSettings
    ) -> AsyncIterator[str]:
        self.notes.append(list(model_settings.notes))
        yield "Sure."

    async def reply(self, chat_ctx: ChatContext) -> None:
        async for _ in self.node(None, chat_ctx, [], ModelSettings()):
            pass


async def test_the_ledger_note_shows_the_procedure_with_done_and_remaining_steps(
    open_store: OpenStore,
) -> None:
    store = await open_store("default")
    ledger = TaskLedger(store, plan=slow_plan())
    assert ledger.plan_progress is not None
    await ledger.plan_progress.record(SituationChosen("Slow connection"))
    await ledger.plan_progress.record(ToolSucceeded("get_line"))
    session = FakeSession()
    ledger.install(session)

    after_tool = ChatContext(
        [
            ChatMessage(role="user", content=["Still slow."]),
            FunctionCallOutput(call_id="c1", output="ok", is_error=False),
        ]
    )
    await session.reply(after_tool)

    [notes] = session.notes
    [plan_note] = [n for n in notes if "Procedure" in n]
    assert "[Slow connection]" in plan_note
    assert "Done: look up line" in plan_note
    assert plan_note.index("restart router") < plan_note.index("line test")
    assert "If the line test fails, transfer to a human agent." in plan_note
    # the delegate's side reads the same text for its request
    assert await ledger.plan_note() == plan_note
    await ledger.aclose()


async def test_the_ledger_takes_a_plan_that_grows(open_store: OpenStore) -> None:
    known: list[PolicyPlan] = []
    ledger = TaskLedger(await open_store("default"), plan=lambda: known[0] if known else None)
    assert ledger.plan_progress is not None
    await ledger.plan_progress.record(SituationChosen("Slow connection"))
    assert await ledger.plan_note() == ""
    known.append(slow_plan())
    assert "[Slow connection]" in await ledger.plan_note()


async def test_a_tracked_turn_records_the_tools_that_succeeded(open_store: OpenStore) -> None:
    from livekit.agents.llm import FunctionCall

    store = await open_store("back")
    ledger = TaskLedger(store, plan=slow_plan())
    turn_ctx = SimpleNamespace(
        task_id="task-1", message=ChatMessage(role="user", content=["slow internet"]), store=store
    )

    async def update(text: str) -> None:
        pass

    turn_ctx.update = update
    calls = [
        FunctionCall(call_id="a", arguments="{}", name="get_line"),
        FunctionCallOutput(call_id="a", output="{}", is_error=False),
        FunctionCall(call_id="b", arguments="{}", name="line_test"),
        FunctionCallOutput(call_id="b", output="no line", is_error=True),
    ]
    async with ledger.track(turn_ctx) as turn:
        turn.report(SimpleNamespace(status="completed", output="ok", new_messages=lambda: calls))

    assert ledger.plan_progress is not None
    assert await ledger.plan_progress.events() == [ToolSucceeded("get_line")]


# --- the approval check reads the tracker ---------------------------------------------------


def policy_verdict(policy_ok: bool, reason: str = "") -> str:
    return json.dumps(
        {
            "agreed": True,
            "values_match": True,
            "mismatch": "",
            "policy_ok": policy_ok,
            "policy_reason": reason,
        }
    )


TRANSFER_SCHEMA = {
    "name": "transfer_to_human",
    "description": "Transfer to a person.",
    "parameters": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
    },
}


async def test_the_approval_check_receives_the_procedure_in_progress() -> None:
    tracker = PlanTracker(
        slow_plan(), [SituationChosen("Slow connection"), ToolSucceeded("get_line")]
    )
    asked: list[tuple[str, object]] = []

    def context(name: str, arguments: object) -> str:
        asked.append((name, arguments))
        return tracker.approval_context()

    judge = FakeLLM([policy_verdict(False, "Steps remain: restart router, line test.")])
    transferred: list[dict[str, Any]] = []

    async def transfer(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        transferred.append(raw_arguments)
        return "transferred"

    tool = function_tool(
        transfer,
        raw_schema=TRANSFER_SCHEMA,
        needs_approval=ApprovalCheck(llm=judge, timeout=1.0, policy_context=context),
    )
    model = FakeLLM(
        [
            tool_call("transfer_to_human", summary="slow line"),
            tool_call("transfer_to_human", summary="slow line"),
            "OK.",
        ]
    )
    agent = Agent(instructions="Help.", llm=model, tools=[tool])
    routing = DelegationOptions(
        routing_model=FakeLLM(
            lambda _: tool_call("route_input_response", candidates=[0], unclear=False)
        )
    )
    store = ContextStore()
    await agent.run("get me a person", context=store.bind(), delegation=routing)
    answered = await agent.run("yes", context=store.bind(), delegation=routing)

    assert transferred == []
    assert asked == [("transfer_to_human", {"summary": "slow line"})]
    [request] = judge.requests
    assert "policy_ok" in (request.items[0].text_content or "")
    prompt = request.items[-1].text_content or ""
    assert "Remaining, in order:" in prompt and "restart router" in prompt
    held = [i.output for i in answered.new_messages() if i.type == "function_call_output"][-1]
    assert "Steps remain: restart router, line test." in held


async def test_a_failing_policy_context_holds_the_call() -> None:
    def context(name: str, arguments: object) -> str:
        raise RuntimeError("tracker gone")

    judge = FakeLLM([policy_verdict(True)])
    ran: list[object] = []

    async def transfer(ctx: RunContext, raw_arguments: dict[str, Any]) -> str:
        ran.append(raw_arguments)
        return "transferred"

    tool = function_tool(
        transfer,
        raw_schema=TRANSFER_SCHEMA,
        needs_approval=ApprovalCheck(llm=judge, timeout=1.0, policy_context=context),
    )
    model = FakeLLM(
        [
            tool_call("transfer_to_human", summary="x"),
            tool_call("transfer_to_human", summary="x"),
            "OK.",
        ]
    )
    agent = Agent(instructions="Help.", llm=model, tools=[tool])
    routing = DelegationOptions(
        routing_model=FakeLLM(
            lambda _: tool_call("route_input_response", candidates=[0], unclear=False)
        )
    )
    store = ContextStore()
    await agent.run("a person please", context=store.bind(), delegation=routing)
    answered = await agent.run("yes", context=store.bind(), delegation=routing)

    assert ran == [] and judge.requests == []
    held = [i.output for i in answered.new_messages() if i.type == "function_call_output"][-1]
    assert "could not be checked" in held


# --- the plan the delegate writes ------------------------------------------------------------

AGENT_TOOLS = ["get_line", "line_test", "transfer_to_human"]

WRITTEN = {
    "situation": "Slow connection",
    "steps": [
        {"name": "look up line", "tool": "get_line", "by": "agent"},
        {"name": "restart router", "tool": "", "by": "person"},
        {"name": "line test", "tool": "line_test", "by": "agent"},
    ],
    "transfer_when": ["If the line test fails, transfer to a human agent."],
}


async def test_write_plan_records_the_steps_in_the_thread(open_store: OpenStore) -> None:
    store = await open_store("back")
    ledger = TaskLedger(store, plans=True)
    tool = ledger.plan_tool(AGENT_TOOLS)

    said = await tool(WRITTEN)

    assert "Plan recorded for Slow connection" in said
    assert said.index("look up line") < said.index("restart router") < said.index("line test")
    front = TaskLedger(await open_store("default"), plans=True)
    assert front.plan_progress is not None
    tracker = await front.plan_progress.load()
    procedure = tracker.procedure("Slow connection")
    assert procedure is not None
    assert [(s.name, s.tools, s.by_person) for s in procedure.steps] == [
        ("look up line", ("get_line",), False),
        ("restart router", (), True),
        ("line test", ("line_test",), False),
    ]
    assert [c.quote for c in procedure.transfer_when] == WRITTEN["transfer_when"]
    assert tracker.active == ["Slow connection"]


async def test_write_plan_refuses_an_unknown_tool_and_lists_the_tools(
    open_store: OpenStore,
) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    tool = ledger.plan_tool(AGENT_TOOLS)
    bad = {**WRITTEN, "steps": [{"name": "reset", "tool": "reset_everything", "by": "agent"}]}

    with pytest.raises(ToolError) as refused:
        await tool(bad)

    assert "reset_everything is not one of your tools" in str(refused.value)
    assert "get_line, line_test, transfer_to_human" in str(refused.value)
    assert ledger.plan_progress is not None and await ledger.plan_progress.events() == []


async def test_write_plan_refuses_a_plan_without_steps(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    tool = ledger.plan_tool(AGENT_TOOLS)

    with pytest.raises(ToolError, match="at least one step"):
        await tool({"situation": "Slow connection", "steps": []})


async def test_write_plan_takes_loose_steps_as_they_are(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    tool = ledger.plan_tool(AGENT_TOOLS)

    await tool({"steps": [{"tool": "get_line"}, {"name": "tell them", "by": "agent"}]})

    assert ledger.plan_progress is not None
    [written] = [e for e in await ledger.plan_progress.events() if isinstance(e, PlanWritten)]
    assert [(s.name, s.by_person) for s in written.procedure.steps] == [
        ("get_line", False),
        ("tell them", False),
    ]


async def test_a_new_plan_for_the_same_situation_replaces_the_old_one(
    open_store: OpenStore,
) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    tool = ledger.plan_tool(AGENT_TOOLS)
    await tool(WRITTEN)
    assert ledger.plan_progress is not None
    await ledger.plan_progress.tool_result("get_line", ok=True)

    await tool(
        {
            "situation": "Slow connection",
            "steps": [
                {"name": "look up line", "tool": "get_line", "by": "agent"},
                {"name": "line test", "tool": "line_test", "by": "agent"},
            ],
        }
    )

    tracker = await ledger.plan_progress.load()
    # the lookup that already succeeded still counts against the new plan
    assert [s.name for s in tracker.done("Slow connection")] == ["look up line"]
    assert [s.name for s in tracker.remaining("Slow connection")] == ["line test"]


async def test_the_written_plan_tracks_tools_and_the_persons_steps(open_store: OpenStore) -> None:
    back = TaskLedger(await open_store("back"), plans=True)
    await back.plan_tool(AGENT_TOOLS)(WRITTEN)
    assert back.plan_progress is not None
    await back.plan_progress.tool_result("get_line", ok=True)
    await back.plan_progress.tool_result("line_test", ok=False)
    front = TaskLedger(await open_store("default"), plans=True)
    record_step = front.person_step_tool()

    await record_step({"step": "Restart router"})

    tracker = await back.plan_progress.load()
    assert [s.name for s in tracker.remaining("Slow connection")] == ["line test"]
    assert "call record_step" in await front.plan_note()


async def test_a_plan_written_in_one_thread_is_not_visible_in_another(
    thread_storage: Storage,
) -> None:
    async def thread_store() -> ContextStore:
        thread_id = (await thread_storage.threads.create_thread()).thread_id
        activation = await thread_storage.threads._core_context_store(thread_id, "default")
        return ContextStore(activation=activation, thread=Thread(thread_storage, thread_id))

    first, second = await thread_store(), await thread_store()
    try:
        await TaskLedger(first, plans=True).plan_tool(AGENT_TOOLS)(WRITTEN)
        other = TaskLedger(second, plans=True)
        assert other.plan_progress is not None
        assert await other.plan_progress.events() == []
        assert await other.plan_note() == ""
    finally:
        first._close()
        second._close()


# --- a required plan: write_plan forced while it is missing -----------------------------------


class ChoiceLLM(FakeLLM):
    """A fake model that keeps each request's tool choice."""

    def __init__(self, replies: Any) -> None:
        super().__init__(replies)
        self.choices: list[object] = []

    def chat(self, *, chat_ctx: ChatContext, tool_choice: object = NOT_GIVEN, **kwargs: Any) -> Any:
        self.choices.append(tool_choice)
        return super().chat(chat_ctx=chat_ctx, **kwargs)


FORCED = {"type": "function", "function": {"name": "write_plan"}}


def planner(ledger: TaskLedger, model: FakeLLM) -> Agent[Any, Any]:
    async def get_line(ctx: RunContext) -> str:
        """Look up the line."""
        return '{"data_used_gb": 1}'

    async def line_test(ctx: RunContext) -> str:
        """Run a line test."""
        return "ok"

    return Agent(
        instructions="Help.",
        llm=ledger.plan_llm(model),
        tools=[
            function_tool(get_line, name="get_line"),
            function_tool(line_test, name="line_test"),
            ledger.plan_tool(["get_line", "line_test"]),
        ],
    )


PLAN_ARGS = {
    "situation": "slow internet",
    "steps": [
        {"name": "look up line", "tool": "get_line", "by": "agent"},
        {"name": "restart router", "tool": "", "by": "person"},
    ],
}


async def test_a_required_plan_forces_write_plan_on_the_first_request(
    open_store: OpenStore,
) -> None:
    ledger = TaskLedger(await open_store("back"), plans="required")
    await ledger.require_plan("Slow connection")
    model = ChoiceLLM([tool_call("write_plan", **PLAN_ARGS), tool_call("get_line"), "Done."])

    await planner(ledger, model).run("my internet is slow")

    assert model.choices[0] == FORCED
    assert all(choice is NOT_GIVEN for choice in model.choices[1:])
    assert ledger.plan_progress is not None
    tracker = await ledger.plan_progress.load()
    # the plan is kept under the situation the run was given
    procedure = tracker.procedure("Slow connection")
    assert procedure is not None
    assert [s.name for s in procedure.steps] == ["look up line", "restart router"]


async def test_a_situation_with_a_plan_is_not_forced(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans="required")
    await ledger.require_plan("Slow connection")
    await planner(ledger, ChoiceLLM([tool_call("write_plan", **PLAN_ARGS), "Planned."])).run("slow")

    await ledger.require_plan("Slow connection")
    model = ChoiceLLM([tool_call("get_line"), "Done."])
    await planner(ledger, model).run("still slow")

    assert model.choices == [NOT_GIVEN, NOT_GIVEN]


async def test_a_new_situation_is_forced_again(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans="required")
    await ledger.require_plan("Slow connection")
    await planner(ledger, ChoiceLLM([tool_call("write_plan", **PLAN_ARGS), "Planned."])).run("slow")

    await ledger.require_plan("Billing")
    model = ChoiceLLM([tool_call("write_plan", **PLAN_ARGS), "Planned."])
    await planner(ledger, model).run("and my bill")

    assert model.choices[0] == FORCED
    assert ledger.plan_progress is not None
    tracker = await ledger.plan_progress.load()
    assert (
        tracker.procedure("Billing") is not None
        and tracker.procedure("Slow connection") is not None
    )


async def test_at_most_two_requests_are_forced_per_situation(
    open_store: OpenStore, caplog: pytest.LogCaptureFixture
) -> None:
    ledger = TaskLedger(await open_store("back"), plans="required")
    await ledger.require_plan("Slow connection")
    bad = {"situation": "x", "steps": [{"name": "wipe", "tool": "wipe_line", "by": "agent"}]}
    model = ChoiceLLM(
        [
            tool_call("write_plan", **bad),
            tool_call("write_plan", **bad),
            tool_call("get_line"),
            "Done.",
        ]
    )

    with caplog.at_level(logging.WARNING):
        result = await planner(ledger, model).run("slow")

    assert model.choices[:2] == [FORCED, FORCED]
    assert all(choice is NOT_GIVEN for choice in model.choices[2:])
    errors = [i.output for i in result.new_messages() if i.type == "function_call_output"][:2]
    assert all("wipe_line is not one of your tools" in e for e in errors)
    assert any(
        "no plan written after the forced requests" in r.getMessage() for r in caplog.records
    )


async def test_an_advisory_plan_is_never_forced(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    await ledger.require_plan("Slow connection")
    model = ChoiceLLM([tool_call("get_line"), "Done."])

    await planner(ledger, model).run("slow")

    assert model.choices == [NOT_GIVEN, NOT_GIVEN]


# --- one current procedure, conditions and prerequisites ------------------------------------

TWO = {
    "situation": "Slow connection",
    "steps": [
        {"name": "look up line", "tool": "get_line", "by": "agent"},
        {
            "name": "add data",
            "tool": "add_data",
            "by": "agent",
            "if": {"tool": "get_line", "field": "data_used_gb", "at_least": ["data_limit_gb"]},
        },
        {"name": "restart router", "tool": "", "by": "person", "after": ["look up line"]},
    ],
}


def test_work_on_one_procedure_does_not_mark_another() -> None:
    first = PlanWritten(
        policy_plan._procedure_from_json(
            {
                "situation": "Messages",
                "steps": [{"name": "check line", "agent_tools": ["get_line"]}],
            }
        )
    )
    second = PlanWritten(
        policy_plan._procedure_from_json(
            {"situation": "Service", "steps": [{"name": "check line", "agent_tools": ["get_line"]}]}
        )
    )
    tracker = PlanTracker(None, [first, second, ToolSucceeded("get_line")])

    assert [s.name for s in tracker.done("Service")] == ["check line"]
    assert [s.name for s in tracker.remaining("Messages")] == ["check line"]
    # naming a situation that has no procedure leaves the current one current
    tracker.apply(SituationChosen("Something unplanned"))
    tracker.apply(SituationChosen("Messages"))
    tracker.apply(ToolSucceeded("get_line"))
    assert tracker.remaining("Messages") == []


async def test_a_conditional_step_applies_by_the_latest_result(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    await ledger.plan_tool(["get_line", "add_data"])(TWO)
    assert ledger.plan_progress is not None
    tracker = ledger.plan_progress.tracker
    [_, add, restart] = tracker.remaining("Slow connection")
    assert (
        tracker.applies(add) is None
        and "only if get_line shows data_used_gb at least data_limit_gb" in tracker.render()
    )
    assert "after look up line" in tracker.render()

    await ledger.plan_progress.tool_result(
        "get_line", ok=True, result='{"data_used_gb": 2, "data_limit_gb": 10}'
    )
    assert [s.name for s in ledger.plan_progress.tracker.remaining("Slow connection")] == [
        "restart router"
    ]

    await ledger.plan_progress.tool_result(
        "get_line", ok=True, result='{"data_used_gb": 12, "data_limit_gb": 10}'
    )
    # the result is kept in the thread, so a fresh read sees the same
    reloaded = await ledger.plan_progress.load()
    assert [s.name for s in reloaded.remaining("Slow connection")] == ["add data", "restart router"]


async def test_a_condition_on_an_unknown_tool_is_refused(open_store: OpenStore) -> None:
    ledger = TaskLedger(await open_store("back"), plans=True)
    bad = {
        "situation": "x",
        "steps": [
            {
                "name": "a",
                "tool": "get_line",
                "by": "agent",
                "if": {"tool": "get_meter", "field": "f", "equals": "1"},
            }
        ],
    }
    with pytest.raises(ToolError, match="get_meter is not one of your tools"):
        await ledger.plan_tool(["get_line"])(bad)


def test_conditions_and_prerequisites_ride_in_the_map_format() -> None:
    data = sample_map()
    data["procedures"][0]["steps"][2]["if"] = {
        "tool": "get_line",
        "field": "status",
        "equals": "Degraded",
    }
    data["procedures"][0]["steps"][1]["after"] = ["look up line"]

    plan = PolicyPlan.from_map_json(data, policy=POLICY)

    slow = plan.procedure("Slow connection")
    assert slow is not None
    assert slow.steps[2].when is not None and slow.steps[2].when.equals == "Degraded"
    assert slow.steps[1].after == ("look up line",)
    again = PolicyPlan.from_map_json(plan.to_map_json(), policy=POLICY)
    assert again.procedure("Slow connection") == slow


def test_a_map_condition_on_a_boolean_value_holds() -> None:
    data = sample_map()
    data["followups"] = [
        {
            "tool": "get_line",
            "quote": FOLLOWUPS["followups"][0]["quote"],
            "if": {"field": "roaming_enabled", "equals": False},
            "then": "add_data",
            "who": "agent",
        }
    ]
    plan = PolicyPlan.from_map_json(data, policy=POLICY)
    assert plan.followups_for("get_line", json.dumps({"roaming_enabled": False}))
    assert not plan.followups_for("get_line", json.dumps({"roaming_enabled": True}))


# --- one current procedure's steps: one mark per success, next steps, heard, hand-off hold ------

CHAIN = {
    "procedures": [
        {
            "situation": "Line Suspension",
            "requires": [],
            "ask_first": [],
            "escalate": [],
            "steps": [
                {
                    "name": "look up the line",
                    "quote": "Look up the member's line to see its data usage.",
                    "agent_tools": ["get_line"],
                    "words": ["line"],
                },
            ],
        },
        {
            "situation": "Slow connection",
            "requires": ["Line Suspension"],
            "ask_first": [],
            "escalate": [
                {"quote": "If the line test fails, transfer to a human agent.", "words": ["fails"]}
            ],
            "steps": [
                {
                    "name": "check the usage",
                    "quote": "Look up the member's line to see its data usage.",
                    "agent_tools": ["get_line"],
                    "words": ["usage"],
                },
                {
                    "name": "restart router",
                    "quote": "Ask the member to restart the router.",
                    "agent_tools": [],
                    "words": ["restart", "router"],
                },
                {
                    "name": "line test",
                    "quote": "Run a line test on the member's line.",
                    "agent_tools": ["line_test"],
                    "words": ["test"],
                },
            ],
        },
    ],
    "policy_sha256": hashlib.sha256(POLICY.encode()).hexdigest(),
}


def chain_plan() -> PolicyPlan:
    return PolicyPlan.from_map_json(CHAIN, policy=POLICY)


def test_one_success_marks_one_step_across_the_chain() -> None:
    tracker = PlanTracker(
        chain_plan(), [SituationChosen("Slow connection"), ToolSucceeded("get_line")]
    )
    # the required procedure's step first; the same lookup does not also mark the later step
    assert [s.name for s in tracker.done("Slow connection")] == ["look up the line"]
    assert [s.name for s in tracker.next_steps()] == ["check the usage", "restart router"]
    tracker.apply(ToolSucceeded("get_line"))
    assert [s.name for s in tracker.next_steps(count=1)] == ["restart router"]


def test_the_note_names_the_next_step() -> None:
    tracker = PlanTracker(chain_plan(), [SituationChosen("Slow connection")])
    assert "Next step: look up the line (tool: get_line)" in tracker.render()


def test_a_persons_step_counts_when_the_conversation_names_it() -> None:
    tracker = PlanTracker(chain_plan(), [SituationChosen("Slow connection")])
    assert tracker.heard("Customer: it is still slow.") == []
    found = tracker.heard(
        "Agent: please restart your router. Customer: I restarted the router, no change."
    )
    assert found == [PersonStepDone("Slow connection", "restart router")]
    for event in found:
        tracker.apply(event)
    assert "restart router" not in [s.name for s in tracker.remaining("Slow connection")]


def test_a_transfer_is_held_while_steps_remain() -> None:
    tracker = PlanTracker(
        chain_plan(),
        [SituationChosen("Slow connection"), ToolSucceeded("get_line"), ToolSucceeded("get_line")],
    )
    hold = tracker.handoff_hold()
    assert hold is not None and hold.startswith("NOT DONE: the procedure for Slow connection")
    assert "restart router" in hold and "If the line test fails, transfer to a human agent." in hold
    tracker.apply(PersonStepDone("Slow connection", "restart router"))
    tracker.apply(ToolSucceeded("line_test"))
    assert tracker.handoff_hold() is None
    assert PlanTracker(chain_plan()).handoff_hold() is None  # nothing current: nothing to hold


# --- a caller's step counts when the caller confirms it ---------------------------------------


def confirming() -> PlanTracker:
    return PlanTracker(chain_plan(), [SituationChosen("Slow connection")])


def test_the_agent_mentioning_a_step_does_not_mark_it() -> None:
    tracker = confirming()
    turns = [
        ("assistant", "Please restart your router and tell me when it is back."),
        ("assistant", "Restarting the router usually fixes this."),
    ]
    assert tracker.confirmed(turns) == []


def test_the_caller_confirming_a_step_marks_it() -> None:
    tracker = confirming()
    turns = [
        ("user", "My internet is slow."),
        ("assistant", "Please restart your router."),
        ("user", "Okay, the router restarted and the lights are green."),
    ]
    assert tracker.confirmed(turns) == [PersonStepDone("Slow connection", "restart router")]


def test_a_caller_turn_that_only_asks_about_a_step_does_not_mark_it() -> None:
    tracker = confirming()
    turns = [("assistant", "Please restart your router."), ("user", "How do I restart the router?")]
    assert tracker.confirmed(turns) == []
    # nor does the caller naming it before anyone asked for it
    assert confirming().confirmed([("user", "I restarted the router yesterday.")]) == []


def test_record_step_takes_a_close_name() -> None:
    tracker = confirming()
    assert tracker.person_done("Restarted the router") == PersonStepDone(
        "Slow connection", "restart router"
    )
    assert confirming().person_done("check the bills") is None


def test_the_front_note_lists_the_callers_steps_with_the_rule() -> None:
    note = confirming().render(person_tool="record_step")
    assert "Steps the caller does themselves: restart router." in note
    assert (
        "When the caller tells you they did one of these, call record_step with its name before you reply."
        in note
    )
