"""Binding follow-up conditions written in the policy's words to the fields of a tool's result:
in code, else by one model call that sees field names and types only; kept on the graph's row."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Sequence
from typing import Any

import pytest

from livekit.agents.beta.condition_binding import (
    Binding,
    FollowupBinder,
    bind_in_code,
    bind_with_model,
    result_field_types,
)
from livekit.agents.beta.knowledge_graph import KnowledgeGraph, KnowledgeGraphStore, validate_graph
from livekit.agents.llm import ChatContext
from tests.fakes import FakeLLM

LINE = {
    "line_id": "L1002",
    "status": "Suspended",
    "roaming_enabled": False,
    "data_used_gb": 12.5,
    "data_limit_gb": 10,
    "data_refueling_gb": 0,
    "contract_end_date": "2026-01-31",
    "plan": {"name": "Gold", "price": 50},
}
BILL = {"bill_id": "B7", "status": "Overdue", "total_due": 42.0}


def types(record: object) -> dict[str, str]:
    return result_field_types(record)


# --- in code --------------------------------------------------------------------------------


def test_field_types_are_names_and_types_only() -> None:
    found = types(LINE)
    assert found["roaming_enabled"] == "boolean" and found["data_used_gb"] == "number"
    assert found["status"] == "string" and found["plan.price"] == "number"
    listed = types({"lines": [{"roaming_enabled": None}, {"roaming_enabled": True}]})
    assert listed == {"lines.roaming_enabled": "boolean"}


@pytest.mark.parametrize(
    "phrase",
    [
        "the line is not roaming enabled",
        "roaming is disabled on the line",
        "roaming_enabled is false",
    ],
)
def test_a_negated_flag_binds_to_false(phrase: str) -> None:
    assert bind_in_code(phrase, types(LINE), LINE) == Binding("roaming_enabled", equals="false")


def test_usage_over_a_limit_binds_to_at_least() -> None:
    assert bind_in_code("the data used exceeds the data limit", types(LINE), LINE) == Binding(
        "data_used_gb", at_least=("data_limit_gb",)
    )
    assert bind_in_code(
        "the data used is more than the data limit plus the refueled data", types(LINE), LINE
    ) == Binding("data_used_gb", at_least=("data_limit_gb", "data_refueling_gb"))


def test_a_status_word_binds_to_the_status_field() -> None:
    bound = bind_in_code("the line is suspended", types(LINE), LINE)
    assert bound == Binding("status", equals="suspended")
    assert bind_in_code("the bill status is Overdue", types(BILL), BILL) == Binding(
        "status", equals="Overdue"
    )


def test_a_list_result_binds_a_dotted_field() -> None:
    record = {"customer_id": "C1", "lines": [{"line_id": "L1", "roaming_enabled": False}]}
    assert bind_in_code("roaming is not enabled", types(record), record) == Binding(
        "lines.roaming_enabled", equals="false"
    )


def test_code_does_not_guess() -> None:
    assert bind_in_code("the customer is traveling abroad", types(LINE), LINE) is None
    assert bind_in_code("the data used exceeds the allowance", types(LINE), LINE) is None


# --- by the model ---------------------------------------------------------------------------


async def test_the_model_sees_field_names_and_types_never_values() -> None:
    model = FakeLLM([json.dumps({"field": "roaming_enabled", "equals": False})])

    bound = await bind_with_model(
        "the customer is traveling abroad", "get_details_by_id", types(LINE), model
    )

    assert bound == Binding("roaming_enabled", equals="false", how="model")
    [request] = model.requests
    prompt = request.items[-1].text_content or ""
    assert "- roaming_enabled: boolean" in prompt and "Tool: get_details_by_id" in prompt
    for value in ("L1002", "Suspended", "12.5", "Gold", "2026-01-31"):
        assert value not in prompt


async def test_a_model_answer_that_is_none_or_invalid_binds_nothing() -> None:
    assert (
        await bind_with_model("x", "t", types(LINE), FakeLLM([json.dumps({"none": True})])) is None
    )
    invented = FakeLLM([json.dumps({"field": "data_usage", "at_least": ["data_limit_gb"]})])
    assert await bind_with_model("x", "t", types(LINE), invented) is None
    text_limit = FakeLLM([json.dumps({"field": "status", "at_least": ["data_limit_gb"]})])
    assert await bind_with_model("x", "t", types(LINE), text_limit) is None


# --- the binder on a graph ------------------------------------------------------------------

POLICY = """# Line policy

If a user is traveling outside their home network, you should check if the line is roaming enabled. If it is not, you should enable it at no cost for the user.

If the line is suspended, you may lift the suspension once all overdue bills are paid.

Refuel data when the user asks for it.
"""
TOOLS = ["get_details_by_id", "enable_roaming", "resume_line", "refuel_data"]


def phrase_graph() -> KnowledgeGraph:
    raw = {
        "followups": [
            {
                "tool": "get_details_by_id",
                "when": "the line is not roaming enabled",
                "then": "enable_roaming",
                "quote": "If it is not, you should enable it at no cost for the user.",
                "who": "agent",
            },
            {
                "tool": "get_details_by_id",
                "when": "the line is suspended",
                "then": "resume_line",
                "quote": "If the line is suspended, you may lift the suspension once all overdue bills are paid.",
                "who": "agent",
            },
            {
                "tool": "get_details_by_id",
                "when": "the user asks for more data",
                "then": "refuel_data",
                "quote": "Refuel data when the user asks for it.",
                "who": "agent",
            },
        ]
    }
    clean, dropped = validate_graph(raw, POLICY, TOOLS)
    assert dropped == []
    return KnowledgeGraph(
        graph=clean, policy=POLICY, tool_names=tuple(TOOLS), model="m", built_at=1.0
    )


class SqliteDatabase:
    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")

    async def execute(self, sql: str, params: Sequence[Any] | None = None) -> int:
        cursor = self.db.execute(sql, list(params or []))
        self.db.commit()
        return cursor.rowcount

    async def fetch(self, sql: str, params: Sequence[Any] | None = None) -> list[list[Any]]:
        return [list(row) for row in self.db.execute(sql, list(params or []))]


def test_an_unbound_phrase_never_fires() -> None:
    plan = phrase_graph().plan
    assert plan.followups_for("get_details_by_id", json.dumps(LINE)) == []


async def test_the_binder_binds_on_the_first_result_and_stores_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    db = SqliteDatabase()
    store = KnowledgeGraphStore("DB_kg", namespace="smoke", database=db)
    graph = phrase_graph()
    await store.put(graph)
    asked: list[ChatContext] = []

    def answer(chat_ctx: ChatContext) -> str:
        asked.append(chat_ctx)
        return json.dumps({"none": True})

    binder = FollowupBinder(graph, store=store, llm=FakeLLM(answer))

    with caplog.at_level(logging.INFO, logger="livekit.agents"):
        texts = await binder.followups_for("get_details_by_id", json.dumps(LINE))

    assert (
        len(texts) == 2
        and any("enable_roaming" in t for t in texts)
        and any("resume_line" in t for t in texts)
    )
    # only the phrase code could not bind went to the model, once; it stays inactive
    assert len(asked) == 1 and "the user asks for more data" in (
        asked[0].items[-1].text_content or ""
    )
    messages = [r.getMessage() for r in caplog.records]
    assert (
        "follow-up bound: get_details_by_id 'the line is not roaming enabled' -> roaming_enabled == false (code)"
        in messages
    )
    assert any(
        m.startswith("follow-up unresolved: get_details_by_id 'the user asks for more data'")
        for m in messages
    )
    await binder.followups_for("get_details_by_id", json.dumps(LINE))
    assert len(asked) == 1  # not asked again in this process

    stored = await store.get_for(POLICY, refresh=True)
    assert stored is not None and stored.version == 2
    bindings = stored.graph["provenance"]["bindings"]
    assert {(b["when"], b["how"]) for b in bindings} == {
        ("the line is not roaming enabled", "code"),
        ("the line is suspended", "code"),
    }
    assert "Suspended" not in json.dumps(bindings)  # the phrase's word, not the result's value

    # a later call's binder starts from the stored row: the bound rules fire, no model needed
    later = FollowupBinder(stored, llm=None)
    active = {"roaming_enabled": True, "status": "Active", "data_used_gb": 1, "data_limit_gb": 10}
    assert await later.followups_for("get_details_by_id", json.dumps(active)) == []
    assert len(await later.followups_for("get_details_by_id", json.dumps(LINE))) == 2


async def test_a_binding_from_the_model_is_kept_and_marked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = phrase_graph()
    model = FakeLLM([json.dumps({"field": "data_used_gb", "at_least": ["data_limit_gb"]})])
    binder = FollowupBinder(graph, llm=model)

    with caplog.at_level(logging.INFO, logger="livekit.agents"):
        texts = await binder.followups_for("get_details_by_id", json.dumps(LINE))

    assert any("refuel_data" in t for t in texts)
    assert any(
        r.getMessage().endswith("-> data_used_gb >= data_limit_gb (model)") for r in caplog.records
    )


# --- results that carry numbers as text ----------------------------------------------------

USAGE = {
    "line_id": "L1002",
    "data_used_gb": "15.1",
    "data_limit_gb": "15.0",
    "data_refueling_gb": "0.0",
    "cycle_end_date": "2025-02-28",
}


def test_numbers_written_as_text_are_numbers() -> None:
    found = types(USAGE)
    assert found["data_used_gb"] == "number" and found["data_limit_gb"] == "number"
    assert found["cycle_end_date"] == "string" and found["line_id"] == "string"


def test_usage_over_the_plans_limit_binds_on_a_result_with_text_numbers() -> None:
    bound = bind_in_code("the data usage exceeds the plan's data limit", types(USAGE), USAGE)
    assert bound == Binding("data_used_gb", at_least=("data_limit_gb",))
    graph_rule = {"field": bound.field, "at_least": list(bound.at_least)}
    from livekit.agents.beta.policy_plan import Followup, FollowupCondition

    rule = Followup(
        "get_data_usage",
        "q",
        "refuel_data",
        when=FollowupCondition(graph_rule["field"], tuple(graph_rule["at_least"])),
    )
    assert rule.holds(USAGE) is True
    assert rule.holds({**USAGE, "data_used_gb": "3.2"}) is False


async def test_a_model_answer_that_does_not_fit_the_result_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = FakeLLM([json.dumps({"field": "data_usage", "at_least": ["data_limit_gb"]})])
    with caplog.at_level(logging.INFO, logger="livekit.agents"):
        assert await bind_with_model("x", "get_data_usage", types(USAGE), model) is None
    assert any(
        "does not fit the result" in r.getMessage() and "data_usage" in r.getMessage()
        for r in caplog.records
    )
