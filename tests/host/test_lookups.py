"""choose_from_lookup picks an option from an earlier tool result by a test done in code."""

from __future__ import annotations

import json
from typing import Any

from livekit.agents import Agent, RunContext, VoiceSession, llm
from livekit.agents.beta.workflows import (
    choose_from_lookup,
    choose_from_records,
    records_from_history,
)
from livekit.agents.llm import ChatContext, FunctionCall, FunctionCallOutput, ToolContext
from tests.fakes import FakeLLM, tool_call

SHOES = json.dumps(
    {
        "name": "Trail Shoes",
        "product_id": "P1",
        "variants": {
            "V1": {
                "variant_id": "V1",
                "options": {"size": "8", "color": "red"},
                "available": True,
                "price": 158.67,
            },
            "V2": {
                "variant_id": "V2",
                "options": {"size": "9", "color": "black"},
                "available": True,
                "price": 155.33,
            },
            "V3": {
                "variant_id": "V3",
                "options": {"size": "9", "color": "white"},
                "available": True,
                "price": 148.95,
            },
            "V4": {
                "variant_id": "V4",
                "options": {"size": "9", "color": "gold"},
                "available": False,
                "price": 199.00,
            },
            "V5": {
                "variant_id": "V5",
                "options": {"size": "9", "color": "yellow"},
                "available": True,
                "price": 147.05,
            },
        },
    }
)
ROOMS = json.dumps(
    [
        {
            "id": "R1",
            "status": "available",
            "rates": {"standard": 120, "flexible": 410},
            "rooms_left": {"standard": 3, "flexible": 900},
        },
        {
            "id": "R2",
            "status": "available",
            "rates": {"standard": 95, "flexible": 455},
            "rooms_left": {"standard": 7, "flexible": 2},
        },
    ]
)
CONNECTIONS = json.dumps(
    [
        [
            {
                "train_id": "T1",
                "status": "available",
                "departs_at": "04:00:00",
                "arrives_at": "06:00:00",
                "fares": {"standard": 100},
            },
            {
                "train_id": "T2",
                "status": "available",
                "departs_at": "07:00:00",
                "arrives_at": "09:30:00",
                "fares": {"standard": 80},
            },
        ],
        [
            {
                "train_id": "T3",
                "status": "available",
                "departs_at": "22:00:00",
                "arrives_at": "23:00:00",
                "fares": {"standard": 60},
            },
            {
                "train_id": "T4",
                "status": "available",
                "departs_at": "23:30:00",
                "arrives_at": "01:00:00+1",
                "fares": {"standard": 70},
            },
        ],
    ]
)
MIDNIGHT = json.dumps(
    [
        [
            {
                "train_id": "T5",
                "status": "available",
                "departs_at": "23:00:00",
                "arrives_at": "01:00:00",
                "date": "2025-03-02",
                "fares": {"standard": 50},
            },
            {
                "train_id": "T6",
                "status": "available",
                "departs_at": "02:00:00",
                "arrives_at": "04:30:00",
                "date": "2025-03-03",
                "fares": {"standard": 50},
            },
        ],
        [
            {
                "train_id": "T7",
                "status": "available",
                "departs_at": "08:00:00",
                "arrives_at": "10:00:00",
                "date": "2025-03-02",
                "fares": {"standard": 50},
            },
            {
                "train_id": "T8",
                "status": "available",
                "departs_at": "11:00:00",
                "arrives_at": "15:00:00",
                "date": "2025-03-02",
                "fares": {"standard": 50},
            },
        ],
    ]
)
PUZZLE = json.dumps(
    {
        "variants": {
            "A": {
                "variant_id": "A",
                "options": {"pieces": "500", "theme": "art"},
                "available": True,
                "price": 10,
            },
            "B": {
                "variant_id": "B",
                "options": {"pieces": "2000", "theme": "art"},
                "available": True,
                "price": 20,
            },
        }
    }
)
PLANS = json.dumps(
    [
        {"code": "BASIC", "tier": "home", "monthly_fee": 20},
        {"code": "PLUS", "tier": "home", "monthly_fee": 35},
        {"code": "TEAM", "tier": "office", "monthly_fee": 60},
    ]
)

ACCOUNT = ("find_account", {"email": "sam@example.com"}, "acct_5521")
SHOES_LOOKUP = ("get_product", {"product_id": "P1"}, SHOES)
PUZZLE_LOOKUP = ("get_product", {"product_id": "P2"}, PUZZLE)
ROOM_ARGS = {"city": "Lisbon", "check_in": "2025-03-02"}
TRAIN_ARGS = {"origin": "Lyon", "destination": "Milan", "date": "2025-03-02"}
DURATION = "arrives_at - departs_at"


def choose(records: list[tuple[str, dict[str, Any], str]], **arguments: Any) -> str:
    arguments.setdefault("keep_same", {})
    arguments.setdefault("pick", "highest")
    arguments.setdefault("by", "")
    return choose_from_records(records, arguments)


def test_the_highest_price_among_the_options_that_keep_the_size_is_chosen() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert out.startswith("Chosen: V2")
    assert "155.33" in out


def test_an_option_that_is_not_available_is_left_out() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert "V4" not in out.split("\n")[0]


def test_the_lowest_value_can_be_chosen() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="lowest",
        by="price",
    )
    assert out.startswith("Chosen: V5")


def test_a_dotted_path_picks_a_nested_value_in_a_list_of_options() -> None:
    records = [ACCOUNT, ("search_rooms", ROOM_ARGS, ROOMS)]
    out = choose(
        records, lookup="search_rooms", lookup_value="Lisbon", pick="lowest", by="rates.flexible"
    )
    assert out.startswith("Chosen: R1")


def test_a_name_found_in_two_places_asks_for_the_full_path() -> None:
    records = [ACCOUNT, ("search_rooms", ROOM_ARGS, ROOMS)]
    out = choose(
        records, lookup="search_rooms", lookup_value="Lisbon", pick="lowest", by="flexible"
    )
    assert "rates.flexible" in out and "rooms_left.flexible" in out
    assert not out.startswith("Chosen")


def test_a_lookup_that_did_not_run_is_named_with_the_lookups_that_did() -> None:
    out = choose([ACCOUNT], lookup="get_product", lookup_value="P9", pick="highest", by="price")
    assert not out.startswith("Chosen")
    assert "find_account" in out


def test_the_lookup_value_is_matched_without_regard_to_case_and_the_latest_call_wins() -> None:
    older = ("get_product", {"product_id": "P1"}, PUZZLE)
    out = choose(
        [ACCOUNT, older, SHOES_LOOKUP],
        lookup="Get_Product",
        lookup_value="p1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert out.startswith("Chosen: V2")


def test_when_nothing_keeps_the_attributes_the_values_that_exist_are_listed() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        keep_same={"size": "11"},
        pick="highest",
        by="price",
    )
    assert not out.startswith("Chosen")
    assert "8" in out and "9" in out


def test_a_number_written_as_text_is_compared_as_a_number() -> None:
    out = choose(
        [ACCOUNT, PUZZLE_LOOKUP],
        lookup="get_product",
        lookup_value="P2",
        pick="highest",
        by="pieces",
    )
    assert out.startswith("Chosen: B")


def test_a_connection_is_one_option_and_its_duration_runs_from_first_departure_to_last_arrival() -> (
    None
):
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, CONNECTIONS)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by=DURATION)
    assert out.startswith("Chosen: T3+T4")
    assert "180" in out.split("\n")[0]


def test_a_price_of_a_connection_is_the_sum_of_its_parts() -> None:
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, CONNECTIONS)]
    out = choose(
        records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by="fares.standard"
    )
    assert out.startswith("Chosen: T3+T4")
    assert "130" in out.split("\n")[0]


def test_a_field_with_no_number_lists_the_fields_that_have_one_and_how_to_subtract_times() -> None:
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, CONNECTIONS)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by="duration")
    assert not out.startswith("Chosen")
    assert "arrives_at" in out and "fares.standard" in out and " - " in out


def test_a_trip_past_midnight_without_a_day_mark_still_has_a_positive_length() -> None:
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, MIDNIGHT)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by=DURATION)
    assert out.startswith(f"Chosen: T5+T6, {DURATION} 330 minutes")


def test_a_date_is_not_taken_for_a_number() -> None:
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, MIDNIGHT)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by="date")
    assert not out.startswith("Chosen")


def test_a_result_that_is_not_json_cannot_be_chosen_from() -> None:
    out = choose([ACCOUNT], lookup="find_account", lookup_value="sam@example.com", by="price")
    assert not out.startswith("Chosen")
    assert "not a list of options" in out


def test_pick_all_lists_every_option_that_keeps_the_attributes_best_first() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="all",
        by="price",
    )
    lines = out.split("\n")
    assert lines[0].startswith("3 available option(s) keep size 9")
    assert [line.split(",")[0] for line in lines[1:4]] == ["V2", "V3", "V5"]
    assert "V4" not in out
    assert "V1" not in out


def test_pick_all_without_a_field_keeps_the_order_of_the_record() -> None:
    out = choose([ACCOUNT, SHOES_LOOKUP], lookup="get_product", lookup_value="P1", pick="all")
    lines = out.split("\n")
    assert [line.split(":")[0] for line in lines[1:]] == ["V1", "V2", "V3", "V5"]


def test_pick_all_stops_at_twenty_options_and_says_so() -> None:
    many = json.dumps(
        [
            {"id": f"I{i}", "options": {"size": "9"}, "available": True, "price": i}
            for i in range(25)
        ]
    )
    out = choose(
        [("list_items", {"category": "all"}, many)],
        lookup="list_items",
        lookup_value="all",
        pick="all",
    )
    assert out.count("\n") == 21
    assert "Showing 20 of 25" in out


def test_same_as_keeps_the_attributes_of_the_original_option() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        same_as="V3",
        pick="lowest",
        by="price",
    )
    assert out.startswith("Chosen: V3")
    assert "size 9, color white" in out
    assert "Kept from V3: size 9, color white." in out


def test_same_as_lets_one_attribute_be_changed() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        same_as="V1",
        keep_same={"size": "9"},
        pick="lowest",
        by="price",
    )
    assert not out.startswith("Chosen")
    assert "No available option keeps size 9, color red" in out
    assert "Kept from V1: color red." in out


def test_same_as_finds_the_original_in_any_earlier_lookup() -> None:
    first = ("get_product", {"product_id": "P2"}, PUZZLE)
    out = choose(
        [ACCOUNT, first, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        same_as="A",
        keep_same={"theme": "art"},
        pick="lowest",
        by="price",
    )
    assert "pieces 500, theme art" in out
    assert "Kept from A: pieces 500." in out


def test_same_as_with_an_unknown_id_says_so() -> None:
    out = choose(
        [ACCOUNT, SHOES_LOOKUP],
        lookup="get_product",
        lookup_value="P1",
        same_as="V9",
        by="price",
    )
    assert not out.startswith("Chosen")
    assert "V9" in out and "Look it up first" in out


# -- id fields


def test_an_option_is_named_by_its_id_or_any_field_ending_in_id() -> None:
    records = [ACCOUNT, ("search_trains", TRAIN_ARGS, CONNECTIONS)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="highest", by=DURATION)
    assert out.startswith("Chosen: T1+T2")


def test_an_option_without_an_id_field_is_named_by_its_position() -> None:
    out = choose(
        [("list_plans", {"region": "north"}, PLANS)],
        lookup="list_plans",
        lookup_value="north",
        pick="lowest",
        by="monthly_fee",
    )
    assert out.startswith("Chosen: 0, monthly_fee 20")


def test_id_fields_name_the_options_by_another_field() -> None:
    out = choose_from_records(
        [("list_plans", {"region": "north"}, PLANS)],
        {"lookup": "list_plans", "lookup_value": "north", "pick": "lowest", "by": "monthly_fee"},
        id_fields=("code",),
    )
    assert out.startswith("Chosen: BASIC, monthly_fee 20")


def test_same_as_finds_the_original_by_an_id_field_and_does_not_keep_the_id() -> None:
    out = choose_from_records(
        [("list_plans", {"region": "north"}, PLANS)],
        {
            "lookup": "list_plans",
            "lookup_value": "north",
            "same_as": "plus",
            "pick": "all",
            "by": "monthly_fee",
        },
        id_fields=("code",),
    )
    assert out.startswith("1 available option(s) keep tier home, monthly fee 35")
    assert out.split("\n")[1].startswith("PLUS, monthly_fee 35")
    assert out.endswith("Kept from plus: tier home, monthly_fee 35.")


# -- history


def test_records_come_from_the_tool_calls_in_the_history_without_errors() -> None:
    chat_ctx = ChatContext.empty()
    chat_ctx.items.extend(
        [
            FunctionCall(
                call_id="c1", name="find_account", arguments='{"email": "sam@example.com"}'
            ),
            FunctionCallOutput(call_id="c1", output="acct_5521", is_error=False),
            FunctionCall(call_id="c2", name="get_product", arguments='{"product_id": "P0"}'),
            FunctionCallOutput(call_id="c2", output="Error: no such product", is_error=True),
            FunctionCall(call_id="c3", name="get_product", arguments='{"product_id": "P1"}'),
            FunctionCallOutput(call_id="c3", output=SHOES, is_error=False),
            FunctionCall(call_id="c4", name="choose_from_lookup", arguments='{"lookup": "x"}'),
            FunctionCallOutput(call_id="c4", output="Chosen: V2", is_error=False),
        ]
    )
    records = records_from_history(chat_ctx)
    assert [(name, args) for name, args, _ in records] == [
        ("find_account", {"email": "sam@example.com"}),
        ("get_product", {"product_id": "P1"}),
    ]
    assert records[1][2] == SHOES


def test_the_tool_schema_closes_every_object_so_strict_providers_accept_it() -> None:
    schema = ToolContext([choose_from_lookup]).parse_function_tools("openai", strict=True)[0]
    objects: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                objects.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    assert len(objects) >= 2
    assert all(o.get("additionalProperties") is False for o in objects)


def _choose_v5_in_size_9() -> list[llm.FunctionToolCall]:
    return [
        tool_call("get_product", product_id="P1"),
        tool_call(
            "choose_from_lookup",
            lookup="get_product",
            lookup_value="P1",
            keep_same=[{"name": "size", "value": "9"}],
            pick="lowest",
            by="price",
        ),
    ]


def _shop(model: FakeLLM) -> Agent:
    agent = Agent(instructions="Help.", llm=model, tools=[choose_from_lookup])

    @agent.tool
    def get_product(ctx: RunContext, product_id: str) -> str:
        """Look up a product."""
        return SHOES

    return agent


async def test_on_a_call_the_tool_chooses_from_a_lookup_made_earlier_in_the_reply() -> None:
    model = FakeLLM([*_choose_v5_in_size_9(), "V5 is the cheapest in size 9."])
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(_shop(model))
        await session.generate_reply(user_input="the cheapest one in size 9")

        outputs = [i for i in session.history.items if isinstance(i, llm.FunctionCallOutput)]
    assert [o.name for o in outputs] == ["get_product", "choose_from_lookup"]
    assert outputs[1].output.startswith("Chosen: V5, price 147.05, the lowest of 3")


async def test_outside_a_call_the_tool_fails_instead_of_asking_for_the_lookup_again() -> None:
    model = FakeLLM([*_choose_v5_in_size_9(), "Sorry."])

    result = await _shop(model).run("the cheapest one in size 9")

    outputs = [i for i in result.new_messages() if isinstance(i, llm.FunctionCallOutput)]
    assert [(o.name, o.is_error) for o in outputs] == [
        ("get_product", False),
        ("choose_from_lookup", True),
    ]
    assert "Look it up first" not in outputs[1].output


async def test_on_a_call_a_lookup_that_returned_a_python_list_can_be_chosen_from() -> None:
    model = FakeLLM(
        [
            tool_call("list_plans", region="north"),
            tool_call(
                "choose_from_lookup",
                lookup="list_plans",
                lookup_value="north",
                keep_same=[],
                pick="lowest",
                by="monthly_fee",
            ),
            "BASIC is the cheapest.",
        ]
    )
    agent = Agent(instructions="Help.", llm=model, tools=[choose_from_lookup])

    @agent.tool
    def list_plans(ctx: RunContext, region: str) -> list[dict[str, Any]]:
        """List the plans."""
        return [{**plan, "available": True} for plan in json.loads(PLANS)]

    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(agent)
        await session.generate_reply(user_input="the cheapest plan")

        outputs = [i for i in session.history.items if isinstance(i, llm.FunctionCallOutput)]
    assert outputs[1].output.startswith("Chosen: 0, monthly_fee 20")


# -- the shape of a record


def _legs(*fares: tuple[str, int, bool]) -> list[dict[str, Any]]:
    return [{"train_id": t, "fare": f, "available": a} for t, f, a in fares]


def test_one_connection_is_chosen_whole_and_not_by_its_legs() -> None:
    data = json.dumps([_legs(("A", 10, True), ("B", 11, True))])
    out = choose(
        [("search_trains", TRAIN_ARGS, data)],
        lookup="search_trains",
        lookup_value="Lyon",
        pick="lowest",
        by="fare",
    )
    assert out.startswith("Chosen: A+B, fare 21, the lowest of 1")


def test_a_closed_leg_leaves_out_its_whole_connection_even_with_more_legs_than_connections() -> (
    None
):
    data = json.dumps(
        [_legs(("A", 1, False), ("B", 2, True), ("C", 3, True)), _legs(("D", 50, True))]
    )
    out = choose(
        [("search_trains", TRAIN_ARGS, data)],
        lookup="search_trains",
        lookup_value="Lyon",
        pick="lowest",
        by="fare",
    )
    assert out.startswith("Chosen: D, fare 50, the lowest of 1")


def test_a_list_inside_each_option_is_not_taken_for_the_options() -> None:
    reviews = [{"stars": 5}, {"stars": 1}, {"stars": 3}]
    data = json.dumps(
        [{"id": "X", "stars": 4, "reviews": reviews}, {"id": "Y", "stars": 2, "reviews": reviews}]
    )
    out = choose([("list_hotels", {"city": "Lisbon"}, data)], lookup="list_hotels", by="stars")
    assert out.startswith("Chosen: X, stars 4, the highest of 2")


def test_a_keyed_collection_with_one_option_is_chosen_from() -> None:
    variant = {"V1": {"price": 99, "available": True}}
    for data in (variant, {"variants": variant}):
        out = choose(
            [("get_product", {"product_id": "P3"}, json.dumps(data))],
            lookup="get_product",
            pick="lowest",
            by="price",
        )
        assert out.startswith("Chosen: V1, price 99, the lowest of 1"), data


def test_a_wrapper_around_a_keyed_collection_is_not_taken_for_an_option() -> None:
    data = {"meta": {"count": 2}, "variants": json.loads(PUZZLE)["variants"]}
    out = choose(
        [("get_product", {"product_id": "P2"}, json.dumps(data))],
        lookup="get_product",
        pick="lowest",
        by="price",
    )
    assert out.startswith("Chosen: A, price 10, the lowest of 2")


# -- which call


OUTBOUND = json.dumps([{"train_id": "OUT", "fare": 40}])
RETURN = json.dumps([{"train_id": "RET", "fare": 30}])
RETURN_ARGS = {"origin": "Milan", "destination": "Lyon", "date": "2025-03-02"}


def test_when_calls_with_different_arguments_match_the_value_the_tool_asks_which() -> None:
    records = [("search_trains", TRAIN_ARGS, OUTBOUND), ("search_trains", RETURN_ARGS, RETURN)]
    out = choose(records, lookup="search_trains", lookup_value="Lyon", pick="lowest", by="fare")
    assert not out.startswith("Chosen")
    assert "origin Lyon" in out and "origin Milan" in out and "=" in out


def test_a_named_lookup_value_picks_one_of_several_calls() -> None:
    records = [("search_trains", TRAIN_ARGS, OUTBOUND), ("search_trains", RETURN_ARGS, RETURN)]
    out = choose(
        records, lookup="search_trains", lookup_value="origin=Lyon", pick="lowest", by="fare"
    )
    assert out.startswith("Chosen: OUT")


# -- numbers


def test_an_explicit_day_mark_keeps_its_whole_days_in_a_duration() -> None:
    data = json.dumps(
        [
            {"train_id": "LONG", "departs_at": "06:00", "arrives_at": "08:00+1"},
            {"train_id": "SHORT", "departs_at": "06:00", "arrives_at": "09:00"},
        ]
    )
    out = choose(
        [("search_trains", TRAIN_ARGS, data)],
        lookup="search_trains",
        lookup_value="Lyon",
        pick="lowest",
        by=DURATION,
    )
    assert out.startswith(f"Chosen: SHORT, {DURATION} 180 minutes")
    assert "LONG (1560)" in out


def test_a_price_with_thousands_separators_is_read_whole() -> None:
    data = json.dumps(
        [
            {"id": "BIG", "price": "$1,200"},
            {"id": "SMALL", "price": "$900"},
            {"id": "BAD", "price": "1,20"},
        ]
    )
    out = choose(
        [("list_items", {"shop": "north"}, data)], lookup="list_items", pick="lowest", by="price"
    )
    assert out.startswith("Chosen: SMALL, price 900, the lowest of 2")
    assert "BIG (1200)" in out
