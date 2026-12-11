from __future__ import annotations

import json
from typing import Any

import pytest

from livekit.agents.beta.workflows import choose_from_records
from livekit.agents.beta.workflows.lookups import records_from_history
from livekit.agents.llm import ChatContext, FunctionCall, FunctionCallOutput

pytestmark = pytest.mark.unit

SHOES = json.dumps(
    {
        "name": "Running Shoes",
        "product_id": "P1",
        "variants": {
            "V1": {
                "item_id": "V1",
                "options": {"size": "8", "color": "red"},
                "available": True,
                "price": 158.67,
            },
            "V2": {
                "item_id": "V2",
                "options": {"size": "9", "color": "black"},
                "available": True,
                "price": 155.33,
            },
            "V3": {
                "item_id": "V3",
                "options": {"size": "9", "color": "white"},
                "available": True,
                "price": 148.95,
            },
            "V4": {
                "item_id": "V4",
                "options": {"size": "9", "color": "gold"},
                "available": False,
                "price": 199.00,
            },
            "V5": {
                "item_id": "V5",
                "options": {"size": "9", "color": "yellow"},
                "available": True,
                "price": 147.05,
            },
        },
    }
)
FLIGHTS = json.dumps(
    [
        {
            "flight_number": "HAT1",
            "status": "available",
            "prices": {"economy": 120, "business": 410},
            "available_seats": {"economy": 3, "business": 900},
        },
        {
            "flight_number": "HAT2",
            "status": "available",
            "prices": {"economy": 95, "business": 455},
            "available_seats": {"economy": 7, "business": 2},
        },
    ]
)
ONESTOP = json.dumps(
    [
        [
            {
                "flight_number": "HAT1",
                "status": "available",
                "scheduled_departure_time_est": "04:00:00",
                "scheduled_arrival_time_est": "06:00:00",
                "prices": {"economy": 100},
            },
            {
                "flight_number": "HAT2",
                "status": "available",
                "scheduled_departure_time_est": "07:00:00",
                "scheduled_arrival_time_est": "09:30:00",
                "prices": {"economy": 80},
            },
        ],
        [
            {
                "flight_number": "HAT3",
                "status": "available",
                "scheduled_departure_time_est": "22:00:00",
                "scheduled_arrival_time_est": "23:00:00",
                "prices": {"economy": 60},
            },
            {
                "flight_number": "HAT4",
                "status": "available",
                "scheduled_departure_time_est": "23:30:00",
                "scheduled_arrival_time_est": "01:00:00+1",
                "prices": {"economy": 70},
            },
        ],
    ]
)
MIDNIGHT = json.dumps(
    [
        [
            {
                "flight_number": "HAT5",
                "status": "available",
                "scheduled_departure_time_est": "23:00:00",
                "scheduled_arrival_time_est": "01:00:00",
                "date": "2024-05-27",
                "prices": {"economy": 50},
            },
            {
                "flight_number": "HAT6",
                "status": "available",
                "scheduled_departure_time_est": "02:00:00",
                "scheduled_arrival_time_est": "04:30:00",
                "date": "2024-05-28",
                "prices": {"economy": 50},
            },
        ],
        [
            {
                "flight_number": "HAT7",
                "status": "available",
                "scheduled_departure_time_est": "08:00:00",
                "scheduled_arrival_time_est": "10:00:00",
                "date": "2024-05-27",
                "prices": {"economy": 50},
            },
            {
                "flight_number": "HAT8",
                "status": "available",
                "scheduled_departure_time_est": "11:00:00",
                "scheduled_arrival_time_est": "15:00:00",
                "date": "2024-05-27",
                "prices": {"economy": 50},
            },
        ],
    ]
)
PUZZLE = json.dumps(
    {
        "variants": {
            "A": {
                "item_id": "A",
                "options": {"pieces": "500", "theme": "art"},
                "available": True,
                "price": 10,
            },
            "B": {
                "item_id": "B",
                "options": {"pieces": "2000", "theme": "art"},
                "available": True,
                "price": 20,
            },
        }
    }
)

USER = ("find_user_id_by_email", {"email": "jo@example.com"}, "jo_lee_1234")
SHOES_LOOKUP = ("get_product_details", {"product_id": "P1"}, SHOES)
PUZZLE_LOOKUP = ("get_product_details", {"product_id": "P2"}, PUZZLE)
FLIGHT_ARGS = {"origin": "JFK", "destination": "SFO", "date": "2024-05-26"}


def choose(records: list[tuple[str, dict[str, Any], str]], **arguments: Any) -> str:
    arguments.setdefault("keep_same", {})
    arguments.setdefault("pick", "highest")
    arguments.setdefault("by", "")
    return choose_from_records(records, arguments)


def test_the_highest_price_among_the_options_that_keep_the_size_is_chosen() -> None:
    out = choose(
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert out.startswith("Chosen: V2")
    assert "155.33" in out


def test_an_option_that_is_not_available_is_left_out() -> None:
    out = choose(
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert "V4" not in out.split("\n")[0]


def test_the_lowest_value_can_be_chosen() -> None:
    out = choose(
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
        lookup_value="P1",
        keep_same={"size": "9"},
        pick="lowest",
        by="price",
    )
    assert out.startswith("Chosen: V5")


def test_a_dotted_path_picks_a_nested_value_in_a_list_of_options() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, FLIGHTS)]
    out = choose(
        records,
        lookup="search_direct_flight",
        lookup_value="JFK",
        pick="lowest",
        by="prices.business",
    )
    assert out.startswith("Chosen: HAT1")


def test_a_name_found_in_two_places_asks_for_the_full_path() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, FLIGHTS)]
    out = choose(
        records, lookup="search_direct_flight", lookup_value="JFK", pick="lowest", by="business"
    )
    assert "prices.business" in out and "available_seats.business" in out
    assert not out.startswith("Chosen")


def test_a_lookup_that_did_not_run_is_named_with_the_lookups_that_did() -> None:
    out = choose(
        [USER], lookup="get_product_details", lookup_value="P9", pick="highest", by="price"
    )
    assert not out.startswith("Chosen")
    assert "find_user_id_by_email" in out


def test_the_lookup_value_is_matched_without_regard_to_case_and_the_latest_call_wins() -> None:
    older = ("get_product_details", {"product_id": "P1"}, PUZZLE)
    out = choose(
        [USER, older, SHOES_LOOKUP],
        lookup="Get_Product_Details",
        lookup_value="p1",
        keep_same={"size": "9"},
        pick="highest",
        by="price",
    )
    assert out.startswith("Chosen: V2")


def test_when_nothing_keeps_the_attributes_the_values_that_exist_are_listed() -> None:
    out = choose(
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
        lookup_value="P1",
        keep_same={"size": "11"},
        pick="highest",
        by="price",
    )
    assert not out.startswith("Chosen")
    assert "8" in out and "9" in out


def test_a_number_written_as_text_is_compared_as_a_number() -> None:
    out = choose(
        [USER, PUZZLE_LOOKUP],
        lookup="get_product_details",
        lookup_value="P2",
        pick="highest",
        by="pieces",
    )
    assert out.startswith("Chosen: B")


def test_a_connection_is_one_option_and_its_duration_runs_from_first_departure_to_last_arrival() -> (
    None
):
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, ONESTOP)]
    out = choose(
        records,
        lookup="search_direct_flight",
        lookup_value="JFK",
        pick="lowest",
        by="scheduled_arrival_time_est - scheduled_departure_time_est",
    )
    assert out.startswith("Chosen: HAT3+HAT4")
    assert "180" in out.split("\n")[0]


def test_a_price_of_a_connection_is_the_sum_of_its_flights() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, ONESTOP)]
    out = choose(
        records,
        lookup="search_direct_flight",
        lookup_value="JFK",
        pick="lowest",
        by="prices.economy",
    )
    assert out.startswith("Chosen: HAT3+HAT4")
    assert "130" in out.split("\n")[0]


def test_a_field_with_no_number_lists_the_fields_that_have_one_and_how_to_subtract_times() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, ONESTOP)]
    out = choose(
        records, lookup="search_direct_flight", lookup_value="JFK", pick="lowest", by="duration"
    )
    assert not out.startswith("Chosen")
    assert "scheduled_arrival_time_est" in out and "prices.economy" in out and " - " in out


def test_a_trip_past_midnight_without_a_day_mark_still_has_a_positive_length() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, MIDNIGHT)]
    out = choose(
        records,
        lookup="search_direct_flight",
        lookup_value="JFK",
        pick="lowest",
        by="scheduled_arrival_time_est - scheduled_departure_time_est",
    )
    assert out.startswith(
        "Chosen: HAT5+HAT6, scheduled_arrival_time_est - scheduled_departure_time_est 330 minutes"
    )


def test_a_date_is_not_taken_for_a_number() -> None:
    records = [USER, ("search_direct_flight", FLIGHT_ARGS, MIDNIGHT)]
    out = choose(
        records, lookup="search_direct_flight", lookup_value="JFK", pick="lowest", by="date"
    )
    assert not out.startswith("Chosen")


def test_a_result_that_is_not_json_cannot_be_chosen_from() -> None:
    out = choose([USER], lookup="find_user_id_by_email", lookup_value="jo@example.com", by="price")
    assert not out.startswith("Chosen")
    assert "not a list of options" in out


def test_pick_all_lists_every_option_that_keeps_the_attributes_best_first() -> None:
    out = choose(
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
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
    out = choose([USER, SHOES_LOOKUP], lookup="get_product_details", lookup_value="P1", pick="all")
    lines = out.split("\n")
    assert [line.split(":")[0] for line in lines[1:]] == ["V1", "V2", "V3", "V5"]


def test_pick_all_stops_at_twenty_options_and_says_so() -> None:
    many = json.dumps(
        [
            {"item_id": f"I{i}", "options": {"size": "9"}, "available": True, "price": i}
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
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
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
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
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
    first = ("get_product_details", {"product_id": "P2"}, PUZZLE)
    out = choose(
        [USER, first, SHOES_LOOKUP],
        lookup="get_product_details",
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
        [USER, SHOES_LOOKUP],
        lookup="get_product_details",
        lookup_value="P1",
        same_as="V9",
        by="price",
    )
    assert not out.startswith("Chosen")
    assert "V9" in out and "Look it up first" in out


def test_records_come_from_the_tool_calls_in_the_history_without_errors() -> None:
    chat_ctx = ChatContext.empty()
    chat_ctx.items.extend(
        [
            FunctionCall(
                call_id="c1", name="find_user_id_by_email", arguments='{"email": "jo@example.com"}'
            ),
            FunctionCallOutput(call_id="c1", output="jo_lee_1234", is_error=False),
            FunctionCall(
                call_id="c2", name="get_product_details", arguments='{"product_id": "P0"}'
            ),
            FunctionCallOutput(call_id="c2", output="Error: no such product", is_error=True),
            FunctionCall(
                call_id="c3", name="get_product_details", arguments='{"product_id": "P1"}'
            ),
            FunctionCallOutput(call_id="c3", output=SHOES, is_error=False),
            FunctionCall(call_id="c4", name="choose_from_lookup", arguments='{"lookup": "x"}'),
            FunctionCallOutput(call_id="c4", output="Chosen: V2", is_error=False),
        ]
    )
    records = records_from_history(chat_ctx)
    assert [(name, args) for name, args, _ in records] == [
        ("find_user_id_by_email", {"email": "jo@example.com"}),
        ("get_product_details", {"product_id": "P1"}),
    ]
    assert records[1][2] == SHOES
