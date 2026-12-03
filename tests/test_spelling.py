from __future__ import annotations

import pytest

from livekit.agents.beta.workflows import join_spelled_identifiers

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("my username is j a n e underscore 1 2 3 4", "my username is jane_1234"),
        ("J, O, S, E.", "jose."),
        ("it's a as in alpha, a, r, a, v, underscore, one one seven seven", "it's aarav_1177"),
        ("Zulu Foxtrot Alpha 0 4 Yankee", "zfa04y"),
        ("c as in charlie s as in sierra", "cs"),
        ("b as in bravo, o, b, dash, 7", "bob-7"),
        ("m i double s", "miss"),
        ("j o s e dot rivera at example dot com", "jose dot rivera at example dot com"),
    ],
)
def test_spelled_runs_are_joined(heard: str, expected: str) -> None:
    assert join_spelled_identifiers(heard) == expected


def test_uppercase_ids_can_be_kept_uppercase() -> None:
    assert join_spelled_identifiers("the code is q r t 7 2 k", case="upper") == (
        "the code is QRT72K"
    )


@pytest.mark.parametrize(
    "said",
    [
        "am I a premium member",
        "I'd like seats 1 2 and 3",
        "I as in myself want to cancel",
        "I need one or two bags",
        "my order is W123456",
        "",
    ],
)
def test_ordinary_speech_is_left_as_it_was(said: str) -> None:
    assert join_spelled_identifiers(said) == said
