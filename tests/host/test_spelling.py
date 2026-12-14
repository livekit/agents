"""Spelled-out identifiers in a transcript are joined into values; ordinary speech is left alone."""

from __future__ import annotations

import pytest

from livekit.agents.beta.workflows import join_spelled_identifiers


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
        "my order is K123456",
        "",
    ],
)
def test_ordinary_speech_is_left_as_it_was(said: str) -> None:
    assert join_spelled_identifiers(said) == said


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        (
            "my username is Alpha Bravo Charlie underscore one two three",
            "my username is abc_123",
        ),
        ("Alpha Bravo Charlie 4 b", "abc4b"),
    ],
)
def test_spelling_alphabet_words_join_with_letters_digits_and_joiners(
    heard: str, expected: str
) -> None:
    assert join_spelled_identifiers(heard) == expected


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("My code is A B C. I need help.", "My code is abc. I need help."),
        ("Alpha Bravo Charlie. One more thing.", "abc. One more thing."),
        ("J. O. S. E. Rivera", "jose. Rivera"),
    ],
)
def test_a_sentence_end_ends_the_spelling(heard: str, expected: str) -> None:
    assert join_spelled_identifiers(heard) == expected


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("Please check A dash 123", "Please check a-123"),
        ("Please check A dash 1 2 3", "Please check a-123"),
        ("Please check 12 A B C", "Please check 12abc"),
    ],
)
def test_grouped_digits_join_like_single_digits(heard: str, expected: str) -> None:
    assert join_spelled_identifiers(heard) == expected


@pytest.mark.parametrize(
    "said",
    ["my zip is 98187", "call 555 1234", "I have 2 orders", "the 3 of us"],
)
def test_numbers_alone_are_not_spellings(said: str) -> None:
    assert join_spelled_identifiers(said) == said
