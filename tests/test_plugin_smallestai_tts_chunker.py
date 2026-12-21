"""Unit tests for the Smallest AI TTS auto_mode chunker (no network)."""

from __future__ import annotations

import re

import pytest

from livekit.plugins.smallestai.tts import _EagerChunker

pytestmark = pytest.mark.plugin("smallestai")


def _chunks(text: str, **kw: int) -> list[str]:
    chunker = _EagerChunker(first_chunk_min_chars=kw.pop("first_chunk_min_chars", 25), **kw)
    out: list[str] = []
    for token in re.findall(r"\S+\s*", text):  # word-sized deltas, like an LLM stream
        out += chunker.push(token)
    tail = chunker.flush()
    return out + ([tail] if tail else [])


def test_first_sentence_released_then_whole_sentences() -> None:
    assert _chunks(
        "Sure, I can help you with that. Could you please confirm your account number?"
    ) == [
        "Sure, I can help you with that.",
        "Could you please confirm your account number?",
    ]


def test_short_first_sentence_goes_out_alone() -> None:
    assert _chunks("Hello! Thanks for calling. How can I help you today?") == [
        "Hello!",
        "Thanks for calling.",
        "How can I help you today?",
    ]


def test_first_chunk_cut_at_clause_once_long_enough() -> None:
    chunks = _chunks(
        "I have gone ahead and checked the details on your account, and it looks like "
        "your last payment was received. Thanks!"
    )
    assert chunks[0] == "I have gone ahead and checked the details on your account,"
    assert chunks[1] == "and it looks like your last payment was received."


def test_numbers_are_not_split() -> None:
    chunks = _chunks("Your balance is $1,250.50 today. The rate is 3.5 percent.")
    assert "".join(chunks).replace(" ", "") == "Yourbalanceis$1,250.50today.Therateis3.5percent."
    assert all(not c.endswith(("1,", "3.")) for c in chunks)


def test_unpunctuated_first_sentence_is_capped() -> None:
    chunks = _chunks(
        "Just to make sure I have everything right you would like to move your delivery "
        "from Tuesday to Friday afternoon and keep the same address on file."
    )
    assert len(chunks[0]) <= 60
    assert " ".join(chunks) == (
        "Just to make sure I have everything right you would like to move your delivery "
        "from Tuesday to Friday afternoon and keep the same address on file."
    )


def test_no_text_is_lost() -> None:
    text = "One. Two three, four five six seven eight nine ten. Eleven? Twelve!"
    assert " ".join(_chunks(text)) == text
