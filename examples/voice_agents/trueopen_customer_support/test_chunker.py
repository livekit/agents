from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trueopen_tts import (
    MAX_TTS_BYTES,
    MAX_TTS_CHARS,
    BoundedSentenceTokenizer,
    chunk_tts_text,
    utf8_byte_len,
)


def _assert_all_within_limits(
    chunks: list[str],
    *,
    max_chars: int = MAX_TTS_CHARS,
    max_bytes: int = MAX_TTS_BYTES,
) -> None:
    assert chunks, "expected at least one chunk"
    for chunk in chunks:
        assert chunk == chunk.strip()
        assert len(chunk) > 0
        assert len(chunk) <= max_chars, f"chunk exceeded {max_chars} chars: {len(chunk)}"
        assert utf8_byte_len(chunk) <= max_bytes, (
            f"chunk exceeded {max_bytes} bytes: {utf8_byte_len(chunk)}"
        )


def _non_ws(text: str) -> str:
    return "".join(text.split())


def test_empty_and_whitespace_return_empty() -> None:
    assert chunk_tts_text("") == []
    assert chunk_tts_text("   \n\t  ") == []


def test_invalid_limits_raise_value_error() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_tts_text("hello", max_chars=0)
    with pytest.raises(ValueError, match="max_bytes"):
        chunk_tts_text("hello", max_bytes=3)


def test_sentence_splitting_preserves_decimals_and_titles() -> None:
    text = (
        "Dr. Patel checked your invoice for $29.00. "
        "Your duplicate charge has been refunded! "
        "Is there anything else I can help with?"
    )
    chunks = chunk_tts_text(text)
    assert chunks == [
        "Dr. Patel checked your invoice for $29.00.",
        "Your duplicate charge has been refunded!",
        "Is there anything else I can help with?",
    ]
    _assert_all_within_limits(chunks)


def test_exact_200_ascii_char_boundary() -> None:
    exact = "a" * 200
    assert chunk_tts_text(exact) == [exact]

    over = "a" * 201
    chunks = chunk_tts_text(over)
    assert len(chunks) == 2
    assert chunks[0] == "a" * 200
    assert chunks[1] == "a"
    _assert_all_within_limits(chunks)


def test_multibyte_utf8_boundaries() -> None:
    # 2-byte UTF-8 character (Latin small letter e with acute): 200 chars = 400 bytes
    two_byte_ok = "\u00e9" * 200
    assert chunk_tts_text(two_byte_ok) == [two_byte_ok]

    # 3-byte UTF-8 character (Euro sign): 200 chars = 600 bytes (exact both limits)
    three_byte_ok = "\u20ac" * 200
    assert utf8_byte_len(three_byte_ok) == 600
    assert chunk_tts_text(three_byte_ok) == [three_byte_ok]

    three_byte_over = "\u20ac" * 201
    chunks_3 = chunk_tts_text(three_byte_over)
    assert [len(c) for c in chunks_3] == [200, 1]
    _assert_all_within_limits(chunks_3)
    assert "".join(chunks_3) == three_byte_over

    # 4-byte UTF-8 character (grinning face emoji): 150 chars = 600 bytes
    four_byte_ok = "\U0001f600" * 150
    assert utf8_byte_len(four_byte_ok) == 600
    assert chunk_tts_text(four_byte_ok) == [four_byte_ok]

    four_byte_over = "\U0001f600" * 151
    chunks_4 = chunk_tts_text(four_byte_over)
    assert [len(c) for c in chunks_4] == [150, 1]
    _assert_all_within_limits(chunks_4)
    assert "".join(chunks_4) == four_byte_over


def test_oversized_sentence_splits_at_clauses_then_words() -> None:
    long_sentence = (
        "Thank you for calling Northstar Cloud Support today, "
        "I reviewed your monthly Pro subscription and confirmed two identical charges on December 28, "
        "so I have already submitted a full refund for the duplicate invoice, "
        "and you should see the credit back on your card within three to five business days."
    )
    assert len(long_sentence) > MAX_TTS_CHARS
    chunks = chunk_tts_text(long_sentence)
    assert len(chunks) >= 2
    _assert_all_within_limits(chunks)
    assert _non_ws(" ".join(chunks)) == _non_ws(long_sentence)


def test_long_unpunctuated_span_hard_splits_without_dropping_text() -> None:
    unspaced = "ORDERREF-" + ("XYZ1234567" * 55) + "\U0001f600" * 40
    chunks = chunk_tts_text(unspaced)
    assert len(chunks) >= 3
    _assert_all_within_limits(chunks)
    assert "".join(chunks) == unspaced


@pytest.mark.asyncio
async def test_bounded_sentence_tokenizer_streams_early_and_respects_limits() -> None:
    tokenizer = BoundedSentenceTokenizer(max_chars=MAX_TTS_CHARS, max_bytes=MAX_TTS_BYTES)
    stream = tokenizer.stream()

    # Push first complete sentence plus start of a long unpunctuated second span.
    stream.push_text("Hello there! ")
    first_event = await stream.__anext__()
    assert first_event.token == "Hello there!"

    # Stream a 420-character unpunctuated sentence token-by-token without closing input.
    unpunctuated_words = [f"word{i:03d}" for i in range(60)]
    full_tail = " ".join(unpunctuated_words)
    for word in unpunctuated_words:
        stream.push_text(f"{word} ")

    stream.end_input()

    remaining: list[str] = []
    async for ev in stream:
        remaining.append(ev.token)

    _assert_all_within_limits(remaining)
    assert len(remaining) >= 3
    assert _non_ws(" ".join(remaining)) == _non_ws(full_tail)
    await stream.aclose()
