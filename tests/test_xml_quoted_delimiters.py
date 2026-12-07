import asyncio
import re

import pytest

from livekit.agents.tokenize.token_stream import (
    _XML_TAG_RE,
    BufferedTokenStream,
    _has_unclosed_xml_tags,
    _xml_wrap_tokenizer,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("quote", ['"', "'"])
def test_xml_tag_with_quoted_greater_than(quote: str) -> None:
    partial = f"<expr label={quote}a>b"
    complete = f"{partial}{quote}/>"
    assert _has_unclosed_xml_tags(partial)
    assert not _has_unclosed_xml_tags(complete)
    assert _XML_TAG_RE.sub("", complete + "Hello") == "Hello"
    match = _XML_TAG_RE.fullmatch(complete)
    assert match is not None and match.group(3) == "/"


@pytest.mark.parametrize("text", ["3 < 5", "<3 wins>", "plain text"])
def test_non_markup_is_not_held_back(text: str) -> None:
    assert not _has_unclosed_xml_tags(text)


@pytest.mark.parametrize("quote", ['"', "'"])
def test_completed_tag_with_quoted_less_than(quote: str) -> None:
    tag = f"<expr label={quote}x<y{quote}/>"
    assert not _has_unclosed_xml_tags(tag + " Sentence.")
    assert _has_unclosed_xml_tags(tag + " Sentence. <expr")


@pytest.mark.parametrize(
    "text",
    [
        "A fragment ends with </>.",
        "The symbol <α> is Greek.",
        "</> then <α> and <3.",
    ],
)
def test_literal_angle_brackets_are_not_held_back(text: str) -> None:
    assert not _has_unclosed_xml_tags(text)


@pytest.mark.parametrize(
    "text",
    [
        '<expr label="First >5, then <3!',
        '<expr label="quoted </b> closer',
        "<expr label='a <b> c",
        "Hello </",
    ],
)
def test_unfinished_tag_with_quoted_delimiters_is_held_back(text: str) -> None:
    assert _has_unclosed_xml_tags(text)


def _split_sentences(text: str) -> list[tuple[str, int, int]]:
    return [(m.group().strip(), m.start(), m.end()) for m in re.finditer(r"[^.!]+[.!]", text)]


@pytest.mark.asyncio
async def test_unfinished_label_with_quoted_less_than_is_not_split() -> None:
    stream = BufferedTokenStream(
        tokenize_fnc=_split_sentences, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    first = '<expr type="expression" label="First >5, then <3! Then soften'
    second = '"/> Hello there.'
    stream.push_text(first)
    stream.push_text(second + " Next sentence.")
    try:
        token = await asyncio.wait_for(anext(stream), timeout=1)
        assert token.token == first + second
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_literal_fragment_closer_emits_before_flush() -> None:
    stream = BufferedTokenStream(
        tokenize_fnc=_split_sentences, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    stream.push_text("A fragment ends with </>. The next element follows it. Another one.")
    try:
        token = await asyncio.wait_for(anext(stream), timeout=1)
        assert token.token == "A fragment ends with </>."
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_completed_delivery_tag_emits_before_flush() -> None:
    def tokenize(text: str):
        return [(m.group().strip(), m.start(), m.end()) for m in re.finditer(r"[^.]+\.", text)]

    stream = BufferedTokenStream(
        tokenize_fnc=tokenize, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    first = '<expr type="expression" label="say x<y softly"/> The first sentence is ready.'
    stream.push_text(first + " The second sentence is also ready.")
    try:
        token = await asyncio.wait_for(anext(stream), timeout=1)
        assert token.token == first
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    "text",
    [
        "If x<y, that's only possible here.",
        "If x<y, that's only possible here when x<3.",
        "If x<y that's possible.",
        'If x<y, "yes" is the answer.',
    ],
)
def test_compact_comparisons_with_prose_quotes_are_not_markup(text: str) -> None:
    assert not _has_unclosed_xml_tags(text)


@pytest.mark.parametrize("quote", ['"', "'"])
def test_whitespace_around_attribute_assignment_preserves_delimiters(quote: str) -> None:
    partial = f"<expr label = {quote}First >5, then <b>"
    complete = f"{partial}{quote}/>"
    assert _has_unclosed_xml_tags(partial)
    assert not _has_unclosed_xml_tags(complete)
    assert _XML_TAG_RE.fullmatch(complete) is not None


@pytest.mark.asyncio
async def test_compact_comparisons_and_delivery_tags_emit_before_flush() -> None:
    stream = BufferedTokenStream(
        tokenize_fnc=_split_sentences, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    first = "If x<y, that's only possible here when x<3."
    second = '<expr type="expression" label="Calm"/> The next step is substitution.'
    try:
        stream.push_text(first + " " + second + " Try it now.")
        assert (await asyncio.wait_for(anext(stream), timeout=1)).token == first
        assert (await asyncio.wait_for(anext(stream), timeout=1)).token == second
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    ("name", "attribute"),
    [("voice.style", "label"), ("prosody", "étiquette"), ("voice.style", "a\u0301")],
)
def test_xml_wrapper_keeps_sentences_together(name: str, attribute: str) -> None:
    prefix = f'<{name} {attribute}="calme'
    opening = prefix + '">'
    text = f"{opening}First sentence. Second sentence.</{name}>"
    assert _has_unclosed_xml_tags(prefix)
    assert _has_unclosed_xml_tags(opening + "First sentence.")
    assert _xml_wrap_tokenizer(_split_sentences)(text) == [(text, 0, len(text))]


@pytest.mark.parametrize("punctuation", [".", "।"])
@pytest.mark.parametrize("following_tag", ["", '<expr label="calm"/> '])
@pytest.mark.asyncio
async def test_sentence_final_comparison_emits_before_flush(punctuation, following_tag):
    def tokenize(text: str):
        return [(m.group().strip(), m.start(), m.end()) for m in re.finditer(r"[^.।]+[.।]", text)]

    stream = BufferedTokenStream(
        tokenize_fnc=tokenize, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    first = f"The condition is true for x<y{punctuation}"
    try:
        stream.push_text(first)
        stream.push_text(f" {following_tag}The next step is substitution. Try another example.")
        assert (await asyncio.wait_for(anext(stream), timeout=1)).token == first
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_fragmented_dotted_tag_is_preserved_before_flush():
    stream = BufferedTokenStream(
        tokenize_fnc=_split_sentences, min_token_len=1, min_ctx_len=1, xml_aware=True
    )
    try:
        stream.push_text("<voice.")
        stream.push_text('style label="calm"/> First sentence. Next sentence.')
        assert (await asyncio.wait_for(anext(stream), timeout=1)).token == (
            '<voice.style label="calm"/> First sentence.'
        )
    finally:
        await stream.aclose()
