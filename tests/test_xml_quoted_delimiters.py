import asyncio
import re

import pytest

from livekit.agents.tokenize.token_stream import (
    BufferedTokenStream,
    _XML_TAG_RE,
    _has_unclosed_xml_tags,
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


@pytest.mark.asyncio
async def test_completed_delivery_tag_emits_before_flush() -> None:
    def tokenize(text: str):
        return [(m.group().strip(), m.start(), m.end())
                for m in re.finditer(r"[^.]+\.", text)]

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
