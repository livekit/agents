import pytest

from livekit.agents.tokenize.token_stream import _XML_TAG_RE, _has_unclosed_xml_tags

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
