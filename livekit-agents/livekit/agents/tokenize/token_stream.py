from __future__ import annotations

import re
import typing
from collections.abc import Callable

from ..utils import aio, shortuuid
from .tokenizer import SentenceStream, TokenData, WordStream

# Tokenizers can either provide us with a list of tokens or a list of tokens along with their start and end indices.  # noqa: E501
# If the start and end indices are not available, we attempt to locate the token within the text using str.find.  # noqa: E501
TokenizeCallable = Callable[[str], list[str] | list[tuple[str, int, int]]]

# the tag name must start with a letter so "<5>" / "<3 wins>" are not counted as
# tags — _has_unclosed_xml_tags applies the same name rule to incomplete tags
# (all TTS markup tags are letter-named)
# XML 1.0 NameStartChar and NameChar. Element candidates retain the narrower
# ASCII initial-letter rule so literal speech such as "<α>" still streams.
_XML_NAME_START = (
    r":A-Z_a-z\xC0-\xD6\xD8-\xF6\xF8-\u02FF\u0370-\u037D\u037F-\u1FFF"
    r"\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF"
    r"\uFDF0-\uFFFD\U00010000-\U000EFFFF"
)
_XML_NAME_TAIL = rf"[{_XML_NAME_START}.0-9\xB7\u0300-\u036F\u203F-\u2040-]*"
_XML_NAME_RE = re.compile(rf"[A-Za-z]{_XML_NAME_TAIL}")
_XML_ATTR_NAME_RE = re.compile(rf"[{_XML_NAME_START}]{_XML_NAME_TAIL}")
_XML_TAG_RE = re.compile(
    rf"<(/?)({_XML_NAME_RE.pattern})"
    rf"""(?:\s+{_XML_ATTR_NAME_RE.pattern}\s*=\s*(?:"[^"]*"|'[^']*'))*\s*(/?)\s*>"""
)


def _is_tag_name_start(char: str) -> bool:
    # same rule as the first character of the name in _XML_TAG_RE
    return char.isascii() and char.isalpha()


def _tag_end(text: str, name_pos: int) -> int | None:
    """Return the tag's closing index, -1 for a valid incomplete prefix, or None for prose."""
    size = len(text)
    name = _XML_NAME_RE.match(text, name_pos)
    if name is None:
        return None
    pos = name.end()
    while pos < size:
        before_space = pos
        while pos < size and text[pos].isspace():
            pos += 1
        if pos == size:
            return -1
        if text[pos] == ">":
            return pos
        if text[pos] == "/":
            pos += 1
            while pos < size and text[pos].isspace():
                pos += 1
            return -1 if pos == size else pos if text[pos] == ">" else None
        if pos == before_space:
            return None
        attr = _XML_ATTR_NAME_RE.match(text, pos)
        if attr is None:
            return None
        pos = attr.end()
        while pos < size and text[pos].isspace():
            pos += 1
        if pos == size:
            return -1
        if text[pos] != "=":
            return None
        pos += 1
        while pos < size and text[pos].isspace():
            pos += 1
        if pos == size:
            return -1
        # A quote can only begin an attribute value after an assignment.
        if text[pos] not in "\"'":
            return None
        closing_quote = text.find(text[pos], pos + 1)
        if closing_quote == -1:
            return -1
        pos = closing_quote + 1
    return -1


def _has_unclosed_xml_tags(text: str, start: int = 0, stop: int | None = None) -> bool:
    """Check markup in [start, stop), using following text to disambiguate prose."""
    depth = 0
    size = len(text)
    boundary = size if stop is None else stop
    i = text.find("<", start, boundary)
    while i != -1:
        name_pos = i + 2 if text.startswith("/", i + 1) else i + 1
        if name_pos >= size:
            # text ends at "<" or "</": the next chunk resolves it
            return True
        if not _is_tag_name_start(text[name_pos]):
            i = text.find("<", i + 1, boundary)
            continue

        end = _tag_end(text, name_pos)
        if end is None:
            # A malformed tag candidate is prose, e.g. "x<y, that's true".
            i = text.find("<", i + 1, boundary)
            continue
        if end == -1 or end >= boundary:
            return True

        if text[i + 1] == "/":
            # a closing tag whose opener is not in this text (already emitted, or
            # never sent) must not cancel out a later opening tag
            depth = max(depth - 1, 0)
        elif not text[name_pos:end].rstrip().endswith("/"):
            depth += 1
        i = text.find("<", end + 1, boundary)

    return depth > 0


def _is_xml_only(text: str) -> bool:
    """Return True if *text* contains XML tags but no substantive text content."""
    if "<" not in text:
        return False

    stripped = _XML_TAG_RE.sub("", text).strip()
    return len(stripped) == 0


def _clean_to_orig(clean_pos: int, tag_spans: list[tuple[int, int]]) -> int:
    """Map a position in tag-stripped text to the corresponding original position.

    Tags that sit right at the boundary are left for the next sentence.
    """
    orig = clean_pos
    for tag_start, tag_end in tag_spans:
        if tag_start < orig:
            orig += tag_end - tag_start
        else:
            break
    return orig


def _xml_wrap_tokenizer(
    tokenize_fnc: TokenizeCallable,
) -> TokenizeCallable:
    """Wrap a tokenizer so XML tags don't interfere with sentence splitting.

    Strips tag markers before tokenization (content inside wrapping tags is
    kept so the tokenizer can account for its length), remaps offsets back to
    the original text, and merges sentences with unclosed or tag-only content.
    """

    def _wrapped(text: str) -> list[str] | list[tuple[str, int, int]]:
        try:
            return _wrapped_impl(text)
        except Exception:
            return [(text, 0, len(text))] if text.strip() else []

    def _wrapped_impl(text: str) -> list[str] | list[tuple[str, int, int]]:
        tag_spans = [(m.start(), m.end()) for m in _XML_TAG_RE.finditer(text)]
        if not tag_spans:
            return tokenize_fnc(text)

        clean_text = _XML_TAG_RE.sub("", text)
        if not clean_text.strip():
            return [(text, 0, len(text))] if text.strip() else []

        raw_tokens = tokenize_fnc(clean_text)
        if not raw_tokens:
            return []

        # extract clean-text end offsets
        clean_ends: list[int] = []
        for tok in raw_tokens:
            clean_ends.append(tok[2] if isinstance(tok, tuple) else -1)

        # if tokenizer didn't provide offsets, approximate from token lengths
        if clean_ends[0] == -1:
            pos = 0
            clean_ends = []
            for tok in raw_tokens:
                tok_text = tok if isinstance(tok, str) else tok[0]
                idx = clean_text.find(tok_text, pos)
                pos = (idx if idx >= 0 else pos) + len(tok_text)
                clean_ends.append(pos)

        # remap to original positions and rebuild sentences
        result: list[tuple[str, int, int]] = []
        start = 0
        for clean_end in clean_ends:
            orig_end = _clean_to_orig(clean_end, tag_spans)
            sentence = text[start:orig_end].strip()
            if sentence:
                result.append((sentence, start, orig_end))
            start = orig_end

        if start < len(text):
            sentence = text[start:].strip()
            if sentence:
                result.append((sentence, start, len(text)))

        # merge sentences with unclosed tags or tag-only content
        if result:
            merged: list[tuple[str, int, int]] = [result[0]]
            for sent_text, s_start, s_end in result[1:]:
                prev_text, prev_start, prev_end = merged[-1]
                if _has_unclosed_xml_tags(text, prev_start, prev_end) or _is_xml_only(prev_text):
                    merged[-1] = (text[prev_start:s_end].strip(), prev_start, s_end)
                else:
                    merged.append((sent_text, s_start, s_end))
            result = merged

        return result

    return _wrapped


class BufferedTokenStream:
    def __init__(
        self,
        *,
        tokenize_fnc: TokenizeCallable,
        min_token_len: int,
        min_ctx_len: int,
        max_token_len: int | None = None,
        retain_format: bool = False,
        xml_aware: bool = False,
    ) -> None:
        """
        Args:
            xml_aware: treat XML markup as atomic — never split a tag across tokens
                and merge tag-only/unclosed spans forward. Only enable when the input
                actually carries markup (e.g. expressive TTS): a stray "<" in plain
                text can otherwise hold back streaming until flush.
        """
        self._event_ch = aio.Chan[TokenData]()
        self._tokenize_fnc = _xml_wrap_tokenizer(tokenize_fnc) if xml_aware else tokenize_fnc
        self._min_ctx_len = min_ctx_len
        self._min_token_len = min_token_len
        self._max_token_len = max_token_len
        self._retain_format = retain_format
        self._xml_aware = xml_aware
        self._current_segment_id = shortuuid()

        self._buf_tokens: list[str] = []  # <= min_token_len
        self._in_buf = ""
        self._out_buf = ""

    @typing.no_type_check
    def push_text(self, text: str) -> None:
        self._check_not_closed()
        if not text:
            return
        self._in_buf += text

        if len(self._in_buf) < self._min_ctx_len:
            return

        while True:
            tokens = self._tokenize_fnc(self._in_buf)
            if len(tokens) <= 1:
                break

            tok = tokens[0]
            tok_text = tok[0] if isinstance(tok, tuple) else tok

            # don't emit a token that would split an XML tag
            if isinstance(tok, tuple):
                token_end = tok[2]
            else:
                token_end = max(self._in_buf.find(tok_text), 0) + len(tok_text)
            if self._xml_aware and _has_unclosed_xml_tags(self._in_buf, stop=token_end):
                break

            tokens.pop(0)

            # if adding this sentence would exceed max, emit what we have first
            if (
                self._max_token_len
                and self._out_buf
                and len(self._out_buf) + 1 + len(tok_text) > self._max_token_len
            ):
                self._event_ch.send_nowait(
                    TokenData(token=self._out_buf, segment_id=self._current_segment_id)
                )
                self._out_buf = ""

            if self._out_buf:
                self._out_buf += " "

            self._out_buf += tok_text
            if len(self._out_buf) >= self._min_token_len:
                self._event_ch.send_nowait(
                    TokenData(token=self._out_buf, segment_id=self._current_segment_id)
                )

                self._out_buf = ""

            if isinstance(tok, tuple):
                self._in_buf = self._in_buf[token_end:]
            else:
                self._in_buf = self._in_buf[token_end:].lstrip()

    @typing.no_type_check
    def flush(self) -> None:
        self._check_not_closed()

        if self._in_buf or self._out_buf:
            tokens = self._tokenize_fnc(self._in_buf)
            for tok in tokens:
                tok_text = tok[0] if isinstance(tok, tuple) else tok

                # honor the cap here too: appending everything into one chunk could
                # exceed max_token_len and trip a provider's send limit. Emit the
                # buffer before it would overflow, then keep batching the rest.
                if (
                    self._max_token_len
                    and self._out_buf
                    and len(self._out_buf) + 1 + len(tok_text) > self._max_token_len
                ):
                    self._event_ch.send_nowait(
                        TokenData(token=self._out_buf, segment_id=self._current_segment_id)
                    )
                    self._out_buf = ""

                if self._out_buf:
                    self._out_buf += " "
                self._out_buf += tok_text

            if self._out_buf:
                self._event_ch.send_nowait(
                    TokenData(token=self._out_buf, segment_id=self._current_segment_id)
                )

        self._current_segment_id = shortuuid()
        self._in_buf = ""
        self._out_buf = ""

    def end_input(self) -> None:
        self.flush()
        self._event_ch.close()

    async def aclose(self) -> None:
        self._event_ch.close()

    def _check_not_closed(self) -> None:
        if self._event_ch.closed:
            cls = type(self)
            raise RuntimeError(f"{cls.__module__}.{cls.__name__} is closed")

    def __aiter__(self) -> BufferedTokenStream:
        return self

    async def __anext__(self) -> TokenData:
        return await self._event_ch.__anext__()


class BufferedSentenceStream(BufferedTokenStream, SentenceStream):
    def __init__(
        self,
        *,
        tokenizer: TokenizeCallable,
        min_token_len: int,
        min_ctx_len: int,
        max_token_len: int | None = None,
        xml_aware: bool = False,
    ) -> None:
        super().__init__(
            tokenize_fnc=tokenizer,
            min_token_len=min_token_len,
            min_ctx_len=min_ctx_len,
            max_token_len=max_token_len,
            xml_aware=xml_aware,
        )


class BufferedWordStream(BufferedTokenStream, WordStream):
    def __init__(
        self,
        *,
        tokenizer: TokenizeCallable,
        min_token_len: int,
        min_ctx_len: int,
    ) -> None:
        super().__init__(
            tokenize_fnc=tokenizer,
            min_token_len=min_token_len,
            min_ctx_len=min_ctx_len,
            xml_aware=False,
        )
