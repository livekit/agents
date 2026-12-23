# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass

# Waffle tags (https://aniwaffle.com/docs/emotion-tags). Spans nest position, then emotion,
# then delivery, so the rank of a span is its depth in that order.
_SPAN_RANKS = {
    **dict.fromkeys(
        ("happy", "sad", "angry", "afraid", "disgusted", "surprised", "embarrassed", "aroused"), 1
    ),
    **dict.fromkeys(("whispering", "shouting"), 2),
}
_POSITION_RANKS = dict.fromkeys(("center", "left:near", "left:far", "right:near", "right:far"), 0)
_SOUNDS = frozenset(
    (
        "sighing",
        "gasping",
        "sniffing",
        "laughing",
        "groaning",
        "crying",
        "coughing",
        "panting",
        "licking",
    )
)
# Known non-speech cues that Waffle has no tag for are omitted. Other bracketed
# phrases may contain ordinary speech, e.g. a meeting time or a place name.
_SKIP_CUES = frozenset(("笑", "face:joy", "moaning"))
# Match complete markup and a possible unfinished suffix in the same left-to-right
# scan. A "<" inside a bracketed phrase (or "[" inside an attribute) belongs to
# that match and cannot start another one. Bound how much text can be held back.
_TAG_NAME = r"[^\W\d_][\w:-]{0,63}"
_TAG_SUFFIX = r"(?:\s[^<>\n]{0,64})?/?"
_MARKUP_RE = re.compile(
    rf"<(/?)({_TAG_NAME})({_TAG_SUFFIX})>"
    r"|\[([^\[\]\n]{1,32})\]"
    rf"|(?P<pending></?(?:{_TAG_NAME}{_TAG_SUFFIX})?"
    r"|\[[^\[\]\n]{0,32})\Z"
)
# A candidate may also be prose between comparisons, as in x<limit and y>0.
# Bare words must be recognized flags, not arbitrary HTML-style attributes.
_ATTRIBUTE_RE = re.compile(r"""\s+([\w:.-]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s"'=<>`]+))?""")
_GLOBAL_FLAGS = {"hidden", "inert", "autofocus", "itemscope"}
_MEDIA_FLAGS = {"autoplay", "controls", "loop", "muted"}
_HTML_FLAGS = {
    "audio": _MEDIA_FLAGS,
    "video": _MEDIA_FLAGS | {"playsinline"},
    "button": {"disabled", "formnovalidate"},
    "details": {"open"},
    "dialog": {"open"},
    "fieldset": {"disabled"},
    "form": {"novalidate"},
    "iframe": {"allowfullscreen"},
    "img": {"ismap"},
    "input": {"checked", "disabled", "formnovalidate", "multiple", "readonly", "required"},
    "link": {"disabled"},
    "ol": {"reversed"},
    "optgroup": {"disabled"},
    "option": {"disabled", "selected"},
    "script": {"async", "defer", "nomodule"},
    "select": {"disabled", "multiple", "required"},
    "textarea": {"disabled", "readonly", "required"},
    "track": {"default"},
}
_HTML_TAGS = _HTML_FLAGS.keys() | set(
    "a abbr address area article aside b base bdi bdo blockquote body br canvas caption cite "
    "code col colgroup data datalist dd del dfn div dl dt em embed figcaption figure footer "
    "h1 h2 h3 h4 h5 h6 head header hgroup hr html i ins kbd label legend li main map mark menu "
    "meta meter nav noscript object output p picture pre progress q rp rt ruby s samp search "
    "section slot small source span strong style sub summary sup table tbody td template tfoot "
    "th thead time title tr u ul var wbr".split()
)
# Waffle reads these as markup unless escaped
_ESCAPES = {"\\": "\\\\", "<": "\\<", "[": "\\["}
# Stand in for tags in the words for the tokenizer, where some of them become a space.
# A sound counts as a closing tag.
_OPEN_TAG, _CLOSE_TAG = _TAGS = ("\x1f", "\x1e")
# The tokenizer divides right after each of these. After other sentence ends it needs a space.
_FULL_STOPS = "。！？"
_STOPS = _FULL_STOPS + ".!?…‼‽⁇⁈⁉؟۔।॥｡．"
# Characters that belong to the text before them, besides closing quotes and brackets
_CLOSERS = _FULL_STOPS + ",:;!?、，\"'" + _CLOSE_TAG


def _valid_attributes(name: str, suffix: str) -> bool:
    pos = 0
    while pos < len(suffix):
        attr = _ATTRIBUTE_RE.match(suffix, pos)
        if not attr:
            # A trailing slash may already belong to a value such as href=/.
            return suffix[pos:].strip() in ("", "/")
        if attr.group(2) is None:
            key = attr.group(1).lower()
            if key not in _HTML_FLAGS.get(name, set()) and not (
                name in _HTML_TAGS and key in _GLOBAL_FLAGS
            ):
                return False
        pos = attr.end()
    return True


@dataclass
class _Piece:
    text: str  # as sent to Waffle
    size: int = 0  # how many visible characters of the spoken words it covers
    depth: int = 0  # 1 if it opens a span, -1 if it closes one
    trailing: bool = False  # belongs to the text before it


def _speaks(text: str) -> bool:
    return any(ch.isalnum() for ch in re.sub(r"(?<!\\)<[^<>]*>", "", text))


def _visible(text: str) -> int:
    # Tokenizers may trim or join whitespace, so positions are counted without it
    return len("".join(text.split()))


class _SentenceEnds:
    """Prepares the spoken words for the sentence tokenizer, which divides right after every 。, ！
    and ？. That would leave the end of 「はい。」 or え？！ to the next sentence, and a tag would do the
    same in "Yes!</happy>)". So hold a sentence end back until a space or a word follows, and let
    the tokenizer divide there. It gets as many visible characters as there are in the text."""

    def __init__(self) -> None:
        self._held = ""  # a sentence end, or a tag after one, and the punctuation that follows
        self._ended = False  # a sentence has ended, and no space or word has followed
        self._quoted = False  # inside straight double quotes
        self._prev = ""

    def push(self, words: str) -> str:
        result = ""
        for ch in words:
            follows = self._follows_sentence(ch)
            if ch in _FULL_STOPS or (self._held and not follows) or (self._ended and ch in _TAGS):
                self._held += ch
            elif ch not in _TAGS:
                result += self._release(ch) + ch
            self._ended = ch in _STOPS or (self._ended and not follows)
            if ch != _OPEN_TAG or not self._prev.isspace():  # a quote after " <happy>" opens
                self._prev = ch
        return result

    def end(self) -> str:
        return self._release("")

    def _follows_sentence(self, ch: str) -> bool:
        """Whether a sentence end is over when ``ch`` comes after it."""
        if ch in _TAGS:
            return False
        if ch == '"':
            if self._prev.isspace() and self._prev not in _TAGS:
                self._quoted = True
            elif self._quoted or not self._prev.isdigit():  # not an inch mark
                self._quoted = not self._quoted
            return self._quoted
        return ch.isspace() or ch.isalnum() or unicodedata.category(ch) in ("Ps", "Pi")

    def _release(self, following: str) -> str:
        held, self._held = self._held, ""
        if not held:
            return ""
        size = len(held)
        touching = following and not following.isspace()
        if touching:
            # The punctuation after the last closing character is part of the next word, as in $5
            if held.rstrip(_OPEN_TAG).endswith((":", ";", "'")):
                size = len(held.rstrip(_OPEN_TAG)) - 1  # as in :D
            while size and not _is_closer(held[size - 1]):
                size -= 1
        ending = "".join(held[:size].split())
        if any(ch in _FULL_STOPS for ch in ending):
            # Only the length matters here, and that there is one place to divide
            ending = "、" * (len(ending) - 1) + "。"
        elif touching:
            ending += " "  # stands in for the tag
        return ending + "".join(held[size:].split())


def _is_closer(ch: str) -> bool:
    return ch in _CLOSERS or unicodedata.category(ch) in ("Pe", "Pf")


class _MarkupFilter:
    """Makes LLM text safe to send to Waffle, which rejects (and so does not speak) text with
    unknown tags, unclosed spans or spans nested out of order.

    Keep Waffle tags and escape literal text, including bracketed phrases. Drop unknown
    XML tags and spans that would nest out of order.

    Where a sentence ends is up to the sentence tokenizer. It gets the spoken words from
    ``push``, and ``take`` returns the same words with their markup, whole spans at a time.
    The two are matched by counting visible characters.
    """

    def __init__(self, *, stereo: bool) -> None:
        self._ranks = {**_SPAN_RANKS, **_POSITION_RANKS} if stereo else _SPAN_RANKS
        self._open: list[str] = []
        self._pending = ""  # a tag that may still be arriving
        self._ends = _SentenceEnds()
        self._pieces = deque[_Piece]()  # filtered text that has not been taken
        self._taken = ""  # taken from the pieces, but inside a span or a bracketed phrase
        self._depth = 0  # spans open at the end of that text
        self._due = 0  # visible characters to take; negative inside a bracketed phrase

    def push(self, text: str) -> str:
        """Filter the next piece of text. Returns spoken words for the tokenizer."""
        return self._ends.push(self._filter(text))

    def _filter(self, text: str) -> str:
        text = self._pending + text
        self._pending = ""
        words = ""
        pos = 0
        for match in _MARKUP_RE.finditer(text):
            words += self._text(text[pos : match.start()])
            pos = match.end()
            if match.lastgroup == "pending":
                self._pending = match.group(0)
                break
            words += self._tag(match)
        return words + self._text(text[pos:])

    def take(self, sentence: str) -> str:
        """Return the filtered text up to the end of ``sentence``, the next one from the
        tokenizer. Returns nothing while a span or a bracketed phrase continues after it, and
        the text then comes with a later sentence."""
        self._due += _visible(sentence)
        while self._pieces and (self._due > 0 or self._pieces[0].trailing):
            piece = self._pieces.popleft()
            self._taken += piece.text
            self._depth += piece.depth
            self._due -= piece.size
        if self._depth or self._due < 0:
            return ""
        text, self._taken = self._taken, ""
        return text

    def end(self) -> str:
        """End the text and close the spans still open. Returns the last spoken words."""
        words = ""
        while pending := self._pending:
            # The tag stays unfinished, so its first character is literal text
            self._pending = ""
            words += self._text(pending[0]) + self._filter(pending[1:])
        while self._open:
            self._close()
        self._keep_sounds()
        return self._ends.push(words) + self._ends.end()

    def rest(self) -> str:
        """Return the filtered text that has not been taken."""
        text = self._taken + "".join(piece.text for piece in self._pieces)
        self._taken = ""
        self._pieces.clear()
        return text

    def _keep_sounds(self) -> None:
        # Sounds at the end of a span or of the reply stay with the words before them
        for piece in reversed(self._pieces):
            if piece.size or piece.depth > 0:
                break
            piece.trailing = True

    def _close(self) -> str:
        self._keep_sounds()
        name = self._open.pop()
        self._pieces.append(_Piece(f"</{name}>", depth=-1, trailing=True))
        return name

    def _text(self, text: str) -> str:
        for ch in text:
            space = ch.isspace()
            self._pieces.append(_Piece(_ESCAPES.get(ch, ch), size=not space, trailing=space))
        return text

    def _tag(self, match: re.Match[str]) -> str:
        closing, name, suffix, sound, _ = match.groups()
        if sound is not None:
            sound = sound.strip().lower()
            if sound in _SOUNDS:
                self._pieces.append(_Piece(f"[{sound}]"))
                return _CLOSE_TAG
            if sound in _SKIP_CUES:
                return ""
            # A literal phrase like [5 p.m. tomorrow] is one unit, never divided
            phrase = match.group(0)
            escaped = "".join(_ESCAPES.get(ch, ch) for ch in phrase)
            self._pieces.append(_Piece(escaped, size=_visible(phrase)))
            return re.sub(f"[{_FULL_STOPS}]", "、", phrase)

        name = name.lower()
        if suffix and not _valid_attributes(name, suffix):
            return self._text(match.group(0))

        rank = self._ranks.get(name)
        if rank is None or match.group(0).endswith("/>"):
            return ""
        if closing:
            if name not in self._open:
                return ""
            while self._close() != name:
                pass
            return _CLOSE_TAG
        if self._open and self._ranks[self._open[-1]] >= rank:
            return ""
        self._open.append(name)
        self._pieces.append(_Piece(f"<{name}>", depth=1))
        return _OPEN_TAG
