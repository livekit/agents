import re
import unicodedata
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from typing import Any, Literal

from .filters import _FLUSH_EMPHASIS_SCRIPTS, filter_emoji, filter_markdown

TextTransforms = (
    Literal["filter_markdown", "filter_emoji"] | Callable[[AsyncIterable[str]], AsyncIterable[str]]
)

_BUILTIN_TRANSFORMS: dict[str, Callable[[AsyncIterable[str]], AsyncIterable[str]]] = {
    "filter_markdown": lambda text: filter_markdown(text),
    "filter_emoji": lambda text: filter_emoji(text),
}


def _apply_text_transforms(
    text: AsyncIterable[Any], transforms: Sequence[TextTransforms]
) -> AsyncIterable[Any]:
    # Resolve + validate eagerly so a bad transform name raises at call time.
    resolved: list[Callable[[AsyncIterable[str]], AsyncIterable[str]]] = []
    for transform in transforms:
        if isinstance(transform, str):
            if transform not in _BUILTIN_TRANSFORMS:
                raise ValueError(
                    f"Invalid transform: {transform}, available transforms: {_BUILTIN_TRANSFORMS.keys()}"
                )
            resolved.append(_BUILTIN_TRANSFORMS[transform])
        elif callable(transform):
            resolved.append(transform)
        else:
            raise ValueError(f"Invalid transform: {transform}, must be a string or callable")

    async def _gen() -> AsyncGenerator[Any, None]:
        aiter = text.__aiter__()
        try:
            first = await aiter.__anext__()
        except StopAsyncIteration:
            return

        async def _rechained() -> AsyncGenerator[Any, None]:
            yield first
            async for chunk in aiter:
                yield chunk

        # The transforms are str-only and stateful (they buffer across chunks). A
        # stream carrying non-str chunks — e.g. structured-output BaseModel deltas —
        # is passed through untouched; the producer emits homogeneous streams
        # (all-str plain text, or all-BaseModel structured output), so the first
        # chunk's type decides the whole stream.
        if not isinstance(first, str):
            async for chunk in _rechained():
                yield chunk
            return

        stream: AsyncIterable[str] = _rechained()
        for fn in resolved:
            stream = fn(stream)
        async for chunk in stream:
            yield chunk

    return _gen()


_LATIN = (
    r"a-zA-Z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02af"
    r"\u1e00-\u1eff"  # latin extended additional, e.g. vietnamese
    r"\u2c60-\u2c7f\ua722-\ua7ff"  # latin extended-c and -d
)
# combining accents, which follow their letter in decomposed text: "e" + U+0301
_ACCENTS = r"\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff"
_LATIN_LETTER = rf"[{_LATIN}{_ACCENTS}]"
# scripts written without spaces between words
_UNSPACED_SCRIPTS = (
    _FLUSH_EMPHASIS_SCRIPTS + r"\u0e80-\u0eff"  # lao
    r"\u0f00-\u0fff"  # tibetan
    r"\u1000-\u109f"  # myanmar
    r"\u1780-\u17ff"  # khmer
    r"\U00020000-\U0003ffff"  # cjk unified ideographs extension b and later
)
# ``\w`` includes these, but ``\d`` does not: superscripts, subscripts, fractions, circled digits
_OTHER_NUMBERS = r"\u00b2\u00b3\u00b9\u00bc-\u00be\u2070-\u24ff"
# vowel signs and other marks that ``\w`` leaves out, e.g. in Hindi or Arabic
_OTHER_MARKS = "".join(
    char
    for char in map(chr, range(0x0300, 0x2000))
    if unicodedata.category(char) in ("Mn", "Mc") and not re.match(f"[{_UNSPACED_SCRIPTS}]", char)
)
# letters of the other scripts that separate words with spaces
_OTHER_LETTER = rf"(?:[^\W\d_{_LATIN}{_UNSPACED_SCRIPTS}{_OTHER_NUMBERS}]|[{_OTHER_MARKS}])"


def _same_word_letter(char: str) -> str | None:
    """Return a pattern for the letters that continue a word next to ``char``.

    ``None`` if any neighbour is fine: digits and symbols (``15kg``, ``C++``) and scripts
    written without spaces. Latin is kept apart from the other scripts because some of
    them attach a prefix to a Latin word, e.g. Hebrew.
    """
    for letter in (_LATIN_LETTER, _OTHER_LETTER):
        if re.match(letter, char):
            return letter
    return None


def replace(
    replacements: dict[str, str], case_sensitive: bool = False, *, whole_words: bool = True
) -> Callable[[AsyncIterable[str]], AsyncIterable[str]]:
    """Create a text transform that replaces words with new words.

    Buffers only a trailing run that may still become a key while streaming, so a key
    split across chunks is still matched but ordinary words are never split.

    Args:
        replacements: A dictionary mapping words to their new words.
        case_sensitive: Whether to match the case of the words.
        whole_words: Whether to leave longer words that contain a key alone, e.g. ``capital``
            for the key ``API``. Set to ``False`` to also replace inside words.
    Returns:
        A callable that can be used as a ``TextTransforms`` entry.
    """
    flags = re.IGNORECASE if not case_sensitive else 0
    keys = list(replacements)
    lookup = replacements if case_sensitive else {k.lower(): v for k, v in replacements.items()}

    def _not_after_letter(key: str) -> str:
        letter = _same_word_letter(key[:1]) if whole_words else None
        return f"(?<!{letter})" if letter else ""

    def _not_before_letter(key: str) -> str:
        # an accent belongs to the letter before it, which decides the script
        last = re.sub(f"[{_ACCENTS}]+$", "", key)[-1:]
        letter = _same_word_letter(last) if whole_words else None
        return f"(?!{letter})" if letter else ""

    # single-pass alternation, longest key first so overlaps prefer the longer match
    pattern = (
        re.compile(
            "|".join(
                _not_after_letter(k) + re.escape(k) + _not_before_letter(k)
                for k in sorted(keys, key=len, reverse=True)
            ),
            flags,
        )
        if keys
        else None
    )
    # longest end-anchored run that a later chunk may complete to a key, or for a whole key
    # that must not be followed by a letter, may still continue as a longer word
    prefixes = {k[:n] for k in keys for n in range(1, len(k) + (1 if _not_before_letter(k) else 0))}
    max_prefix = max(map(len, prefixes), default=0)
    holdback_re = (
        re.compile(
            "(?:" + "|".join(_not_after_letter(p) + re.escape(p) for p in prefixes) + r")\Z", flags
        )
        if prefixes
        else None
    )

    def _apply(buffer: str, start: int, end: int) -> str:
        # matches against the whole buffer, so the characters around ``start`` and ``end``
        # still count as neighbours
        if pattern is None:
            return buffer[start:end]
        parts = []
        for m in pattern.finditer(buffer, start):
            if m.start() >= end:
                break
            # map each match to its value literally (no backreference expansion)
            value = lookup[m.group(0) if case_sensitive else m.group(0).lower()]
            parts += [buffer[start : m.start()], value]
            start = m.end()
        return "".join(parts) + buffer[start:end]

    def _flush_index(buffer: str, start: int) -> int:
        # ``buffer[cut:]`` is kept back because it may still grow into a longer key;
        # a match that straddles that boundary must be pulled into the flushed part,
        # otherwise it would be split and never matched.
        cut = len(buffer)
        if holdback_re is not None:
            # only the last max_prefix chars can begin a match
            held = holdback_re.search(buffer, max(start, len(buffer) - max_prefix))
            if held:
                cut = held.start()
        if pattern is not None:
            for m in pattern.finditer(buffer, start):
                if m.end() <= cut:
                    continue
                if m.start() >= cut:
                    break
                cut = m.end()
        return cut

    async def _transform(text: AsyncIterable[str]) -> AsyncIterable[str]:
        # ``raw`` only ever holds un-substituted input, so a replacement's own output is
        # never scanned again (``_apply`` is a single pass, like ``str.replace``).
        raw = ""
        prev = ""  # the last flushed input character, the left neighbour of ``raw``
        async for chunk in text:
            buffer = prev + raw + chunk
            start = len(prev)
            cut = _flush_index(buffer, start)
            if cut > start:
                yield _apply(buffer, start, cut)
                prev = buffer[cut - 1]
            raw = buffer[cut:]

        if raw:
            buffer = prev + raw
            yield _apply(buffer, len(prev), len(buffer))

    return _transform
