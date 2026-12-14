from __future__ import annotations

import re
from typing import Literal

_NATO = {
    "alpha": "a",
    "alfa": "a",
    "bravo": "b",
    "charlie": "c",
    "delta": "d",
    "echo": "e",
    "foxtrot": "f",
    "golf": "g",
    "hotel": "h",
    "india": "i",
    "juliet": "j",
    "juliett": "j",
    "kilo": "k",
    "lima": "l",
    "mike": "m",
    "november": "n",
    "oscar": "o",
    "papa": "p",
    "quebec": "q",
    "romeo": "r",
    "sierra": "s",
    "tango": "t",
    "uniform": "u",
    "victor": "v",
    "whiskey": "w",
    "xray": "x",
    "x-ray": "x",
    "yankee": "y",
    "zulu": "z",
}

_DIGIT_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_JOINERS = {"underscore": "_", "dash": "-", "hyphen": "-", "dot": "."}

_REPEATS = {"double": 2, "triple": 3}

# "i" and "a" are also English words, so a run of only these letters is not a spelling.
_WORD_LETTERS = {"i", "a"}

# Marks a letter spelled with an example word ("c as in charlie"); removed at the end.
_MARK = "\u2063"  # INVISIBLE SEPARATOR

_NATO_WORD = "|".join(re.escape(w) for w in _NATO)
_DIGIT_WORD = "|".join(_DIGIT_WORDS)

# "c as in charlie", "c as in cat": the example word must start with the spelled letter, so
# "I as in myself" is ordinary speech.
_AS_IN = re.compile(r"\b([A-Za-z]) as in ([A-Za-z-]+)\b[,.]?", re.IGNORECASE)
# "a as alpha": the "in" dropped by the caller or the transcript.
_AS_NATO = re.compile(r"\b([A-Za-z]) as (" + _NATO_WORD + r")\b[,.]?", re.IGNORECASE)
# A run of spelling-alphabet words with digits between them: "Zulu Foxtrot Alpha 0 4 Yankee".
_NATO_RUN = re.compile(
    r"(?:\b(?:" + _NATO_WORD + r"|" + _DIGIT_WORD + r"|\d+)\b[,.]?(?:\s+|$)){3,}",
    re.IGNORECASE,
)


def join_spelled_identifiers(text: str, *, case: Literal["lower", "upper"] = "lower") -> str:
    """Write the identifiers a user spelled out as the identifiers themselves.

    A speech-to-text transcript keeps a spelling as the words the user said, so a lookup
    with "j a n e underscore 1 2 3 4" finds nothing. This joins each spelled run into one
    value and leaves the rest of the text as it was:

    - "a as in alpha" and "c as in cat" become the letter.
    - Three or more spelling-alphabet words ("Zulu Foxtrot Alpha 0 4") become their letters.
    - Runs of single letters and digits are joined, with "underscore", "dash" and "dot"
      written as symbols and "double s" as "ss". Digits said as words count as digits, and
      digits the transcript grouped ("123") join like digits said one by one.
    - Spelling-alphabet words, single letters, digits and joiners join into one run
      ("Alpha Bravo Charlie underscore one two three" becomes "abc_123").
    - A period ends a run unless the run's letters are each followed by one ("J. O. S. E."),
      so the next sentence stays out of it.

    A run needs three letters or digits, or two with a joiner or two example words. A run
    of only "I" and "a" is English, not a spelling, so "am I a member" is left alone.

    Example:
        ```python
        @session.on_user_turn_completed
        async def add_spelled_ids(
            ctx: RunContext, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
        ) -> None:
            text = new_message.text_content or ""
            joined = join_spelled_identifiers(text)
            if joined != text:
                new_message.content.append(f"[spelled out: {joined}]")
        ```

    Args:
        text: A user turn, as transcribed.
        case: The letter case of each joined run. Use ``"upper"`` when the identifiers
            are uppercase, such as booking codes.

    Returns:
        The text with each spelled run joined. Text with no spelled run comes back unchanged.
    """
    text = _AS_IN.sub(_letter_for_example, text)
    text = _AS_NATO.sub(_letter_for_example, text)
    text = _NATO_RUN.sub(_nato_letters, text)
    return _join_runs(text, case).replace(_MARK, "")


def _letter_for_example(match: re.Match[str]) -> str:
    letter, example = match.group(1), match.group(2)
    if example[0].lower() != letter.lower():
        return match.group(0)
    return letter + _MARK


def _nato_letters(match: re.Match[str]) -> str:
    """Each spelling-alphabet word of the run as its letter, marked like a letter spelled with an
    example word. Digits, punctuation and spacing stay as they were, so the run pass that follows
    can join these letters with the digits, joiners and single letters around them."""
    whole = match.group(0)
    if sum(1 for t in re.findall(r"[A-Za-z-]+", whole) if t.lower() in _NATO) < 3:
        return whole
    return re.sub(
        r"\b(?:" + _NATO_WORD + r")\b",
        lambda m: _NATO[m.group(0).lower()] + _MARK,
        whole,
        flags=re.IGNORECASE,
    )


def _single(token: str) -> str | None:
    """The letter or digit a token spells, or None."""
    core = token.rstrip(",.").replace(_MARK, "")
    if len(core) == 1 and core.isalnum():
        return core
    return _DIGIT_WORDS.get(core.lower())


def _join_runs(text: str, case: str) -> str:
    tokens = text.split(" ")
    out: list[str] = []
    i = 0
    while i < len(tokens):
        parts: list[str] = []
        singles = marked = 0
        joiners = groups = 0
        # "J. O. S. E.": a period after the run's first letter separates letters; otherwise a
        # period ends the sentence, and with it the spelling ("A B C. I need help").
        dotted = tokens[i].endswith(".")
        j = i
        while j < len(tokens):
            token = tokens[j]
            core = token.rstrip(",.").replace(_MARK, "").lower()
            single = _single(token)
            if single is not None:
                parts.append(single)
                singles += 1
                marked += _MARK in token
            elif core in _REPEATS and j + 1 < len(tokens) and _single(tokens[j + 1]):
                letter = _single(tokens[j + 1]) or ""
                parts.append(letter * _REPEATS[core])
                singles += _REPEATS[core]
                j += 1
            elif parts and core in _JOINERS:
                parts.append(_JOINERS[core])
                joiners += 1
            elif core.isdigit():
                # digits the transcript grouped ("123") join like digits said one by one
                parts.append(core)
                groups += 1
            else:
                break
            j += 1
            if token.endswith(".") and not dotted:
                break

        # a joiner said last belongs to the words after the run ("j o s e dot rivera")
        while parts and parts[-1] in _JOINERS.values():
            parts.pop()
            joiners -= 1
            j -= 1

        letters = [c for c in "".join(parts) if c.isalpha()]
        has_digit = any(c.isdigit() for c in "".join(parts))
        word_letters_only = bool(letters) and all(c.lower() in _WORD_LETTERS for c in letters)
        # grouped digits count only beside a spelled letter or digit, so a number alone stays
        spelled = (
            singles >= 3
            or (joiners > 0 and singles >= 1 and singles + groups >= 2)
            or (singles >= 2 and groups > 0 and singles + groups >= 3)
            or marked >= 2
        )
        if spelled and not (word_letters_only and not has_digit and not joiners and marked < 2):
            joined = "".join(parts)
            joined = joined.upper() if case == "upper" else joined.lower()
            if tokens[j - 1].endswith("."):
                joined += "."
            out.append(joined)
            i = j
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)
