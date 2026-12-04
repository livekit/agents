from __future__ import annotations

import functools
import re
from dataclasses import dataclass

from livekit import blingfire

from . import token_stream, tokenizer

__all__ = [
    "SentenceTokenizer",
]

# a danda, plus any closing quotes/brackets it ends, followed by whitespace
_DANDA_BOUNDARY_RE = re.compile(r"[।॥][\"'”’»)]*(?=\s)")
# a line break ends a sentence (e.g. bulleted/numbered lists without trailing punctuation)
_NEWLINE_BOUNDARY_RE = re.compile(r"\r?\n")

# blingfire knows English abbreviations ("Dr. Smith", "Main St. Suite 200") but ends a
# sentence after these, which in their languages come before a name, a street or a
# number and do not end a sentence. Matched case-sensitively, as written, plus the
# capitalised form of the lowercase ones (at the start of a sentence).
_NON_FINAL_ABBREVIATIONS = {
    # Turkish
    *("Doç", "Uzm", "Yrd", "Öğr", "Arş", "Müh"),  # titles: "Uzm. Ayşe Kaya"
    *("Cad", "Cd", "Sok", "Sk", "Mah", "Mh", "Blv"),  # addresses: "Atatürk Cad. No: 12"
    # Spanish
    *("Dra", "Lic", "Ing", "Dña", "Avda", "Pza", "Ctra"),
    # Portuguese
    *("Dra", "Pç"),
    # Italian
    *("Dott", "Avv", "Ing"),
    # Dutch ("ir" left out: Spanish and Portuguese "to go")
    *("dhr", "mevr", "mw", "mr"),
    # Polish ("os" left out: French "bone", Spanish and Portuguese pronoun/article)
    *("inż", "ul"),
    # German
    "Hrn",
}
_NON_FINAL_ABBREVIATIONS |= {a.capitalize() for a in _NON_FINAL_ABBREVIATIONS}
_ABBREVIATION_AT_END_RE = re.compile(r"(?<![\w.])(\w+)\.$")
_NON_SPACE_RE = re.compile(r"\S")


def _ends_in_non_final_abbreviation(text: str, end: int) -> bool:
    # the entries are short, so look at the last few characters before `end`; the
    # lookbehind still sees the character before the window, so a word cut by the
    # window does not match
    m = _ABBREVIATION_AT_END_RE.search(text, max(0, end - 16), end)
    return m is not None and m.group(1) in _NON_FINAL_ABBREVIATIONS


def _joins_next_sentence(text: str, end: int, retain_format: bool) -> bool:
    if not _ends_in_non_final_abbreviation(text, end):
        return False
    if _NON_SPACE_RE.search(text, end):
        return True
    # only whitespace follows. With retain_format it would come out as a token of its
    # own, and a stream commits the sentence before it as soon as a second token exists,
    # so keep the whitespace in the sentence. Without retain_format it is dropped, and
    # keeping the boundary sends the sentence through the newline normalization below
    return retain_format


def _split_sentences(
    text: str, min_sentence_len: int, *, retain_format: bool = False
) -> list[tuple[str, int, int]]:
    if not text or not text.strip():
        return []

    _, offsets = blingfire.text_to_sentences_with_offsets(text)

    # blingfire doesn't treat the danda ("।", "॥") used by Hindi, Bengali, etc. or bare
    # line breaks (e.g. unpunctuated lists) as sentence terminators, so include both
    ends = sorted(
        {end for _, end in offsets if not _joins_next_sentence(text, end, retain_format)}
        | {m.end() for m in _DANDA_BOUNDARY_RE.finditer(text)}
        | {m.end() for m in _NEWLINE_BOUNDARY_RE.finditer(text)}
    )

    sentences: list[tuple[str, int, int]] = []
    start = 0

    for end in ends:
        raw_sentence = text[start:end]
        sentence = re.sub(r"\s*\n+\s*", " ", raw_sentence).strip()
        if not sentence or len(sentence) < min_sentence_len:
            continue

        if retain_format:
            sentences.append((raw_sentence, start, end))
        else:
            sentences.append((sentence, start, end))
        start = end

    if start < len(text):
        raw_sentence = text[start:]
        if retain_format:
            sentences.append((raw_sentence, start, len(text)))
        elif sentence := re.sub(r"\s*\n+\s*", " ", raw_sentence).strip():
            sentences.append((sentence, start, len(text)))

    return sentences


@dataclass
class _TokenizerOptions:
    min_sentence_len: int
    stream_context_len: int
    retain_format: bool
    max_token_len: int | None
    min_token_len: int | None
    xml_aware: bool


class SentenceTokenizer(tokenizer.SentenceTokenizer):
    def __init__(
        self,
        *,
        min_sentence_len: int = 20,
        stream_context_len: int = 10,
        retain_format: bool = False,
        max_token_len: int | None = None,
        min_token_len: int | None = None,
        xml_aware: bool = False,
    ) -> None:
        """
        Args:
            min_sentence_len: minimum length for a span to be treated as its own
                sentence; shorter spans are merged forward into the next one.
            stream_context_len: minimum buffered text before the stream emits.
            retain_format: keep original whitespace/formatting in emitted tokens.
            max_token_len: hard cap on emitted token length; a token is flushed
                before appending a sentence that would exceed it.
            min_token_len: minimum length a token must reach before it is emitted.
                Sentences are batched together until the running token reaches this
                length, so raising it (e.g. toward ``max_token_len``) yields larger,
                fewer chunks. Defaults to ``min_sentence_len`` (per-sentence emission).
            xml_aware: treat XML markup as atomic — never split a tag across tokens
                and keep tags attached to the following sentence. Only enable when
                the input actually carries markup (e.g. expressive TTS): a stray "<"
                in plain text can otherwise hold back streaming until flush.
        """
        self._config = _TokenizerOptions(
            min_sentence_len=min_sentence_len,
            stream_context_len=stream_context_len,
            retain_format=retain_format,
            max_token_len=max_token_len,
            min_token_len=min_token_len,
            xml_aware=xml_aware,
        )

    def tokenize(self, text: str, *, language: str | None = None) -> list[str]:
        tokenize_fnc: token_stream.TokenizeCallable = functools.partial(
            _split_sentences,
            min_sentence_len=self._config.min_sentence_len,
            retain_format=self._config.retain_format,
        )
        if self._config.xml_aware:
            tokenize_fnc = token_stream._xml_wrap_tokenizer(tokenize_fnc)
        return [tok[0] if isinstance(tok, tuple) else tok for tok in tokenize_fnc(text)]

    def stream(self, *, language: str | None = None) -> tokenizer.SentenceStream:
        return token_stream.BufferedSentenceStream(
            tokenizer=functools.partial(
                _split_sentences,
                min_sentence_len=self._config.min_sentence_len,
                retain_format=self._config.retain_format,
            ),
            max_token_len=self._config.max_token_len,
            min_token_len=(
                self._config.min_token_len
                if self._config.min_token_len is not None
                else self._config.min_sentence_len
            ),
            min_ctx_len=self._config.stream_context_len,
            xml_aware=self._config.xml_aware,
        )
