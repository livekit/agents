"""Language support, language hints, and model selection for Cartesia STT.

See https://docs.cartesia.ai/use-the-api/stt/languages.
"""

from __future__ import annotations

from collections.abc import Iterable

from livekit.agents import LanguageCode

INK_2_LANGUAGES = frozenset({"en", "es", "fr", "hi", "ja"})
"""Base language codes that ``ink-2`` transcribes."""

INK_PREVIEW_LANGUAGES = frozenset(
    {
        "ar",
        "bg",
        "bn",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "es",
        "fi",
        "fr",
        "gu",
        "he",
        "hi",
        "hu",
        "id",
        "it",
        "ja",
        "ka",
        "kn",
        "ko",
        "ml",
        "mr",
        "ms",
        "nl",
        "no",
        "or",
        "pa",
        "pl",
        "pt",
        "ro",
        "ru",
        "sk",
        "sv",
        "ta",
        "te",
        "th",
        "tl",
        "tr",
        "uk",
        "ur",
        "vi",
        "yue",
        "zh",
    }
)
"""Base language codes that ``ink-preview`` transcribes."""

MAX_LANGUAGE_HINTS = 6
"""Most distinct language hints Cartesia accepts on one connection."""

# codes that ask for detection instead of naming a language
_NON_SPECIFIC_LANGUAGE_CODES = frozenset({"auto", "multi"})


def is_whisper_model(model: str) -> bool:
    return str(model).startswith("ink-whisper")


def accepts_language_hints(model: str) -> bool:
    """Whether to send language hints to this model.

    ``ink-2`` rejects hints, and ``ink-whisper`` uses a different endpoint. Every other
    turn-detecting model receives them.
    """
    return not is_whisper_model(model) and model != "ink-2"


def returns_words(model: str) -> bool:
    """Whether this model is known to return word timestamps."""
    return model == "ink-preview" or is_whisper_model(model)


def is_specific_language(language: LanguageCode | None) -> bool:
    return language is not None and language.language not in _NON_SPECIFIC_LANGUAGE_CODES


def supported_languages(model: str) -> frozenset[str] | None:
    """Base codes the model transcribes, or ``None`` when the plugin does not know."""
    if model == "ink-2":
        return INK_2_LANGUAGES
    if model == "ink-preview":
        return INK_PREVIEW_LANGUAGES
    return None


def supports_language(model: str, language: LanguageCode) -> bool:
    supported = supported_languages(model)
    return supported is None or language.language in supported


def select_model(*, language: LanguageCode | None, language_hint: list[str] | None) -> str:
    """Pick a model when the developer does not name one.

    The first matching rule wins:

    1. Nonempty language hints: ``ink-preview``.
    2. No specific language, or a language ``ink-2`` transcribes: ``ink-2``.
    3. A language ``ink-preview`` transcribes: ``ink-preview``.
    4. Any other language: ``ink-whisper``.
    """
    if language_hint:
        return "ink-preview"
    if not is_specific_language(language):
        return "ink-2"
    assert language is not None
    if language.language in INK_2_LANGUAGES:
        return "ink-2"
    if language.language in INK_PREVIEW_LANGUAGES:
        return "ink-preview"
    return "ink-whisper"


def normalize_language_hints(language_hint: Iterable[str], *, model: str) -> list[str]:
    """Return distinct base codes in order, for example ``["es-AR", "en", "es"]`` → ``["es", "en"]``.

    Raises:
        ValueError: If there are more than :data:`MAX_LANGUAGE_HINTS` distinct codes, or if
            ``model`` is ``ink-preview`` and a code is not one of its languages.
    """
    if isinstance(language_hint, str):
        raise ValueError("language_hint must be a list of language codes, not a string")

    codes: list[str] = []
    for hint in language_hint:
        code = LanguageCode(hint).language
        if code not in codes:
            codes.append(code)

    if len(codes) > MAX_LANGUAGE_HINTS:
        raise ValueError(
            f"Cartesia STT accepts at most {MAX_LANGUAGE_HINTS} language hints, got {len(codes)}"
        )

    if model == "ink-preview":
        unsupported = [code for code in codes if code not in INK_PREVIEW_LANGUAGES]
        if unsupported:
            raise ValueError(
                f"ink-preview does not support these language hints: {', '.join(unsupported)}."
                " See https://docs.cartesia.ai/use-the-api/stt/languages"
            )

    return codes


def effective_language_hints(
    *, model: str, language_hint: list[str] | None, language: LanguageCode | None
) -> list[str]:
    """The hints to send.

    Explicit hints win, on every model that accepts hints. Otherwise ``ink-preview`` uses a
    specific, supported ``language`` as a single hint. Other models, including pinned
    snapshots, get no hint from ``language``, because some of them reject hints.
    """
    if not accepts_language_hints(model):
        return []
    if language_hint is not None:
        return list(language_hint)
    if (
        model == "ink-preview"
        and language is not None
        and is_specific_language(language)
        and supports_language(model, language)
    ):
        return [language.language]
    return []
