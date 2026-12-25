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
"""Tell which lip model fits what the agent says.

The face's lips are computed in the visitor's browser by a small speech model
trained for one language. The MeshLite web SDK has one model each for English,
French and Mandarin Chinese. This is the same rule the SDK applies to the
subtitles of its own managed voice, so both paths switch at the same moment.
"""

from __future__ import annotations

import re
import unicodedata

from livekit.agents import LanguageCode

MESHLITE_LANGUAGES = ("en", "fr", "zh-CN")
"""Language codes the MeshLite web SDK has a lip model for."""

_FRENCH_WORDS = frozenset(
    "le la les des du de un une et est sont je tu il elle nous vous ils elles ce cette ces "
    "que qui ne pas pour dans avec sur au aux mais ou donc tres bien oui non merci bonjour "
    "c'est j'ai".split()
)
_ENGLISH_WORDS = frozenset(
    "the an and is are was were i you he she we they it this that these to of in for with "
    "not but or so very well yes thanks hello what how can will".split()
)
_HAN = re.compile("[㐀-鿿]")
_ACCENTS = re.compile("[éèêàâùûçôîïë]", re.IGNORECASE)
_WORDS = re.compile("[a-z']+")


def lip_language_of(language: str) -> str:
    """Return the lip-model code for a language in any common format.

    Args:
        language: A language name or code (``"french"``, ``"en-US"``, ``"zh"``).

    Raises:
        ValueError: If MeshLite has no lip model for this language.
    """
    tag = LanguageCode(language)
    # "zh-yue" names Cantonese, like "yue": the Chinese lip model is Mandarin.
    variety = tag.split("-")[1:2]
    other_chinese = (
        tag.language == "zh" and variety and len(variety[0]) == 3 and variety[0] != "CMN"
    )
    if not other_chinese:
        for code in MESHLITE_LANGUAGES:
            if LanguageCode(code).language == tag.language:
                return code
    raise ValueError(f"language must be one of {', '.join(MESHLITE_LANGUAGES)}, got {language!r}")


def spoken_language_of(text: str) -> str | None:
    """Return the lip-model code of the language a text is written in, if it is clear.

    Args:
        text: What the agent said in one reply.

    Returns:
        ``"zh-CN"``, ``"fr"`` or ``"en"``, or ``None`` while the text is too short or
        mixed to tell (fewer than four telling words, or no two-to-one majority).

    Examples:
        >>> spoken_language_of("Bonjour, je suis content de vous aider.")
        'fr'
        >>> spoken_language_of("Hello, I am happy to help you with this.")
        'en'
    """
    han = len(_HAN.findall(text))
    letters = sum(1 for char in text if char.isalpha())
    if han >= 4 and han > letters * 0.3:
        return "zh-CN"
    french = len(_ACCENTS.findall(text)) * 0.5
    english = 0
    plain = "".join(
        char
        for char in unicodedata.normalize("NFD", text.lower())
        if not unicodedata.combining(char)
    )
    for word in _WORDS.findall(plain):
        if word in _FRENCH_WORDS:
            french += 1
        elif word in _ENGLISH_WORDS:
            english += 1
    if french + english < 4:
        return None
    if french >= 2 * english:
        return "fr"
    if english >= 2 * french:
        return "en"
    return None
