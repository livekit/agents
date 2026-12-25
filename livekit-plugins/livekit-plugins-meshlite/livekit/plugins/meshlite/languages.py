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
French and Mandarin Chinese. An agent can speak any other language: the face then
keeps the lip model it has.
"""

from __future__ import annotations

import re
import unicodedata

from livekit.agents import LanguageCode

MESHLITE_LANGUAGES = ("en", "fr", "zh-CN")
"""Language codes the MeshLite web SDK has a lip model for."""

# Common words, without accents.
_FRENCH_WORDS = frozenset(
    """
    au aussi aux avec avez avons bien bonjour c'est c'etait ce ces cet cette chez comme
    comment d'accord dans de des donc du elle elles en est et etre fait il ils j'ai je l'on
    la le les leur leurs ma mais merci mes mon n'est ne non nos notre nous ont ou oui pas
    peut peux pour pouvez puis qu'elle qu'il quand que quel quelle qui s'il sa sans se sera
    ses si sont sur tous tout toute tres tu un une vos votre voulez vous y
    """.split()
)
_ENGLISH_WORDS = frozenset(
    """
    about an and are at be been but can do does for from has have he hello here how i if in
    is it my not of or our she so thanks that the there these they this to very was we well
    were what when which will with would yes you your
    """.split()
)
# French words that other languages also write (Spanish, Portuguese, Italian, Catalan,
# Dutch): on their own they do not show that a text is French.
_SHARED_WORDS = frozenset(
    """
    bien ces de des en il je la le les ma mais mes ne non ont ou que qui sa se sera si sur
    toute tres tu un y
    """.split()
)
# Common words of languages without a lip model that could pass for French or English.
_OTHER_WORDS = frozenset(
    """
    al alla amb anche ao aquest aquesta aqui auf bij che ciao com como con cu cual cuando da
    dal das dat dei del della delle dem den der deze di din dos e een ein eine el els em
    esta estan este eu foi fur gli gracias grazie ha hay hebben heeft het ho hola ich ik im
    isso ist kun kunt las lo los maar mas mi mit molto muy naar nao nel nicht niet o
    obrigado ola ons onze op os para pela pelo pentru per pero piu por puede puedes questa
    questo quiero sei ser seu seva sie sono su sua sunt sus tambem ti tiene um uma una und
    uw voce von voor wie wij wir zijn zu
    """.split()
)
_LANGUAGE_CODE = re.compile("[a-z]{2,3}")
_HAN = re.compile("[㐀-鿿]")
_KANA = re.compile("[\u3040-\u30ff]")
_ACCENTS = re.compile("[éèêàâùûçôîïë]", re.IGNORECASE)
# Letters and marks that neither French nor English uses ("ñ", "ß", "ã", "¿").
_OTHER_LETTERS = re.compile(r"[^\W\d_a-zàâæçéèêëîïôœùûüÿ]|[¿¡]", re.IGNORECASE)
_WORDS = re.compile("[a-z']+")


def lip_language_of(language: str) -> str | None:
    """Return the lip-model code for a language in any common format.

    Args:
        language: A language name or code (``"french"``, ``"en-US"``, ``"zh"``).

    Returns:
        ``"en"``, ``"fr"`` or ``"zh-CN"``, or ``None`` for a language without its
        own lip model (``"es"``, ``"yue"``): the face still speaks it.

    Raises:
        ValueError: If the value is not a language name or code.
    """
    tag = LanguageCode(language)
    if not _LANGUAGE_CODE.fullmatch(tag.language):
        raise ValueError(f'language must be a language code such as "en" or "es", got {language!r}')
    # "zh-yue" names Cantonese, like "yue": the Chinese lip model is Mandarin.
    # Three letters are a variety; three digits ("cmn-142") are a region.
    variety = tag.split("-")[1:2]
    if (
        tag.language == "zh"
        and variety
        and len(variety[0]) == 3
        and variety[0].isalpha()
        and variety[0] != "CMN"
    ):
        return None
    for code in MESHLITE_LANGUAGES:
        if LanguageCode(code).language == tag.language:
            return code
    return None


def spoken_language_of(text: str) -> str | None:
    """Return the lip-model code of the language a text is written in, if it is clear.

    Args:
        text: What the agent said in one reply.

    Returns:
        ``"zh-CN"``, ``"fr"`` or ``"en"``, or ``None`` when the text is too short or
        mixed to tell (fewer than four telling words, or no two-to-one majority) or
        looks like another language.

    Examples:
        >>> spoken_language_of("Bonjour, je suis content de vous aider.")
        'fr'
        >>> spoken_language_of("Hello, I am happy to help you with this.")
        'en'
    """
    text = text.replace("\u2019", "'")
    if _KANA.search(text):
        return None  # Japanese, even when most of the text is Han characters
    han = len(_HAN.findall(text))
    letters = sum(1 for char in text if char.isalpha())
    if han >= 4 and han > letters * 0.3:
        return "zh-CN"
    french = len(_ACCENTS.findall(text)) * 0.5
    french_only = 0
    english = 0
    other = len(_OTHER_LETTERS.findall(text))
    plain = "".join(
        char
        for char in unicodedata.normalize("NFD", text.lower())
        if not unicodedata.combining(char)
    )
    for word in _WORDS.findall(plain):
        if word in _FRENCH_WORDS:
            french += 1
            french_only += word not in _SHARED_WORDS
        elif word in _ENGLISH_WORDS:
            english += 1
        elif word in _OTHER_WORDS:
            other += 1
    if french + english < 4 or max(french, english) < 3 * other:
        return None
    if french >= 2 * english:
        return "fr" if french_only else None
    if english >= 2 * french:
        return "en"
    return None
