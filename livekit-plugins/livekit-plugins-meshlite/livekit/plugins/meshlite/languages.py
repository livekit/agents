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

"""Tell the page when the agent changes language, so the lips follow.

An agent can speak any language.
"""

from __future__ import annotations

import re
import unicodedata

from livekit.agents import LanguageCode

MESHLITE_LANGUAGES = ("en", "fr", "zh-CN")
"""Language codes sent to the page."""

_LANGUAGE_CODE = re.compile("[a-z]{2,3}")
_SUBTAG = re.compile("[A-Za-z0-9]{1,8}")


def lip_language_of(language: str) -> str | None:
    """Return the code sent to the page for a language in any common format.

    Args:
        language: A language name or code (``"french"``, ``"en-US"``, ``"zh"``).

    Returns:
        The code to send, or ``None`` when the lips stay as they are. The face
        speaks the language in both cases.

    Raises:
        ValueError: If the value is not a language name or code.
    """
    tag = LanguageCode(language)
    if not _LANGUAGE_CODE.fullmatch(tag.language) or not all(
        _SUBTAG.fullmatch(part) for part in tag.split("-")
    ):
        raise ValueError(f'language must be a language code such as "en" or "es", got {language!r}')
    # "zh-yue" names Cantonese, like "yue", not Mandarin.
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


# Common words, written without accents. The MeshLite plugin for Pipecat uses the same rule.
_FRENCH_WORDS = frozenset(
    """
    ai alors apres au aujourd'hui aussi aux avait avant avec avez avoir avons beaucoup
    besoin bien bienvenu bienvenue bienvenues bienvenus bonjour bonsoir c'est c'etait ce
    cela ces cet cette chez combien comme commencer commencons comment crois d'accord d'un
    d'une dans de demain demandez depuis des deux donc du elle elles en enchante enchantee
    enchantees enchantes encore est et etait ete etes etre faire fait faut fois heures ici
    il ils j'ai jamais je jour jours l'a l'ai l'appareil l'on la le les leur leurs lui m'a
    m'appelle ma mais maison meme merci mes moi moins mon n'a n'ai n'est n'y ne non nos
    notre nous ont ou oui par parler parlez pas personne peu peut peux plait plus pour
    pourquoi pouvez puis qu'elle qu'est qu'il quand que quel quelle quelles quelque
    quelques quels qui quoi rien s'est s'il sa sais salut sans se sera ses si soit sommes
    son sont souhaite sous souvent suis sur t'ecoute ta tes toi ton toujours tous tout
    toute toutes tres trois trop tu un une vais veut veux viens vient voici voila vos
    votre voudrais voulez vous y
    """.split()
)
_ENGLISH_WORDS = frozenset(
    """
    about an and are at be been but can could did do does don't for from get good got
    great had has have he hello help her here hi his how i i'm if in is it it's just know
    let let's like more much my need not now of okay one or our out please shall she
    should so some speak sure take tell than thank thanks that the their them then there
    these they this those to today up very want was we welcome well were what when where
    which who why will with would yes you your
    """.split()
)
# French or English words that other languages also write ("la", "que", "in", "was"): on
# their own they do not show that a text is French or English.
_SHARED_WORDS = frozenset(
    """
    ai an are be bien ces d'un de des do du en et had has he i il in is je la le les lui
    ma mais mes mon ne non nos of ou par plus que quel quelle qui sa se sera si so son sur
    sure ta toute tres tu un vos was we will y
    """.split()
)
# Common words of other languages that could pass for French or English.
_OTHER_WORDS = frozenset(
    """
    al alla amb anche ao aquest aquesta aqui auf bij che ciao com como con cu cual cuando
    da dal das dat dei del della delle dem den der deze di din dos e een ein eine el els
    em esta estan este eu foi fur gli gracias grazie ha hay hebben heeft het ho hola ich
    ik im isso ist kun kunt las lo los maar mas mi mit molto muy naar nao nel nicht niet o
    obrigado ola ons onze op os para pela pelo pentru per pero piu por puede puedes questa
    questo quiero sei ser seu seva sie sono su sua sunt sus tambem ti tiene um uma una und
    uw voce von voor wie wij wir zijn zu czy deg dig er jeg jest og til vi
    """.split()
)
_HAN = re.compile("[㐀-鿿]")
# Not the middle dot "・" (U+30FB): Chinese also writes it in foreign names.
_KANA = re.compile("[\u3040-\u30fa\u30fd-\u30ff]")
_ACCENTS = re.compile("[éèêàâùûçôîïë]", re.IGNORECASE)
# Letters and marks that neither French nor English uses ("ñ", "ß", "ã", "¿").
_OTHER_LETTERS = re.compile(r"[^\W\d_a-zàâæçéèêëîïôœùûüÿ²³½¼¾ªº]|[¿¡]", re.IGNORECASE)
_WORDS = re.compile("[a-z']+")
# "AI" in capitals is the English abbreviation (French writes "IA"), and "AI Plus" a product
# name. Not the "AI" of "J'AI" in a French text in capitals.
_AI = re.compile(r"(?<![\w'])AI(?: Plus)?\b")
# "plus" alone is also English and a product name ("ChatGPT Plus"). Here it is French: "ne ...
# plus", "le plus", "plus que", "plus de 100". In capitals too, but "Plus" with one capital
# only at the start of a sentence. "Un plus de 100 euros" is Spanish.
_PLUS = r"(?:plus|PLUS|(?:(?<=^)|(?<=[.!?] ))Plus)\b"
_FRENCH_PLUS = re.compile(
    rf"\b(?i:ne |n')(?:[\w']+ ){{1,3}}{_PLUS}"
    rf"|\b(?i:les?|la|de|en|non|est|sont|et|ou) {_PLUS}"
    rf"|\b(?i:a|ai|as|avez|avons|ont) {_PLUS} (?i:des?)\b"
    rf"|{_PLUS} (?i:que\b|d'|qu')"
    rf"|(?<!\b[Uu][Nn] ){_PLUS} (?i:de) \d"
)


def spoken_language_of(text: str) -> str | None:
    """Return the code of the language a text is written in, if it is clear.

    Args:
        text: What the agent said in one reply.

    Returns:
        ``"zh-CN"``, ``"fr"`` or ``"en"``, or ``None`` when it is not sure: the text is too
        short (fewer than four telling words), mixed (no two-to-one majority), has no word
        that only French or only English uses, or looks like another language. A French or
        English name in a text of another language can still tip the answer.

    Examples:
        >>> spoken_language_of("Bonjour, je suis content de vous aider.")
        'fr'
        >>> spoken_language_of("Hello, I am happy to help you with this.")
        'en'
        >>> spoken_language_of("La entrega es gratis y el pedido llega de lunes a viernes.")
    """
    text = _AI.sub(" ", text.replace("\u2019", "'"))
    if _KANA.search(text):
        return None  # Japanese, even when most of the text is Han characters
    han = len(_HAN.findall(text))
    letters = sum(1 for char in text if char.isalpha())
    if han >= 4 and han > letters * 0.3:
        return "zh-CN"
    french = len(_ACCENTS.findall(text)) * 0.5
    english = 0
    french_words = set()
    french_only = 1 if _FRENCH_PLUS.search(text) else 0
    english_only = 0
    # Once for each word: one foreign name does not outweigh a clear sentence.
    other = sum(1 for word in text.split() if _OTHER_LETTERS.search(word))
    plain = "".join(
        char
        for char in unicodedata.normalize("NFD", text.lower())
        if not unicodedata.combining(char)
    )
    for word in _WORDS.findall(plain):
        # Only French shortens "je" and "que" ("j'arrive", "qu'une").
        if word in _FRENCH_WORDS or word.startswith(("j'", "qu'")):
            french += 1
            french_words.add(word)
            french_only += word not in _SHARED_WORDS
        elif word in _ENGLISH_WORDS:
            english += 1
            english_only += word not in _SHARED_WORDS
        elif word in _OTHER_WORDS:
            other += 1
    if french + english < 4 or max(french, english) < 3 * other:
        return None
    if french >= 2 * english:
        # One word said many times ("add a comment, edit a comment") proves nothing.
        return "fr" if french_only and len(french_words) > 1 else None
    if english >= 2 * french:
        return "en" if english_only else None
    return None
