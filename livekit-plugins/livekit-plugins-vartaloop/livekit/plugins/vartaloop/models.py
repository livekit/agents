from typing import Literal

STTLanguages = Literal["hi", "en", "auto"]
"""Language of the speech: ``hi`` Hindi and Hinglish, ``en`` English, ``auto`` whichever is spoken."""

STTScripts = Literal["native", "roman", "deva"]
"""How a transcript is written: ``native`` Hindi in Devanagari and English in Latin letters,
``roman`` everything in Latin letters, ``deva`` everything in Devanagari."""

STTExpect = Literal["free", "digits", "amount", "date", "time"]
"""What the user is asked for, which decides how numbers are written."""

TTSVoices = Literal[
    "saanvi",
    "sahil",
    "meera",
    "mahesh",
    "ananya",
    "arjun",
    "kiara",
    "kevin",
    "hx6_bela",
    "hx6_sahil",
]
"""A few of the voice ids. ``GET /v1/voices`` on the API lists every voice of the key with its
language, gender and the expressions it carries; any id from that list is accepted."""

TTSExpressions = Literal["neutral", "excited", "sad", "whisper"]
"""Expression of the delivery (the API's ``style`` field). ``neutral`` sends nothing and plays the
voice as is. A voice without the requested expression plays neutral; any other name is refused."""

TTSDigits = Literal["auto", "hi", "mixed", "en"]
"""How digits are read in Hinglish text: ``hi`` Hindi number words, ``mixed`` codes/OTPs/phones in
English digit names with amounts in Hindi, ``en`` English number words with Indian grouping,
``auto`` picks ``en`` when the text has Latin words and ``hi`` otherwise. English voices ignore it."""

TTSProfiles = Literal["default", "telephony"]
"""Output chain profile. ``telephony`` adds a 300 Hz high-pass, a presence lift and a de-esser tuned
for 8 kHz mu-law / PSTN delivery."""

TTSRomanHindi = Literal["auto", "off"]
"""Typed Roman Hindi: ``auto`` (server default) reads "aapka order kal aayega" as Hindi, ``off``
reads Latin words as written."""
