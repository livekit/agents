import asyncio
import functools

import pytest

from livekit.agents import tokenize
from livekit.agents.tokenize import basic, blingfire, token_stream
from livekit.agents.tokenize._basic_paragraph import split_paragraphs
from livekit.agents.tokenize._basic_sent import split_sentences
from livekit.plugins import nltk

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]

# Download the punkt tokenizer, will only download if not already present
nltk.NltkPlugin().download_files()

TEXT = (
    "Hi! "
    "LiveKit is a platform for live audio and video applications and services. \n\n"
    "R.T.C stands for Real-Time Communication... again R.T.C. "
    "Mr. Theo is testing the sentence tokenizer. "
    "\nThis is a test. Another test. "
    "A short sentence.\n"
    "A longer sentence that is longer than the previous sentence. "
    "f(x) = x * 2.54 + 42. "
    "Hey!\n Hi! Hello! "
    "\n\n"
    "This is a sentence. 这是一个中文句子。これは日本語の文章です。"
    "你好！LiveKit是一个直播音频和视频应用程序和服务的平台。"
    "\nThis is a sentence contains   consecutive spaces."
)

EXPECTED_MIN_20 = [
    "Hi! LiveKit is a platform for live audio and video applications and services.",
    "R.T.C stands for Real-Time Communication... again R.T.C.",
    "Mr. Theo is testing the sentence tokenizer.",
    "This is a test. Another test.",
    "A short sentence. A longer sentence that is longer than the previous sentence.",
    "f(x) = x * 2.54 + 42.",
    "Hey! Hi! Hello! This is a sentence.",
    "这是一个中文句子。 これは日本語の文章です。",
    "你好！ LiveKit是一个直播音频和视频应用程序和服务的平台。",
    "This is a sentence contains   consecutive spaces.",
]

EXPECTED_MIN_20_RETAIN_FORMAT = [
    "Hi! LiveKit is a platform for live audio and video applications and services.",
    " \n\nR.T.C stands for Real-Time Communication... again R.T.C.",
    " Mr. Theo is testing the sentence tokenizer.",
    " \nThis is a test. Another test.",
    " A short sentence.\nA longer sentence that is longer than the previous sentence.",
    " f(x) = x * 2.54 + 42.",
    " Hey!\n Hi! Hello! \n\nThis is a sentence.",
    " 这是一个中文句子。これは日本語の文章です。",
    "你好！LiveKit是一个直播音频和视频应用程序和服务的平台。",
    "\nThis is a sentence contains   consecutive spaces.",
]

EXPECTED_MIN_20_NLTK = [
    "Hi! LiveKit is a platform for live audio and video applications and services.",
    "R.T.C stands for Real-Time Communication... again R.T.C.",
    "Mr. Theo is testing the sentence tokenizer.",
    "This is a test. Another test.",
    "A short sentence. A longer sentence that is longer than the previous sentence.",
    "f(x) = x * 2.54 + 42.",
    "Hey! Hi! Hello! This is a sentence.",
    # nltk does not support character-based languages like CJK
    "这是一个中文句子。これは日本語の文章です。你好！LiveKit是一个直播音频和视频应用程序和服务的平台。\nThis is a sentence contains   consecutive spaces.",  # noqa: E501
]

EXPECTED_MIN_20_BLINGFIRE = [
    "Hi! LiveKit is a platform for live audio and video applications and services.",
    "R.T.C stands for Real-Time Communication... again R.T.C. Mr. Theo is testing the sentence tokenizer.",
    "This is a test. Another test.",
    "A short sentence. A longer sentence that is longer than the previous sentence. f(x) = x * 2.54 + 42.",
    "Hey! Hi! Hello! This is a sentence.",
    "这是一个中文句子。これは日本語の文章です。",
    "你好！LiveKit是一个直播音频和视频应用程序和服务的平台。",
    "This is a sentence contains   consecutive spaces.",
]


SENT_TOKENIZERS = [
    (nltk.SentenceTokenizer(min_sentence_len=20), EXPECTED_MIN_20_NLTK),
    (basic.SentenceTokenizer(min_sentence_len=20), EXPECTED_MIN_20),
    (
        basic.SentenceTokenizer(min_sentence_len=20, retain_format=True),
        EXPECTED_MIN_20_RETAIN_FORMAT,
    ),
    (blingfire.SentenceTokenizer(min_sentence_len=20), EXPECTED_MIN_20_BLINGFIRE),
]


@pytest.mark.parametrize("tokenizer, expected", SENT_TOKENIZERS)
def test_sent_tokenizer(tokenizer: tokenize.SentenceTokenizer, expected: list[str]):
    segmented = tokenizer.tokenize(text=TEXT)
    print(segmented)
    for i, segment in enumerate(expected):
        assert segment == segmented[i]


@pytest.mark.parametrize("tokenizer, expected", SENT_TOKENIZERS)
async def test_streamed_sent_tokenizer(tokenizer: tokenize.SentenceTokenizer, expected: list[str]):
    # divide text by chunks of arbitrary length (1-4)
    pattern = [1, 2, 4]
    text = TEXT
    chunks = []
    pattern_iter = iter(pattern * (len(text) // sum(pattern) + 1))

    for chunk_size in pattern_iter:
        if not text:
            break
        chunks.append(text[:chunk_size])
        text = text[chunk_size:]

    stream = tokenizer.stream()
    for chunk in chunks:
        stream.push_text(chunk)

    stream.end_input()

    for i in range(len(expected)):
        ev = await stream.__anext__()
        assert ev.token == expected[i]


MULTILINGUAL_SENT_CASES = [
    # Arabic question mark
    (
        "هل تريد حجز موعد غداً؟ لدينا مواعيد متاحة في الصباح.",
        ["هل تريد حجز موعد غداً؟", "لدينا مواعيد متاحة في الصباح."],
    ),
    # Urdu full stop
    ("آپ کیسے ہیں۔ میں ٹھیک ہوں۔", ["آپ کیسے ہیں۔", "میں ٹھیک ہوں۔"]),
    # Devanagari danda (Hindi)
    ("आप कैसे हैं। मैं ठीक हूँ। धन्यवाद", ["आप कैसे हैं।", "मैं ठीक हूँ।", "धन्यवाद"]),
    # Devanagari double danda
    ("श्लोक एक॥ श्लोक दो॥", ["श्लोक एक॥", "श्लोक दो॥"]),
    # Bengali also uses the danda
    ("আপনি কেমন আছেন। আমি ভালো আছি।", ["আপনি কেমন আছেন।", "আমি ভালো আছি।"]),
    # the closing quote stays with the sentence it ends
    ("वह बोली “मैं ठीक हूँ।” अगला वाक्य।", ["वह बोली “मैं ठीक हूँ।”", "अगला वाक्य।"]),
]


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(min_sentence_len=1), blingfire.SentenceTokenizer(min_sentence_len=1)],
)
@pytest.mark.parametrize("text, expected", MULTILINGUAL_SENT_CASES)
def test_sent_tokenizer_non_latin_terminators(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
):
    assert tokenizer.tokenize(text=text) == expected


TERMINATOR_RUN_CASES = [
    ("Really?! Yes it is.", ["Really?!", "Yes it is."]),
    ("Wow!!! That was great.", ["Wow!!!", "That was great."]),
    ("What?? No way.", ["What??", "No way."]),
    ('She asked "really?!" and left.', ['She asked "really?!"', "and left."]),
]


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(min_sentence_len=1), blingfire.SentenceTokenizer(min_sentence_len=1)],
)
@pytest.mark.parametrize("text, expected", TERMINATOR_RUN_CASES)
def test_sent_tokenizer_terminator_runs(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
):
    assert tokenizer.tokenize(text=text) == expected


def test_basic_sent_tokenizer_keeps_terminator_runs_unspaced():
    # with the default min_sentence_len the pieces were merged back with spaces
    text = "That is amazing!!! I cannot believe it happened today."
    assert basic.SentenceTokenizer().tokenize(text=text) == [
        "That is amazing!!! I cannot believe it happened today."
    ]


async def test_streamed_sent_tokenizer_emits_hindi_before_end_of_input():
    # the first sentence must reach TTS while the LLM is still generating
    stream = blingfire.SentenceTokenizer().stream()
    for word in "आप कैसे हैं, आज का दिन कैसा रहा। मैं ठीक हूँ, धन्यवाद आपका".split(" "):
        stream.push_text(word + " ")

    ev = await asyncio.wait_for(stream.__anext__(), timeout=1.0)
    assert ev.token == "आप कैसे हैं, आज का दिन कैसा रहा।"
    await stream.aclose()


WORDS_TEXT = "This is a test. Blabla another test! multiple consecutive spaces:     done"
WORDS_EXPECTED = [
    "This",
    "is",
    "a",
    "test",
    "Blabla",
    "another",
    "test",
    "multiple",
    "consecutive",
    "spaces",
    "done",
]

WORD_TOKENIZERS = [basic.WordTokenizer()]


@pytest.mark.parametrize("tokenizer", WORD_TOKENIZERS)
def test_word_tokenizer(tokenizer: tokenize.WordTokenizer):
    tokens = tokenizer.tokenize(text=WORDS_TEXT)
    for i, token in enumerate(WORDS_EXPECTED):
        assert token == tokens[i]


@pytest.mark.parametrize("tokenizer", WORD_TOKENIZERS)
async def test_streamed_word_tokenizer(tokenizer: tokenize.WordTokenizer):
    # divide text by chunks of arbitrary length (1-4)
    pattern = [1, 2, 4]
    text = WORDS_TEXT
    chunks = []
    pattern_iter = iter(pattern * (len(text) // sum(pattern) + 1))

    for chunk_size in pattern_iter:
        if not text:
            break
        chunks.append(text[:chunk_size])
        text = text[chunk_size:]

    stream = tokenizer.stream()
    for chunk in chunks:
        stream.push_text(chunk)

    stream.end_input()

    for i in range(len(WORDS_EXPECTED)):
        ev = await stream.__anext__()
        assert ev.token == WORDS_EXPECTED[i]


WORDS_PUNCT_TEXT = (
    'This is <phoneme alphabet="cmu-arpabet" ph="AE K CH UW AH L IY">actually</phoneme> tricky to handle.'  # noqa: E501
    "这是一个中文句子。 これは日本語の文章です。"
)

WORDS_PUNCT_EXPECTED = [
    "This",
    "is",
    "<phoneme",
    'alphabet="cmu-arpabet"',
    'ph="AE',
    "K",
    "CH",
    "UW",
    "AH",
    "L",
    'IY">actually</phoneme>',
    "tricky",
    "to",
    "handle.",
    "这",
    "是",
    "一",
    "个",
    "中",
    "文",
    "句",
    "子",
    "。",
    "こ",
    "れ",
    "は",
    "日",
    "本",
    "語",
    "の",
    "文",
    "章",
    "で",
    "す",
    "。",
]

WORD_PUNCT_TOKENIZERS = [basic.WordTokenizer(ignore_punctuation=False, split_character=True)]


@pytest.mark.parametrize("tokenizer", WORD_PUNCT_TOKENIZERS)
def test_punct_word_tokenizer(tokenizer: tokenize.WordTokenizer):
    tokens = tokenizer.tokenize(text=WORDS_PUNCT_TEXT)
    for i, token in enumerate(WORDS_PUNCT_EXPECTED):
        assert token == tokens[i]


@pytest.mark.parametrize("tokenizer", WORD_PUNCT_TOKENIZERS)
async def test_streamed_punct_word_tokenizer(tokenizer: tokenize.WordTokenizer):
    # divide text by chunks of arbitrary length (1-4)
    pattern = [1, 2, 4]
    text = WORDS_PUNCT_TEXT
    chunks = []
    pattern_iter = iter(pattern * (len(text) // sum(pattern) + 1))

    for chunk_size in pattern_iter:
        if not text:
            break
        chunks.append(text[:chunk_size])
        text = text[chunk_size:]

    stream = tokenizer.stream()
    for chunk in chunks:
        stream.push_text(chunk)

    stream.end_input()

    for i in range(len(WORDS_PUNCT_EXPECTED)):
        ev = await stream.__anext__()
        assert ev.token == WORDS_PUNCT_EXPECTED[i]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("مرحبا، كيف حالك؟", ["مرحبا", "كيف", "حالك"]),  # Arabic comma and question mark
        ("تم الحجز؛ شكراً", ["تم", "الحجز", "شكراً"]),  # Arabic semicolon
        ("آپ کیسے ہیں۔", ["آپ", "کیسے", "ہیں"]),  # Urdu full stop
        ("आप कैसे हैं।", ["आप", "कैसे", "हैं"]),  # Devanagari danda
        ("你好，我很好。", ["你", "好", "我", "很", "好"]),  # fullwidth CJK punctuation
    ],
)
def test_word_tokenizer_ignores_non_ascii_punctuation(text: str, expected: list[str]):
    tokenizer = basic.WordTokenizer(ignore_punctuation=True, split_character=True)
    assert tokenizer.tokenize(text=text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("好的，我可以帮您。需要提醒吗？", ["好的，", "我可以帮您。", "需要提醒吗？"]),
        ("はい、できます。", ["はい、", "できます。"]),
        ("「はい」。わかりました。", ["「はい」。", "わかりました。"]),
        # spaces still split, and a mark followed by a space adds no empty word
        (
            "LiveKit是一个平台， 用于 voice agents",
            ["LiveKit是一个平台，", "用于", "voice", "agents"],
        ),
        # a full-width number keeps its separators, and a sentence ending in one still ends
        (
            "お会計は１，０００。会議は１０：３０から。",
            ["お会計は１，０００。", "会議は１０：３０から。"],
        ),
        # a mark that doesn't follow CJK text, e.g. in an SSML attribute, doesn't end a
        # word, since ElevenLabs rejoins the words of a tag with spaces
        (
            'Say <phoneme alphabet="ipa" ph="ni，hao">hello</phoneme>',
            ["Say", "<phoneme", 'alphabet="ipa"', 'ph="ni，hao">hello</phoneme>'],
        ),
    ],
)
def test_word_tokenizer_splits_cjk_at_clause_punctuation(text: str, expected: list[str]):
    tokenizer = basic.WordTokenizer(ignore_punctuation=False)
    assert tokenizer.tokenize(text=text) == expected


async def test_streamed_word_tokenizer_releases_cjk_before_end_of_input():
    # TTS plugins such as Deepgram send the LLM text through this stream. A CJK reply has
    # no spaces, so it used to come out only once the whole reply had arrived
    stream = basic.WordTokenizer(ignore_punctuation=False).stream()
    stream.push_text("好的，我可以")
    first = await asyncio.wait_for(anext(stream), timeout=1)
    assert first.token == "好的，"
    stream.end_input()
    assert [ev.token async for ev in stream] == ["我可以"]


HYPHENATOR_TEXT = [
    "Segment",
    "expected",
    "communication",
    "window",
    "welcome",
    "bedroom",
]

HYPHENATOR_EXPECTED = [
    ["Seg", "ment"],
    ["ex", "pect", "ed"],
    ["com", "mu", "ni", "ca", "tion"],
    ["win", "dow"],
    ["wel", "come"],
    ["bed", "room"],
]


def test_hyphenate_word():
    for i, word in enumerate(HYPHENATOR_TEXT):
        hyphenated = basic.hyphenate_word(word)
        assert hyphenated == HYPHENATOR_EXPECTED[i]


REPLACE_TEXT = (
    "This is a test. Hello world, I'm creating this agents..     framework. Once again "
    "framework.  A.B.C"
)
REPLACE_EXPECTED = (
    "This is a test. Hello universe, I'm creating this assistants..     library. twice again "
    "library.  A.B.C.D"
)

REPLACE_REPLACEMENTS = {
    "world": "universe",
    "framework": "library",
    "a.b.c": "A.B.C.D",
    "once": "twice",
    "agents": "assistants",
}


def test_replace_words():
    replaced = tokenize.utils.replace_words(text=REPLACE_TEXT, replacements=REPLACE_REPLACEMENTS)
    assert replaced == REPLACE_EXPECTED


@pytest.mark.parametrize(
    "text, replacements, expected",
    [
        ("مرحبا، كيف حالك؟", {"مرحبا": "أهلاً", "حالك": "أحوالك"}, "أهلاً، كيف أحوالك؟"),
        ("नमस्ते। आप कैसे हैं", {"नमस्ते": "नमस्कार"}, "नमस्कार। आप कैसे हैं"),
        # a key that ends in punctuation still matches as a whole word
        ("ג׳ שלום", {"ג׳": "ד׳"}, "ד׳ שלום"),
        # ...and keeps any punctuation that follows it
        ("ג׳, שלום", {"ג׳": "ד׳"}, "ד׳, שלום"),
    ],
)
def test_replace_words_non_ascii_punctuation(
    text: str, replacements: dict[str, str], expected: str
):
    assert tokenize.utils.replace_words(text=text, replacements=replacements) == expected


async def test_replace_words_async():
    pattern = [1, 2, 4]
    text = REPLACE_TEXT
    chunks = []
    pattern_iter = iter(pattern * (len(text) // sum(pattern) + 1))

    for chunk_size in pattern_iter:
        if not text:
            break
        chunks.append(text[:chunk_size])
        text = text[chunk_size:]

    async def _replace_words_async():
        for chunk in chunks:
            yield chunk

    replaced_chunks = []

    async for chunk in tokenize.utils.replace_words(
        text=_replace_words_async(), replacements=REPLACE_REPLACEMENTS
    ):
        replaced_chunks.append(chunk)

    replaced = "".join(replaced_chunks)
    assert replaced == REPLACE_EXPECTED


async def test_replace_words_matches_keys_across_full_width_punctuation():
    # replace_words keeps whitespace-only words, so a key spanning a full-width mark
    # still matches the CJK text it covers
    replacements = {"你好，世界": "hello"}
    assert tokenize.utils.replace_words(text="你好，世界", replacements=replacements) == "hello"

    async def _chunks():
        for chunk in ("你好", "，世", "界"):
            yield chunk

    replaced = [
        chunk
        async for chunk in tokenize.utils.replace_words(text=_chunks(), replacements=replacements)
    ]
    assert "".join(replaced) == "hello"


PARAGRAPH_TEST_CASES = [
    ("Single paragraph.", [("Single paragraph.", 0, 17)]),
    (
        "Paragraph 1.\n\nParagraph 2.",
        [("Paragraph 1.", 0, 12), ("Paragraph 2.", 14, 26)],
    ),
    (
        "Para 1.\n\nPara 2.\n\nPara 3.",
        [("Para 1.", 0, 7), ("Para 2.", 9, 16), ("Para 3.", 18, 25)],
    ),
    (
        "\n\nParagraph with leading newlines.",
        [("Paragraph with leading newlines.", 2, 34)],
    ),
    (
        "Paragraph with trailing newlines.\n\n",
        [("Paragraph with trailing newlines.", 0, 33)],
    ),
    (
        "\n\n  Paragraph with leading and trailing spaces.  \n\n",
        [("Paragraph with leading and trailing spaces.", 4, 47)],
    ),
    (
        "Para 1.\n\n\n\nPara 2.",  # Multiple newlines between paragraphs
        [("Para 1.", 0, 7), ("Para 2.", 11, 18)],
    ),
    (
        "Para 1.\n \n \nPara 2.",  # Newlines with spaces between paragraphs
        [("Para 1.", 0, 7), ("Para 2.", 12, 19)],
    ),
    (
        "",  # Empty string
        [],
    ),
    (
        "\n\n\n",  # Only newlines
        [],
    ),
    (
        "Line 1\nLine 2\nLine 3",  # Single paragraph with newlines
        [("Line 1\nLine 2\nLine 3", 0, 20)],
    ),
]


@pytest.mark.parametrize(
    "test_case",
    PARAGRAPH_TEST_CASES,
)
def test_split_paragraphs(test_case):
    input_text, expected_output = test_case
    result = split_paragraphs(input_text)
    assert result == expected_output, f"Failed for input: {input_text}"


@pytest.mark.parametrize(
    "text",
    [
        "Hello world.",
        # dotted numbers (versions, IPs) are one sentence, not "1.2." + "3 is out today."
        "Version 1.2.3 is out today.",
        "The server is at 192.168.1.1 right now.",
    ],
)
def test_basic_sent_single_sentence_span_covers_the_whole_text(text: str) -> None:
    assert split_sentences(text, min_sentence_len=20) == [(text, 0, len(text))]


def test_basic_sent_last_span_ends_at_the_text_end() -> None:
    text = "This is the first sentence. Second one here."
    sentences = split_sentences(text, min_sentence_len=20)
    assert sentences[-1][2] == len(text)
    assert text[sentences[-1][1] : sentences[-1][2]].strip() == sentences[-1][0]


def test_basic_sent_still_splits_after_a_number() -> None:
    text = "One 1. Two 2. Three 3."
    sentences = split_sentences(text, min_sentence_len=0)
    assert [sent for sent, _, _ in sentences] == ["One 1.", "Two 2.", "Three 3."]
    for sent, start, end in sentences:
        assert text[start:end].strip() == sent


def test_basic_sent_xml_wrapper_keeps_last_char() -> None:
    wrapped = token_stream._xml_wrap_tokenizer(
        functools.partial(split_sentences, min_sentence_len=20)
    )
    text = "<expr type='expression' label='happy'/>Hello world."
    assert wrapped(text) == [(text, 0, len(text))]


NEWLINE_LIST_TEXT = (
    "Keep the dressing clean and dry\n"
    "Change it once a day after a bath\n"
    "Call your nurse if you see redness or swelling"
)

NEWLINE_LIST_EXPECTED = [
    "Keep the dressing clean and dry",
    "Change it once a day after a bath",
    "Call your nurse if you see redness or swelling",
]


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(), blingfire.SentenceTokenizer()],
)
def test_sent_tokenizer_splits_on_line_breaks(tokenizer: tokenize.SentenceTokenizer) -> None:
    assert tokenizer.tokenize(text=NEWLINE_LIST_TEXT) == NEWLINE_LIST_EXPECTED


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(), blingfire.SentenceTokenizer()],
)
@pytest.mark.parametrize(
    "text, expected",
    [
        # Windows CRLF line endings
        (
            "Keep the dressing clean and dry\r\nChange it once a day after a bath\r\nCall your nurse if you see redness",
            [
                "Keep the dressing clean and dry",
                "Change it once a day after a bath",
                "Call your nurse if you see redness",
            ],
        ),
        # Multiple blank lines and surrounding spaces
        (
            "Keep the dressing clean and dry  \n\n\n  Change it once a day after a bath",
            [
                "Keep the dressing clean and dry",
                "Change it once a day after a bath",
            ],
        ),
        # Short lines below min_sentence_len merge forward cleanly without leaving raw newlines
        (
            "Step one\nStep two",
            ["Step one Step two"],
        ),
        # Short intro line merges into next longer line, third line stays separate
        (
            "Quick steps\nKeep the dressing clean and dry\nChange it once a day after a bath",
            [
                "Quick steps Keep the dressing clean and dry",
                "Change it once a day after a bath",
            ],
        ),
    ],
)
def test_sent_tokenizer_line_break_edge_cases(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
) -> None:
    assert tokenizer.tokenize(text=text) == expected


@pytest.mark.parametrize(
    "tokenizer",
    [
        basic.SentenceTokenizer(retain_format=True),
        blingfire.SentenceTokenizer(retain_format=True),
    ],
)
@pytest.mark.parametrize(
    "text, expected",
    [
        (
            NEWLINE_LIST_TEXT,
            [
                "Keep the dressing clean and dry\n",
                "Change it once a day after a bath\n",
                "Call your nurse if you see redness or swelling",
            ],
        ),
        (
            "Keep the dressing clean and dry\n\nChange it once a day after a bath",
            [
                "Keep the dressing clean and dry\n",
                "\nChange it once a day after a bath",
            ],
        ),
    ],
)
def test_sent_tokenizer_line_breaks_retain_format(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
) -> None:
    tokens = tokenizer.tokenize(text=text)
    assert tokens == expected
    assert "".join(tokens) == text


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(), blingfire.SentenceTokenizer()],
)
@pytest.mark.parametrize(
    "chunks",
    [
        # newline at the end of a chunk (like filter_markdown line output)
        [
            "Keep the dressing clean and dry\n",
            "Change it once a day after a bath\n",
            "Call your nurse if you see redness or swelling",
        ],
        # newline mid-chunk across small streamed tokens
        [
            "Keep the dressing ",
            "clean and dry\nChange ",
            "it once a day ",
            "after a bath\nCall your ",
            "nurse if you see redness or swelling",
        ],
        # blank lines + CRLF streamed in small chunks
        [
            "Keep the dressing clean and dry\r\n",
            "\r\n",
            "Change it once a day after a bath\n\n",
            "Call your nurse if you see redness or swelling",
        ],
    ],
)
async def test_streamed_sent_tokenizer_emits_lines_before_end_of_input(
    tokenizer: tokenize.SentenceTokenizer, chunks: list[str]
) -> None:
    # the first line must reach TTS as soon as the second line begins, before end_input()
    stream = tokenizer.stream()
    stream.push_text(chunks[0])
    stream.push_text(chunks[1])
    if len(chunks) > 2 and chunks[1].strip() == "":
        stream.push_text(chunks[2])
        remaining = chunks[3:]
    else:
        remaining = chunks[2:]

    first = await asyncio.wait_for(stream.__anext__(), timeout=1.0)
    assert first.token == NEWLINE_LIST_EXPECTED[0]

    for chunk in remaining:
        stream.push_text(chunk)
    stream.end_input()

    rest = [ev.token async for ev in stream]
    assert [first.token, *rest] == NEWLINE_LIST_EXPECTED


@pytest.mark.parametrize(
    "splitter",
    [
        functools.partial(split_sentences, min_sentence_len=20),
        functools.partial(blingfire._split_sentences, min_sentence_len=20),
    ],
)
def test_split_sentences_line_break_offsets_stay_accurate(splitter) -> None:
    text = "Keep the dressing clean and dry\n\nChange it once a day after a bath\r\nCall your nurse if you see redness"
    spans = splitter(text)
    assert [s for s, _, _ in spans] == [
        "Keep the dressing clean and dry",
        "Change it once a day after a bath",
        "Call your nurse if you see redness",
    ]
    assert spans[0][1] == 0
    assert spans[-1][2] == len(text)
    for sent, start, end in spans:
        assert text[start:end].strip() == sent
    for prev, curr in zip(spans, spans[1:], strict=False):
        assert prev[2] == curr[1]


def test_blingfire_xml_aware_handles_line_breaks() -> None:
    tok = blingfire.SentenceTokenizer(min_sentence_len=20, xml_aware=True)
    # self-closing tag after newline stays with the following line
    text = (
        "Keep the dressing clean and dry\n"
        '<expr type="emotion" label="warm"/>Change it once a day after a bath'
    )
    assert tok.tokenize(text) == [
        "Keep the dressing clean and dry",
        '<expr type="emotion" label="warm"/>Change it once a day after a bath',
    ]
    # wrapping tag spanning a line break is kept intact
    wrapped = (
        "<whisper>Keep the dressing clean and dry\nChange it once a day after a bath</whisper>"
    )
    assert tok.tokenize(wrapped) == [wrapped]


@pytest.mark.parametrize("retain_format", [False, True])
def test_basic_sent_preserves_literal_nel_and_offsets(retain_format: bool) -> None:
    text = "The placeholder is <nel>. Then continue with the next step."
    spans = split_sentences(text, min_sentence_len=20, retain_format=retain_format)
    assert len(spans) == 2
    assert spans[0] == ("The placeholder is <nel>.", 0, 25)
    expected_second = (
        " Then continue with the next step."
        if retain_format
        else "Then continue with the next step."
    )
    assert spans[1] == (expected_second, 25, len(text))

    with_newline = "The placeholder is <nel>\nThen continue with the next step."
    nl_spans = split_sentences(with_newline, min_sentence_len=20, retain_format=retain_format)
    assert nl_spans == [
        ("The placeholder is <nel>\n" if retain_format else "The placeholder is <nel>", 0, 25),
        ("Then continue with the next step.", 25, len(with_newline)),
    ]


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(), blingfire.SentenceTokenizer()],
)
@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "The placeholder is <nel>. Then continue with the next step.",
            ["The placeholder is <nel>.", "Then continue with the next step."],
        ),
        (
            "The placeholder is <nel>\nThen continue with the next step.",
            ["The placeholder is <nel>", "Then continue with the next step."],
        ),
    ],
)
async def test_streamed_sent_tokenizer_preserves_literal_nel(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
) -> None:
    stream = tokenizer.stream()
    pattern = [1, 2, 4]
    idx = 0
    step = 0
    while idx < len(text):
        size = pattern[step % len(pattern)]
        stream.push_text(text[idx : idx + size])
        idx += size
        step += 1
    stream.end_input()

    emitted = [ev.token async for ev in stream]
    assert emitted == expected


@pytest.mark.parametrize(
    "tokenizer",
    [basic.SentenceTokenizer(), blingfire.SentenceTokenizer()],
)
@pytest.mark.parametrize(
    "text, expected",
    [
        # LF: short heading followed by an unindented line-start initial
        (
            "Preferred provider\nJ. Smith will handle your request.",
            ["Preferred provider J. Smith will handle your request."],
        ),
        # CRLF: short heading followed by an unindented line-start initial
        (
            "Preferred provider\r\nJ. Smith will handle your request.",
            ["Preferred provider J. Smith will handle your request."],
        ),
        (
            "Line one\nJ. Smith arrived.",
            ["Line one J. Smith arrived."],
        ),
        (
            "Line one\r\nJ. Smith arrived.",
            ["Line one J. Smith arrived."],
        ),
        # Long line before line-start initial keeps the name intact as its own sentence
        (
            "Keep the dressing clean and dry\nJ. Smith will handle your request.",
            [
                "Keep the dressing clean and dry",
                "J. Smith will handle your request.",
            ],
        ),
        # Trailing sentence exercises mid-stream emission before end_input()
        (
            "Preferred provider\nJ. Smith will handle your request. Please call tomorrow.",
            [
                "Preferred provider J. Smith will handle your request.",
                "Please call tomorrow.",
            ],
        ),
        (
            "Preferred provider\r\nJ. Smith will handle your request.\r\nPlease call tomorrow.",
            [
                "Preferred provider J. Smith will handle your request.",
                "Please call tomorrow.",
            ],
        ),
    ],
)
async def test_sent_tokenizer_preserves_line_start_initials(
    tokenizer: tokenize.SentenceTokenizer, text: str, expected: list[str]
) -> None:
    assert tokenizer.tokenize(text=text) == expected

    stream = tokenizer.stream()
    pattern = [1, 2, 4]
    idx = 0
    step = 0
    while idx < len(text):
        size = pattern[step % len(pattern)]
        stream.push_text(text[idx : idx + size])
        idx += size
        step += 1
    stream.end_input()

    assert [ev.token async for ev in stream] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Preferred provider\nJ. Smith will handle your request.",
        "Preferred provider\r\nJ. Smith will handle your request.",
    ],
)
def test_basic_sent_retain_format_preserves_line_start_initials(text: str) -> None:
    tok = basic.SentenceTokenizer(retain_format=True)
    tokens = tok.tokenize(text=text)
    assert tokens == [text]
    assert "".join(tokens) == text

    tok_short = basic.SentenceTokenizer(min_sentence_len=1, retain_format=False)
    assert tok_short.tokenize(text=text) == [
        "Preferred provider",
        "J. Smith will handle your request.",
    ]


@pytest.mark.parametrize("chunk_size", [1, 100])
@pytest.mark.parametrize("context_len", [1, 100])
async def test_streamed_sent_tokenizer_retains_format_when_flushed(chunk_size, context_len):
    text = "  Hello.\n\n\tWorld.  "
    tokenizer = basic.SentenceTokenizer(
        min_sentence_len=1, stream_context_len=context_len, retain_format=True
    )
    stream = tokenizer.stream()
    for start in range(0, len(text), chunk_size):
        stream.push_text(text[start : start + chunk_size])
    stream.end_input()

    assert "".join([event.token async for event in stream]) == text


@pytest.mark.parametrize("retain_format", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 100])
async def test_streamed_blingfire_retains_format_when_batching(retain_format, chunk_size):
    text = "Hello.\n\tWorld.  Goodbye!"
    tokenizer = blingfire.SentenceTokenizer(
        min_sentence_len=1,
        min_token_len=100,
        stream_context_len=1,
        retain_format=retain_format,
    )
    stream = tokenizer.stream()
    for start in range(0, len(text), chunk_size):
        stream.push_text(text[start : start + chunk_size])
    stream.end_input()

    result = "".join([event.token async for event in stream])
    assert result == (text if retain_format else "Hello. World. Goodbye!")


@pytest.mark.parametrize("text", ["Hello.\n\t", "\n\t"])
async def test_streamed_blingfire_retains_trailing_whitespace(text):
    tokenizer = blingfire.SentenceTokenizer(
        min_sentence_len=1, stream_context_len=1, retain_format=True
    )
    stream = tokenizer.stream()
    stream.push_text(text)
    stream.end_input()

    assert "".join([event.token async for event in stream]) == text
    assert "".join(tokenizer.tokenize(text)) == text


@pytest.mark.parametrize("streaming", [True, False])
async def test_xml_sent_tokenizer_retains_format(streaming):
    text = "\n<emphasis>Hi. There.</emphasis>\n\nNext.\t"
    tokenizer = blingfire.SentenceTokenizer(
        min_sentence_len=1,
        min_token_len=100,
        stream_context_len=1,
        retain_format=True,
        xml_aware=True,
    )
    if streaming:
        stream = tokenizer.stream()
        for char in text:
            stream.push_text(char)
        stream.end_input()
        tokens = [event.token async for event in stream]
    else:
        tokens = tokenizer.tokenize(text)

    assert "".join(tokens) == text


@pytest.mark.parametrize("retain_format", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 100])
async def test_streamed_blingfire_caps_formatted_batches(retain_format, chunk_size):
    tokenizer = blingfire.SentenceTokenizer(
        min_sentence_len=1,
        min_token_len=100,
        max_token_len=13,
        stream_context_len=1,
        retain_format=retain_format,
    )
    text = "Hello. World. Again."
    stream = tokenizer.stream()
    for start in range(0, len(text), chunk_size):
        stream.push_text(text[start : start + chunk_size])
    stream.end_input()
    tokens = [event.token async for event in stream]

    assert tokens == ["Hello. World.", " Again." if retain_format else "Again."]
    assert all(len(token) <= 13 for token in tokens)


@pytest.mark.parametrize("tokenizer_type", [basic.SentenceTokenizer, blingfire.SentenceTokenizer])
async def test_formatted_sentence_stream_flush_starts_a_new_segment(tokenizer_type):
    tokenizer = tokenizer_type(min_sentence_len=1, stream_context_len=100, retain_format=True)
    stream = tokenizer.stream()
    stream.push_text("Hello.\nWorld.")
    stream.flush()
    stream.push_text("\tNext.   End.")
    stream.end_input()
    events = [event async for event in stream]

    assert [event.token for event in events] == ["Hello.\nWorld.", "\tNext.   End."]
    assert events[0].segment_id != events[1].segment_id


@pytest.mark.parametrize("retain_format", [True, False])
@pytest.mark.parametrize("chunk_size", [1, 100])
async def test_buffered_sentence_stream_retains_string_token_whitespace(retain_format, chunk_size):
    stream = tokenize.BufferedSentenceStream(
        tokenizer=lambda text: text.splitlines(keepends=True),
        min_token_len=1,
        min_ctx_len=1,
        retain_format=retain_format,
    )
    text = "Hello.\n\tWorld.\n"
    for start in range(0, len(text), chunk_size):
        stream.push_text(text[start : start + chunk_size])
    stream.end_input()

    assert [event.token async for event in stream] == [
        "Hello.\n",
        "\tWorld.\n" if retain_format else "World.\n",
    ]
