import pytest

from livekit.agents.tokenize._basic_sent import split_sentences

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("suffix", ["Inc", "Ltd", "Co", "Jr", "Sr"])
def test_suffix_sentence_boundary_preserves_period_and_offset(suffix: str) -> None:
    first = f"I work with Acme {suffix}."
    second = "He works there."
    text = f"{first} {second}"
    tokens = split_sentences(text, min_sentence_len=1)
    assert [token[0] for token in tokens] == [first, second]
    assert tokens[0][2] == len(first)
    assert tokens[1][2] == len(text)
    assert text[tokens[0][2] :].strip() == second
