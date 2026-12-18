import pytest

from livekit.plugins import openai


def test_with_genmagic_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENMAGIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GENMAGIC_API_KEY"):
        openai.LLM.with_genmagic()


def test_with_genmagic_reads_env_and_sets_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENMAGIC_API_KEY", "gm_test_key")
    llm = openai.LLM.with_genmagic(model="google/gemma-4-31b-it:free")
    assert llm.model == "google/gemma-4-31b-it:free"
    assert str(llm._client.base_url).rstrip("/") == "https://genmagic.co/api/v1"
    assert llm._client.api_key == "gm_test_key"


def test_with_genmagic_accepts_explicit_args_and_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GENMAGIC_API_KEY", raising=False)
    llm = openai.LLM.with_genmagic(
        model="anthropic/claude-sonnet-5.5",
        api_key="gm_explicit_key",
        base_url="https://proxy.example.com/v1",
    )
    assert llm.model == "anthropic/claude-sonnet-5.5"
    assert str(llm._client.base_url).rstrip("/") == "https://proxy.example.com/v1"
    assert llm._client.api_key == "gm_explicit_key"
