from __future__ import annotations

import httpx2 as httpx
import openai
import pytest

from livekit.agents.types import NOT_GIVEN
from livekit.plugins import moss

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOSS_PROJECT_ID", "env-id")
    monkeypatch.setenv("MOSS_PROJECT_KEY", "env-key\n")


def test_defaults() -> None:
    llm = moss.LLM()
    assert llm.model == "moss/fastlane-beta"
    assert llm.provider == "Moss"
    assert str(llm._client.base_url) == "https://inference.moss.dev/v1/"
    assert llm._client.api_key == "env-id:env-key"
    assert llm._client.max_retries == 0
    assert llm._opts.extra_headers is NOT_GIVEN
    assert llm._strict_tool_schema is False


def test_arguments_override_the_environment() -> None:
    llm = moss.LLM(project_id="id", project_key="key")
    assert llm._client.api_key == "id:key"


def test_options_reach_the_openai_llm() -> None:
    timeout = httpx.Timeout(7.0)
    llm = moss.LLM(
        user="caller",
        temperature=0.3,
        parallel_tool_calls=False,
        tool_choice="required",
        timeout=timeout,
        max_retries=2,
    )
    assert llm._opts.user == "caller"
    assert llm._opts.temperature == 0.3
    assert llm._opts.parallel_tool_calls is False
    assert llm._opts.tool_choice == "required"
    assert llm._client.max_retries == 2
    assert llm._client._client.timeout == timeout


def test_given_client_is_used() -> None:
    client = openai.AsyncClient(api_key="id:key", base_url="https://example.com/v1")
    llm = moss.LLM(client=client)
    assert llm._client is client
    assert llm._owns_client is False


@pytest.mark.parametrize(("project_id", "project_key"), [("", "key"), ("id", " ")])
def test_empty_credentials_raise(project_id: str, project_key: str) -> None:
    with pytest.raises(ValueError, match="MOSS_PROJECT_ID"):
        moss.LLM(project_id=project_id, project_key=project_key)


def test_missing_credentials_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOSS_PROJECT_KEY")
    with pytest.raises(ValueError, match="MOSS_PROJECT_KEY"):
        moss.LLM()
