from __future__ import annotations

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
    assert llm.model == "moss/fastlane-1"
    assert llm.provider == "Moss"
    assert str(llm._client.base_url) == "https://inference.moss.dev/v1/"
    assert llm._client.api_key == "env-id:env-key"
    assert llm._opts.extra_headers is NOT_GIVEN


def test_arguments_override_the_environment() -> None:
    llm = moss.LLM(project_id="id", project_key="key")
    assert llm._client.api_key == "id:key"


@pytest.mark.parametrize(("project_id", "project_key"), [("", "key"), ("id", " ")])
def test_empty_credentials_raise(project_id: str, project_key: str) -> None:
    with pytest.raises(ValueError, match="MOSS_PROJECT_ID"):
        moss.LLM(project_id=project_id, project_key=project_key)


def test_missing_credentials_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MOSS_PROJECT_KEY")
    with pytest.raises(ValueError, match="MOSS_PROJECT_KEY"):
        moss.LLM()
