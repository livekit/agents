"""Unit tests for resolving a ``llm=`` model string to an inference model.

Realtime (speech-to-speech) model strings resolve to ``inference.RealtimeModel``, except
Gemini Live, which resolves to the google plugin's native client when it is installed;
duplex model strings to ``inference.DuplexModel`` (Gemini Live Duplex ones to
``inference.GeminiLiveDuplexModel``), everything else to ``inference.LLM``.
Translation model strings are refused: a translator holds no conversation.
"""

from __future__ import annotations

import builtins
import sys

import pytest

from livekit.agents import inference
from livekit.agents.llm import DuplexRealtimeAdapter
from livekit.agents.voice import Agent, AgentSession

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def inference_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret-that-is-at-least-32-bytes")
    monkeypatch.delenv("LIVEKIT_INFERENCE_URL", raising=False)


@pytest.mark.parametrize(
    "model",
    [
        "openai/gpt-realtime",
        "openai/gpt-realtime-mini",
        "openai/gpt-realtime-2.1",
        "openai/gpt-realtime-2.1-mini",
        "xai/grok-voice",
        "xai/grok-voice-latest",
        "xai/grok-voice-3.0",
        "rime/prism",
        "fishaudio/realtime-1-mini",
        # retired ids stay realtime rather than falling through to a text LLM
        "openai/gpt-realtime-2",
        "openai/gpt-realtime-1.5",
        "xai/grok-voice-think-fast-2.0",
    ],
)
def test_realtime_model_strings(model: str) -> None:
    assert inference.is_realtime_model(model)
    assert not inference.is_duplex_model(model)

    resolved = inference.llm_from_model_string(model)
    assert isinstance(resolved, inference.RealtimeModel)
    assert resolved.model == model


GEMINI_LIVE_MODELS = [
    "google/gemini-3.8-live",
    "google/gemini-3.8-live-extended-thinking",
    "google/gemini-4-live",
    "google/gemini-live",
    "google/gemini-live-1",
    "google/gemini-live-extended-thinking",
]


@pytest.mark.parametrize("model", GEMINI_LIVE_MODELS)
def test_gemini_live_model_strings_use_the_native_endpoint(model: str) -> None:
    assert inference.is_realtime_model(model)

    resolved = inference.llm_from_model_string(model)
    assert isinstance(resolved, inference.GeminiRealtime)
    assert resolved.model == model
    assert resolved.provider == "livekit"


@pytest.mark.parametrize("model", GEMINI_LIVE_MODELS)
def test_gemini_live_model_strings_without_the_google_plugin(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # None in sys.modules makes the import raise ImportError
    monkeypatch.setitem(sys.modules, "livekit.plugins.google.realtime", None)

    resolved = inference.llm_from_model_string(model)
    assert isinstance(resolved, inference.RealtimeModel)
    assert resolved.model == model


def test_gemini_live_model_string_when_the_plugin_import_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first import of a plugin off the main thread raises RuntimeError."""
    real_import = builtins.__import__

    def _import(name: str, *args: object, **kwargs: object) -> object:
        if name == "livekit.plugins.google.realtime":
            raise RuntimeError("Plugins must be registered on the main thread")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", _import)

    resolved = inference.llm_from_model_string("google/gemini-4-live")
    assert isinstance(resolved, inference.RealtimeModel)


def test_gemini_live_model_string_on_a_plain_http_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", "http://localhost:8080/v1")

    resolved = inference.llm_from_model_string("google/gemini-4-live")
    assert isinstance(resolved, inference.RealtimeModel)


@pytest.mark.parametrize(
    "model",
    [
        "openai/gpt-4o",
        "google/gemini-2.5-flash",
        "zai/glm-5.1",
        # a realtime model has to be listed in RealtimeModels to be recognized
        "openai/gpt-realtime-not-released-yet",
    ],
)
def test_llm_model_strings(model: str) -> None:
    assert not inference.is_realtime_model(model)

    resolved = inference.llm_from_model_string(model)
    assert isinstance(resolved, inference.LLM)
    assert resolved.model == model


def test_duplex_model_string() -> None:
    assert inference.is_duplex_model("openai/gpt-live-1")
    assert not inference.is_realtime_model("openai/gpt-live-1")

    resolved = inference.llm_from_model_string("openai/gpt-live-1")
    assert isinstance(resolved, inference.DuplexModel)
    assert resolved.model == "openai/gpt-live-1"


def test_gemini_duplex_model_string() -> None:
    assert inference.is_duplex_model("google/gemini-live-duplex-1")
    assert not inference.is_realtime_model("google/gemini-live-duplex-1")

    resolved = inference.llm_from_model_string("google/gemini-live-duplex-1")
    assert isinstance(resolved, inference.GeminiLiveDuplexModel)
    assert not isinstance(resolved, inference.DuplexModel)
    assert resolved.model == "google/gemini-live-duplex-1"


def test_translation_model_string_is_refused() -> None:
    assert inference.is_translation_model("google/gemini-4-live-translate")
    assert not inference.is_realtime_model("google/gemini-4-live-translate")

    with pytest.raises(ValueError, match="inference.TranslationModel"):
        inference.llm_from_model_string("google/gemini-4-live-translate")
    with pytest.raises(ValueError, match="inference.TranslationModel"):
        AgentSession(llm="google/gemini-4-live-translate")


def test_agent_session_accepts_realtime_model_string() -> None:
    session = AgentSession(llm="openai/gpt-realtime")
    assert isinstance(session.llm, inference.RealtimeModel)


def test_agent_session_wraps_a_duplex_model_string() -> None:
    session = AgentSession(llm="openai/gpt-live-1")
    assert isinstance(session.llm, DuplexRealtimeAdapter)
    assert isinstance(session.llm._duplex_model, inference.DuplexModel)


def test_agent_accepts_model_strings() -> None:
    agent = Agent(instructions="you are a helpful assistant", llm="openai/gpt-realtime")
    assert isinstance(agent.llm, inference.RealtimeModel)

    agent = Agent(instructions="you are a helpful assistant", llm="openai/gpt-4o")
    assert isinstance(agent.llm, inference.LLM)

    agent.update_options(llm="openai/gpt-realtime")
    assert isinstance(agent.llm, inference.RealtimeModel)
