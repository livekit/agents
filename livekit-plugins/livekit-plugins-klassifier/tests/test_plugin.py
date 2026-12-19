import pytest

from livekit.agents import Plugin
from livekit.plugins import klassifier


def test_plugin_registered():
    names = [p.package for p in Plugin.registered_plugins]
    assert "livekit.plugins.klassifier" in names
    assert klassifier.__version__ == "0.1.0"


def test_api_key_required():
    with pytest.raises(ValueError, match="KLASSIFIER_API_KEY"):
        klassifier.TTS()
    with pytest.raises(ValueError, match="KLASSIFIER_API_KEY"):
        klassifier.STT()


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("KLASSIFIER_API_KEY", "env-key")
    assert klassifier.TTS()._api_key == "env-key"
    stt = klassifier.STT()
    assert stt._api_key == "env-key"
    assert stt.capabilities.streaming and stt.capabilities.interim_results
    assert stt.provider == "Klassifier"
