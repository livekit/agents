import json
from types import SimpleNamespace

import pytest

from livekit.agents.provider_preflight import capability_report

pytestmark = pytest.mark.unit


def test_preflight_reports_only_declared_flags():
    stt = SimpleNamespace(
        api_key="private-secret",
        capabilities=SimpleNamespace(streaming=True, diarization=False,
                                     aligned_transcript="word"),
    )
    result = capability_report({"stt": stt}, required={"stt": ["diarization"]})
    flags = result["components"]["stt"]
    assert flags["streaming"]["status"] == "supported"
    assert flags["diarization"]["status"] == "unsupported"
    assert flags["aligned_transcript"]["status"] == "supported"
    assert flags["manual_flush"]["status"] == "unknown"
    assert result["warnings"] == ["stt.diarization explicitly unsupported"]
    assert "private-secret" not in json.dumps(result)
