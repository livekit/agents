import pytest

from livekit.agents import inference
from livekit.agents.llm._realtime import meta as core_meta, meta_tools
from livekit.plugins import meta

pytestmark = pytest.mark.plugin


def test_the_plugin_reexports_the_core_meta_client() -> None:
    assert "realtime" in meta.__all__
    assert meta.realtime.RealtimeModel is core_meta.RealtimeModel
    assert meta.realtime.RealtimeSession is core_meta.RealtimeSession
    assert meta.realtime.WebSearch is meta_tools.WebSearch
    assert meta.realtime.DEFAULT_URL == core_meta.DEFAULT_URL
    assert meta.realtime.InferenceRealtimeModel is inference.realtime.meta.RealtimeModel
