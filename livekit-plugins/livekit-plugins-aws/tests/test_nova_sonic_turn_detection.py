"""
Tests for Nova Sonic sessionStart serialization and RealtimeModel defaults.

Nova 2 Sonic and Nova 2.5 Sonic reject the sessionStart event with a
ValidationException unless the turn-detection setting is nested under
turnDetectionConfiguration, so SonicEventBuilder always emits the nested form.

RealtimeModel defaults to Nova 2.5 Sonic. Nova Sonic 1.0 (amazon.nova-sonic-v1:0)
was deprecated and is no longer supported.
"""

import importlib.util
import json
import sys
from typing import Literal
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.unit

# ---------------------------------------------------------------------------
# Stub out the optional AWS Smithy/Bedrock SDK when not installed in the venv.
# Importing the realtime package pulls in realtime_model, which imports the SDK.
# Only stub modules that are actually missing: replacing an installed package
# with a MagicMock breaks real submodule imports (e.g. smithy_core.aio.utils).
# ---------------------------------------------------------------------------
_AWS_STUBS = [
    "aws_sdk_bedrock_runtime",
    "aws_sdk_bedrock_runtime.client",
    "aws_sdk_bedrock_runtime.models",
    "aws_sdk_bedrock_runtime.config",
    "smithy_aws_core",
    "smithy_aws_core.identity",
    "smithy_aws_event_stream",
    "smithy_aws_event_stream.exceptions",
    "smithy_core",
    "smithy_core.aio",
    "smithy_core.aio.interfaces",
    "smithy_core.aio.interfaces.identity",
]
for _mod in _AWS_STUBS:
    if _mod in sys.modules:
        continue
    try:
        _installed = importlib.util.find_spec(_mod) is not None
    except (ImportError, ValueError):
        _installed = False
    if not _installed:
        sys.modules[_mod] = MagicMock()


def _session_start(sensitivity: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH") -> dict:
    from livekit.plugins.aws.experimental.realtime.events import SonicEventBuilder

    builder = SonicEventBuilder("prompt-name", "audio-content-name")
    payload = builder.create_session_start_event(endpointing_sensitivity=sensitivity)
    return json.loads(payload)["event"]["sessionStart"]


class TestSessionStartTurnDetection:
    """Serialization of the turn-detection setting."""

    @pytest.mark.parametrize("sensitivity", ["HIGH", "MEDIUM", "LOW"])
    def test_nests_under_turn_detection_configuration(
        self, sensitivity: Literal["HIGH", "MEDIUM", "LOW"]
    ):
        ss = _session_start(sensitivity)

        assert ss["turnDetectionConfiguration"]["endpointingSensitivity"] == sensitivity
        # the legacy flat field (Nova Sonic 1.0 only) must never be emitted
        assert "endpointingSensitivity" not in ss


class TestRealtimeModelDefaults:
    """Nova 2.5 Sonic is the default; Nova Sonic 1.0 is removed."""

    def test_default_model_is_nova_2_5_sonic(self):
        from livekit.plugins.aws.experimental.realtime import RealtimeModel

        model = RealtimeModel()

        assert model.model == "amazon.nova-2-5-sonic"
        assert model.modalities == "mixed"

    def test_with_nova_sonic_2_5_matches_default(self):
        from livekit.plugins.aws.experimental.realtime import RealtimeModel

        model = RealtimeModel.with_nova_sonic_2_5()

        assert model.model == RealtimeModel().model
        assert model.modalities == "mixed"

    def test_with_nova_sonic_2_still_available(self):
        from livekit.plugins.aws.experimental.realtime import RealtimeModel

        model = RealtimeModel.with_nova_sonic_2()

        assert model.model == "amazon.nova-2-sonic-v1:0"
        assert model.modalities == "mixed"

    def test_nova_sonic_1_removed(self):
        from typing import get_args

        from livekit.plugins.aws.experimental import realtime
        from livekit.plugins.aws.experimental.realtime import REALTIME_MODELS, RealtimeModel

        assert not hasattr(RealtimeModel, "with_nova_sonic_1")
        assert not hasattr(realtime, "SONIC1_VOICES")
        assert "amazon.nova-sonic-v1:0" not in get_args(REALTIME_MODELS)

    @pytest.mark.parametrize("model_id", ["amazon.nova-sonic-v1:0", "us.amazon.nova-sonic-v1:0"])
    def test_nova_sonic_1_id_warns(self, model_id, caplog):
        from livekit.plugins.aws.experimental.realtime import RealtimeModel

        with caplog.at_level("WARNING", logger="livekit.plugins.aws"):
            RealtimeModel(model=model_id)
        assert any("end of life" in r.getMessage() for r in caplog.records)

    def test_supported_model_does_not_warn(self, caplog):
        from livekit.plugins.aws.experimental.realtime import RealtimeModel

        with caplog.at_level("WARNING", logger="livekit.plugins.aws"):
            RealtimeModel()
        assert not any("end of life" in r.getMessage() for r in caplog.records)
