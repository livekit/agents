from unittest.mock import patch

import pytest

from livekit.agents import NOT_GIVEN, NotGivenOr, utils
from livekit.plugins.protoface.api import ProtofaceAPI, VideoQuality

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "quality", [NOT_GIVEN, None, "standard", "high"], ids=["omitted", "none", "standard", "high"]
)
async def test_session_quality_is_only_sent_when_specified(
    quality: NotGivenOr[VideoQuality | None],
) -> None:
    api = ProtofaceAPI(api_key="test")
    transport = {"type": "livekit"}
    expected = {"avatar_id": "av_stock_001", "transport": transport}

    with patch.object(api, "_json") as request:
        if not utils.is_given(quality):
            await api.start_session(avatar_id="av_stock_001", transport=transport)
        else:
            await api.start_session(avatar_id="av_stock_001", transport=transport, quality=quality)
            if quality is not None:
                expected["quality"] = quality

    request.assert_awaited_once_with("POST", "/v1/sessions", json=expected)
