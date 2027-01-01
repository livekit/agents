import pytest

from livekit.agents import APIConnectOptions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("field", ["retry_interval", "timeout"])
def test_api_connect_options_rejects_nan(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        APIConnectOptions(**{field: float("nan")})


@pytest.mark.parametrize("value", [0.0, 1.0, float("inf")])
def test_api_connect_options_preserves_existing_timeout_values(value: float) -> None:
    options = APIConnectOptions(timeout=value, retry_interval=value)
    assert options.timeout == value
    assert options.retry_interval == value
