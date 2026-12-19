import pytest

from livekit.agents.utils import MovingAverage

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("window_size", [0, -1, -10])
def test_invalid_window_size(window_size: int) -> None:
    with pytest.raises(ValueError, match="window_size must be positive"):
        MovingAverage(window_size)


@pytest.mark.parametrize("window_size", [1, 2, 5])
def test_positive_window_rollover_and_reset(window_size: int) -> None:
    average = MovingAverage(window_size)
    values: list[float] = []
    assert average.get_avg() == 0
    for sample in range(1, 12):
        values.append(float(sample))
        average.add_sample(sample)
        expected = values[-window_size:]
        assert average.size() == len(expected)
        assert average.get_avg() == pytest.approx(sum(expected) / len(expected))
    average.reset()
    assert average.size() == 0
    assert average.get_avg() == 0
    average.add_sample(7)
    assert average.get_avg() == 7
