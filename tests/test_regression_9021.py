import pytest

from livekit.agents.utils.audio import AudioArrayBuffer

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


def test_negative_shift_leaves_buffer_unchanged() -> None:
    buf = AudioArrayBuffer(buffer_size=8)
    with pytest.raises(ValueError, match="non-negative"):
        buf.shift(-1)
    assert len(buf) == 0
    assert buf.read().size == 0
    buf.shift(0)
    assert len(buf) == 0
