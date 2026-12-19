import pytest

from livekit.agents.utils.audio import AudioByteStream

from .pcm_fragmentation import fragment_pcm

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", [0, 42, 2026])
@pytest.mark.parametrize("channels", [1, 2])
def test_seeded_pcm_schedule(seed, channels):
    pcm = bytes(range(256)) * 8
    kwargs = dict(sample_rate=16000, channels=channels, seed=seed, max_chunk=23)
    schedule = fragment_pcm(pcm, **kwargs)
    assert schedule == fragment_pcm(pcm, **kwargs)
    stream = AudioByteStream(sample_rate=16000, num_channels=channels)
    received = bytearray()
    for step in schedule:
        frames = stream.push(pcm[step.start:step.end])
        if step.flush:
            frames.extend(stream.flush())
        for frame in frames:
            received.extend(frame.data.tobytes())
        if step.flush:
            assert len(received) == step.complete_samples * channels * 2, (seed, step)
    assert received == pcm, (seed, schedule)


def test_incomplete_final_requires_opt_in():
    with pytest.raises(ValueError):
        fragment_pcm(b"x", sample_rate=16000, channels=2, seed=0)
