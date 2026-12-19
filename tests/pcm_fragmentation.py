"""Seeded PCM chunk schedules for offline streaming tests."""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Fragment:
    start: int
    end: int
    flush: bool
    complete_samples: int


def fragment_pcm(
    pcm: bytes, *, sample_rate: int, channels: int, seed: int,
    max_chunk: int = 1024, allow_empty: bool = True,
    allow_partial_final: bool = False,
) -> tuple[Fragment, ...]:
    """Return a replayable schedule with cumulative complete samples per channel."""
    if min(sample_rate, channels, max_chunk) <= 0:
        raise ValueError("positive sample rate, channels and chunk size required")
    stride = 2 * channels
    if len(pcm) % stride and not allow_partial_final:
        raise ValueError("partial final sample requires explicit opt-in")
    rng = Random(seed)
    offset = 0
    out = []
    while offset < len(pcm):
        if allow_empty and rng.randrange(5) == 0:
            out.append(Fragment(offset, offset, True, offset // stride))
        end = min(len(pcm), offset + rng.randint(1, max_chunk))
        out.append(Fragment(offset, end, end == len(pcm) or rng.randrange(3) == 0,
                            end // stride))
        offset = end
    return tuple(out)
