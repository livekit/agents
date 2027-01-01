import struct

import pytest

from livekit.agents.utils.codecs import AudioStreamDecoder

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]


@pytest.mark.asyncio
@pytest.mark.parametrize("fragment_size", [1, 7, 37])
@pytest.mark.parametrize("metadata", [b"x", b"abc", b"abcd"])
async def test_wav_inline_decoder_skips_riff_padding(fragment_size, metadata) -> None:
    pcm = b"\x01\x00\x02\x00"
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return kind + struct.pack("<I", len(payload)) + payload + b"\0" * (len(payload) % 2)

    body = b"WAVE" + chunk(b"JUNK", metadata) + chunk(b"fmt ", fmt) + chunk(b"data", pcm)
    wav = b"RIFF" + struct.pack("<I", len(body)) + body
    decoder = AudioStreamDecoder(format="audio/wav", sample_rate=16000, num_channels=1)
    try:
        for i in range(0, len(wav), fragment_size):
            decoder.push(wav[i : i + fragment_size])
        decoder.end_input()
        frames = [frame async for frame in decoder]
        assert b"".join(bytes(frame.data) for frame in frames) == pcm
    finally:
        await decoder.aclose()
