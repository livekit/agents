# Local speech recognition with FunASR

Use [SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice) to transcribe
English, Mandarin, Cantonese, Japanese or Korean on the agent host. The
[FunASR](https://github.com/modelscope/FunASR) recognizer returns a final
transcript for each utterance. No speech service API key is required.

## Try a recording from this checkout

From the root of the LiveKit Agents repository, install the local plugin and
its dependencies. Run these commands in a fresh checkout if you want to
keep your existing project environment unchanged.

```bash
uv sync --locked --package livekit-plugins-funasr --no-default-groups --inexact
git lfs pull --include="tests/change-sophie.wav"
```

Save the following as `transcribe.py` in the repository root and run
`uv run --no-sync python transcribe.py`. To use your own recording, replace
the sample path with a short 16-bit PCM WAV file and skip the Git LFS step.

```python
import asyncio
import wave

from livekit import rtc
from livekit.plugins import funasr


async def main():
    with wave.open("tests/change-sophie.wav", "rb") as wav:
        frame = rtc.AudioFrame(
            data=wav.readframes(wav.getnframes()),
            sample_rate=wav.getframerate(),
            num_channels=wav.getnchannels(),
            samples_per_channel=wav.getnframes(),
        )

    recognizer = funasr.STT(device="cpu")
    try:
        result = await recognizer.recognize(frame)
        best = result.alternatives[0]
        print(best.language, best.text)
    finally:
        await recognizer.aclose()


asyncio.run(main())
```

The first recognition call downloads `iic/SenseVoiceSmall` from ModelScope
unless it is cached. For offline use, pass the path to a local model directory
as `model`. Omit `language` for automatic detection or specify a language such
as `language="zh"`.

## Use in an agent

Pass `funasr.STT()` as the `stt` argument to `AgentSession` and supply a voice
activity detector through `vad` to mark utterance boundaries. The plugin does
not produce interim transcripts.

For GPU inference, use compatible PyTorch and torchaudio builds for your
CUDA runtime and pass `device="cuda"`.
