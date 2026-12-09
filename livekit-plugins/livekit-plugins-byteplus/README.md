# BytePlus TTS plugin for LiveKit Agents

Support for [BytePlus Voice](https://docs.byteplus.com/en/docs/byteplusvoice/texttospeechv2)
text-to-speech services in LiveKit Agents.

See the
[BytePlus unidirectional TTS documentation](https://docs.byteplus.com/en/docs/byteplusvoice/unidirectional_tts_http)
and [BytePlus Voice List](https://docs.byteplus.com/en/docs/byteplusvoice/voicelist).
The [LiveKit BytePlus TTS documentation](https://docs.livekit.io/agents/models/tts/byteplus/)
will be available after release.

## Installation

Before the package is published to PyPI, install it from the repository root:

```bash
uv pip install -e ./livekit-agents -e ./livekit-plugins/livekit-plugins-byteplus
```

After publication:

```bash
pip install livekit-plugins-byteplus
```

## Pre-requisites

Create a BytePlus API key and expose it as an environment variable:

```bash
export BYTEPLUS_API_KEY="your-api-key"
```

The API key must have access to the selected resource ID and voice.
Use `seed-tts-2.0` with a TTS 2.0 voice for standard synthesis. The former
TTS 1.0 resource IDs are no longer supported by the plugin.
The `X-Api-App-Key` value used by the protocol is a public BytePlus identifier,
not an account credential. Authentication is provided by `BYTEPLUS_API_KEY` or
the legacy App ID/access key pair.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import byteplus

session = AgentSession(
    tts=byteplus.TTS(
        model="seed-tts-2.0",
        voice="zh_female_vv_uranus_bigtts",
        audio_format="pcm",
        sample_rate=24000,
    )
)
```

By default, timestamps are not requested. `AgentSession` automatically wraps the
plugin in `tts.StreamAdapter` for streamed text, with retries for each sentence
and sentence-level start timestamps. For streamed text outside a session, use
`tts.StreamAdapter(tts=byteplus.TTS(...))`.

The generic adapter queues a sentence's transcript before its audio arrives.
If BytePlus returns HTTP 499 (client closed the request), that sentence can
appear in the aligned transcript alongside audio from a later sentence.
The native stream described below stops at the cancelled sentence.

To preserve BytePlus character timestamps with TTS/ICL 2.0, enable subtitles:

```python
session = AgentSession(
    tts=byteplus.TTS(
        model="seed-tts-2.0",
        enable_subtitle=True,
    ),
    use_tts_aligned_transcript=True,
)
```

With `enable_subtitle=True`, the plugin advertises streaming support and
`AgentSession` uses its native stream. It reuses the same HTTP synthesis and
per-sentence retries, preserving provider start/end timestamps and confidence.
Sentence offsets use the decoded audio duration. For ICL 1.0 voices
(`seed-icl-1.0` or `volc.megatts.default`), `enable_timestamp=True` selects the
same native path. Outside a session, call `provider.stream()` directly when
timestamps are enabled.
If a sentence has no timing data, the native stream sends its transcript once
the request succeeds. The timestamp still points to the start of the sentence;
audio can already be playing when the transcript arrives.

Both modes support `synthesize()` for complete text. `update_options()` affects
newly created streams; an active native stream keeps its configuration across
all sentences. Change `model` after active synthesis finishes so metrics use the
correct resource ID. A manually created `StreamAdapter` continues to provide
sentence-level alignment.

For standalone scripts, pass a caller-managed `aiohttp.ClientSession` as
`http_session`, including when streaming. For example, to return WAV bytes:

```python
import aiohttp
from livekit.plugins import byteplus


async def synthesize_wav(text: str) -> bytes:
    async with aiohttp.ClientSession() as http_session:
        provider = byteplus.TTS(http_session=http_session)
        async with provider, provider.synthesize(text) as stream:
            return (await stream.collect()).to_wav_bytes()
```

When using `tts.FallbackAdapter`, configure timestamps **before** constructing
the adapter: it records its providers' capabilities at construction. If you
change the timestamp mode later, recreate the fallback adapter before using it
in a session.

Character usage is reported through LiveKit's standard `metrics_collected` event.
Available voices and resource IDs depend on the BytePlus account configuration.
