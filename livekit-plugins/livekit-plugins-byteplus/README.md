# BytePlus TTS plugin for LiveKit Agents

This plugin supports overseas BytePlus [Seed TTS 3.0](https://docs.byteplus.com/en/docs/byteplusvoice/seed-tts-3)
for complete text over HTTP or incremental text over a bidirectional WebSocket.
The [LiveKit integration guide](https://docs.livekit.io/agents/models/tts/byteplus/)
will be available after the plugin is released.

## Installation

To try this PR before release, install from the repository root:

```bash
uv pip install -e ./livekit-agents -e ./livekit-plugins/livekit-plugins-byteplus
```

After the first PyPI release, install with `pip install livekit-plugins-byteplus`.

Set `BYTEPLUS_API_KEY` to a BytePlus API key authorized for the model and voice.
3.0 uses `X-Api-Key` and `model_id="dola-seed-tts-3.0"`. Choose a speaker ID from the
[overseas voice list](https://docs.byteplus.com/en/docs/byteplusvoice/voicelist-3-0)
or use a cloned voice your account can access.

| Method | Default Asia Pacific endpoint |
|---|---|
| `synthesize()` | `https://voice.ap-southeast-1.bytepluses.com/api/v3/text-to-speech/{voice_id}/streaming` |
| `stream()` | `wss://voice.ap-southeast-1.bytepluses.com/api/v3/text-to-speech/{voice_id}/streaming-input` |

To use the EU endpoint, set `BYTEPLUS_TTS_BASE_URL=https://voice.eu-west.bytepluses.com`.
You can also pass `base_url` to override the environment setting. Use the HTTPS origin;
the plugin adds the path and uses WSS when streaming text.

## LiveKit voice agents

```python
from livekit.agents import AgentSession
from livekit.plugins import byteplus

session = AgentSession(
    tts=byteplus.TTS(
        voice="multi_female_tuanzi_v3_uranus_bigtts",  # default voice
        language_code="zh",
        enable_subtitle=True,
        enable_markdown_filter=True,
        first_sentence_flush=True,
    ),
    tts_text_transforms=["filter_emoji"],
    use_tts_aligned_transcript=True,
)
```

By default, `AgentSession` uses the native [WebSocket](https://docs.byteplus.com/en/docs/byteplusvoice/seed-tts-3-0-websocket)
for streamed text, including when `enable_subtitle` is omitted. The plugin sends incremental
text on one connection while receiving audio. If you set `silence_duration` above zero, the
default agent uses LiveKit's HTTP stream adapter instead. It adds silence per request and
forwards sentence-level timing. For provider word timing in an agent, leave `silence_duration`
unset or zero. Subtitles are optional: when enabled, BytePlus
sends word timings in seconds in separate `alignment` events, which can arrive after the
audio for a batch. `use_tts_aligned_transcript=True` tells LiveKit to use this alignment.
Check the [language table](https://docs.byteplus.com/en/docs/byteplusvoice/seed-tts-3-0-language-support)
for availability. The EU endpoint does not support subtitles.

For realtime aligned captions, use the default PCM output. The plugin forwards the words
and times BytePlus returns. A segment with incomplete word timings is delivered as provider
text without invented times. If BytePlus sends no alignment, the plugin has no provider
caption for that audio.

Keep LiveKit's [synchronized transcription](https://docs.livekit.io/agents/multimodality/text/#synchronized-transcription-forwarding)
enabled and append deltas from `lk.transcription` on the client. The provider's word
times are relative to the whole synthesis stream, including across BytePlus wire batches.
An alignment event can contain a sentence even though only its first word is playing.
Rendering that event or the LLM text directly can show a paragraph too early. LiveKit
paces the deltas against server-side playout; it cannot show a word on time if its
alignment arrives late or measure when a particular device starts playing it.
If a custom player schedules its own captions, use `TextOutputOptions(sync_transcription=False,
json_format=True)` to receive the original word times and render them against the player's
audio clock. Displaying those packets immediately disables pacing.

For low-latency Chinese input, the example keeps LiveKit's emoji filter and lets BytePlus
parse Markdown. LiveKit's default Markdown transform may hold text until punctuation or a
separator before forwarding it to the plugin.

The native stream passes all input through LiveKit's streaming sentence tokenizer. It
sends each emitted sentence as a WebSocket `text` message and drains the last sentence
on `flush()` or `end_input()`. By default these sentences share one provider batch.
With `first_sentence_flush=True`, the plugin can submit the first sentence as a separate
batch while input is open and the next sentence has begun. A pause after `Dr.` does not
trigger a batch. This can reduce time to first audio but may change prosody at the boundary.

Use `instructions=["Warm and natural"]` for delivery instructions or put native
[Audio Tags](https://docs.byteplus.com/en/docs/byteplusvoice/audiotags) in the text,
for example `[happy] [laughs] Welcome back!`. Use the tags listed for the selected transport:
the WebSocket accepts a subset of the HTTP tags. The plugin forwards tags supplied by the
caller. It removes recognized directives from provider-aligned subtitles. A UI that displays
the original LLM text can still show the tags; the plugin does not rewrite chat history.

Tags may arrive across `push_text()` calls. A standalone `[happy]` or `[laughs]` is sent
to BytePlus like any other text. Provider errors keep their code, message and request ID.
If BytePlus ends the request successfully but returns no audio, LiveKit reports its usual
no-audio error. Empty or whitespace-only input ends normally.

## Complete text and standalone use

`synthesize()` sends one [HTTP request](https://docs.byteplus.com/en/docs/byteplusvoice/seed-tts-3-0-http-streaming)
and streams the audio as it arrives. In a standalone application, supply an
`aiohttp.ClientSession`; a LiveKit agent job provides its own session.

```python
import aiohttp
from livekit.plugins import byteplus


async def synthesize_wav(text: str) -> bytes:
    async with aiohttp.ClientSession() as http:
        async with byteplus.TTS(
            voice="multi_male_tim_v3_uranus_bigtts",
            language_code="en",
            http_session=http,
        ) as provider:
            async with provider.synthesize(text) as audio:
                return (await audio.collect()).to_wav_bytes()
```

`collect()` is convenient for short samples. To write long responses, iterate over the
audio frames and write `event.frame.data` to the WAV file as it arrives.

For incremental input outside an agent, use `provider.stream()`, call `push_text()`
as text arrives, then `end_input()`, and consume audio with `async for`:

```python
async with provider.stream() as audio:
    audio.push_text("Hello, ")
    audio.push_text("how can I help?")
    audio.end_input()
    async for event in audio:
        # Process event.frame as audio arrives.
        print(event.frame.samples_per_channel)
```

Use that block inside the provider context from the HTTP example. Use **one stream per
LiveKit segment**. If you call `flush()` explicitly, it ends that segment; create a new
stream for more text. `end_input()` includes the final flush. The receiver keeps reading
through the provider's `FLUSHED` events until `CLOSED`, so late subtitles are delivered.
Interrupt by closing the stream. The plugin does not retry a reply
after audio has been delivered. Retryable rate limits and server errors before output
follow LiveKit's `APIConnectOptions`. BytePlus [error codes](https://docs.byteplus.com/en/docs/byteplusvoice/seed-tts-3-0-errors)
and provider request IDs are available on errors.

## Synthesis options

| Setting | 3.0 behavior |
|---|---|
| Model and voice | Use `dola-seed-tts-3.0` and an authorized 3.0 voice. The old TTS and ICL models, preset IDs, and legacy App ID/access key authentication are unsupported. |
| Audio | The plugin explicitly requests PCM at 24000 Hz by default. Ogg Opus requires 48000 Hz. MP3/Opus accept 64000 or 160000 bps; 8000 Hz MP3 accepts only 64000. Omit `bit_rate` for PCM. |
| Speed and volume | Use `speed` and `volume` multipliers from 0.5 to 2.0. Both default to 1.0. |
| Language and style | `language_code` accepts LiveKit language names and regional codes: `english` and `en-US` use `en`; `en-GB` and `zh-CN-x-sichuan` keep their specific voice dialect. |
| Other 3.0 options | `text_normalization`, `pronunciation_dictionary` (a list of `term/correction` rules), and `similarity_boost` for cloned voices. |
| HTTP-only | Plain text is limited to 10000 characters. Use `synthesize(document, ssml=True)` for complete SSML instead of plain text. `silence_duration` appends trailing silence on HTTP. |

`update_options()` affects new streams. Set the sample rate at construction. Configure subtitles
before creating a `tts.FallbackAdapter`, which captures the providers' capabilities at construction.
