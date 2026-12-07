# EchoNova plugin for LiveKit Agents

Support for [EchoNova](https://echonova.ai/) speech-to-text and text-to-speech in
LiveKit Agents. EchoNova is Arabic-first:

- **Speech-to-text**: real-time recognition of Modern Standard Arabic, Arabic dialects
  and English, including Arabic–English code-switching, with custom terminology.
- **Text-to-speech**: Arabic voices in Egyptian, Emirati, Saudi, Kuwaiti, Jordanian,
  Lebanese and Syrian dialects and in Fusha, plus English voices.

## Installation

```bash
pip install "livekit-agents[echonova]"
```

## Pre-requisites

You'll need an API key from EchoNova. Set it as an environment variable:
`ECHONOVA_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import echonova, silero

session = AgentSession(
    stt=echonova.STT(language="auto"),
    llm=inference.LLM("openai/gpt-4.1-mini"),
    tts=echonova.TTS(voice="<voice id>"),
    vad=silero.VAD.load(),
)
```

### Turn detection

EchoNova returns one final transcript per speech segment, with no interim results,
and does no voice activity detection on the server. Use a VAD, optionally with
LiveKit's turn detector: when they end the user's turn, the framework flushes the
STT stream, and the plugin asks EchoNova to transcribe the segment right away.
Speech longer than 15 seconds is transcribed in parts.

A segment's transcript arrives about 0.6 seconds after the flush. When the user pauses
mid-sentence, the turn already holds text, and a shorter endpointing delay can commit
it before the last words are transcribed. Set the minimum delay to about 0.8 seconds:

```python
session = AgentSession(
    stt=echonova.STT(language="auto"),
    # ...
    turn_handling={"endpointing": {"min_delay": 0.8}},
)
```

This rarely adds latency: a turn without a pause already waits for its transcript.

`turn_detection="stt"` is not supported, because the STT emits no end-of-speech
events of its own.

### Custom terminology

Correct names, products and jargon in transcripts:

```python
stt = echonova.STT(
    keywords=[
        "KYC",
        {"term": "SWIFT", "variants": ["سويفت"], "context_words": ["تحويل", "بنك"]},
    ],
)
```

Each entry is a term, or a dict with `term` plus optional `variants`, `blocked`,
`context_words` and `needs_context`. The transcript carries the corrected text. Up to
500 terms of up to 100 characters each.

Update the terms during a call without reconnecting; they apply from the next segment:

```python
stt.update_options(keywords=["IBAN", "SWIFT"])
```

Terms set through `AgentSession`'s speech-to-text context are merged with these.

### Voices

The voice sets the dialect. List the available voices and pick one by its id:

```python
tts = echonova.TTS()
for voice in await tts.list_voices():
    print(voice.id, voice.display_name, voice.language, voice.gender)
```

## Full example

```python
from dotenv import load_dotenv

from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, inference
from livekit.plugins import echonova, silero

load_dotenv()

server = AgentServer()


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "أنت مساعد صوتي ودود. أجب باللغة التي يتحدث بها المستخدم، "
                "واجعل إجاباتك قصيرة وواضحة ومناسبة للقراءة بصوت عالٍ."
            )
        )


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=echonova.STT(language="auto"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=echonova.TTS(voice="<voice id>"),
        vad=silero.VAD.load(),
        turn_handling={"endpointing": {"min_delay": 0.8}},
    )

    await session.start(agent=Assistant(), room=ctx.room)
    await ctx.connect()


if __name__ == "__main__":
    agents.cli.run_app(server)
```

## Parameters

### `echonova.STT`

| Parameter | Default | Description |
| --- | --- | --- |
| `language` | `"auto"` | `"auto"` detects Arabic or English per segment; `"ar"` or `"en"` fixes it. |
| `sample_rate` | `16000` | Rate of the audio sent to EchoNova, 8000–48000 Hz. Input is resampled. |
| `keywords` | `None` | Custom terminology, see above. |
| `numbers_as_digits` | `True` | Write numbers as digits. Applies to `recognize()` only. |
| `api_key` | `ECHONOVA_API_KEY` | API key, if not set in the environment. |
| `base_url` | `ECHONOVA_BASE_URL` or `https://api.echonova.ai` | API base URL. |

### `echonova.TTS`

| Parameter | Default | Description |
| --- | --- | --- |
| `voice` | `fu_ayman` (Fusha) | Voice id; the voice sets the dialect. |
| `speed` | `1.0` | Speaking rate, 0.5–2.0. |
| `cfg` | `2.0` | Guidance strength, 1–5. |
| `num_steps` | `48` | Synthesis steps: 16, 32, 48, 64 or 128. More is slower and smoother. |
| `normalize` | `True` | Spell out numbers, dates and symbols. |
| `tashkeel` | `False` | Add diacritics before reading (Fusha voices). |
| `expressiveness` | `0` | How strongly emotions tagged in the text are performed, 0–3. |
| `text_pacing` | `False` | Batch sentences while earlier audio plays. |
| `api_key` | `ECHONOVA_API_KEY` | API key, if not set in the environment. |
| `base_url` | `ECHONOVA_BASE_URL` or `https://api.echonova.ai` | API base URL. |

## Limits

A workspace runs up to 10 concurrent streams, shared between speech-to-text and
text-to-speech. Each agent session uses one of each.
