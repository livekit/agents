# AssemblyAI plugin for LiveKit Agents

Support for Streaming Speech-to-Text and Streaming Text-to-Speech from AssemblyAI.

More information is available in the docs for the [STT](https://docs.livekit.io/agents/integrations/stt/assemblyai/) integration and for AssemblyAI's [Streaming TTS](https://www.assemblyai.com/docs/tts/getting-started/quickstart).

## Installation

```bash
pip install livekit-plugins-assemblyai
```

## Pre-requisites

You'll need to specify an AssemblyAI API Key. It can be set as environment variable: `ASSEMBLYAI_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import assemblyai

session = AgentSession(
    stt=assemblyai.STT(model="assemblyai-stt-3-7-realtime-agent", mode="balanced"),
    tts=assemblyai.TTS(
        voice="49c443a4-8a1d-5f7e-b70b-98bdbd9823c3",  # Audrey
    ),
    # let AssemblyAI decide when the user has finished speaking
    turn_handling=TurnHandlingOptions(turn_detection="stt"),
    # use the TTS word timings for the transcript and for what an interrupted reply said
    use_tts_aligned_transcript=True,
    # ... llm, vad, etc.
)
```

### Speech-to-text

`assemblyai.STT` streams AssemblyAI-STT-3.7-Realtime-Agent by default (`model`). Useful options:

- `mode`: `"min_latency"`, `"balanced"`, `"max_accuracy"` or `"manual"` (see below).
- `language_codes`: steer transcription toward one or more expected languages (`"es"` or
  `["en", "es"]`).
- `prompt`: context about the audio, such as its domain or scenario, to help recognize likely
  vocabulary (up to 1,750 characters).
- `keyterms_prompt`: names and terms the model should get right.

#### Manual mode

To let a LiveKit turn detector decide when the user is done, set `mode="manual"`. AssemblyAI then
doesn't end turns on short pauses. When LiveKit ends the turn, the plugin sends AssemblyAI a
`ForceEndpoint` and gets that turn's final transcript back right away.

```python
from livekit.agents import AgentSession, TurnHandlingOptions, inference
from livekit.plugins import assemblyai

session = AgentSession(
    stt=assemblyai.STT(model="assemblyai-stt-3-7-realtime-agent", mode="manual"),
    vad=inference.VAD(),
    turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    # ... llm, tts, etc.
)
```

Manual mode needs `assemblyai-stt-3-7-realtime-agent` and a LiveKit turn detector or VAD turn
detection, and doesn't support `speaker_labels` yet. Leave `min_turn_silence` unset. `max_turn_silence` (10 s by default) only ends a turn
when LiveKit never does. See
[manual mode](https://www.assemblyai.com/docs/streaming/turn-detection#manual-mode).

### Text-to-speech

`assemblyai.TTS` streams speech over a pooled WebSocket and cancels in-flight audio when the user
interrupts. Useful options:

- `voice`: a voice's id, from the [voice library](https://www.assemblyai.com/docs/tts/voices)
  or a custom (cloned) voice. Slugs such as `"aai-linda-3"` also work, but can change, while ids
  don't. Without `voice`, the plugin uses Audrey, unless `language` is set: then AssemblyAI picks
  that language's default voice.
- `language`: a code such as `"es"` or `"ja"`, or an English name such as `"cantonese"`, set
  independently of the voice. Set it to the language of the text: AssemblyAI doesn't detect it.
  Without it, a voice speaks its own language.
- `model`: leave it out unless you need a particular model. AssemblyAI then runs the default model
  of the session's language, and `tts.model` reports which one it used.
- `base_url`: the US data zone by default; `wss://tts.eu.assemblyai.com` keeps data in the EU.
- `word_timestamps`: per-word timings (default `True`). With
  `AgentSession(use_tts_aligned_transcript=True)`, LiveKit uses them to sync the transcript and to
  record an interrupted reply up to the word the user heard.

Call `tts.prewarm()` to open the session before the first reply.

#### Models and languages

| Model | Languages |
|---|---|
| `assemblyai-tts-1` | English, Spanish, German, French, Italian, Portuguese (the default model for these six) |
| `assemblyai-tts-1-1` | The six above, plus Japanese, Vietnamese, Chinese (Mandarin), Swedish, Dutch, Russian, Danish, Hindi, Arabic, Norwegian, Romanian, Finnish, Korean, Urdu, Catalan, Hebrew, Turkish, Cantonese and Afrikaans (the default model for these 19) |

Each model speaks its voices in any of its languages, though a voice sounds best in its own
language. Voices recorded in the first six languages work on both models, and voices recorded in
the 19 newer ones on `assemblyai-tts-1-1` only: to have one of those speak one of the first six
languages, pass `model="assemblyai-tts-1-1"`.

Language codes are mapped to AssemblyAI's language names: `"yue"`, `"zh-HK"` and `"zh-MO"` select
Cantonese, and the other Chinese codes Mandarin; `"nb"` and `"nn"` select Norwegian, and `"iw"`
Hebrew.

In Japanese, Chinese and Cantonese, word timings come per Han or kana character, and the aligned
transcript keeps the text's own spacing, so it reads `我用iPhone15拍照。` rather than with a space
after every character.
