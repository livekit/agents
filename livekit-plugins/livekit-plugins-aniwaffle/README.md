# Aniwaffle TTS for LiveKit Agents

Give an agent a Japanese or English voice using [Aniwaffle](https://aniwaffle.com/).
The plugin sends complete utterances to `POST /v1/tts` and streams incremental text
and PCM audio over `/v1/tts/stream`. Aniwaffle handles synthesis under your workspace account.

## Run from source

From the root of this checkout in a fresh Python 3.10–3.14 environment, install the
SDK and plugin together. No published Aniwaffle plugin package is required.

```sh
python -m pip install -e ./livekit-agents -e ./livekit-plugins/livekit-plugins-aniwaffle
```

Set `ANIWAFFLE_API_KEY` in the agent server environment using a key from
[Aniwaffle Studio](https://aniwaffle.com/app/keys). Keep the key out of browser code
and source control.

The [voice example](examples/voice_agent.py) uses LiveKit Inference for English speech
recognition and language generation. Set `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and
`LIVEKIT_API_SECRET` for a LiveKit Cloud project with access to those models.
Running the example can consume usage on both services.

```sh
python livekit-plugins/livekit-plugins-aniwaffle/examples/voice_agent.py dev
```

Join the project using a LiveKit Agents client. Ask for a picnic idea, then ask
what to pack for it. Listen for an answer that uses the first turn.

## Add speech to an existing agent

Keep the existing STT, LLM, and turn settings. Pass this instance as the
`tts` argument of `AgentSession`.

```python
from livekit.plugins import aniwaffle

speech = aniwaffle.TTS(voice="builtin_voice_051", model="waffle:0.1-flash-preview")
```

The default voice is Nagi (`builtin_voice_062`). This example selects Maki.
Use `GET /v1/voices` to list the voices available to your account.
The default model is Waffle Mono Flash. See [model IDs](https://aniwaffle.com/docs/models)
for Waffle Mono and Waffle Stereo. Use 24 kHz unless your workspace supports
44.1 or 48 kHz. Stereo needs a two-channel room output.

The plugin preserves supported [delivery cues](https://aniwaffle.com/docs/emotion-tags),
such as `<happy>一緒に行こう！</happy>`. Check the transcript shown to your users
for visible tags. For the Japan endpoint, set `base_url="https://jp.aniwaffle.com"`.
Other endpoints require an explicit key.

Replies are divided by LiveKit's `blingfire.SentenceTokenizer`, which joins short
sentences. To start speaking after the first one, for example with short Japanese
sentences, pass a tokenizer that keeps them apart:

```python
from livekit.agents import tokenize

speech = aniwaffle.TTS(tokenizer=tokenize.blingfire.SentenceTokenizer(min_sentence_len=1))
```

For coding assistants, put a speech transform **before** `filter_markdown`.
The default filter removes backticks before the plugin sees the text. The
[English example](examples/voice_agent.py) names angle and square brackets in
single-backtick inline code, so a quoted `<details open>` is spoken while real
HTML formatting is removed. Adapt those words for your language. This example
does not parse fenced code blocks or multiline code.
