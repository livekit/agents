# Pronunciada plugin for LiveKit Agents

Pronunciation scoring for [LiveKit Agents](https://github.com/livekit/agents), with [Pronunciada](https://github.com/moglearn/pronunciada).

Your agent asks the user to say a sentence. `TurnScorer` keeps the audio of the user's turn and tells you how well each word and each sound was pronounced. It runs on the machine the agent runs on, with a 52 MB model and no API key, in ten languages: English, Mandarin, Japanese, Spanish, French, German, Italian, Portuguese, Russian and Korean.

## Installation

```bash
pip install livekit-plugins-pronunciada
```

Mandarin and Japanese need Pronunciada's text front ends: `pip install "pronunciada[zh]"` or `"pronunciada[ja]"`.

## Usage

```python
from livekit.agents import Agent
from livekit.plugins import pronunciada


class Tutor(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a pronunciation tutor.")
        self.scorer = pronunciada.TurnScorer(lang="en")
        self.sentence = "It was a beautiful day for a float"

    async def on_enter(self) -> None:
        self.scorer.attach(self.session)  # follow when the user starts and stops speaking

    async def stt_node(self, audio, model_settings):
        # the audio goes on to speech recognition unchanged; the scorer keeps a copy
        return Agent.default.stt_node(self, self.scorer.listen(audio), model_settings)

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        result = await self.scorer.score(self.sentence)
        if result is None:
            return
        weak = [w.text for w in result.words if w.prob < 0.5]
        turn_ctx.add_message(
            role="system",
            content=f"Pronunciation score {result.prob:.2f}. Words to practice: {', '.join(weak) or 'none'}.",
        )
```

`score` returns a `pronunciada.SentenceResult`. `result.prob` is the sentence, `result.words[i].prob` a word and `result.words[i].phones[j].prob` a sound: each is the probability, from 0 to 1, that a human rater would accept it. The fields are described in the [Pronunciada README](https://github.com/moglearn/pronunciada#readme).

Scoring runs in a worker thread and takes about 50 ms for a three-second turn on a laptop. The model is downloaded the first time a turn is scored.

## Options

| Argument | Default | What it does |
|---|---|---|
| `lang` | `"en"` | Language of the reference text. `score(text, lang=...)` overrides it for one call. |
| `pre_roll_secs` | `0.5` | Audio kept from before the user was reported as speaking. |
| `tail_secs` | `0.2` | Audio kept after the user was reported as no longer speaking. |
| `min_secs`, `max_secs` | `0.2`, `30` | Least audio scored, longest stretch kept. |
| `max_pause_secs` | `3.0` | A silence longer than this starts a new turn. |
| `strictness` | `0.5` | 0 is lenient, 1 is strict. |
| `scorer_options` | `None` | Further arguments for `pronunciada.score`. |

Without `attach`, `score` uses all the audio since the previous `score` call.

A turn that is never scored does not leak into the next one: the scorer starts a new turn when the session commits the user's message, and after any silence longer than `max_pause_secs`.

## Compatibility

Tested with Pronunciada 1.3.0.

## License

Apache-2.0. The licenses of Pronunciada's models and word lists are listed in its [licensing notes](https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md).
