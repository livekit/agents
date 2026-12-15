# Avatar

A voice agent with a talking-head avatar you can swap mid-conversation.
Pick a persona from the dropdown — Leila, Jess, a software engineer, a
cat, a fox, a Tavus face, or an Atmee avatar — and the agent's face, voice,
and personality all change without dropping the call. Each persona picks its
avatar provider (`provider="lemonslice"`, `"tavus"` or `"atmee"` in
[`personas.py`](./personas.py)), so you can switch providers mid-call too.

Try it in the [LiveKit Playground](https://agents.livekit.io/?example=avatar).

> **Inference variant:** [`inference_agent.py`](./inference_agent.py) is a
> minimal version that provisions the avatar through **LiveKit Inference**
> instead of the BYOK plugin — no `LEMONSLICE_API_KEY` is needed; the agent
> authenticates with your LiveKit credentials and the gateway creates the
> provider session with LiveKit's wholesale key. Requires the
> `avatar_lemonslice` feature flag on your project. Run with
> `uv run inference_agent.py dev` and set `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
> `LIVEKIT_API_SECRET`, and `LEMONSLICE_IMAGE_URL`.

## What's in here

- **9 personas** to choose from — each has its own face, voice, system
  prompt, and idle/speaking body-language hints.
- **Live persona switching** — the dropdown fires a `set_avatar` RPC; a
  short hold tone plays while the avatar reconnects with the new face
  and voice.
- **Hero motions** — for **Leila**, **Jess**, and **Mr Fox**, the LLM can
  trigger wave, dance, or turn via tool calls (one motion at a time,
  ~6 seconds each). They wave automatically when the session starts.
- **Facial emotions** — for the **Tavus** persona, the LLM sets the
  face's emotion (happiness, sadness, surprise, …) via a `set_emotion`
  tool call as the mood of the conversation changes. The **Atmee**
  persona sets a warm face and a wave from app code when it starts.
- **The avatar's own voice** — the **Atmee (own voice)** persona speaks
  in the Atmee avatar's voice (`atmee.TTS`, text mode). With `expressive=True`,
  the LLM can steer both speech and facial expressions. Text mode needs a v2 avatar.
- **LiveKit Inference** for STT + LLM (Deepgram Nova-3 + Gemini 3.5
  Flash), Cartesia for TTS, [LemonSlice](https://lemonslice.com),
  [Tavus](https://tavus.io) or [Atmee](https://www.atmee.ai) for the
  avatar video.

## Running it locally

You'll need:

- A LiveKit Cloud project (`LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`,
  `LIVEKIT_URL`).
- For LemonSlice personas, including the default, get an API key from
  [lemonslice.com](https://lemonslice.com). Export it as
  `LEMONSLICE_API_KEY`.
- For the Tavus persona, a Tavus API key exported as `TAVUS_API_KEY`.
  Optionally set `TAVUS_FACE_ID` / `TAVUS_PAL_ID` (or `face_id` on the
  persona); otherwise the stock pal is used.
- For the Atmee persona, an Atmee API key exported as `ATMEE_API_KEY`,
  and the avatar to render as `ATMEE_AVATAR_ID` (or `avatar_id` on the
  persona). Create one in the [Atmee studio](https://www.atmee.ai) or with
  the [Atmee API](https://www.atmee.ai/docs/api/create-avatar).

Run these commands from the repository root.

```bash
uv sync --all-extras --dev
uv run examples/avatar/agent.py dev
```

Connect from any LiveKit client. Set the starting persona in the job metadata.
Use `{"set_avatar": "atmee_text"}` for the avatar’s own voice,
`{"set_avatar": "atmee"}` for Atmee with Cartesia, or
`{"set_avatar": "tavus"}` for Tavus. The default persona is Leila.

## Adding or editing personas

Everything lives in [`personas.py`](./personas.py). Each entry has:

- `image_url` — the picture LemonSlice will animate.
- `voice_id` — a Cartesia voice id.
- `system_prompt` — who the persona *is*. Keep it tight; the shared
  `COMMON_INSTRUCTIONS` block already covers global rules (be brief,
  no markdown, etc.).
- `speaking_prompt` / `idle_prompt` — short body-language cues sent to
  LemonSlice (`agent_prompt` / `agent_idle_prompt`).

To add a persona, append a new `Persona(...)` to the `PERSONAS` dict.
The playground UI auto-discovers it once
[`examples/playground.yaml`](../playground.yaml) is updated too.

## How persona switching works

When the playground dropdown changes, the frontend calls the agent's
`set_avatar` RPC. The agent:

1. Plays a short hold tone in the background.
2. Closes the current avatar session.
3. Opens a fresh one with the new face + body-language prompts.
4. Swaps the TTS voice + system prompt.
5. Greets you as the new persona.

No reconnect, no page refresh — the same call, with a different face.

## Files

```
agent.py        entry point + the set_avatar RPC
actions.py      pose controller (opening wave + LLM tool motions)
personas.py     the 9 personas and the shared prompt rules
hold_music.py   the soft three-note "please wait" tone
Dockerfile      for cloud deploys
```
