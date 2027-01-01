# TrueOpen Customer Support Voice Agent

A multi-turn English customer support voice agent built with LiveKit Agents, pairing standard STT plugins (`livekit-plugins-deepgram` or `livekit-plugins-openai`) with [TrueOpen](https://llm.trueopen.ai/v1) OpenAI-compatible LLM and TTS endpoints.

| Stage | Plugin / Endpoint | Default Model |
| --- | --- | --- |
| Speech-to-Text (STT) | `livekit-plugins-deepgram` (or `livekit-plugins-openai`) | `nova-3` (`en`) |
| Language Model (LLM) | `livekit-plugins-openai` -> TrueOpen (`https://llm.trueopen.ai/v1`) | `huihui-ai/huihui-qwen3.8-27b-abliterated` |
| Text-to-Speech (TTS) | `livekit-plugins-openai` -> TrueOpen (`https://llm.trueopen.ai/v1`) | `qwen/qwen3-tts-1.7b` (voice `alloy`, 24 kHz PCM) |
| VAD & Barge-In | `livekit-plugins-silero` | Silero VAD (`turn_detection="vad"`, interruption enabled) |

> **Demo data notice:** All customer accounts, orders, and tickets in `support_desk.py` are synthetic in-memory fixtures with no real customer data.

## Key Implementation Details

1. **Low-TTFT OpenAI-compatible LLM (`enable_thinking=False`)**
   `create_trueopen_llm()` configures `openai.LLM` with:
   ```python
   extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
   ```
   This disables reasoning preambles on `huihui-ai/huihui-qwen3.8-27b-abliterated` so spoken replies stream immediately.

2. **Strict TrueOpen TTS input chunking (`<= 200 chars` AND `<= 600 UTF-8 bytes`)**
   TrueOpen's `qwen/qwen3-tts-1.7b` endpoint rejects `/v1/audio/speech` inputs above 200 Unicode characters or 600 UTF-8 bytes with HTTP 400. `trueopen_tts.py` implements:
   - `chunk_tts_text()` — sentence-aware splitting with automatic clause, word, and UTF-8 code-point fallbacks (preserving all text safely, including multi-byte UTF-8 characters).
   - `BoundedSentenceTokenizer` — streaming LiveKit `SentenceTokenizer` used by `tts.StreamAdapter` for low time-to-first-audio (TTFA) during LLM generation.
   - `TrueOpenTTS` — serialized wrapper (`asyncio.Lock`) around `openai.TTS` (`response_format="pcm"`, 24 kHz) so overlapping chunks never collide.

3. **Multi-turn conversation & barge-in (interruption)**
   `build_session()` configures `AgentSession` with Silero VAD, `turn_detection="vad"`, and `interruption.enabled=True`. When a caller speaks over the agent, LiveKit cancels the active TTS stream immediately and handles the new turn.

4. **Single-concurrency TTS constraint (important)**
   TrueOpen's hosted `qwen/qwen3-tts-1.7b` endpoint enforces **single-concurrency admission site-wide** and returns HTTP 429 (`capacity_exceeded`) if concurrent synthesis requests overlap. Because of this constraint:
   - This example serializes its own TTS requests via `asyncio.Lock` and sets `preemptive_generation.enabled=False` so it never triggers self-inflicted 429 errors.
   - This configuration is suited for **single-stream / single-caller demos and local evaluation**, not high-concurrency multi-call production centers.

## Prerequisites

- Python 3.10+ (3.12 recommended) and [uv](https://docs.astral.sh/uv/)
- `TRUEOPEN_API_KEY` for TrueOpen LLM and TTS
- An STT API key:
  - `DEEPGRAM_API_KEY` (default, `STT_PROVIDER=deepgram`), or
  - `OPENAI_API_KEY` (set `STT_PROVIDER=openai`)
- LiveKit credentials (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`) when connecting via WebRTC room mode (`dev` / `start`)

## Quick Start

From the repository root (see also [`examples/README.md`](../../README.md)):

```bash
uv sync --all-extras --dev
cp examples/voice_agents/trueopen_customer_support/.env.example .env.local
# Fill in TRUEOPEN_API_KEY, DEEPGRAM_API_KEY (or OPENAI_API_KEY),
# and LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET for room mode.
```

Run interactively in console mode (no LiveKit room required):

```bash
uv run examples/voice_agents/trueopen_customer_support/agent.py console
```

Or connect as a LiveKit worker:

```bash
uv run examples/voice_agents/trueopen_customer_support/agent.py dev
```

### Sample Demo Prompts

Use the synthetic fixtures in `support_desk.py`:

- *"Hi, I was charged twice for my monthly subscription. My email is alex.chen@example.com."* -> calls `lookup_account`, `lookup_order`, and `process_refund` for `ORD-1043`.
- *"Can you check order ORD-2019 for jordan.taylor@example.com?"* -> calls `lookup_order` and offers `create_support_ticket` since it is outside the 30-day window.
- Speak over the agent mid-sentence to verify immediate barge-in cancellation.

### Supported TTS Voices

`qwen/qwen3-tts-1.7b` accepts OpenAI voice aliases (`alloy`, `nova`, `echo`, `fable`, `onyx`, `shimmer`, `ash`, `ballad`, `coral`, `sage`, `verse`) and built-in preset speakers (`vivian`, `serena`, `ryan`, `aiden`, `uncle_fu`, `ono_anna`, `sohee`, `dylan`, `eric`). Set `TRUEOPEN_TTS_VOICE` to customize.

## Running Offline Tests

The offline unit and headless session test suite requires no API keys and opens no network ports:

```bash
uv run pytest -v -o addopts="" examples/voice_agents/trueopen_customer_support/test_chunker.py examples/voice_agents/trueopen_customer_support/test_agent.py
```
