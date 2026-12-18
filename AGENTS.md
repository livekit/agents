# Working in this repository

Agents 2.0 (`v2.0`) has a shared Rust core designed for Python, Node.js and additional
language bindings. Shared behavior belongs in Rust; bindings adapt it to each host language.

## Before editing

1. Read [CODE_STYLE.md](CODE_STYLE.md).
2. Read the relevant [feature contract](docs/README.md). Feature docs describe the intended
   API; inspect the implementation to determine what remains. Discuss unresolved API choices
   before changing the specification.
3. Follow the [execution path](docs/internals/architecture.md#execution-paths) to the owner.
   Read the relevant [implementation guide](docs/internals/README.md) before changing a boundary.
4. Check the working tree and preserve unrelated work.

## Repository map

| Path | Contents |
| --- | --- |
| `rust/crates/` | Shared core, I/O crates and native host-language bindings |
| `rust/ai_slop/` | Binding generators and build tools |
| `python/livekit-agents/` | Public Python API and host adapters |
| `python/livekit-plugins/` | Python provider plugins |
| `tests/` | Python host, plugin, smoke and E2E suites; shared fakes in `tests/fakes.py` |
| `examples/` | Frontend voice agents delegating to backend agents |
| `docs/` | Feature contracts and implementation guides |
| `bench/` | Performance benchmarks |

Place language packages under their language directory (`python/`, `node/`, etc.), with
native binding crates beside `lk-agents-py` in `rust/crates/`.

## Build and check

Run commands from the repository root. Python uses **uv**. The commands below cover Rust
and current Python tooling; keep other bindings' build and test commands with their packages.

| Task | Command |
| --- | --- |
| Install development dependencies | `make install` |
| Rebuild the Python extension | `make build` (`make build-debug` for native symbols) |
| Build all Rust crates, including FFmpeg | `make -C rust build` |
| Format/fix Python | `make fix` |
| Check Python formatting, lint and strict types | `make check` |
| Format Rust | `make -C rust format` |
| Check Rust formatting, Clippy, architecture and codegen | `make -C rust check` |
| Test architecture checks and generators | `make -C rust test-checks` |

Rust Make targets use `mbx` by default (`cargo install --locked mbx`). Pass
`CARGO_RUNNER=cargo` to use ordinary Cargo. Give each concurrent worktree its own
`CARGO_TARGET_DIR`. See [local builds](docs/internals/development.md#local-builds) for setup,
RTC linking, cache configuration and benchmarks.

## Test the changed behavior

Choose the suite for the layer that owns the behavior. Reuse existing fakes and fixtures.
Rebuild the affected native binding before testing changed Rust code through Python,
Node.js or another host language. Run equivalent conformance cases across bindings.

| Layer | Command |
| --- | --- |
| Rust crates, excluding bindings and DST | `make -C rust test` |
| Python binding contracts beside their Rust implementation | `make -C rust test-bindings` |
| Real executors over deterministic port fakes | `make -C rust dst` |
| Python bindings and host adapters | `uv run pytest tests/host` |
| Provider plugins against local peers | `uv run pytest tests/plugins` |
| Installed package and public API journeys | `uv run pytest tests/smoke` |
| All hermetic Python suites | `make test` |
| Real processes and LiveKit rooms | `make test-e2e` |

For a focused Python run, pass its file to `uv run pytest`. E2E requires `LIVEKIT_URL`,
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`; E2E scenarios may also require provider keys.
See [testing](docs/internals/testing.md) for fixture conventions and coverage boundaries.

## Running an agent

Use `lk agent dev`, `lk agent console` or `lk agent start`. The CLI's
`python main.py start [--dev]` and `python main.py console` calls are its internal interface.

## Releases

Change versions only in release PRs (`livekit-agents@X.Y.Z`), including `version.py` and
plugin `livekit-agents` dependency floors. Default to a patch bump; minor or major bumps
require explicit human confirmation.

## Before finishing

Run the checks and tests appropriate to the changed layers. Review the diff for unnecessary
abstractions, generated-file edits and unrelated changes. Report what changed, what ran,
and any unverified behavior. Do not claim a narrow check establishes broader correctness.
