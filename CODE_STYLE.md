# Code style

Repository rules for Rust and its Python, Node.js and future language bindings. Prefer
readable, typed code with clear ownership and few concepts. Feature contracts live in
[docs](docs/README.md); [AGENTS.md](AGENTS.md) describes the development workflow.

The Rust core implements shared behavior. Language bindings expose it to Python, Node.js
and other hosts. ABI (`lk-agents-abi`) declares the types and interfaces shared across that
boundary; code generation produces their bindings.

- [Architecture](#architecture)
- [Code organization](#code-organization)
- [Types and APIs](#types-and-apis)
- [Functions and naming](#functions-and-naming)
- [Errors and recovery](#errors-and-recovery)
- [Concurrency and cancellation](#concurrency-and-cancellation)
- [Host bindings](#host-bindings)
- [Telemetry](#telemetry)
- [Comments and invariants](#comments-and-invariants)
- [Tests](#tests)

## Architecture

### Keep one owner for each decision

Implement reusable framework behavior once in Rust so Python, Node.js and other bindings
share it. Keep language bindings focused on host adaptation; do not duplicate validation,
defaults, lifecycle rules or orchestration in each language. Extend ABI and code generation
when a binding needs a Rust capability. Application callbacks and plugin-specific behavior
may remain in their host language.

Core and voice own synchronous decisions. Runtime performs the requested work and returns
results identified by the request they answer. Provider, worker, storage and
transport I/O belong to their respective crates. Host languages, including Python and Node.js,
own their integration, plugins and application callbacks. Preserve the explicit
[crate graph](rust/check/src/graph.rs); only language bindings and deterministic simulation
testing (DST) depend on runtime.
Core never depends on storage. New bindings extend the graph without adding host dependencies
to shared decision code.

### Use sans-I/O where it improves testability

A sans-I/O state machine owns state and decisions. Its caller supplies events and the current
time; the machine updates its state and returns effects describing work to perform elsewhere.
For example, it can request a model call without opening a connection itself.

Use this separation when stateful logic becomes complex or its event/time orderings need
simulation tests. Keep simple computations as ordinary functions and straightforward I/O as
async Rust.

### Keep decision state self-contained

Decision code in ABI, core, voice and media follows these restrictions:

- Receive time, IDs and random seeds as inputs. Do not read system time, generate randomness
  or inspect environment variables and process state.
- Do not spawn tasks or threads, run async code, or use locks, atomics or unbounded channels.
- Use `BTreeMap`/`BTreeSet` or `IndexMap` for deterministic iteration over decision state.

Their dependency trees exclude Tokio, futures, pyo3, network/database clients and LiveKit SDKs;
`livekit-protocol` records are allowed.

### Make every DST run reproducible

Deterministic simulation testing (DST) runs production code in a controlled environment.
With the same build, configuration, inputs, seed and scheduling policy, a run must repeat the
same execution order and observable outcomes. This applies to every component exercised in DST.

Control time, randomness, IDs, task wakeups and external completions through supplied, seeded
or recorded inputs. Uncontrolled OS threads, wall-clock time and live services must not decide
simulated outcomes. Control or fake their results before they enter the simulation, including
native thread-pool completions. Locks and queues are compatible with DST when their users
follow the controlled schedule and use supplied clocks.

DST can run real async executors with injected `Spawner`/`Clock` and controlled boundary
implementations; participation does not require a component to become a sans-I/O machine.
See [harness coverage](docs/internals/testing.md#deterministic-simulation-testing),
[execution and scheduling](rust/crates/lk-agents-fuzz/README.md#follow-execution-and-observations)
and [partial-order sampling](docs/internals/testing.md#partial-order-sampling).

### Generate mechanical code

Declare shared exports, defaults and conversions once in ABI. Fix missing accessors in the
schema or generator. Generate pure forwarding APIs; keep handwritten host code host-specific.
Never edit generated output by hand.
See [bindings](docs/internals/bindings.md).

## Code organization

### Keep related implementation together

Organize by domain and responsibility. Keep helpers beside their users; avoid tiny forwarding
files and pointless directory layers. A module with children uses `name/mod.rs`; leaf modules
use `name.rs`. Never put `name.rs` beside a `name/` directory. Handwritten Rust files must
stay within 1,250 lines; split by responsibility.

### Keep the machine's public interface in public.rs

Each state-machine component has a public contract and a private implementation:

```text
<subject>/
├── mod.rs          # Public exports
├── public.rs       # Machine inputs, outputs and supporting public types
└── machine/
    └── mod.rs      # State and transitions
```

`public.rs` declares input events, configuration, outcomes, effects and supporting payload types.
Callers use it to understand what the machine accepts and produces. Types have domain
names such as `AgentRunEvent` and `AgentRunEffect`. Effects contain data and resource IDs,
never executable closures. Shared records come from ABI without duplicate declarations.

`machine/` owns state, transitions and private coordination. Its entry point is `machine/mod.rs`.
Organize submachines and helpers in separate files within `machine/` by responsibility.
The subject's `mod.rs` exports the contract and machine entry points. Each domain has one
cohesive interface, without per-enum files or wrapper types. Unrelated notifications belong
to their own domains.
See [source layout](docs/internals/architecture.md#state-machine-source-layout).

## Types and APIs

### Represent coupled lifecycle state together

Use private enums to represent mutually exclusive phases and the data valid in each phase.
For example, an upload is not complete when the last byte is sent; it still needs the server's
confirmation:

```rust
enum UploadState {
    Sending { num_bytes_sent: u64 },
    AwaitingConfirmation,
    Completed { receipt: Receipt },
    Failed { error: UploadError },
}
```

The receipt exists only in `Completed`. Separate `sending`, `completed` and `failed` flags
would allow contradictory states, such as completed and failed at once. These phases are
internal machine state; confirmation is an input, and sending data is an effect.
Independent facts may remain ordinary fields. Handle task termination and duplicate inputs
without leaving operations waiting forever or processing their completion twice.

### Use typed schemas when keys are known

Use typed schemas for every payload with known keys, including in `lk-agents-py` and other
host-binding crates. Decode untyped input once; use generated records, accessors and upstream
serializers afterward. Avoid handwritten `dict.get("field")`, JSON indexing and string-based
attribute lookup for known fields. Fix missing accessors in the schema or generator.
Fixed sets of framework values, such as lifecycle statuses, use ABI enums with generated
string representations. Maps with application-defined keys and provider payloads passed
through without interpretation may remain dynamic.

Handle future provider messages according to their protocol. Unknown message variants must
not cause panics; malformed known messages still follow their validation/error contract.

### Keep public APIs idiomatic and fully typed

Preserve the application's context and output types through agents, run contexts and results.
Do not replace them with public `Any`/`any`. Express the shared contract through idiomatic
Python and Node.js/TypeScript APIs; a private Rust enum need not become many tiny host classes.
Generate language adaptation without independently choosing defaults, ownership or errors.
Prefer fields over getters/setters unless a method protects an invariant.

Use named records for values crossing between Rust and a host language. Tuples are limited
to scalar pairs (strings, bytes or numbers), such as headers or ranges.

## Functions and naming

### Add abstractions only when necessary

Keep APIs small: a few robust, flexible primitives are easier to understand and compose.
Add a struct, trait, wrapper or method only when it enforces a necessary invariant, owns a
resource or meaningfully simplifies real callers. Reuse existing mechanisms and keep trivial
operations visible.

Keep related state and the code that changes it under one owner where possible. Sharing that
state across components adds locks, coordination and cleanup responsibilities. Before adding
helpers to manage those responsibilities, check whether one component can own the work instead.

### Group related arguments into a configuration struct

Use a configuration struct when positional arguments become difficult to read. Named fields
make each argument's purpose visible:

```rust
connect(ConnectionOptions {
    url,
    max_retries: 3,
    timeout: Duration::from_secs(10),
});
```

Reuse existing configuration types. Choose based on clarity rather than a fixed argument
count; not every function needs an options struct. Python keyword arguments and named
Node.js/TypeScript options serve the same purpose.

### Prefer direct control flow

Use branches, early returns and intermediate names to expose decisions and ordering. Use
iterator chains for clear transformations; use loops when chains hide mutations or failures.
Extract cohesive operations, keeping their inputs and consequences visible at the call site.
See [Google's iterator guidance](https://google.github.io/styleguide/rustguide.html#dont-use-iterator-combinator-chains-when-direct-iteration-is-clearer)
(avoid long, complex chains; prefer named intermediate values or loops when clearer).

### Give code room to breathe

- Group related lines; separate distinct steps with a blank line.
- Use names that explain their role: `command_tx`, `worker_config`, `background`.
- Keep an operation together; avoid tiny helpers that force readers to jump between files.
- Import types such as `BlockingIo` instead of repeating long paths, unless qualification
  clarifies an ambiguity or follows a specific convention such as `telemetry::Item`.

Before:

```rust
fn start(cfg: WorkerConfig, io: lk_agents_net::blocking_io::BlockingIo) -> Worker {
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let w = Worker::new(cfg, io, rx);
    w.attach(tx);
    w
}
```

After:

```rust
use lk_agents_net::blocking_io::BlockingIo;
use tokio::sync::mpsc;

fn start(config: WorkerConfig, blocking_io: BlockingIo) -> Worker {
    let (command_tx, command_rx) = mpsc::channel(64);

    let worker = Worker::new(config, blocking_io, command_rx);
    worker.attach(command_tx);

    worker
}
```

### Use established domain names

Preserve API vocabulary across languages. Name protocols for their domain: `AgentRunEffect`,
`AvatarEvent`, `UserTurnCommitDecision`. Avoid bare `Event` or `Effect`, including import
aliases. Private phases can use contextual names such as `Phase`.

Prefer symmetry when operations have natural counterparts, such as `begin_segment()` and
`end_segment()`. Symmetry is a readability preference; it does not require unused methods,
callbacks or events.

### Name counts, queries and operations consistently

Follow [Google's Rust naming guidance](https://google.github.io/styleguide/rustguide.html#naming-methods)
and the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/naming.html).
Use `num_` for domain counts in methods, fields and locals (`numPendingRequests`
in Node.js/TypeScript). Name what is actually counted; preserve standard names such as `len()`
and iterator `count()`.

## Errors and recovery

### Branch on typed errors

- Use existing `ApiError`, `StorageError`, typed `HostError`, cancellation and invalid-input
  kinds. Add an error variant only when a caller takes a different action for it.
- Keep diagnostic detail in the message, but never branch on that message. Avoid
  `Result<_, String>`, which loses the typed failure information.
- Handle every awaited result, including its error path. An operation whose failure is always
  safe to ignore returns `()` and documents why.
- Runtime reports failures to the decision owner. It does not log an error and silently
  choose a fallback.

### Keep retries in one layer

Use the shared request/retry machinery; do not add independent retry loops at each layer.
A provider retrying internally and a wrapper retrying the same call multiply attempts and
make deadlines harder to reason about. Assign the retry budget to one owner.
See [retry execution](docs/internals/runtime.md#retries-and-adapters) for the primitives.

## Concurrency and cancellation

### Use async in execution and I/O code

`async`/`.await` belongs in runtime and the I/O crates: net, inference, worker and storage,
plus host-binding adapters and async telemetry work. Decision machines remain synchronous.
Use the existing process runtime and injected execution primitives; do not introduce another
executor or runtime in a component.

### Use injected execution primitives

- `Spawner` starts work on the supplied executor; `Clock` supplies time and waits. Use them
  instead of direct Tokio spawning, runtime or time APIs outside their declared exemptions.
- `TaskSet` owns related tasks; `ScopedTask` holds an individual task. Work that outlives its
  caller uses the owner's `TaskSet` or `owned::Background`, which schedules work under that
  owner; never detach it.
- Use `parking_lot` for locks and `blocking_io` or the media pool for blocking work.
- Use `media_queue` to feed audio consumers, with its buffering policy instead of bounded
  channels that fail when full.

### Reuse the shared networking layer

`lk-agents-net` provides the common transport infrastructure:

- `http` supplies the shared HTTP client; `sse` decodes server-sent events.
- `dns` resolves names through the platform resolver on the blocking I/O pool.
- `websocket` supplies shared WebSocket connection handling.
- `transport` defines interfaces for HTTP and WebSocket operations that tests can replace
  with controlled implementations.

Use these implementations instead of creating separate clients, resolvers or socket adapters.
Keep direct socket access inside declared boundary adapters.

### Keep raced futures safe to cancel

`select!` drops losing futures. Every raced future must be safe to drop at any await point.

- Race cancellation-safe waits, such as receiving an item or observing a cancellation signal.
- Keep operations with partial progress pinned outside the race and poll them by mutable
  reference. Retain them until completion or explicit cancellation and cleanup.
- Do not race a future that removes an item and then awaits processing without retaining
  ownership of that item when cancelled.
- In DST executor modules, use `biased;`. Put data branches (`next()`/`recv()`) before a
  producer's `run()` branch, and account for queued data before completing teardown.

### Make waits terminate through ownership

`signal` is the shared waitable-state primitive in `lk-agents-net`. It pairs a writer
(`Producer`) with readers (`Cell`); readers observe updates and learn when the writer ends.

- Keep the producer in the task or loop that makes progress. Its drop resolves readers,
  returning `Err(Ended)` if the requested state was never reached.
- Use `signal::Shared` when several parties update the state. Include a terminal state every
  waiter accepts, so shutdown cannot leave a waiter blocked.
- Share asynchronous work through an owning task, with its result published through `signal`.
- Use `TaskSet::scoped_feeding` for tasks that report to a machine; it reports task termination
  so the machine cannot wait for a result that will never arrive.
- Keep raw `Notify`, `watch` and futures `Shared` inside the signal primitive. Host waits must
  resolve when their session ends.

### Register closeable resources with Owned

`owned::Owned` pairs a resource with its close operation. Explicit close runs that operation;
dropping the guard schedules bounded cleanup in the owner's task set.

Wrap a stream, track or connection as soon as it is acquired, before the next await. Otherwise,
cancellation during that await can skip the code that would close it. Keep the guard until
another owner accepts responsibility for the resource.

### Let cleanup finish after cancellation

An operation's deadline stops its work; cleanup still needs an owner and its own bounded
completion. Avoid a second timeout around an operation that already manages its deadline.

For example, a model request reaches its 10-second deadline while a stream is open. Cancel
the request and close the stream within its cleanup budget. A second timeout must not drop
that close operation halfway through. `Owned` keeps the same close running if its waiter
is cancelled.

Do not put a write or send directly inside a timeout race: it may be dropped after partial
progress. Use the request/transport machinery to report the timeout and retain cleanup ownership.
See [timeout lifecycle](docs/internals/runtime.md#timeout-lifecycle).

## Host bindings

### Keep host access at the declared boundary

Declare shared exports in ABI and generate their Python, Node.js and other language bindings.
Generated proxies forward calls between Rust and host objects. `HostInvoker` is the interface
through which framework code invokes application callbacks. Keep interpreter objects and
event-loop adaptation inside the binding. Plugin base classes implement every method their
proxy calls.

### Preserve callback context and stream ownership

- Release locks before calling host code or dropping host objects. Never hold a lock across
  an await.
- Preserve the host's execution context through callbacks, stream reads and cleanup. A callback
  must keep its invocation and tracing context after it resumes.
- Close returned streams even when nobody consumes them.
- Awaited host calls receive the enclosing `&telemetry::Cx`, the operation's tracing context.
  Use `Cx::NONE` only for per-item calls and background loops without an enclosing operation.

### Keep interpreter details in the binding

`pyo3` integrates Rust with Python; it belongs only in `lk-agents-py`. Keep interpreter locks,
object access and event-loop integration out of shared Rust code. Follow the
[binding contracts](docs/internals/bindings.md), including Python's
[GIL boundary](docs/internals/bindings.md#the-gil-boundary).

### Keep process ownership explicit

`ProcessEnv` supplies the process runtime and services through the declared host environment.
An OS-process owner kills its child on drop unless the child has been reaped (its exit collected).

## Telemetry

### Declare once and qualify at use sites

Declare spans, metrics and attribute keys in ABI. Refer to them as `telemetry::Item`; do not
import item names directly or repeat their keys as string literals at emission sites.

Sans-I/O machines record through their supplied `Trace`. `ScopedSpan` and `Tracer`, which
manage live spans, and `start`/`end`/`measure` calls belong outside decision code.

See [telemetry](docs/internals/telemetry.md) for the recording and export mechanisms.

## Comments and invariants

### Explain contracts rather than narrating code

Document component responsibilities, state/input/output meanings and surprising invariants.
Keep comments beside their subject; omit narrative preambles and migration diaries. Preserve
useful API documentation in the host language's conventions, including Google-style Python
docstrings and Node.js/TypeScript documentation comments. Source code states its contract
directly, without `docs/*.md` pointers.

### Explain invariants and unsafe boundaries

Outside tests/fuzz, use `?`, typed errors or `expect` explaining the invariant; no `unwrap`.
Every `#[allow]` needs `reason = "..."`. Every unsafe block needs a `// SAFETY:` comment;
keep unsafe code in narrow OS/FFI/codec adapters, with ownership and lifetime checks.

## Tests

### Test observable regressions

Use existing fakes and standard runners. Test public outcomes, events/effects and wire payloads;
avoid trivial configuration readbacks, private request-count proxies and third-party behavior
tests. Run equivalent conformance cases through Python, Node.js and future bindings, asserting
the same contract outcomes rather than identical scheduler traces.

### Control time and model real failures

Hermetic tests run without live services or credentials. In every host language, control
time and await events instead of real pauses. A negative assertion waits for an event proving
its observation window closed: for example, await request completion before checking that
no retry was sent.

DST regressions exercise production code through controlled boundaries. Reproduce ordering
and cancellation bugs there when the affected path is covered. Model lost answers after commit
and failure after partial output, as well as ordinary failures. See
[testing](docs/internals/testing.md) for coverage and test conventions.
