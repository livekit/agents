# Product stats for agents and plugins

Goal: LiveKit learns how the agents framework and its plugins behave across the fleet
(versions, provider errors, latency, retries, crashes), in key mode and token mode, with
development kept apart from production, without ever touching customer data.

## Names

| Where | Name |
| --- | --- |
| HTTP path | `/observability/productstats/agents/metrics/otlp/v0` |
| Collector route, Kafka topic, namespace | `ProductStatsRoute`, `productstats` |
| Rows | `service.name=livekit-agents` on every row |
| Attribute keys | `lk.productstats.*` |
| Rust modules | `abi::productstats`, `lk_agents_net::export::productstats` |
| Opt-out | `LIVEKIT_PRODUCT_STATS=0` (and `DO_NOT_TRACK=1`) |
| Docs | "product statistics" |

The name says who the data is for (LiveKit), not who sends it; the product path segment
scopes it. `/observability/productstats/{product}/{signal}/otlp/v0` is a family, `agents` its first member:

- `{product}` is a closed set: the collector registers one handler per product, never a
  wildcard, so an unknown product is a 404 and adding one is a reviewed change.
- The collector stamps the product on every row from the matched path, never from the body;
  `service.name` stays informational.
- Each product owns its schema, its `lk.productstats.*` keys and its dashboards; products
  share the route, the topic, the auth and the no-quota, no-flag policy.
- Every product keeps the same contract: LiveKit-only, no content, no PII, opt-out on the
  sending side. Customer-facing data never joins the family.

Avoided (all taken): `sdk` and `agent*` (client telemetry, agent insights, `agents`/`agentsv3`),
`telemetry`, `usage`, `health`, `diagnostics`, `vitals`, `pulse`, `fleet`, `analytics`.

## Two products, never mixed

| | Observability (customer data) | Product stats (LiveKit data) |
| --- | --- | --- |
| Purpose | the customer debugs their agent | LiveKit sees framework and plugin health |
| Reader | the customer, in their Cloud dashboard | LiveKit engineering only |
| Content | anything, incl. transcripts, prompts, recordings, `lk.pii.*` | a fixed schema; no content, no PII |
| Owner | the customer's project | LiveKit |
| Consent | project flag `EnableUserDataRecording` | opt-out env var, our terms |
| Billing | project observation quota | never billed |
| Path | `/observability/{signal}/otlp/v0` | `/observability/productstats/agents/metrics/otlp/v0` |
| Store | project namespaces the aggregator serves | `productstats`, no customer read touches it |

Rules:

- Nothing crosses: product stats never land in a customer namespace; observability never
  feeds product dashboards. They share encoder and transport code only.
- Disabling customer observability does not disable product stats, and the product stats
  opt-out does not disable customer observability.
- Independent of client telemetry: no `livekit-telemetry` crate, no client-sdk-js code, no
  `enable_client_telemetry` flag, no `clientWrite` grant, no client quota, no `client`
  namespace, no wait on their unmerged branches. The collector service is only the host.

## Why not the client route

- Customers see it: the aggregator serves `client_logs` in the customer log view
  (`customerLogMembers`).
- Customers pay for it: uploads count against the project's `client_observations` quota,
  metered as `client_collector`.
- Customers switch it off: the route is gated on `enable_client_telemetry`.
- Sharing it means routing on `service.name` after decoding: a sender-set field, so any
  `clientWrite` holder could bypass a customer's disable flag and quota.
- Every `Route` field differs (namespace, source, quota: none, gate: none, readers: none);
  what is shared is code, which this plan reuses anyway.

## Decisions

- **P1 Destination**: `ProductStatsRoute` in cloud-observability, under the existing
  `/observability/` mount at `/observability/productstats/`, namespace and topic
  `productstats`, no quota check or increment, no usage report (never billed), no project
  flag, 30-day lifetime. v1 registers only `agents`, but the handler is written per
  product (a product column stamped from the path) so the next product is one registration.
  The aggregator never reads it: customer queries are
  allowlists that do not name `productstats`, and a collector test pins that. Internal
  dashboards read the namespace directly.
- **P2 Signal**: OTLP/HTTP protobuf metrics only (aggregated, delta temporality, gzip, one
  export per minute per process). No traces, no log bodies. Discrete facts (crash or stall
  signature) are counters with typed labels.
- **P3 Schema**: declared once in ABI under `abi::productstats`; a `rust/check` rule fails if
  a product stats label type is `Content`, `GenAiContent`, free text, or a key under
  `lk.pii.*`. Labels are closed enums or bounded identifiers (provider, model, plugin name,
  version).
- **P4 Contents (v1)**:
  - resource: `service.name=livekit-agents`, framework version, Python version, OS/arch,
    the P7 `launch` and `kind` (`lk.productstats.runner.*`), plugin name + version per loaded
    plugin
  - per provider/model/operation (STT, TTS, LLM, realtime, EOT, VAD): requests, failures by
    typed `error.type`, retries, fallbacks taken, reconnects, stalls; histograms TTFB / TTFT /
    request duration (existing `DURATION_BOUNDS`)
  - process: job starts and outcomes (`ok | failed | cancelled`), crash and stall counts by
    signature (frame names only)
  - no room, participant, job, thread or agent names; no request ids
- **P5 Identity**: the project id, taken by the collector from the verified bearer; the agent
  sends no id of its own. Hosting comes from the agent's runner `kind` (the collector records
  hosting only with usage, which this route does not report).
- **P6 Auth**: the same bearer as customer observability: key mode signs `write` locally,
  token mode uses the job's observability token (#8759). Cloud hosts only: a non-Cloud
  `LIVEKIT_URL` sends nothing. In token mode process aggregates export with the most recent
  live job's token; with no job yet they stay in memory (one bounded window, dropped and
  counted when replaced).
- **P7 Runner detection**: `start` runs on laptops too, so the process derives what kind of
  runner it is once at start; every telemetry consumer reads the same `Runner` record
  (`abi::telemetry::runner`, closed ABI enums):

  | Field | Values | Source |
  | --- | --- | --- |
  | `launch` | `dev \| console \| simulation \| start \| none` | `CliArgs`; `none` when no `lk agent` command started the process (a script, a test) |
  | `kind` | `production \| development \| ci \| unknown` | derived, below |

  - `kind`, first match wins: `ci` if `CI=true` (set by GitHub Actions, GitLab and nearly
    every CI); `production` if Cloud-hosted (`LK_HOSTED_AGENTS`); `development` if `launch`
    is `dev | console | simulation`, or `start` on macOS or Windows; `production` if `start` on Linux; `unknown` if `launch=none`.
  - `CI` and `LK_HOSTED_AGENTS` are inputs only, not fields: `kind` already says CI, the
    collector records verified hosting, and OS is in the P4 resource.
  - Known miss: `start` on a Linux laptop counts as production. A field is added only if the
    dashboards show it matters.
  - One pure function (`Runner::detect`, table-tested with fake variables, like
    `AppConfig::from_vars`); the variable reads live in `lk_agents_net::env`, done once before
    the runtime starts. No hostname, user name or path is ever read.
- **P8 Opt-out**: on by default. `LIVEKIT_PRODUCT_STATS=0` (and `DO_NOT_TRACK=1`) disables it
  for the process, read once at start by the Rust core, before any instrument records.
  Documented in the README and the docs' privacy page.
- **P9 Loss**: drops (no credential, refused, queue) are counted locally and exported as
  counters on the next export, never silently.
- **Dropped for now**: a default-on customer-visible operational observability route; it
  returns only if customers ask to see plugin health in their own dashboard.

## Work

| # | Repo | Change | Who |
| --- | --- | --- | --- |
| 1 | cloud-observability | `ProductStatsRoute` under `/observability/productstats/`, bearer validation without project flag or quota, `productstats` schema + migration, test that no customer read reaches it | us, reviewed by collector owners |
| 2 | cloud-config | none: `/observability` is already routed to the collector everywhere | — |
| 3 | agents: runner detection | `abi::telemetry::runner::Runner` (P7), `Runner::detect` with its table test, the probes in `lk_agents_net::env`, `CliArgs` → `launch` | us |
| 4 | agents: ABI | `abi::productstats` instruments (P3/P4), resource keys, `rust/check` content-type rule, codegen | us |
| 5 | agents: net exporter | `export::productstats` destination beside the customer Cloud and App ones; metrics-only encode; P6 credential; Cloud-host rule; P9 counters | us |
| 6 | agents: runtime and inference | record P4 at the existing measurement points (inference attempt end, retry `Backoff::announce`, fallback, reconnect, stall sampler, job end); one shared recorder, never per plugin | us |
| 7 | agents: CLI and Python | P8 opt-out; plugin name/version from the `Plugin` registry | us |
| 8 | agents: tests | hermetic: export carries only declared product stats keys (no `lk.pii.*`, no GenAI content), opt-out sends nothing, non-Cloud URL sends nothing, token mode exports with a job token and holds without one, a customer observability refusal leaves product stats on; e2e: one export lands in staging `productstats` | us |

Order: 3-8 start now against a local OTLP collector (3 first: P4's resource reads it) and
land behind #8759; 1-2 in parallel. The Cloud endpoint is switched on once 1 is in staging and
the docs and terms wording is agreed.

## Open with others

- cloud-observability owners: review of the `ProductStatsRoute` PR (P1), retention, who owns
  the product dashboards. A review, not a dependency on their roadmap.
- dz: whether job tokens for a project with observability disabled still carry
  `observability.write` (P6 depends on it).
## Legal

Product stats are "Telemetry Data" under the Terms of Service §7.2 (web#7221, DPA web#7357,
merged 2026-11-19/20): technical, usage and operational data (model selections, performance
and reliability metrics, error rates, latency), not Customer Data, LiveKit as Controller,
retained up to 60 days. No new terms are needed. Constraints: never Customer Data (P3, P4),
retention ≤ 60 days (P1 uses 30), and the docs name the opt-out and point to §7.2.
