//! The inference gateway's provider clients, detectors and fallback adapters, over the shared
//! transport of `lk-agents-net`.
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests drive Tokio's paused clock and spawn directly; the library is linted without"
    )
)]

/// The provider traits, re-exported so a call site names one crate.
pub use lk_agents_abi as abi;

// Conversation judges: model calls run concurrently on one conversation.
pub mod decision_gateway;
pub mod decisions;
pub mod delegation;
pub mod effects;
pub mod evals;

pub mod extra;
pub mod headers;
pub mod ids;
pub mod images;
pub mod provider;
pub mod retry;
// The two model-backed detectors: same credentials and transport as the providers below.
pub mod eot;
pub mod interruption;

// A full-duplex speech model run as the session's realtime model.
pub mod duplex;

// A fallback adapter is a provider assembled from other providers, over any `Arc<dyn Llm>`.
pub mod fallback;

// AMD has no socket of its own: it classifies a greeting with this crate's LLM and STT.
pub mod amd;

// The avatar sessions the gateway provisions: one create and one terminate over HTTPS.
pub mod avatar;
pub mod codecs;
pub mod credentials;

pub mod llm;
// `_core`'s inference lookups, declared in ABI.
pub mod local_models;
pub mod models;
// A plugin's provider WebSocket: the plugin encodes and decodes, the executor runs it.
pub mod stt;
pub mod telemetry;
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;
pub mod tts;
pub mod vad;
pub mod websocket;

pub use ids::{RequestKind, create_inference_request_id, shortuuid};

/// Resolves at `at` on `clock`; with no deadline it never resolves. Either way it waits on the
/// clock, so a host clock skipping time knows the waiting task is back to waiting.
pub(crate) async fn wait_for_deadline(clock: &dyn abi::Clock, at: Option<abi::Ts>) {
    clock.wait_until(at.unwrap_or(abi::Ts::from_nanos(u64::MAX))).await;
}
pub use llm::models::{drop_unsupported_params, min_reasoning_effort};

/// This crate, under the name every other crate calls it by, so `#[derive(Host)]` paths resolve
/// here too.
extern crate self as lk_agents_inference;

// Two network clients over this crate's transport.
pub mod realtime;
