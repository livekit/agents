//! `lk-agents-runtime`: I/O, Tokio execution, real clocks, task ownership and effect execution
//! for the synchronous cores.
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests drive Tokio's paused clock and spawn directly; the library is linted without"
    )
)]

/// The declared classes a core implements outright, which the extension reaches through here.
pub mod cores {
    pub use lk_agents_core::a2a::card::CardBuilder;
    pub use lk_agents_core::a2a::handler::HandlerOutcomes;
    pub use lk_agents_core::agent_authoring::{AgentConfig, ToolNames};
    pub use lk_agents_core::llm::chat_dict::ChatDict;
    pub use lk_agents_core::llm::ctx_diff::ChatDiffs;
    pub use lk_agents_core::llm::decisions::Decisions;
    pub use lk_agents_core::llm::history::ChatPlans;
    pub use lk_agents_core::markup::{ProviderMarkup, SpeechMarkup};
    pub use lk_agents_core::metrics::provider::{LlmMetricState, ProviderMetrics, TtsMetricState};
    pub use lk_agents_core::request::ConnectOptionsRules;
    pub use lk_agents_core::text::Languages;
    pub use lk_agents_core::tokenize::sentences::{SentenceStream, SpeechSentenceTokenizer};
    pub use lk_agents_core::tokenize::{
        BufferedTokenStream, SpeechTokenizer, SpeechWordTokenizer, WordStream,
    };
    pub use lk_agents_core::tool_outcome::ToolReports;
    pub use lk_agents_core::tool_search::{Bm25, Document as SearchDocument, ToolDiscovery};
}

// The cores' in-place `_core` registrations are linked with the extension only from a crate it
// links that names them.
extern crate lk_agents_media as _;
extern crate lk_agents_voice as _;

/// The provider clients, judges and detectors, wired to this process by [`process::env`]; the
/// extension names their declared classes through this path.
pub use lk_agents_inference as inference;
/// The shared transport, A2A credentials, the delegation client and telemetry's export (the host
/// span and tagger classes), wired the same way.
pub use lk_agents_net as net;
/// Thread storage over AgentDB and local SQLite, wired the same way.
pub use lk_agents_storage as storage;

pub mod a2a;
pub mod agent_run;
pub mod delegation;
pub mod host;
pub mod mcp;
mod output_validation;
pub mod persistence;
pub mod process;
pub mod recording;
mod session;
pub mod telemetry;

pub mod text_session;

pub use lk_agents_worker as worker;

/// Process launcher and its host adapters.
pub use lk_agents_cli as cli;

/// Synchronous media algorithms used by the generated host adapters.
pub use lk_agents_media as media;

/// The voice session queue owner and its I/O effect execution.
pub mod voice;

pub mod avatar;
/// Runtime room execution over the ABI-declared SDK capabilities.
pub mod room_io;
pub mod rtc;
pub mod tcp;

pub mod toolsets;

pub mod run_stream;
