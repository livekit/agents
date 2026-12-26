#[crate::host(file(module = "a2a_metadata"))]
const _: () = ();

#[crate::host(constant(path = "livekit.agents.a2a"))]
pub const EXTENSION_URI: &str = "https://livekit.io/a2a/ext/agents/v1";
#[crate::host(constant)]
pub const EXTENSIONS_HEADER: &str = "A2A-Extensions";
/// Where an endpoint publishes its agent card, under `/<endpoint>`.
#[crate::host(constant(path = "livekit.agents.a2a"))]
pub const AGENT_CARD_PATH: &str = "/.well-known/agent-card.json";
/// Where an endpoint's JSON-RPC methods live, under `/<endpoint>`; the card's URL points here.
#[crate::host(constant)]
pub const RPC_PATH: &str = "/v1";
#[crate::host(constant(name = "CHANNEL"))]
pub const CHANNEL_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/channel";
#[crate::host(constant(name = "KIND"))]
pub const KIND_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/kind";
/// The delegating agent forwarded the caller's exact response. This does not imply approval.
#[crate::host(constant(name = "CALLER_RESPONSE"))]
pub const CALLER_RESPONSE_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/callerResponse";
#[crate::host(constant(name = "INTERRUPTED"))]
pub const INTERRUPTED_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/interrupted";
#[crate::host(constant(name = "INTERRUPTION_REASON"))]
pub const INTERRUPTION_REASON_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/interruptionReason";
#[crate::host(constant(name = "MERGED_INTO"))]
pub const MERGED_INTO_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/mergedInto";
#[crate::host(constant(name = "REASON"))]
pub const REASON_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/reason";
#[crate::host(constant(name = "VERBATIM"))]
pub const VERBATIM_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/verbatim";
/// A working message explicitly offered for conversational presentation, without requiring
/// extension negotiation. Unflagged working text is status, not an announcement request.
#[crate::host(constant(name = "PROGRESS", path = "livekit.agents.a2a"))]
pub const PROGRESS_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/progress";
#[crate::host(constant)]
pub const KIND_DELEGATION: &str = "delegation";
#[crate::host(constant)]
pub const KIND_CHAT_CTX: &str = "chat_ctx";
/// The frontend line included for this answer outside the normal transcript window.
#[crate::host(constant(name = "ANSWER_CONTEXT_ID"))]
pub const ANSWER_CONTEXT_ID_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/answerContextId";
#[crate::host(constant)]
pub const ANSWER_ARTIFACT_NAME: &str = "answer";

/// Active delegation ancestors, used to reject re-entry into their owned partitions.
#[crate::host(constant)]
pub const PARTITION_CHAIN_KEY: &str = "https://livekit.io/a2a/ext/agents/v1/partitionChain";
