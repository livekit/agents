use std::sync::Arc;

use crate::errors::{HostError, Invalid};
use crate::llm::decisions::{Decision, DecisionModel, DecisionResponse};
use crate::telemetry::Cx;
use crate::voice::session_effects::GuardrailAction;
use crate::{BoxFuture, ChatItem, ChatMessage, ChatRequest};
use indexmap::IndexMap;

#[crate::host(file(module = "guardrail"))]
const _: () = ();

#[crate::host(record(module = "guardrail", emit, extract))]
#[crate::host(wire_strs)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardrailHook {
    UserTurn,
    AgentSentence,
    AgentTurn,
}

#[crate::host(record(module = "guardrail", dataclass, extract))]
#[derive(Clone, Debug)]
pub struct GuardrailCheck {
    pub handler: String,
    pub hook: GuardrailHook,
    pub decisions: IndexMap<String, Decision>,
    pub history: bool,
    pub timeout: f64,
    pub block_on_error: bool,
    pub eager: bool,
    pub enabled: bool,
}

#[crate::host(record(module = "guardrail", dataclass, extract))]
#[derive(Clone, Debug)]
pub struct GuardrailUpdate {
    pub decisions: Option<IndexMap<String, Decision>>,
    pub history: Option<bool>,
    pub timeout: Option<f64>,
    pub block_on_error: Option<bool>,
    pub enabled: Option<bool>,
}

#[crate::host(record(module = "guardrail", dataclass, emit))]
#[derive(Clone, Debug)]
pub struct GuardrailResult {
    pub hook: GuardrailHook,
    pub response: DecisionResponse,
    pub input_text: String,
    pub speech_id: Option<String>,
    pub item_id: Option<String>,
}

/// A registered application callback. The host checks the callable's argument types.
#[crate::host(proxy(host = "livekit.agents.beta.guardrail._Handler", owns))]
pub trait GuardrailHandler: Send + Sync {
    #[host(await, name = "_core_decide")]
    fn decide<'a>(
        &'a self,
        cx: &Cx,
        event: GuardrailResult,
        request: &'a ChatRequest,
        direct: bool,
    ) -> BoxFuture<'a, Result<Option<GuardrailAction>, HostError>>;
}

#[crate::host(class(name = "DecisionGuardrail", native = crate::voice::session_effects::Guardrail))]
pub trait DecisionGuardrail: Send + Sync + Sized + 'static {
    #[host(env)]
    type Env;

    #[host(new)]
    fn new(env: &Self::Env, model: Arc<dyn DecisionModel>) -> Self;

    #[host(call)]
    fn register(
        &self,
        handler: Arc<dyn GuardrailHandler>,
        check: GuardrailCheck,
    ) -> Result<(), Invalid>;

    #[host(call)]
    fn update(&self, indices: Vec<usize>, update: GuardrailUpdate) -> Result<(), Invalid>;

    #[host(call)]
    fn enabled(&self, hook: GuardrailHook) -> bool;

    #[host(call)]
    fn transcribed(
        &self,
        cx: Cx,
        transcript_text: String,
        history: Vec<ChatItem>,
        server_turns: bool,
    ) -> Result<(), Invalid>;

    #[host(call)]
    fn observe(
        &self,
        cx: Cx,
        message: ChatMessage,
        history: Vec<ChatItem>,
        speech_id: Option<String>,
    ) -> Result<(), Invalid>;

    /// Freeze the current transcript for its recognition turn, or discard it.
    #[host(call)]
    fn end_turn(&self, turn: Option<u64>);

    #[host(call)]
    fn discard(&self, turn: u64);

    #[host(await)]
    async fn check(
        &self,
        cx: Cx,
        turn: Option<u64>,
        history: Vec<ChatItem>,
        message: ChatMessage,
        tools: crate::llm::fallback::HostTools,
        realtime: Option<crate::llm::realtime::RealtimeCapabilities>,
    ) -> Option<GuardrailAction>;

    #[host(await)]
    async fn aclose(&self);
}
