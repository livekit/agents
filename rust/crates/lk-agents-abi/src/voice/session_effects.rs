/// A user-turn hook result: updated text, history and whether it stopped the response.
use crate::voice::session_options::RecordingOptions;
use std::sync::Arc;

#[crate::host(file(module = "session_wire"))]
const _: () = ();

#[crate::host(constant)]
pub const DEFAULT_HOOK_BOUND: f64 = 15.0;
#[crate::host(constant)]
pub const DEFAULT_MAX_UNRECOVERABLE_ERRORS: i64 = 3;

#[crate::host(record(module = "session_wire", emit))]
#[derive(Clone)]
pub struct DefaultModelPlan {
    pub vad_model: Option<DefaultVadModel>,
    pub turn_detector: bool,
}

#[crate::host(record(module = "session_wire", emit))]
#[derive(Clone)]
pub enum DefaultVadModel {
    #[host(rename = "silero")]
    Silero,
}

#[crate::host(record(module = "session_wire", typed_dict, emit))]
#[derive(Clone)]
pub struct ExceededTurnReply {
    pub instructions: String,
    pub allow_interruptions: bool,
    pub tool_choice: crate::ToolChoice,
}

/// A job's plan for a session it starts, as the session's owner decides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StartPlan {
    pub recording: RecordingOptions,
    pub is_primary: bool,
    /// `is_primary and (session_host if given else True)`: a second session must never host.
    pub hosting: bool,
    /// `records_anything` on the resolved options.
    pub records: bool,
}

/// How a job's session starts, decided before its loop opens.
#[crate::host(functions)]
pub trait SessionStart {
    #[host(function)]
    fn default_session_models(
        vad_supplied: bool,
        detector_supplied: bool,
        realtime: bool,
    ) -> DefaultModelPlan;

    #[host(function)]
    fn user_turn_exceeded_reply() -> ExceededTurnReply;
}

/// What a filler's callable answered: nothing, its text to say, or anything else (a speech it
/// scheduled itself).
#[crate::host(record(module = "session_effects", extract, transparent))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FillerReply {
    Declined,
    Text(String),
    #[host(host_type = "builtins.object")]
    Spoke,
}

/// What `on_user_turn_completed` left: the message's text as the hook left it, the turn's items
/// when it changed them, and whether it raised `StopResponse`.
#[crate::host(record(module = "user_turn", dataclass, extract))]
#[derive(Debug, Clone, PartialEq)]
pub struct CompletedUserTurn {
    pub user_text: Option<String>,
    pub items: Option<Vec<crate::ChatItem>>,
    pub stop_response: bool,
    #[host(default = None)]
    pub guardrail: Option<GuardrailAction>,
}

/// The agent's hooks, run by the host and awaited by the core: each hook call is answered with
/// what its method returns, or `Failed` when it raises (after `hook_failed`). A hook still running
/// when the loop has returned is cancelled.
#[crate::host(proxy(host = "livekit.agents.voice.agent_session._AgentHooks"))]
pub trait SessionHooks: Send + Sync {
    /// `Agent.on_enter()` for `agent`, the `Agent` the host installed, with its `on_enter` span
    /// current (`trace`).
    #[host(await, name = "_core_on_enter")]
    fn on_enter<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        agent: &'a crate::HostRef,
    ) -> crate::BoxFuture<'a, Result<(), crate::errors::HostError>>;
    /// `Agent.on_exit()`, with its `on_exit` span current.
    #[host(await, name = "_core_on_exit")]
    fn on_exit<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        agent: &'a crate::HostRef,
    ) -> crate::BoxFuture<'a, Result<(), crate::errors::HostError>>;
    /// Framework ownership is native; the host only identifies its Python toolset objects.
    #[host(read_once, getter = "_toolsets")]
    fn toolset_scopes(&self) -> &Arc<dyn crate::llm::toolsets::ScopesPort>;
    #[host(call, name = "_core_toolset_resources")]
    fn toolset_resources(
        &self,
        tools: &crate::HostRef,
    ) -> Result<Vec<Arc<dyn crate::llm::toolsets::ToolsetHooks>>, crate::errors::HostError>;
    /// Python reflection runs after native acquisition so dynamically registered tools are visible.
    #[host(call, name = "_core_tool_infos")]
    fn tool_infos(
        &self,
        tools: &crate::HostRef,
    ) -> Result<Vec<crate::agent::FunctionToolInfo>, crate::errors::HostError>;
    /// The session closes: what runs beside it (AMD) closes first.
    #[host(await, name = "_core_closing")]
    fn closing(
        &self,
        cx: &crate::telemetry::Cx,
    ) -> crate::BoxFuture<'_, Result<(), crate::errors::HostError>>;
    /// `agent.on_user_turn_completed(turn_ctx, new_message)`, `turn_ctx` built from `chat_ctx`
    /// (a copy of the agent's own context). Its span is current.
    #[host(await, name = "_core_on_user_turn_completed")]
    fn on_user_turn_completed<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        agent: &'a crate::HostRef,
        chat_ctx: Vec<crate::ChatItem>,
        new_transcript: &'a str,
        turn: Option<u64>,
        transcript_confidence: Option<f64>,
    ) -> crate::BoxFuture<'a, Result<CompletedUserTurn, crate::errors::HostError>>;
    /// `agent.on_user_turn_exceeded(ev)`.
    #[host(await, name = "_core_on_user_turn_exceeded")]
    fn on_user_turn_exceeded<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        agent: &'a crate::HostRef,
        ev: &'a crate::voice::events::UserTurnExceededEvent,
    ) -> crate::BoxFuture<'a, Result<(), crate::errors::HostError>>;
    /// The `function_tools_executed` event emitted: each output's `reply_required` as its
    /// handlers left it.
    #[host(await, name = "_core_function_tools_executed")]
    fn function_tools_executed(
        &self,
        cx: &crate::telemetry::Cx,
        function_calls: Vec<crate::FunctionCall>,
        function_call_outputs: Vec<crate::FunctionCallOutput>,
    ) -> crate::BoxFuture<'_, Result<Vec<bool>, crate::errors::HostError>>;
    /// A filler's callable `source` called for `step`, awaited when it returns an awaitable.
    #[host(await, name = "_core_filler_source")]
    fn filler_source<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        source: &'a crate::HostRef,
        step: u32,
    ) -> crate::BoxFuture<'a, Result<FillerReply, crate::errors::HostError>>;
    /// Hook `hook` raised `error` (the exception itself, when there is one): logged.
    #[host(notify, name = "_core_hook_failed")]
    fn hook_failed(
        &self,
        hook: crate::voice::events::HookName,
        error: Option<crate::errors::CapturedError>,
    );
}

/// The session as its delivered events left it, a value that never changes: each event reaches
/// the host with the one it belongs to, so a callback reads the session as of its event.
#[crate::host(native(refused = "expected a native session state"))]
pub trait DeliveredState: std::any::Any + Send + Sync {}

/// `_core_SessionState`: one delivered state (the history and the agent's and user's states), as
/// the host reads it.
#[crate::host(class(name = "_core_SessionState", native = DeliveredState))]
pub trait SessionState: Send + Sync + Sized + 'static {
    /// `session.history`'s items, in history order: the host's own objects, the same ones each
    /// later state and every event naming the item hand back.
    #[host(getter)]
    fn history(&self) -> Vec<crate::HostRef>;

    /// `session.agent_state`: `"initializing"` until the first `agent_state_changed`.
    #[host(getter)]
    fn agent_state(&self) -> crate::voice::events::AgentState;

    /// `session.user_state`: `"listening"` until the first `user_state_changed`.
    #[host(getter)]
    fn user_state(&self) -> crate::voice::events::UserState;
}

/// Where a host session's events go: one notification per event, delivered in driver order on
/// the host loop.
#[crate::host(proxy(host = "livekit.agents.voice.agent_session.VoiceSession"))]
pub trait SessionEvents: Send + Sync {
    /// `wire`, with the session's state as of it.
    #[host(notify, name = "_core_event")]
    fn event(&self, wire: crate::voice::events::HostWire, state: Arc<dyn DeliveredState>);

    /// The host's objects for history items about to be delivered: the history holds these.
    #[host(call, name = "_core_history_items")]
    fn history_items(
        &self,
        items: Vec<crate::ChatItem>,
    ) -> Result<Vec<crate::HostRef>, crate::errors::HostError>;

    /// `str()` of the error record `error` is emitted with: the message the remote session sends.
    #[host(call, name = "_core_error_message")]
    fn error_message(
        &self,
        error: &crate::voice::events::SessionErrorWire,
    ) -> Result<String, crate::errors::HostError> {
        Ok(error.error.to_string())
    }

    /// The event stream ended, however the session's runtime ended: no event follows.
    #[host(notify, name = "_core_events_ended")]
    fn ended(&self) {}
}

/// The combined result of a user-turn guardrail. Only this reply may apply it.
#[crate::host(record(module = "user_turn", dataclass, emit, extract))]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuardrailAction {
    pub block: bool,
    pub say: Option<String>,
    pub instructions: Option<String>,
    pub tool_choice: Option<crate::ToolChoice>,
    pub tool_calls: Vec<crate::FunctionToolCall>,
}

/// Native guardrail held by the session and each reply that was admitted with it.
#[crate::host(native(refused = "expected a native decision guardrail"))]
pub trait Guardrail: Send + Sync {
    fn checks_user_turn(&self) -> bool;
    fn on_transcript(
        &self,
        cx: &crate::telemetry::Cx,
        text: String,
        history: &[crate::ChatItem],
        server_turns: bool,
    );
    fn on_turn_end(&self, turn: Option<u64>);
    fn on_turn_dropped(&self, turn: u64);

    fn check_input<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        request: &'a crate::ChatRequest,
        message: crate::ChatMessage,
    ) -> crate::BoxFuture<'a, Result<Option<GuardrailAction>, crate::errors::HostError>>;

    fn checks_sentences(&self) -> bool;

    fn check_sentence(
        &self,
        cx: &crate::telemetry::Cx,
        history: &[crate::ChatItem],
        prefix: String,
        speech_id: &str,
    ) -> crate::BoxFuture<'static, Option<GuardrailAction>>;
}
