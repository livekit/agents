pub mod assertions;
pub mod authoring;
pub mod resources;
pub mod run;
pub mod stream;

use serde_json::{Map, Value};

use crate::errors::HostError;
use crate::invoke::Scope;
use crate::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
use crate::llm::tool_executor::{Approval, ToolReport};
use crate::utils::host_ref::HostRef;
use crate::{FunctionCall, ToolSpec};
use std::sync::Arc;

/// What a tool's run reports: its outcome, the call's `extra` as the body left it, and what a
/// delegate it ran in process (an agent tool) consumed, which the caller's usage includes.
#[crate::host(record(module = "tool_report", dataclass, extract))]
#[derive(Debug, Clone)]
pub struct ToolCompletion {
    pub report: ToolReport,
    pub extra: Map<String, Value>,
    #[host(default = None)]
    pub usage: Option<crate::usage::Usage>,
}

/// A definition no invocation can run.
#[crate::host(record(module = "agent_run", emit))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentError {
    /// A raw-schema tool has no signature to bind validated arguments to.
    ApprovalOnRawSchema {
        tool: String,
    },
    DuplicateTool {
        tool: String,
    },
    /// The name the structured output is offered under.
    ReservedToolName {
        tool: String,
    },
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ApprovalOnRawSchema { tool } => {
                write!(f, "tool `{tool}` has a raw schema and cannot require approval")
            }
            Self::DuplicateTool { tool } => write!(f, "tool `{tool}` is registered twice"),
            Self::ReservedToolName { tool } => {
                write!(f, "tool `{tool}` uses the name reserved for the structured output")
            }
        }
    }
}

impl std::error::Error for AgentError {}

/// What one host callback runs within, captured when the owning operation was created (a
/// `run()` call entry), never from whichever task dispatches it later.
#[crate::host(record(module = "agent_run", emit))]
#[derive(Debug, Clone)]
pub struct Invocation {
    /// This callback, unique within its agent invocation: what [`AgentCallbacks::cancel`] names.
    pub operation: u64,
    /// The agent invocation this callback belongs to.
    pub invocation_id: String,
    pub agent_name: String,
    pub execution_id: Option<String>,
    pub frame_id: Option<crate::text_session::FrameId>,
    pub history: Vec<crate::ChatItem>,
    /// The tool call, for a tool's preparation, read-back and body.
    pub function_call: Option<FunctionCall>,
    /// The call's approval scope: the body runs on a granted read-back.
    pub approval: Option<Approval>,
    /// The reply's speech (`_core.SpeechHandle`), for a callback a voice session runs.
    #[host(default = None)]
    pub speech: Option<std::sync::Arc<dyn crate::voice::speech_handle::Speech>>,
    /// The host execution context captured at the operation's entry (Python: a
    /// `contextvars.Context`); the adapter enters a copy of it for the callback.
    #[host(skip)]
    pub host_context: Option<HostRef>,
}

/// What a host call runs in: the host context captured at its operation's entry, and the
/// framework scopes that operation holds; the span it runs under is its `cx`. A `#[host(context)]`
/// proxy parameter is one; a proxy call without one runs in the context captured when the proxy
/// was taken, else (taken with no running loop) the one of the operation driving the call
/// (`lk_agents_net::task::host_context`), holding no scope.
pub trait HostContext {
    fn host_context(&self) -> Option<&HostRef>;

    fn holds(&self, scope: Scope) -> bool {
        let _ = scope;
        false
    }
}

impl HostContext for HostRef {
    fn host_context(&self) -> Option<&HostRef> {
        Some(self)
    }
}

/// A proxy's context: the one it captured when taken, else the one its driving operation set.
impl HostContext for Option<HostRef> {
    fn host_context(&self) -> Option<&HostRef> {
        self.as_ref()
    }
}

impl HostContext for Invocation {
    fn host_context(&self) -> Option<&HostRef> {
        self.host_context.as_ref()
    }

    fn holds(&self, scope: Scope) -> bool {
        match scope {
            Scope::Agent => true,
            Scope::ToolCall => self.function_call.is_some(),
            Scope::Approval => self.approval.is_some(),
            Scope::Speech => self.speech.is_some(),
            Scope::Job => false,
        }
    }
}

/// The validated arguments a call is identified by: their JSON, or a fingerprint the host
/// declares for a value JSON cannot represent.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, PartialEq)]
pub enum ArgumentIdentity {
    #[host(field = "value")]
    Json(Value),
    #[host(field = "value")]
    Fingerprint(String),
}

/// Arguments the host bound and validated: `prepared` holds them for the body.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone)]
pub struct PreparedArguments {
    pub prepared: HostRef,
    pub identity: ArgumentIdentity,
}

/// Decoding, binding or validation of a call's arguments failed: feedback for the model. The
/// framework (decoding) or the host raises it; its message is the feedback.
#[crate::host(error(raised = "livekit.agents.voice.agent_run.ToolArgumentError"))]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ToolArgumentError {
    pub message: String,
}

impl From<String> for ToolArgumentError {
    fn from(message: String) -> Self {
        ToolArgumentError { message }
    }
}

/// What a read-back function returned.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, PartialEq)]
pub enum ReadBackAnswer {
    #[host(field = "question")]
    Question(String),
    /// A detail is missing before there is anything to approve.
    InputRequired { question: String, verbatim: bool },
}

/// An output candidate for the host to validate.
#[crate::host(record(module = "agent_run", emit))]
#[derive(Debug, Clone, PartialEq)]
pub enum OutputCandidate {
    #[host(field = "text")]
    Text(String),
    /// `final_result`'s value, unwrapped.
    #[host(field = "value")]
    Value(Value),
}

/// An available JSON representation, including JSON null. Absence means the host value
/// has no persistent representation.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone)]
pub struct SerializedOutput {
    pub value: Value,
}

/// The host's verdict on an output candidate.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone)]
pub enum ValidatedOutput {
    /// Accepted: a `str` output's final text, or the validated value the host keeps.
    Accepted {
        text: Option<String>,
        value: Option<HostRef>,
        #[host(default = None)]
        serialized: Option<SerializedOutput>,
    },
    /// `ModelRetry` or a validation error: the model corrects its output.
    #[host(field = "reason")]
    Retry(String),
    /// A validator or output function failed outright.
    #[host(field = "error")]
    Failed(String),
}

/// A `tool_handling` template the framework asks the host to render (`AsyncToolOptions`), with
/// the arguments its `*PromptArgs` names.
#[crate::host(record(module = "agent_run", emit))]
#[derive(Debug, Clone, PartialEq)]
pub enum ToolTemplate {
    /// `on_duplicate="reject"` refused a call of `function_name` while `fnc_calls_json` run.
    DuplicateReject { function_name: String, fnc_calls_json: Vec<String>, fnc_calls_text: String },
    /// `on_duplicate="confirm"` asks the model to call again to confirm.
    DuplicateConfirm { function_name: String, fnc_calls_json: Vec<String>, fnc_calls_text: String },
    /// The deferred reply's instructions for the updates `call_ids`, the last still the record's
    /// tail: the agent has not spoken since.
    ReplyAtTail { call_ids: Vec<String> },
    /// The deferred reply's instructions when newer items came after the updates.
    ReplyMaybeCovered { call_ids: Vec<String> },
}

/// An `AsyncToolOptions` key: the host's `ctx.update` template, or the one overriding a
/// [`ToolTemplate`].
#[crate::host(record(module = "agent_run", emit))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolTemplateKey {
    #[host(rename = "update_template")]
    Update,
    #[host(rename = "duplicate_reject_template")]
    DuplicateReject,
    #[host(rename = "duplicate_confirm_template")]
    DuplicateConfirm,
    #[host(rename = "reply_at_tail_template")]
    ReplyAtTail,
    #[host(rename = "reply_maybe_covered_template")]
    ReplyMaybeCovered,
}

impl ToolTemplate {
    pub fn key(&self) -> ToolTemplateKey {
        match self {
            ToolTemplate::DuplicateReject { .. } => ToolTemplateKey::DuplicateReject,
            ToolTemplate::DuplicateConfirm { .. } => ToolTemplateKey::DuplicateConfirm,
            ToolTemplate::ReplyAtTail { .. } => ToolTemplateKey::ReplyAtTail,
            ToolTemplate::ReplyMaybeCovered { .. } => ToolTemplateKey::ReplyMaybeCovered,
        }
    }
}

/// The application callbacks of one agent definition, run by the host object of
/// `livekit.agents.voice.agent_run.AgentCallbacks` (its methods carry these names). Every call
/// carries its [`Invocation`] and runs in a copy of the host context it captured; the caller's
/// context is never entered or changed.
#[crate::host(proxy(host = "livekit.agents.voice.agent_run.AgentCallbacks"))]
pub trait AgentCallbacks: Send + Sync {
    /// The surrounding managed turn's verdict; true yields before a model call or delivery.
    #[host(await)]
    fn checkpoint<'a>(
        &'a self,
        _cx: &crate::telemetry::Cx,
        #[host(context)] _invocation: &'a Invocation,
    ) -> crate::BoxFuture<'a, Result<bool, HostError>> {
        Box::pin(async move { Ok(false) })
    }

    /// The `@agent.instructions` functions, rendered and joined.
    #[host(await)]
    fn render_instructions<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
    ) -> crate::BoxFuture<'a, Result<String, HostError>>;

    /// The tools available for this model step, after toolset discovery.
    #[host(await)]
    fn list_tools<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
    ) -> crate::BoxFuture<'a, Result<Vec<FunctionToolInfo>, HostError>>;

    /// Binds the call's arguments to the tool's signature and validates them, in the call's
    /// invocation scope.
    #[host(await, requires(tool_call))]
    fn prepare_tool<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
        arguments: Map<String, Value>,
    ) -> crate::BoxFuture<'a, Result<Result<PreparedArguments, ToolArgumentError>, HostError>>;

    /// The tool's read-back function on the prepared arguments.
    #[host(await, requires(tool_call))]
    fn read_back<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
        prepared: &'a HostRef,
    ) -> crate::BoxFuture<'a, Result<ReadBackAnswer, HostError>>;

    /// Runs the body with the prepared arguments and classifies what it returned or raised.
    #[host(await, requires(tool_call))]
    fn run_tool<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
        prepared: &'a HostRef,
    ) -> crate::BoxFuture<'a, Result<ToolCompletion, HostError>>;

    /// Validate a VoiceTask completion through the application's Python output type and validators.
    /// Voice decides when this callback is needed.
    #[host(await, requires(tool_call))]
    fn validate_tool_completion<'a>(
        &'a self,
        _cx: &crate::telemetry::Cx,
        #[host(context)] _invocation: &'a Invocation,
        _prepared: &'a HostRef,
        report: crate::llm::tool_executor::ToolReport,
    ) -> crate::BoxFuture<'a, Result<crate::llm::tool_executor::ToolReport, HostError>> {
        Box::pin(async move { Ok(report) })
    }

    /// The output type, validators and output function on a candidate.
    #[host(await)]
    fn validate_output<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        #[host(context)] invocation: &'a Invocation,
        candidate: OutputCandidate,
    ) -> crate::BoxFuture<'a, Result<ValidatedOutput, HostError>>;

    /// The agent's `tool_handling` template for `template`, or its toolset's when the
    /// invocation's call is of a tool whose toolset overrides it, rendered with its arguments.
    /// `None` keeps the framework's text.
    #[host(await)]
    fn render_template<'a>(
        &'a self,
        _cx: &crate::telemetry::Cx,
        #[host(context)] _invocation: &'a Invocation,
        _key: ToolTemplateKey,
        _template: ToolTemplate,
    ) -> crate::BoxFuture<'a, Result<Option<String>, HostError>> {
        Box::pin(async move { Ok(None) })
    }

    /// Cancels the callback in flight for `invocation` (its tool call, when it has one). Its
    /// awaited call still settles, with the cancellation as its outcome.
    #[host(notify)]
    fn cancel(&self, #[host(context)] invocation: &Invocation);

    /// The person's reply to the question the expert of `invocation`'s delegated call asked,
    /// forwarded to the call's body by its voice session.
    #[host(notify, requires(tool_call))]
    fn answer_expert(
        &self,
        #[host(context)] _invocation: &Invocation,
        _answer: crate::a2a::remote::DelegationInput,
    ) {
    }
}

/// The shared agent definition (agents.md "Agent"): reusable configuration every invocation reads
/// and none mutates. Host callables (tool bodies, validators, instruction functions, output
/// functions, read-backs) stay in the host; the definition says which of them exist.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, PartialEq)]
pub struct AgentDefinition {
    pub name: String,
    /// The static instructions.
    pub instructions: String,
    /// `@agent.instructions` functions are registered: the host renders them before each request.
    pub dynamic_instructions: bool,
    pub tools: Vec<FunctionToolInfo>,
    pub output: OutputSpec,
    pub retries: Retries,
}

/// One agent as a voice session installs it (an `update_agent` frame, a `VoiceTask`): its
/// definition, the host running its callbacks, and the host context they run in, captured when
/// the frame was built. Only `_core.VoiceAgent` is one.
#[crate::host(native(refused = "expected an agent's voice frame (`_core.VoiceAgent`)"))]
pub trait AgentFrame: Send + Sync {
    fn definition(&self) -> &AgentDefinition;
    fn toolset_scope(&self) -> u64 {
        crate::llm::toolsets::SESSION_TOOLSET_SCOPE
    }
    fn host(&self) -> &Arc<dyn AgentCallbacks>;
    fn host_context(&self) -> &HostRef;
}

impl std::fmt::Debug for dyn AgentFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentFrame").field("agent", &self.definition().name).finish()
    }
}

/// `_core.VoiceAgent(definition, host, host_context)`: an [`AgentFrame`], built where the
/// definition converts.
#[crate::host(class(name = "VoiceAgent", native = AgentFrame))]
pub trait VoiceAgent: AgentFrame + Sized + 'static {
    #[host(new)]
    fn new(
        definition: AgentDefinition,
        host: Arc<dyn AgentCallbacks>,
        host_context: HostRef,
        #[host(default = 0)] toolset_scope: u64,
    ) -> Self;
}

/// `FunctionToolInfo`: one tool as the model and the gate see it.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionToolInfo {
    pub spec: ToolSpec,
    /// Declared by a raw JSON schema (`raw_schema=`, MCP): no signature to validate against.
    #[host(default = false)]
    pub raw_schema: bool,
    /// `needs_approval=`: the body runs only on an answered read-back.
    #[host(default = None)]
    pub needs_approval: Option<ReadBack>,
    #[host(default = "allow")]
    pub on_duplicate: DuplicateMode,
    #[host(default = "name")]
    pub duplicate_scope: DuplicateScope,
    /// `retries=` on the tool: its own budget in place of the run's `Retries.tools`.
    #[host(default = None)]
    pub retries: Option<u32>,
    /// A RemoteAgent's stable configured identity, independent of its model-visible name.
    #[host(default = None)]
    pub remote: Option<String>,
    /// Session-local number of the remote's endpoint and token: the same for two tools that
    /// reach it with the same access.
    #[host(default = None)]
    pub remote_scope: Option<u64>,
    /// A transient local agent tool's child identity, kept separate from remote IDs.
    #[host(default = None)]
    pub local_agent: Option<String>,
}

/// How a `needs_approval` tool asks.
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadBack {
    /// "Please confirm: <first sentence> (<arguments>). Yes or no?"
    Default,
    /// The application's read-back function, run by the host on the prepared arguments.
    Function,
}

/// The final output contract (`output_type`).
#[crate::host(record(module = "agent_run", extract))]
#[derive(Debug, Clone, PartialEq)]
pub enum OutputSpec {
    /// `str`: the model's text is the output. `validated` when output validators are registered.
    Text { validated: bool },
    /// Any other type, or an output function: the parameters' JSON schema. The host validates
    /// every candidate (type, validators, output function).
    Structured { schema: Value },
}

/// A run's retry budgets (`Agent(retries=)`, `run(retries=)`): how many
/// consecutive retries the model gets before the run fails, per tool for argument errors and
/// `ModelRetry`, and for the final output.
#[crate::host(record(module = "agent_run", extract, emit, default))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Retries {
    #[host(default = 1)]
    pub tools: u32,
    #[host(default = 1)]
    pub output: u32,
}

/// The agent's `@agent.instructions` functions, rendered by the host for each model request of a
/// reply (`Agent._render_dynamic_instructions`). `speech` is the reply's, as the host's
/// `SpeechHandle` sees it.
#[crate::host(proxy(host = "livekit.agents.voice.agent_session._DynamicInstructions", owns))]
pub trait HostInstructions: Send + Sync {
    #[host(await, name = "_core_render")]
    fn render<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        speech: std::sync::Arc<dyn crate::voice::speech_handle::Speech>,
    ) -> crate::BoxFuture<'a, Result<String, crate::errors::HostError>>;
}
