//! Read-only conversation views; execution resources and command capabilities are not stored.

pub mod control;
pub mod remote;
pub mod snapshot;

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// A private acquired checkpoint scope. Dropping it releases its storage ownership; it is
/// neither a saved snapshot nor a host API. The owner applies decisions before committing it.
pub trait SessionCheckpoint: Send + Sync {
    /// Rows reconciled under the acquired lease; memory-only checkpoints have no reload.
    fn history(&self) -> Option<crate::voice::store::VoiceHistory>;
    fn commit(&self) -> crate::BoxFuture<'_, Result<Value, crate::storage::StorageError>>;
}

/// One outbound delegation's address and recent dialogue, read from the same snapshot.
#[derive(Default, Clone)]
pub struct RemoteSendContext {
    pub default_context: Option<String>,
    pub transcript: Vec<crate::ChatItem>,
    /// The first line sent ahead of older lines, so that the answer comes with its question.
    pub answer_context_id: Option<String>,
}

/// Owner-qualified input occurrence. Local continuation and remote transport remain distinct.
#[crate::host(record(module = "session_input", emit, extract))]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
#[serde(tag = "owner", rename_all = "snake_case")]
pub enum InputRequestRef {
    Agent {
        agent_id: String,
        request_id: String,
    },
    RemoteTask {
        remote_id: String,
        task: crate::delegation::remote::RemoteTaskRef,
        request_id: String,
    },
}

impl InputRequestRef {
    /// Transport addressing exists only after the reference identifies a remote owner.
    pub fn remote(&self) -> Option<(&str, &crate::delegation::remote::RemoteTaskRef, &str)> {
        match self {
            Self::RemoteTask { remote_id, task, request_id } => Some((remote_id, task, request_id)),
            Self::Agent { .. } => None,
        }
    }
}

/// Native delivery and response admission. A reference never authorizes its own presentation.
#[derive(Debug, Clone)]
pub enum SessionInputCommand {
    Retain { agent_id: String, request_id: String, input: Box<AgentInputRequest> },
    Presented { requests: Vec<InputRequestRef>, message_id: String },
    Respond { requests: Vec<InputRequestRef>, message_id: String },
    Correct { request: InputRequestRef, previous_message_id: String, message_id: String },
    Delivered { requests: Vec<InputRequestRef>, message_id: String },
    Close { requests: Vec<InputRequestRef> },
}

/// Detector correlation only: matching a response does not approve a business operation.
#[derive(Debug, Clone, PartialEq)]
pub enum InputRoute {
    NoMatch,
    Matched(Vec<InputRequestRef>),
    Unclear,
    /// No routing model judged the message.
    Unrouted,
}

/// Ephemeral detector input, resolved from canonical content and actual presentation evidence.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct InputCandidate {
    pub reference: InputRequestRef,
    pub question: String,
    pub presentation: crate::ChatMessage,
    /// A held response can be corrected until local delivery or remote send preparation.
    pub response: Option<crate::ChatMessage>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputRoutingRequest {
    /// One classification attempt; a transcript revision gets a fresh identity.
    pub request_id: String,
    pub message: crate::ChatMessage,
    pub history: Vec<crate::ChatMessage>,
    pub candidates: Vec<InputCandidate>,
}

/// Private context for the frontend model. An unrouted turn needs the receiving
/// agent's installed tools before its note can name any destinations.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum InputObservation {
    #[default]
    None,
    Note(String),
    /// The note asks to clarify: the message must not be sent on as it is.
    Unclear(String),
    Unrouted,
}

/// Accepted correlation, distinct from the detector's untrusted verdict. Not serialized.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InputAdmission {
    pub observation: InputObservation,
    /// Atomically reserved occurrences; delivery still requires a checkpoint and eligibility.
    pub requests: Vec<InputRequestRef>,
    /// Frozen post-admission occurrences for the frontend model turn this response releases.
    pub offered: Vec<InputCandidate>,
}

/// Native recovery authority names the original business call or an explicit task control.
/// Neither a saved address nor a restored tool name can install a live transport owner.
#[derive(Debug, Clone)]
pub enum SessionRecovery {
    Call(ToolCallRef),
    /// Read conclusive accepted task evidence after checkpointing an observation. No I/O.
    Observation(crate::delegation::remote::RemoteTaskRef),
    Cancellation {
        task: crate::delegation::remote::RemoteTaskRef,
        /// Fresh dispatch is allowed only after this exact, definitely refused control.
        retry_after: Option<String>,
    },
}

/// Serialized conversation authority. No host policy callback or saved command capability.
#[crate::host(native(refused = "expected the active native conversation owner"))]
pub trait SessionCommands: std::any::Any + Send + Sync {
    fn checkpoint(&self) -> crate::BoxFuture<'_, Result<Value, crate::storage::StorageError>>;
    /// Safe lifetime signal for I/O already admitted by this serialized owner.
    fn ended(&self) -> crate::BoxFuture<'_, ()>;

    /// Read the proposed call against this owner's state; input occurrences were frozen when
    /// the frontend model turn began, rather than looked up when its tool finally runs.
    fn routing_context<'a>(
        &'a self,
        remote_id: &'a str,
        endpoint: &'a str,
        proposed: Value,
        selected_task: Option<&'a str>,
        offered: &'a [InputCandidate],
    ) -> crate::BoxFuture<
        'a,
        Result<crate::delegation::routing::CallRoutingRequest, crate::storage::StorageError>,
    >;

    /// Recheck the classifier's offered task and occurrence immediately before dispatch.
    fn admit_call<'a>(
        &'a self,
        request: &'a crate::delegation::routing::CallRoutingRequest,
        verdict: Option<
            Result<crate::delegation::routing::CallRoute, crate::errors::ProviderError>,
        >,
        usage: crate::usage::Usage,
        candidate: std::sync::Weak<dyn crate::a2a::remote::RemoteTaskDriver>,
    ) -> crate::BoxFuture<
        'a,
        Result<crate::a2a::remote::RemoteCallAdmission, crate::storage::StorageError>,
    >;

    /// The owner's separate classifier, with the session's options for its LLM requests; `None`
    /// deliberately disables automatic routing.
    fn routing_model(
        &self,
    ) -> Option<(std::sync::Arc<dyn crate::Llm>, Option<crate::ApiConnectOptions>)>;

    /// Weak runtime resources never enter the saved state. Register before preparing the
    /// operation so a concurrent observer cannot claim a task without being discoverable.
    fn register_remote_driver(
        &self,
        remote_id: &str,
        endpoint: &str,
        request_id: &str,
        driver: std::sync::Weak<dyn crate::a2a::remote::RemoteTaskDriver>,
    );

    /// The task that `first_call_id` observes took the message of the call `call_id`; both are
    /// item IDs. A text run ignores it: its result is the call's own return value.
    fn call_forwarded(&self, call_id: &str, first_call_id: &str);

    /// Resolve through the saved operation-to-task association under the conversation owner.
    /// A claimant is the call whose peer just named this task. A lookup alone has none.
    fn remote_driver<'a>(
        &'a self,
        remote_id: &'a str,
        endpoint: &'a str,
        task: &'a crate::delegation::remote::RemoteTaskRef,
        claimant: Option<std::sync::Weak<dyn crate::a2a::remote::RemoteTaskDriver>>,
    ) -> crate::BoxFuture<
        'a,
        Result<
            Option<std::sync::Arc<dyn crate::a2a::remote::RemoteTaskDriver>>,
            crate::storage::StorageError,
        >,
    >;

    /// Admit cancellation against this owner's current state. Configured clients keep their
    /// authority; a retained task requires a freshly checked bound delegation scope.
    fn cancel_remote<'a>(
        &'a self,
        target: &'a control::RemoteControlRef,
        scope: Option<&'a crate::delegation::remote::RemoteControlScope>,
        candidate: std::sync::Arc<dyn control::RemoteCancellation>,
        retry_after: Option<&'a str>,
    ) -> crate::BoxFuture<
        'a,
        Result<control::RemoteCancellationAdmission, crate::a2a::client::AgentClientError>,
    >;

    /// The frontend model's cancel: resolve `task_id` among this remote's known, nonterminal
    /// tasks, then admit it as `cancel_remote` does, with this intent's retry evidence.
    fn cancel_task<'a>(
        &'a self,
        remote_id: &'a str,
        endpoint: &'a str,
        task_id: &'a str,
        scope: Option<&'a crate::delegation::remote::RemoteControlScope>,
        candidate: std::sync::Arc<dyn control::RemoteCancellation>,
    ) -> crate::BoxFuture<
        'a,
        Result<
            (control::RemoteControlRef, control::RemoteCancellationAdmission),
            crate::a2a::client::AgentClientError,
        >,
    >;

    /// After a cancellation settled: what this owner's checkpointed journal proves about it.
    fn cancel_outcome<'a>(
        &'a self,
        target: &'a control::RemoteControlRef,
    ) -> crate::BoxFuture<
        'a,
        Result<crate::delegation::remote::RemoteCancelOutcome, crate::storage::StorageError>,
    >;

    /// Validate the offered occurrences and checkpoint their reservations before continuation.
    fn admit_input(
        &self,
        request: InputRoutingRequest,
        verdict: Option<Result<InputRoute, crate::errors::ProviderError>>,
    ) -> crate::BoxFuture<'_, Result<InputAdmission, crate::storage::StorageError>>;

    fn input<'a>(
        &'a self,
        command: SessionInputCommand,
    ) -> crate::BoxFuture<'a, Result<(), crate::storage::StorageError>>;

    fn recover<'a>(
        &'a self,
        remote_id: &'a str,
        endpoint: &'a str,
        target: &'a SessionRecovery,
    ) -> crate::BoxFuture<
        'a,
        Result<Option<crate::delegation::remote::RemoteRecovery>, crate::storage::StorageError>,
    >;

    fn send_context<'a>(
        &'a self,
        remote_id: &'a str,
        endpoint: &'a str,
        task_id: Option<&'a str>,
        answer: Option<&'a InputRequestRef>,
    ) -> crate::BoxFuture<'a, Result<RemoteSendContext, crate::storage::StorageError>>;

    /// Returns an open input observation's exact occurrence only after its checkpoint.
    fn remote<'a>(
        &'a self,
        command: crate::delegation::remote::RemoteCommand,
    ) -> crate::BoxFuture<'a, Result<Option<InputRequestRef>, crate::storage::StorageError>>;
}

#[crate::host(record(
    module = "session",
    path = "livekit.agents.storage.session_state",
    emit,
    extract,
    dataclass,
    frozen,
    kw_only,
    slots
))]
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ToolCallRef {
    /// Agent context containing the originating tool call.
    pub agent_id: String,
    /// Canonical FunctionCall.id within that context; provider call_id values may repeat.
    pub call_id: String,
}

#[crate::host(record(module = "session", emit, extract))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentCallStatus {
    Approval,
    Ready,
    Running,
}

#[crate::host(record(
    module = "session",
    path = "livekit.agents.storage.session_state",
    emit,
    dataclass,
    frozen,
    kw_only,
    slots
))]
#[derive(Debug, Clone, PartialEq)]
pub struct AgentCallState {
    /// Parent tool call receiving the child's accepted output.
    pub origin: ToolCallRef,
    /// Parent model invocation that admitted this call.
    pub parent_invocation_id: String,
    /// Parent workflow/task correlation; independent of the child agent-state ID.
    pub parent_execution_id: String,
    /// Name of the agent-as-tool function exposed by the parent.
    pub parent_tool_name: String,
    /// Configured agent to execute after approval and validation.
    pub agent_name: String,
    /// Accepted JSON arguments passed to that agent-as-tool function.
    #[host(annotation = "dict[str, pydantic.JsonValue]")]
    pub validated_arguments: Map<String, Value>,
    /// Canonical validated-argument identity used by approval.
    pub identity: String,
    /// Local admission/execution state; never an A2A task status.
    pub status: AgentCallStatus,
    /// Child's entry in the session map, allocated only when it starts.
    pub agent_id: Option<String>,
}

#[crate::host(record(module = "session", emit, extract))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputRequestState {
    /// Waiting for a response to this occurrence.
    Open,
    /// A response is reserved; its remote admission is not yet confirmed.
    Responding,
    /// A successful response or observed task history confirmed admission.
    Responded,
    /// A replacement input occurrence retired this unsent selection.
    Superseded,
    /// Input is no longer requested; retained correlation does not prove admission.
    Closed,
}

#[crate::host(record(
    module = "session",
    path = "livekit.agents.storage.session_state",
    emit,
    extract,
    dataclass,
    frozen,
    kw_only,
    slots
))]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AgentInputRequest {
    /// This occurrence's response lifecycle, independent of its asking tool's completion.
    pub state: InputRequestState,
    /// The requested question; native delivery receipts separately establish presentation.
    pub source_message: crate::ChatMessage,
    /// Human response reserved for this occurrence, if one was selected.
    pub response_message: Option<crate::ChatMessage>,
    /// Asking call's provenance; it never directs the next input to a tool.
    pub origin: Option<ToolCallRef>,
    /// Canonical assistant delivery proving this request was presented, not merely queued.
    #[host(skip)]
    pub presented_message_id: Option<String>,
}

#[crate::host(record(
    module = "session",
    path = "livekit.agents.storage.session_state",
    emit,
    dataclass,
    frozen,
    kw_only,
    slots
))]
#[derive(Debug, Clone, PartialEq)]
pub struct AgentState {
    /// Configured behavior; no Python Agent instance is serialized.
    pub agent_name: String,
    /// This agent context's private model history.
    #[host(
        emit_class = "livekit.agents.llm.chat_context._ReadOnlyChatContext",
        annotation = "livekit.agents.llm.ChatContext"
    )]
    pub chat_ctx: Vec<crate::ChatItem>,
    /// Parent call receiving this agent's output; None for the root.
    pub origin: Option<ToolCallRef>,
    /// Unresolved local agent calls, indexed by the parent's tool-call ID.
    pub calls: BTreeMap<String, AgentCallState>,
    /// Retained input occurrences owned by this agent context.
    pub input_requests: BTreeMap<String, AgentInputRequest>,
    /// Latest invocation accepted an output; a JSON null is still a completed output.
    pub completed: bool,
    /// Accepted serialized output retained until its parent receives it.
    #[host(annotation = "pydantic.JsonValue | None")]
    pub output: Option<Value>,
    /// Diagnostic failure, separate from a successful output or cancellation.
    pub error: Option<String>,
}
