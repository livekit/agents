use serde_json::{Map, Value};

use crate::errors::ProviderError;
use crate::{ApiConnectOptions, ChatItem};

#[derive(Debug, Clone, Default, PartialEq)]
#[crate::host(record(module = "a2a_client", path = "livekit.agents.a2a", emit, extract))]
pub struct MessageMetadata {
    #[host(default = None)]
    pub kind: Option<String>,
    #[host(default = None)]
    pub channel: Option<String>,
    #[host(default = None)]
    pub verbatim: Option<String>,
    #[host(default = None)]
    pub merged_into: Option<String>,
    #[host(default = None)]
    pub reason: Option<String>,
    #[host(default = None)]
    pub interrupted: Option<bool>,
    #[host(default = None)]
    pub interruption_reason: Option<String>,
    #[host(default = None)]
    pub application: Option<Map<String, Value>>,
}

#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "a2a_client", path = "livekit.agents.a2a", emit, extract))]
pub enum MessagePart {
    #[host(name = "TextPart")]
    TextPart {
        text: String,
        #[host(default = None)]
        metadata: Option<Map<String, Value>>,
    },
    #[host(name = "DataPart")]
    DataPart {
        data: Value,
        #[host(default = None)]
        metadata: Option<Map<String, Value>>,
    },
    #[host(name = "FilePart")]
    FilePart {
        #[host(default = None)]
        url: Option<String>,
        #[host(default = None)]
        data: Option<Vec<u8>>,
        #[host(default = None)]
        filename: Option<String>,
        #[host(default = None)]
        media_type: Option<String>,
        #[host(default = None)]
        metadata: Option<Map<String, Value>>,
    },
}

#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "a2a_client", path = "livekit.agents.a2a", emit, extract))]
#[python(
    property(
        name = "text",
        ret = "str",
        hook = "_core_a2a_message_text",
        doc = "The text parts, joined by newlines."
    ),
    property(
        name = "data",
        ret = "dict[str, object] | None",
        hook = "_core_a2a_message_data",
        doc = "The first object data part, if any."
    ),
    property(
        name = "caller_turns",
        ret = "list[str] | None",
        hook = "_core_a2a_caller_turns",
        doc = "The caller's own recent turns a delegating frontend attached, oldest first."
    )
)]
pub struct Message {
    pub parts: Vec<MessagePart>,
    #[host(default = None)]
    pub metadata: Option<MessageMetadata>,
    #[host(default = None)]
    pub message_id: Option<String>,
    #[host(default = None)]
    pub task_id: Option<String>,
    #[host(default = None)]
    pub context_id: Option<String>,
    #[host(default = "user")]
    pub role: String,
    #[host(default = None)]
    pub channel: Option<String>,
    #[host(default = None)]
    pub received_at: Option<f64>,
    #[host(default = None)]
    pub raw: Option<Value>,
}

/// What the host reads from a generated A2A message.
#[crate::host(functions)]
pub trait MessageContent: Send + Sync + Sized + 'static {
    /// The text parts of a generated A2A message, joined by newlines.
    #[host(function)]
    fn _core_a2a_message_text(message: Message) -> String;

    /// The first object data part of a generated A2A message.
    #[host(function)]
    fn _core_a2a_message_data(message: Message) -> Option<Map<String, Value>>;

    /// The caller's own recent turns a delegating frontend attached to the message, oldest
    /// first; `None` when it attached none.
    #[host(function)]
    fn _core_a2a_caller_turns(message: Message) -> Option<Vec<String>>;
}

/// A string is shorthand for a generated message with one text part.
#[derive(Debug, Clone)]
#[crate::host(record(module = "a2a_client", extract, transparent))]
pub enum MessageInput {
    Text(String),
    Message(Box<Message>),
}

#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "a2a_client", path = "livekit.agents.a2a", emit, extract))]
pub struct Artifact {
    pub artifact_id: String,
    #[host(default = None)]
    pub name: Option<String>,
    #[host(default = None)]
    pub description: Option<String>,
    pub parts: Vec<MessagePart>,
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "a2a_client", path = "livekit.agents.a2a", emit, extract))]
pub struct TaskUpdate {
    /// Upstream protocol state, including authentication interruption and unspecified status.
    pub state: crate::a2a::protocol::TaskState,
    pub text: String,
    /// The working message or update explicitly requests progress presentation.
    #[host(default = false)]
    pub progress: bool,
    pub task_id: String,
    pub context_id: String,
    pub metadata: Map<String, Value>,
    pub artifacts: Vec<Artifact>,
}

#[derive(Debug, Clone, PartialEq)]
#[crate::host(record(module = "a2a_client", emit))]
pub struct AgentCard {
    pub name: String,
    pub description: String,
    pub extensions: Vec<String>,
    pub input_schema: Map<String, Value>,
    pub structured_input: bool,
}

#[derive(Debug, Clone, thiserror::Error)]
#[crate::host(error(kind = "RuntimeError"))]
pub enum AgentClientError {
    #[error("{0}")]
    #[host(kind = "ValueError")]
    InvalidInput(String),
    #[error("{0}")]
    Protocol(String),
    #[error("another pull of this reply is still in flight")]
    #[host(kind = "livekit.agents._bindings.StreamStateError")]
    Overlap,
    #[error(transparent)]
    #[host(delegate)]
    Provider(#[from] ProviderError),
    /// A send failed because its task ended. That task's own call reports the outcome.
    #[error(transparent)]
    Ended(Box<AgentClientError>),
}

#[crate::host(class(name = "Reply", module = "livekit.agents.a2a"))]
pub trait Reply: Send + Sync + Sized + 'static {
    #[host(getter)]
    fn task_id(&self) -> String;
    #[host(getter)]
    fn thread_id(&self) -> String;
    #[host(next)]
    async fn next(&self) -> Result<Option<TaskUpdate>, AgentClientError>;
    /// The unnormalized SDK response for native state inspection and protocol conformance.
    #[host(await)]
    async fn _core_next_event(
        &self,
    ) -> Result<Option<super::protocol::StreamResponse>, AgentClientError>;
    #[host(await)]
    async fn aclose(&self);
}

#[crate::host(class(name = "AgentClient", module = "livekit.agents.a2a"))]
pub trait AgentClient: Send + Sync + Sized + 'static {
    #[host(class(name = "Reply"))]
    type Reply;
    /// What the hosting process lends the class.
    #[host(env)]
    type Env;

    #[host(new)]
    fn new(
        env: &Self::Env,
        endpoint_url: String,
        #[host(kw, default = None)] token: Option<String>,
        #[host(default = None)] conn_options: Option<ApiConnectOptions>,
    ) -> Result<Self, AgentClientError>;
    #[host(await)]
    async fn connect(&self) -> Result<AgentCard, AgentClientError>;
    #[host(getter)]
    fn offers_extension(&self) -> bool;
    #[host(await)]
    async fn send(
        &self,
        message: MessageInput,
        #[host(kw, default = None)] thread_id: Option<String>,
        #[host(default = None)] task_id: Option<String>,
        #[host(default = None)] metadata: Option<MessageMetadata>,
        #[host(default = None)] chat_ctx: Option<Vec<ChatItem>>,
        cx: crate::telemetry::Cx,
    ) -> Result<Self::Reply, AgentClientError>;
    #[host(await)]
    async fn _core_subscribe(
        &self,
        task_id: String,
        thread_id: String,
        cx: crate::telemetry::Cx,
    ) -> Result<Self::Reply, AgentClientError>;
    #[host(await)]
    async fn cancel(
        &self,
        task_id: String,
        #[host(kw, default = None)] thread_id: Option<String>,
        #[host(default = None)] reason: Option<String>,
        cx: crate::telemetry::Cx,
    ) -> Result<TaskUpdate, AgentClientError>;
    #[host(await)]
    async fn aclose(&self);
}
