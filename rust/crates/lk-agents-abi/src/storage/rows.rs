use serde_json::{Map, Value};

/// A task's state: the storage core's `TaskState` as the host reads it.
#[crate::host(record(module = "storage_class", extract, emit))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TaskState {
    #[host(rename = "submitted")]
    Submitted,
    #[host(rename = "working")]
    Working,
    #[host(rename = "input-required")]
    InputRequired,
    #[host(rename = "completed")]
    Completed,
    #[host(rename = "failed")]
    Failed,
    #[host(rename = "canceled")]
    Canceled,
    #[host(rename = "rejected")]
    Rejected,
}

impl TaskState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Canceled | Self::Rejected)
    }
}

/// A transport task's waiting question and diagnostic provenance, never response authority.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Ask {
    pub question: String,
    /// The tool that asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[host(default = None)]
    pub tool: Option<String>,
    /// The asking call's provider wire label; it does not select a continuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[host(default = None)]
    pub call_id: Option<String>,
}

/// A reply to one message of a task whose other work still runs, for that message's request.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TaskReply {
    /// The A2A `messageId` it answers.
    pub message_id: String,
    pub text: String,
}

/// One line of dialogue kept only while the receiving task is open.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CallerLine {
    pub id: String,
    pub text: String,
    /// Earlier tasks stored only the caller's words.
    #[serde(default)]
    pub from_frontend: bool,
    #[serde(default)]
    pub interrupted: bool,
}

/// An outcome of a task that its caller never got, because a newer message overtook the turn.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UndeliveredOutcome {
    pub status: TaskState,
    pub text: String,
    /// The questions the turn asked in its conversation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<crate::session::InputRequestRef>,
}

/// A task's pending question and handler settlement.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskInternal {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask: Option<Ask>,
    /// A turn answered the task `working` (its handler's `Working` outcome): no run holds it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub answered: bool,
    /// In the order they were made, kept after the task ends: a request reads its own late.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    #[host(skip)]
    pub replies: Vec<TaskReply>,
    /// Private model context. Excluded from task listings and public history.
    #[host(skip)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caller_transcript: Vec<CallerLine>,
    /// Kept until an outcome of the task is published.
    #[host(skip)]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub undelivered: Vec<UndeliveredOutcome>,
}

/// One history item of a partition.
#[crate::host(record(module = "storage_class", extract, emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct ItemRow {
    pub id: String,
    /// The A2A `messageId` of the message this item came from, the idempotency key.
    pub message_id: Option<String>,
    pub payload: crate::llm::chat_context::ChatItem,
}

/// The A2A `Task` fields a task keeps, as v1 protobuf JSON.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaskData {
    pub history: Vec<Value>,
    pub artifacts: Option<Vec<Value>>,
    pub metadata: Map<String, Value>,
    /// `Task.status.message`.
    pub status_message: Option<Value>,
}

/// One A2A task of a partition: `id = task_id`, `contextId` the thread id, `status = (status,
/// data.status_message, updated_at_ms)`, plus the fields of `data`.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct TaskRecord {
    pub task_id: String,
    pub partition_key: String,
    /// Submission order; the partition runs its runnable tasks in it.
    pub pos: i64,
    /// An optional application task label.
    pub name: Option<String>,
    /// Optional initiating A2A message id, used for retry deduplication.
    /// None for tasks initiated without an incoming message.
    pub message_id: Option<String>,
    pub status: TaskState,
    /// Unix milliseconds.
    pub updated_at_ms: i64,
    pub data: TaskData,
    /// What the framework keeps to resume the task: its pending question and handler settlement.
    pub internal: Option<TaskInternal>,
}

/// One page of A2A `tasks/list`.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaskPage {
    pub tasks: Vec<TaskRecord>,
    /// Empty on the last page.
    pub next_page_token: String,
    pub page_size: i64,
    /// Every page's tasks, in all.
    pub total_size: i64,
}

/// One partition: a registered agent's state, lease and inbox cursor.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionRow {
    pub partition_key: String,
    /// The fencing token: a run loaded at `v` commits only `WHERE version = v`.
    pub version: i64,
    /// The application's typed state, one snapshot per run.
    pub state: Option<Value>,
    pub lease_holder: Option<String>,
    /// Unix milliseconds on agent-db's clock; `0` is released.
    pub lease_expires_at_ms: i64,
    /// The id of the last inbox row a drain consumed.
    pub drained_id: i64,
}

/// One journal entry: every `AgentSessionEvent`, plus `run_started` and `run_ended`.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct EventRow {
    pub id: i64,
    pub occurred_at_ms: i64,
    pub partition_key: String,
    pub run_id: String,
    pub r#type: String,
    pub payload: Value,
}

/// One message received while the partition was running, under the `inbox` policy.
#[crate::host(record(module = "storage_class", emit))]
#[derive(Debug, Clone, PartialEq)]
pub struct InboxRow {
    pub id: i64,
    pub partition_key: String,
    /// The task created for the message; also its answer stream.
    pub task_id: String,
    pub message_id: String,
    /// The A2A `Message`.
    pub message: Value,
    pub received_at_ms: i64,
}
