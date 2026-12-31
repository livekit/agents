use std::time::Duration;

use livekit_protocol::agent::ChatRole;
use livekit_protocol::agent::chat_context::{ChatItem, chat_item};
use serde_json::{Map, Value};

use super::{Ask, StorageError, TaskInternal, TaskReply, TaskState};

/// Decode the persisted protobuf JSON using the same conversion as history loads.
pub fn decode_stored_item(payload: Map<String, Value>) -> Result<crate::ChatItem, StorageError> {
    let item: ChatItem = serde_json::from_value(Value::Object(payload))
        .map_err(|error| StorageError::Invalid(error.to_string()))?;
    crate::llm::chat_context::protocol::decode_chat_item(item)
        .map_err(|error| StorageError::Invalid(error.to_string()))
}

/// One history item of a partition.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ItemRow {
    pub id: String,
    /// The A2A `messageId` of the message this item came from, the idempotency key.
    #[serde(default)]
    pub message_id: Option<String>,
    /// The `ChatContext.ChatItem`, as protobuf JSON.
    pub payload: ChatItem,
}

impl ItemRow {
    pub fn new(kind: chat_item::Item) -> Self {
        let id = match &kind {
            chat_item::Item::Message(m) => &m.id,
            chat_item::Item::FunctionCall(f) => &f.id,
            chat_item::Item::FunctionCallOutput(f) => &f.id,
            chat_item::Item::AgentHandoff(h) => &h.id,
            chat_item::Item::AgentConfigUpdate(c) => &c.id,
        }
        .clone();
        Self { id, message_id: None, payload: ChatItem { item: Some(kind) } }
    }

    pub fn kind(&self) -> Option<&chat_item::Item> {
        self.payload.item.as_ref()
    }

    pub fn kind_mut(&mut self) -> Option<&mut chat_item::Item> {
        self.payload.item.as_mut()
    }

    /// Unix seconds; `0` when unset.
    pub fn created_at(&self) -> f64 {
        let t = match self.kind() {
            Some(chat_item::Item::Message(m)) => m.created_at.as_ref(),
            Some(chat_item::Item::FunctionCall(f)) => f.created_at.as_ref(),
            Some(chat_item::Item::FunctionCallOutput(f)) => f.created_at.as_ref(),
            Some(chat_item::Item::AgentHandoff(h)) => h.created_at.as_ref(),
            Some(chat_item::Item::AgentConfigUpdate(c)) => c.created_at.as_ref(),
            None => None,
        };
        t.map_or(0.0, |t| t.seconds as f64 + f64::from(t.nanos) / 1e9)
    }

    /// Instructions are rendered per run, never stored, and `agent_config_update` is a
    /// runtime note to the model, not a chat item of the extension.
    pub fn stored(&self) -> bool {
        match self.kind() {
            Some(chat_item::Item::AgentConfigUpdate(_)) | None => false,
            Some(chat_item::Item::Message(m)) => {
                !matches!(m.role(), ChatRole::System | ChatRole::Developer)
            }
            _ => true,
        }
    }
}

/// One A2A task of a partition. The A2A `Task` is
/// `id = task_id`, `contextId = the thread id`, `status = (status, data.statusMessage, updated_at_ms)`,
/// plus the fields of `data`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TaskRow {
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
    /// The A2A `Task` fields: `history`, `artifacts`, `metadata`.
    pub data: TaskData,
    /// The pending question and handler settlement used to resume this task.
    pub internal: Option<TaskInternal>,
}

impl TaskRow {
    pub fn terminal(&self) -> bool {
        self.status.is_terminal()
    }
}

/// The `data` column: the A2A `Task` fields a row keeps, as v1 protobuf JSON; an absent field is
/// left out.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TaskData {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<a2a::Message>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Vec<a2a::Artifact>>,
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub metadata: Map<String, Value>,
    /// `Task.status.message`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_message: Option<a2a::Message>,
}

/// One message received while the partition was running, under the `inbox` policy.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InboxRow {
    pub id: i64,
    pub partition_key: String,
    /// The task created for the message; also its answer stream.
    pub task_id: String,
    pub message_id: String,
    pub message: a2a::Message,
    pub received_at_ms: i64,
}

/// A queued message and the endpoint recorded when it was admitted.
#[derive(Debug, Clone, PartialEq)]
pub struct RoutedInbox {
    pub row: InboxRow,
    pub endpoint: Option<String>,
}

impl From<InboxRow> for RoutedInbox {
    fn from(row: InboxRow) -> Self {
        Self { row, endpoint: None }
    }
}

/// One task row a write upserts: every column but `partition_key`, `pos` and `updated_at_ms`, which the
/// statement fills.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TaskWrite {
    pub task_id: String,
    pub status: TaskState,
    pub message_id: Option<String>,
    /// An optional application task label.
    pub name: Option<String>,
    pub data: TaskData,
    pub internal: Option<TaskInternal>,
}

impl TaskWrite {
    /// The row as stored, `pos` and `updated_at_ms` unknown until written.
    pub fn row(&self, partition_key: &str) -> TaskRow {
        TaskRow {
            task_id: self.task_id.clone(),
            partition_key: partition_key.to_owned(),
            pos: 0,
            name: self.name.clone(),
            message_id: self.message_id.clone(),
            status: self.status,
            updated_at_ms: 0,
            data: self.data.clone(),
            internal: self.internal.clone(),
        }
    }
}

impl From<TaskRow> for TaskWrite {
    fn from(r: TaskRow) -> Self {
        Self {
            task_id: r.task_id,
            status: r.status,
            message_id: r.message_id,
            name: r.name,
            data: r.data,
            internal: r.internal,
        }
    }
}

/// The `livekit/reason` codes the framework writes on a task it fails or cancels (server.md
/// "Tasks on the wire"). A host's own cancel reason is its text.
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskReason {
    #[host(rename = "worker-lost")]
    WorkerLost,
    #[host(rename = "lease-timeout")]
    LeaseTimeout,
    #[host(rename = "thread-not-found")]
    ThreadNotFound,
    #[host(rename = "storage-unavailable")]
    StorageUnavailable,
    /// An answer whose task row this worker did not write.
    #[host(rename = "not-written")]
    NotWritten,
    /// A run a client canceled with `tasks/cancel`.
    #[host(rename = "client-cancel")]
    ClientCancel,
    /// A remote task canceled because its caller exited or its exchange failed.
    #[host(rename = "caller-canceled")]
    CallerCanceled,
}

/// The channel of the append-only run that writes a task's `submitted` row before the lease.
pub const SUBMIT_CHANNEL: &str = "submit";

/// What `run_ended` records.
#[crate::host(record(module = "storage_class", extract))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RunOutcome {
    Completed,
    #[host(rename = "input-required")]
    InputRequired,
    Failed,
    Canceled,
    Rejected,
}

/// The reason codes the storage itself records when it abandons a run; a host abandons with its
/// own text.
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbandonReason {
    /// The voice store could not load the thread's history.
    #[host(rename = "voice-load")]
    VoiceLoad,
    /// A voice item could not be encoded for the journal.
    #[host(rename = "voice-encode")]
    VoiceEncode,
    /// The speech the run recorded was abandoned.
    #[host(rename = "voice-generation")]
    VoiceGeneration,
    #[host(rename = "voice-close")]
    VoiceClose,
    /// The context save lost to a concurrent writer.
    #[host(rename = "context-version-conflict")]
    ContextVersionConflict,
    /// The acquire was dropped after its request may have taken the partition.
    #[host(rename = "acquire-canceled")]
    AcquireCanceled,
    /// The run was dropped before it committed or was abandoned.
    #[host(rename = "run-dropped")]
    RunDropped,
}

/// How a task listing is ordered.
#[crate::host(record(module = "storage_class", extract))]
#[crate::host(wire_strs)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TaskOrder {
    /// Last updated first, ties by task id: A2A `tasks/list`.
    #[default]
    Updated,
    /// Insertion order (`tasks.pos`), oldest first: browsing a thread.
    Inserted,
}

/// How a run takes its partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartitionAccess {
    /// The `concurrent` policy: no lease, append-only commit.
    Concurrent,
    /// Takes the lease, doing `WhenHeld` while another holder has it.
    Exclusive(WhenHeld),
}

/// What an exclusive run does while another holder has the partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhenHeld {
    /// Fails with `StorageError::Rejected` at once.
    Reject,
    /// Waits for the release, up to the wait timeout.
    Wait,
}

/// What an acquire does with the run's task row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskPickup {
    /// Takes a `submitted` row to `working` in the acquire.
    Claim,
    /// Leaves the row as it stands.
    Leave,
}

/// What a commit does with the run's lease.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LeaseAfterCommit {
    /// Releases it with the write.
    #[default]
    Release,
    /// Extends it: the runner continues with pending inbox rows.
    Keep,
}

/// What a write changes; everything left `None` keeps the existing row's value, except that a
/// terminal row never keeps an earlier `status_message`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaskPatch {
    pub message_id: Option<String>,
    /// An optional application task label, the `name` column.
    pub name: Option<String>,
    /// Merged over the row's `data.metadata`; an empty map changes nothing.
    pub metadata: Option<Map<String, Value>>,
    pub ask: Option<Ask>,
    pub caller_transcript: Option<Vec<super::CallerLine>>,
    /// Added to the row's undelivered outcomes: this write's own, unless the row publishes it.
    pub undelivered: Option<super::UndeliveredOutcome>,
    pub status_message: Option<a2a::Message>,
    pub history: Option<Vec<a2a::Message>>,
    pub artifacts: Option<Vec<a2a::Artifact>>,
    /// The turn answers the row `working`: no run holds it once committed.
    pub answered: bool,
    /// Added to the row's replies.
    pub replies: Vec<TaskReply>,
}

/// The pending transition a task waits on.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaitOptions {
    /// For a conversation tool's `InputRequired`, the pending call's tool.
    pub tool: Option<String>,
    /// For a conversation tool's `InputRequired`, the pending call.
    pub call_id: Option<String>,
    /// The tool's parameter schema, added to the status message as a data part.
    pub schema: Option<Value>,
}

/// `input-required`'s patch: the question is the status message (`message_id`), `ask` the
/// pending transition, the tool's schema a data part when given.
pub fn wait_patch(
    task_id: &str,
    question: &str,
    opts: WaitOptions,
    message_id: String,
) -> TaskPatch {
    let ask = Ask { question: question.to_owned(), tool: opts.tool, call_id: opts.call_id };
    let mut parts = vec![a2a::Part::text(question)];
    if let Some(schema) = opts.schema {
        parts.push(a2a::Part::data(schema));
    }
    TaskPatch {
        ask: Some(ask),
        status_message: Some(agent_message(parts, task_id, message_id)),
        ..TaskPatch::default()
    }
}

/// A task write: `patch` over `base`, `data` and `internal` rebuilt from both. A terminal base is
/// immutable.
pub fn merge_write(
    task_id: &str,
    base: Option<&TaskWrite>,
    status: TaskState,
    patch: TaskPatch,
) -> Result<TaskWrite, StorageError> {
    if let Some(b) = base
        && b.status.is_terminal()
    {
        return Err(StorageError::Invalid(format!(
            "task {task_id} is {}: terminal rows are immutable",
            b.status.as_str()
        )));
    }
    let mut data = base.map(|b| b.data.clone()).unwrap_or_default();
    if let Some(metadata) = patch.metadata {
        data.metadata.extend(metadata);
    }
    if let Some(history) = patch.history {
        data.history = history;
    }
    if let Some(artifacts) = patch.artifacts {
        data.artifacts = Some(artifacts);
    }
    // a reply of a task that works on is published
    let published = status == TaskState::Working
        && patch.status_message.is_some()
        && patch.undelivered.is_none();
    // a `working` row keeps its question: a canceled reply makes it wait again
    if patch.status_message.is_some() || status.is_terminal() {
        data.status_message = patch.status_message;
    }

    let ask = if patch.ask.is_none() && (status.is_terminal() || status == TaskState::Working) {
        // a terminal or running row holds no pending question
        None
    } else {
        patch.ask.or_else(|| {
            base.and_then(|b| b.internal.as_ref().and_then(|internal| internal.ask.clone()))
        })
    };

    Ok(TaskWrite {
        task_id: task_id.to_owned(),
        status,
        message_id: patch.message_id.or_else(|| base.and_then(|b| b.message_id.clone())),
        name: patch.name.or_else(|| base.and_then(|b| b.name.clone())),
        data,
        internal: {
            let answered = patch.answered;
            let base = base.and_then(|b| b.internal.as_ref());
            let mut replies = base.map_or_else(Vec::new, |internal| internal.replies.clone());
            replies.extend(patch.replies);
            // cleared by the database, which decides whether the task really ends
            let caller_transcript = patch.caller_transcript.unwrap_or_else(|| {
                base.map_or_else(Vec::new, |internal| internal.caller_transcript.clone())
            });
            // cleared by the database too, when it publishes the outcome
            let mut undelivered = base
                .filter(|_| !published)
                .map_or_else(Vec::new, |internal| internal.undelivered.clone());
            undelivered.extend(patch.undelivered);
            let kept =
                !replies.is_empty() || !caller_transcript.is_empty() || !undelivered.is_empty();
            (ask.is_some() || answered || kept).then_some(TaskInternal {
                ask,
                answered,
                replies,
                caller_transcript,
                undelivered,
            })
        },
    })
}

/// An agent message `message_id` of `task_id`.
pub fn agent_message(parts: Vec<a2a::Part>, task_id: &str, message_id: String) -> a2a::Message {
    a2a::Message {
        message_id,
        task_id: Some(task_id.to_owned()),
        ..a2a::Message::new(a2a::Role::Agent, parts)
    }
}

/// The first step of a retry's backoff: a request refused unapplied, a socket redialed.
pub const RETRY_MIN_BACKOFF: Duration = Duration::from_millis(100);
/// The step a retry's backoff doubles up to.
pub const RETRY_MAX_BACKOFF: Duration = Duration::from_secs(5);

/// A backoff schedule: each repeated attempt waits the next step, doubling from its first up to
/// its last, until a deadline. A poll ([`Backoff::new`]) waits each step whole; a retry
/// ([`Backoff::jittered`]) waits between half and all of it, so clients refused together do not
/// come back together.
#[derive(Debug, Clone)]
pub struct Backoff {
    deadline: Duration,
    max: Duration,
    pause: Duration,
    /// The jitter's generator state, seeded by the caller; `None` waits each step whole.
    jitter: Option<u64>,
}

impl Backoff {
    /// A poll until `timeout` past `now`: 100 ms doubling to 1 s. How a partition another holder
    /// has is polled.
    pub fn new(now: Duration, timeout: Duration) -> Self {
        let poll = Self {
            deadline: Duration::MAX,
            max: Duration::from_secs(1),
            pause: Duration::from_millis(100),
            jitter: None,
        };
        poll.until(now, timeout)
    }

    /// A retry's schedule: `min` doubling to `max`, each wait drawn from `seed` between half and
    /// all of its step; no deadline but [`Backoff::until`]'s.
    pub fn jittered(min: Duration, max: Duration, seed: u64) -> Self {
        Self { deadline: Duration::MAX, max, pause: min, jitter: Some(seed) }
    }

    /// The schedule, ending `timeout` past `now`.
    pub fn until(self, now: Duration, timeout: Duration) -> Self {
        Self { deadline: now.saturating_add(timeout), ..self }
    }

    /// The next step's wait, whatever the deadline.
    pub fn delay(&mut self) -> Duration {
        let step = self.pause;
        self.pause = step.saturating_mul(2).min(self.max);
        let Some(state) = &mut self.jitter else {
            return step;
        };
        let half = step / 2;
        let span = u64::try_from((step - half).as_nanos()).unwrap_or(u64::MAX);
        half + Duration::from_nanos(splitmix64(state) % span.saturating_add(1))
    }

    /// When to try again after a miss at `now`; `None` once the deadline passed.
    pub fn next(&mut self, now: Duration) -> Option<Duration> {
        if now >= self.deadline {
            return None;
        }
        Some(now.saturating_add(self.delay()))
    }
}

/// The next of a SplitMix64 sequence: enough to spread waits, from a seed the caller supplies.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Unix seconds as a `Timestamp`, to the nearest nanosecond, so the float reads back unchanged.
pub fn timestamp(t: f64) -> pbjson_types::Timestamp {
    let seconds = t.floor();
    let nanos = ((t - seconds) * 1e9).round() as i32;
    if nanos >= 1_000_000_000 {
        pbjson_types::Timestamp { seconds: seconds as i64 + 1, nanos: 0 }
    } else {
        pbjson_types::Timestamp { seconds: seconds as i64, nanos }
    }
}

/// The host's twins: chat items and A2A messages
/// become their protobuf JSON, which cannot fail for these types.
mod host {
    use serde::Serialize;
    use serde_json::Value;

    use super::super as host;
    use super::{InboxRow, ItemRow, StorageError, TaskData, TaskRow};

    fn json<T: Serialize>(v: &T) -> Value {
        serde_json::to_value(v).unwrap_or_default()
    }

    impl TryFrom<ItemRow> for host::ItemRow {
        type Error = StorageError;

        /// A stored item that is not a chat item is invalid data.
        fn try_from(row: ItemRow) -> Result<Self, StorageError> {
            let payload = crate::llm::chat_context::protocol::decode_chat_item(row.payload)
                .map_err(|e| StorageError::Invalid(format!("item {}: {e}", row.id)))?;
            Ok(host::ItemRow { id: row.id, message_id: row.message_id, payload })
        }
    }

    impl From<host::ItemRow> for ItemRow {
        fn from(row: host::ItemRow) -> Self {
            let payload = crate::llm::chat_context::protocol::encode_chat_item(&row.payload);
            ItemRow { id: row.id, message_id: row.message_id, payload }
        }
    }

    impl From<TaskData> for host::TaskData {
        fn from(data: TaskData) -> Self {
            host::TaskData {
                history: data.history.iter().map(json).collect(),
                artifacts: data.artifacts.map(|a| a.iter().map(json).collect()),
                metadata: data.metadata,
                status_message: data.status_message.as_ref().map(json),
            }
        }
    }

    impl From<TaskRow> for host::TaskRecord {
        fn from(row: TaskRow) -> Self {
            host::TaskRecord {
                task_id: row.task_id,
                partition_key: row.partition_key,
                pos: row.pos,
                name: row.name,
                message_id: row.message_id,
                status: row.status,
                updated_at_ms: row.updated_at_ms,
                data: row.data.into(),
                internal: row.internal,
            }
        }
    }

    impl From<InboxRow> for host::InboxRow {
        fn from(row: InboxRow) -> Self {
            host::InboxRow {
                message: json(&row.message),
                id: row.id,
                partition_key: row.partition_key,
                task_id: row.task_id,
                message_id: row.message_id,
                received_at_ms: row.received_at_ms,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn message(id: &str) -> a2a::Message {
        a2a::Message { message_id: id.into(), ..a2a::Message::new(a2a::Role::User, vec![]) }
    }

    /// Each wait of a retry stays within half and all of its step, the steps double to the cap,
    /// so refused clients spread out and never retry with no wait.
    #[test]
    fn a_retry_waits_between_half_and_all_of_each_doubling_step() {
        let ms = Duration::from_millis;
        for seed in 0..200 {
            let mut retry = Backoff::jittered(RETRY_MIN_BACKOFF, RETRY_MAX_BACKOFF, seed);
            for step in [100, 200, 400, 800, 1600, 3200, 5000, 5000] {
                let wait = retry.delay();
                assert!(wait >= ms(step) / 2 && wait <= ms(step), "seed {seed}: {wait:?}");
            }
        }
        let waits: BTreeSet<Duration> = (0..20)
            .map(|seed| Backoff::jittered(RETRY_MIN_BACKOFF, RETRY_MAX_BACKOFF, seed).delay())
            .collect();
        assert!(waits.len() > 10, "the jitter spreads clients: {waits:?}");
    }

    #[test]
    fn a_retry_stops_at_its_deadline() {
        let (t0, ms) = (Duration::from_secs(100), Duration::from_millis);
        let mut retry = Backoff::jittered(ms(100), ms(5000), 7).until(t0, ms(1000));
        let mut now = t0;
        while let Some(at) = retry.next(now) {
            assert!(at > now);
            now = at;
        }
        assert!(now >= t0 + ms(1000) && now < t0 + ms(1000) + ms(5000));
    }

    #[test]
    fn every_write_carries_the_private_caller_transcript() {
        let lines = vec![crate::storage::CallerLine {
            id: "m".into(),
            text: "Which airport?".into(),
            from_frontend: true,
            interrupted: true,
        }];
        let patch = TaskPatch { caller_transcript: Some(lines.clone()), ..TaskPatch::default() };
        let task = merge_write("flight", None, TaskState::InputRequired, patch).unwrap();
        let resumed =
            merge_write("flight", Some(&task), TaskState::Working, TaskPatch::default()).unwrap();
        assert_eq!(resumed.internal.as_ref().unwrap().caller_transcript, lines);
        for status in
            [TaskState::Completed, TaskState::Canceled, TaskState::Failed, TaskState::Rejected]
        {
            let done = merge_write("flight", Some(&resumed), status, TaskPatch::default()).unwrap();
            assert_eq!(done.internal.unwrap().caller_transcript, lines);
        }
    }

    #[test]
    fn a_later_write_keeps_the_row_and_clears_the_ask_when_terminal_or_working() {
        let base = merge_write(
            "AST_1",
            None,
            TaskState::InputRequired,
            TaskPatch {
                message_id: Some("m1".into()),
                ask: Some(Ask { question: "when?".into(), ..Ask::default() }),
                history: Some(vec![message("m1")]),
                ..TaskPatch::default()
            },
        )
        .unwrap();
        let ask = |w: &TaskWrite| w.internal.as_ref().and_then(|internal| internal.ask.clone());
        assert_eq!(ask(&base).map(|a| a.question), Some("when?".into()));
        let msg = merge_write(
            "AST_1",
            Some(&base),
            TaskState::InputRequired,
            TaskPatch { history: Some(vec![message("m2"), message("m3")]), ..TaskPatch::default() },
        )
        .unwrap();
        assert_eq!(ask(&msg), ask(&base), "input-required keeps the pending transition");
        assert_eq!(msg.message_id.as_deref(), Some("m1"));
        let done = merge_write(
            "AST_1",
            Some(&base),
            TaskState::Completed,
            TaskPatch { artifacts: Some(vec![]), ..TaskPatch::default() },
        )
        .unwrap();
        assert_eq!(ask(&done), None);
        assert_eq!(done.data.artifacts, Some(vec![]));
        assert_eq!(done.data.history, vec![message("m1")]);
        let working =
            merge_write("AST_1", Some(&base), TaskState::Working, TaskPatch::default()).unwrap();
        assert_eq!(ask(&working), None);
        let again = merge_write("AST_1", Some(&done), TaskState::Working, TaskPatch::default());
        assert!(matches!(again, Err(StorageError::Invalid(m)) if m.contains("is completed")));
    }

    /// Each reply waits for its own message's request, also after the task ended.
    #[test]
    fn a_reply_to_one_follow_up_never_replaces_another() {
        let reply = |id: &str| TaskReply { message_id: id.into(), text: format!("to {id}") };
        let mut task = None;
        for (status, id) in [(TaskState::Working, "m2"), (TaskState::Working, "m3")] {
            let patch = TaskPatch { replies: vec![reply(id)], ..TaskPatch::default() };
            task = Some(merge_write("AST_1", task.as_ref(), status, patch).unwrap());
        }
        let ended = merge_write("AST_1", task.as_ref(), TaskState::Completed, TaskPatch::default());
        assert_eq!(ended.unwrap().internal.unwrap().replies, [reply("m2"), reply("m3")]);
    }

    #[test]
    fn metadata_merges_over_the_stored_metadata() {
        let base = merge_write(
            "AST_1",
            None,
            TaskState::Submitted,
            TaskPatch {
                name: Some("T".into()),
                metadata: Some(json!({"a": 1, "b": 1}).as_object().cloned().unwrap()),
                ..TaskPatch::default()
            },
        )
        .unwrap();
        let next = merge_write(
            "AST_1",
            Some(&base),
            TaskState::Canceled,
            TaskPatch {
                metadata: Some(json!({"b": 2, "c": 3}).as_object().cloned().unwrap()),
                ..TaskPatch::default()
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&next.data.metadata).unwrap(),
            json!({"a": 1, "b": 2, "c": 3})
        );
        assert_eq!(next.name.as_deref(), Some("T"));
    }

    /// The float reads back unchanged, and a rounding to a whole second carries.
    #[test]
    fn a_timestamp_keeps_the_seconds_float() {
        let t = timestamp(1791760302.4035509);
        assert_eq!(t.seconds as f64 + f64::from(t.nanos) / 1e9, 1791760302.4035509);
        assert_eq!(timestamp(0.9999999999), pbjson_types::Timestamp { seconds: 1, nanos: 0 });
    }
}
