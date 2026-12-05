use lk_agents_abi::a2a_protocol as a2a;
use serde_json::{Map, Value};

use lk_agents_abi::a2a::metadata::{INTERRUPTED_KEY, MERGED_INTO_KEY, REASON_KEY};
use lk_agents_abi::livekit_protocol::agent::ChatRole;
use lk_agents_abi::livekit_protocol::agent::chat_context::chat_item;
use lk_agents_abi::storage::journal::JournalEvent;
use lk_agents_abi::storage::thread::TaskData;
use lk_agents_abi::storage::thread::{
    ItemRow, RunOutcome, TaskPatch, TaskReason, TaskRow, WaitOptions, agent_message, wait_patch,
};
use lk_agents_abi::storage::{Ask, StorageError, TaskState};

use crate::a2a::{HandlerOutput, Message, Policy, TurnResult, chat_message};

/// One microsecond, in Unix seconds: how far apart items made in the same instant are ordered.
pub(crate) const ITEM_ORDER_STEP: f64 = 1e-6;

/// The metadata of a `canceled` row the server interrupted, as the turn writes it.
pub fn interrupted_metadata() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(INTERRUPTED_KEY.into(), Value::Bool(true));
    m
}

/// Why a turn yields at a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// A client canceled the task with `tasks/cancel`.
    ClientCanceled,
}

/// One task row a turn writes: its status and what changes.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskTransition {
    pub task_id: String,
    pub status: TaskState,
    pub patch: TaskPatch,
}

/// One change a turn makes to the partition's history.
#[derive(Debug, Clone, PartialEq)]
pub enum HistoryEdit {
    /// The item, by its `created_at`, unless an item with its id is there; `message_id` (the A2A
    /// `messageId` it came from) is stamped on the stored item.
    Add { item: ItemRow, message_id: Option<String> },
}

impl HistoryEdit {
    pub fn apply(self, history: &mut Vec<ItemRow>) {
        match self {
            HistoryEdit::Add { item, message_id } => {
                let id = item.id.clone();
                if !history.iter().any(|i| i.id == id) {
                    insert_by_created_at(history, item);
                }
                if let Some(message_id) = message_id
                    && let Some(stored) = history.iter_mut().find(|i| i.id == id)
                {
                    stored.message_id = Some(message_id);
                }
            }
        }
    }
}

/// Which task a message is on, as its turn correlates it.
#[derive(Debug, Clone, PartialEq)]
pub struct Correlation {
    /// The task that carries the reply.
    pub answer_task: String,
    pub transitions: Vec<TaskTransition>,
    /// The question of the task the message continues by its `taskId`.
    pub continued: Option<Ask>,
    /// Why the message cannot be on the task it names: it is refused, never new work.
    pub refused: Option<Refusal>,
}

/// Why a message naming a task cannot be on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    NotFound,
    /// The task is another endpoint's.
    OtherPartition,
    Ended,
    /// The task runs and is not waiting for this message.
    Running,
}

impl Refusal {
    /// What the refused message is told.
    pub fn reason(self) -> &'static str {
        match self {
            Refusal::NotFound => "the task is not in this thread",
            Refusal::OtherPartition => "the task is not served by this endpoint",
            Refusal::Ended => "a follow-up to a terminal task must start a new task",
            Refusal::Running => "the task is running; send to it when it asks or ends",
        }
    }

    /// The refusal a stored receipt's [`reason`](Self::reason) names.
    pub fn of_reason(text: &str) -> Option<Refusal> {
        let all = [Refusal::NotFound, Refusal::OtherPartition, Refusal::Ended, Refusal::Running];
        all.into_iter().find(|refusal| refusal.reason() == text)
    }
}

/// Why a turn ends without an answer: its storage failed, or its message was refused before its
/// receipt.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnError {
    Storage(StorageError),
    Refused(Refusal),
}

impl From<StorageError> for TurnError {
    fn from(error: StorageError) -> Self {
        TurnError::Storage(error)
    }
}

impl From<TurnError> for StorageError {
    fn from(error: TurnError) -> Self {
        match error {
            TurnError::Storage(error) => error,
            TurnError::Refused(refused @ (Refusal::NotFound | Refusal::OtherPartition)) => {
                StorageError::NotFound(refused.reason().into())
            }
            TurnError::Refused(refused) => StorageError::Invalid(refused.reason().into()),
        }
    }
}

/// Why a message under `policy` naming `row` cannot be on it, if it cannot. A task of this
/// partition that has not ended takes it on `live`, never on `concurrent` (no lease orders it),
/// elsewhere only while it waits for its input.
pub fn refusal(row: Option<&TaskRow>, partition_key: &str, policy: Policy) -> Option<Refusal> {
    let Some(row) = row else { return Some(Refusal::NotFound) };
    let continues = match policy {
        Policy::Live => true,
        Policy::Concurrent => false,
        _ => waiting(row).is_some(),
    };
    if row.partition_key != partition_key {
        Some(Refusal::OtherPartition)
    } else if row.terminal() {
        Some(Refusal::Ended)
    } else {
        (!continues).then_some(Refusal::Running)
    }
}

fn waiting(row: &TaskRow) -> Option<&Ask> {
    let ask = row.internal.as_ref().and_then(|internal| internal.ask.as_ref());
    ask.filter(|_| row.status == TaskState::InputRequired)
}

/// The task a message is on: the one it names (`taskId`) when no [`refusal`] holds, working with
/// the message appended and the receipt merged into it; else refused, or its receipt when it names
/// none.
pub fn correlate(
    pending: Option<&TaskRow>,
    last: &Message,
    received_task: &str,
    policy: Policy,
) -> Correlation {
    let mut out = Correlation {
        answer_task: received_task.to_owned(),
        transitions: Vec::new(),
        continued: None,
        refused: None,
    };
    if last.task_id.is_none() {
        return out;
    }
    // the turn reads only a task of its partition that has not ended
    let target = pending.filter(|p| last.task_id.as_deref() == Some(p.task_id.as_str()));
    out.refused = match target {
        None => Some(Refusal::Ended),
        Some(target) => refusal(Some(target), &target.partition_key, policy),
    };
    let Some(pending) = target.filter(|_| out.refused.is_none()) else { return out };
    out.continued = waiting(pending).cloned();
    out.answer_task = pending.task_id.clone();
    out.transitions.push(TaskTransition {
        task_id: received_task.to_owned(),
        status: TaskState::Completed,
        patch: TaskPatch {
            message_id: Some(last.message_id.clone()),
            history: Some(vec![last.to_a2a()]),
            metadata: Some(merged_into(&pending.task_id)),
            ..TaskPatch::default()
        },
    });
    // the continued task keeps its own message and history; the message is appended
    let mut history = pending.data.history.clone();
    history.push(last.to_a2a());
    out.transitions.push(TaskTransition {
        task_id: pending.task_id.clone(),
        status: TaskState::Working,
        patch: TaskPatch { history: Some(history), ..TaskPatch::default() },
    });
    out
}

/// The ids a settlement may mint, supplied by the caller.
#[derive(Debug, Clone)]
pub struct TurnIds {
    /// The assistant item of a text answer no run stored.
    pub assistant_item: String,
    /// The answer task's status message.
    pub status_message: String,
    pub artifact: String,
}

/// What a turn settled: every row it writes, how the run ends and the reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Settlement {
    pub edits: Vec<HistoryEdit>,
    pub transitions: Vec<TaskTransition>,
    pub outcome: RunOutcome,
    pub reason: Option<String>,
    /// Journal entries to append.
    pub events: Vec<JournalEvent>,
    pub output: Option<Value>,
    pub interrupted: bool,
}

/// What the turn's inputs and the handler's output make of the history and the task rows.
pub struct Settle<'a> {
    pub batch: &'a [Message],
    /// One received task per message, in order.
    pub task_ids: &'a [String],
    pub answer_task: &'a str,
    /// The batch as one user message, stored when no run stored it.
    pub user_message: ItemRow,
    pub out: &'a HandlerOutput,
    pub stop: Option<Stop>,
    /// The answer row was already canceled by a client when the turn yielded.
    pub answer_canceled: bool,
    /// The question of the task the message continued ([`Correlation::continued`]).
    pub continued: Option<&'a Ask>,
    /// A question becomes the partition's pending one, the next message's to answer; not under a run
    /// without the partition's lease, which no lease orders against the partition's other turns.
    pub partition_question: bool,
    /// A live source still owns the task after this turn: the turn ends nothing on it, and its
    /// answer, question or error is a `working` status that leaves the row to that source.
    pub held: bool,
    /// Unix seconds, after everything loaded.
    pub now: f64,
    pub ids: TurnIds,
}

/// The turn's end: the runs' new items (or the message and a text answer) for the history, then
/// the rows: a client cancel leaves the answer row as the client wrote it, and the task a
/// canceled reply continued waiting on its question again; a raise fails it; an interrupt
/// cancels it; a question waits; otherwise it completes with the answer as an artifact. Every
/// earlier message of a batch completes merged into the answer.
pub fn settle(s: Settle<'_>) -> Result<Settlement, StorageError> {
    let out = s.out;
    let last = s.batch.last().ok_or_else(|| StorageError::Invalid("an empty batch".into()))?;
    let mut settled = Settlement {
        edits: history_edits(out, last, s.user_message, s.now, s.ids.assistant_item)?,
        transitions: Vec::new(),
        outcome: RunOutcome::Completed,
        reason: None,
        events: out
            .tool_executions
            .iter()
            .cloned()
            .map(JournalEvent::ToolExecutionUpdated)
            .collect(),
        output: None,
        interrupted: s.stop.is_some() || out.interrupted,
    };
    let answer = s.answer_task.to_owned();
    settled.merge_batch(s.batch, s.task_ids, &answer);
    if s.stop == Some(Stop::ClientCanceled) || (settled.interrupted && s.answer_canceled) {
        return Ok(settled.client_canceled(answer, s.answer_canceled, s.continued));
    }
    // a continued task (an answer to its pending question) keeps its own message and the
    // history `correlate` gave it: the message is the receipt row's
    let received = s.task_ids.last().is_some_and(|t| *t == answer);
    let base = match received {
        true => TaskPatch {
            message_id: Some(last.message_id.clone()),
            history: Some(s.batch.iter().map(Message::to_a2a).collect()),
            ..TaskPatch::default()
        },
        false => TaskPatch::default(),
    };
    if let Some(err) = &out.error {
        return Ok(settled.failed(answer, err, base, s.ids.status_message, s.held));
    }
    if settled.interrupted {
        return Ok(settled.canceled_by_handler(answer, base, s.held));
    }
    let metadata = Some(out.metadata.clone()).filter(|m| !m.is_empty());
    let question = out.input_required.as_deref();
    if let Some(question) = question.filter(|_| !s.held) {
        let asked = Asked { question, partition_question: s.partition_question, metadata };
        return Ok(settled.input_required(out, answer, asked, base, s.ids.status_message));
    }
    let output = out.output.clone().filter(|o| !o.is_null());
    let text = question.or(output.as_ref().and_then(Value::as_str)).filter(|t| !t.is_empty());
    let status_message = text.map(|t| agent_text(&answer, t, s.ids.status_message.clone()));
    let patch = TaskPatch { status_message, metadata, ..base };
    // the last source on a held task ends it: this answer is its working status
    if let Some(status) = out.status.or(s.held.then_some(TaskState::Working)) {
        return settled.transport_status(status, answer, patch, s.held);
    }
    Ok(settled.completed(answer, output, patch, s.ids.artifact))
}

/// The runs' new items, else the batch's user message and a text answer no run stored.
fn history_edits(
    out: &HandlerOutput,
    last: &Message,
    user_message: ItemRow,
    now: f64,
    assistant_item: String,
) -> Result<Vec<HistoryEdit>, StorageError> {
    if !out.new_items.is_empty() {
        return out
            .new_items
            .iter()
            .map(|payload| {
                let kind = payload.item.clone().ok_or_else(|| {
                    StorageError::Invalid("the handler returned an empty chat item".into())
                })?;
                let user =
                    matches!(&kind, chat_item::Item::Message(m) if m.role() == ChatRole::User);
                // a user item carries the A2A `messageId` it came from: the idempotency key
                let message_id = user.then(|| last.message_id.clone());
                Ok(HistoryEdit::Add { item: ItemRow::new(kind), message_id })
            })
            .collect();
    }
    let user = ItemRow { message_id: Some(last.message_id.clone()), ..user_message };
    let mut edits = vec![HistoryEdit::Add { item: user, message_id: None }];
    if let Some(text) = out.output.as_ref().and_then(Value::as_str)
        && !text.is_empty()
        && out.error.is_none()
        && out.status.is_none()
        && !out.interrupted
    {
        let at = now + ITEM_ORDER_STEP;
        let item = chat_message(ChatRole::Assistant, vec![text.to_owned()], at, assistant_item);
        edits.push(HistoryEdit::Add { item, message_id: None });
    }
    Ok(edits)
}

/// The question a turn ended on and how its answer row records it.
struct Asked<'a> {
    question: &'a str,
    partition_question: bool,
    metadata: Option<Map<String, Value>>,
}

impl Settlement {
    /// Every earlier message of the batch completes merged into the answer.
    fn merge_batch(&mut self, batch: &[Message], task_ids: &[String], answer: &str) {
        let n = batch.len();
        for (tid, m) in task_ids[..n - 1].iter().zip(&batch[..n - 1]) {
            self.transitions.push(TaskTransition {
                task_id: tid.clone(),
                status: TaskState::Completed,
                patch: TaskPatch {
                    message_id: Some(m.message_id.clone()),
                    history: Some(vec![m.to_a2a()]),
                    metadata: Some(merged_into(answer)),
                    ..TaskPatch::default()
                },
            });
        }
    }

    /// The answer row is the client's; the history keeps what ran, the run says why it ended.
    fn client_canceled(
        mut self,
        answer: String,
        answer_canceled: bool,
        continued: Option<&Ask>,
    ) -> Self {
        if !answer_canceled {
            let (status, patch) = match continued {
                // the client canceled the reply continuing it: its question waits again
                Some(ask) => (
                    TaskState::InputRequired,
                    TaskPatch { ask: Some(ask.clone()), ..TaskPatch::default() },
                ),
                // nothing to put back: the row ends canceled, so no row is left `working`
                None => (TaskState::Canceled, TaskPatch::default()),
            };
            self.transitions.push(TaskTransition { task_id: answer, status, patch });
        }
        self.outcome = RunOutcome::Canceled;
        self.reason = Some(TaskReason::ClientCancel.as_str().into());
        self
    }

    /// A raise fails the answer row, unless another source holds it: then it is its working status.
    fn failed(
        mut self,
        answer: String,
        err: &str,
        base: TaskPatch,
        status_message: String,
        held: bool,
    ) -> Self {
        let status_message = Some(agent_text(&answer, err, status_message));
        self.transitions.push(TaskTransition {
            task_id: answer,
            status: if held { TaskState::Working } else { TaskState::Failed },
            patch: TaskPatch { status_message, ..base },
        });
        self.events.push(JournalEvent::Error { error: err.to_owned() });
        self.outcome = RunOutcome::Failed;
        self.reason = Some(err.to_owned());
        self
    }

    /// An interrupt cancels the answer row, unless another source holds it.
    fn canceled_by_handler(mut self, answer: String, base: TaskPatch, held: bool) -> Self {
        if !held {
            self.transitions.push(TaskTransition {
                task_id: answer,
                status: TaskState::Canceled,
                patch: TaskPatch { metadata: Some(interrupted_metadata()), ..base },
            });
        }
        self.outcome = RunOutcome::Canceled;
        self
    }

    fn input_required(
        mut self,
        out: &HandlerOutput,
        answer: String,
        asked: Asked<'_>,
        base: TaskPatch,
        status_message: String,
    ) -> Self {
        let call = out.pending_call.as_ref();
        let wait = WaitOptions {
            tool: call.map(|c| c.name.clone()),
            call_id: call.map(|c| c.call_id.clone()),
            ..WaitOptions::default()
        };
        let waiting = wait_patch(&answer, asked.question, wait, status_message);
        let patch = TaskPatch {
            metadata: asked.metadata,
            ask: waiting.ask.filter(|_| asked.partition_question),
            status_message: waiting.status_message,
            ..base
        };
        self.transitions.push(TaskTransition {
            task_id: answer,
            status: TaskState::InputRequired,
            patch,
        });
        self.outcome = RunOutcome::InputRequired;
        self.output = out.output.clone();
        self
    }

    /// A transport transition: its text is the status message, never an artifact.
    fn transport_status(
        mut self,
        status: TaskState,
        answer: String,
        patch: TaskPatch,
        held: bool,
    ) -> Result<Self, StorageError> {
        self.outcome = match status {
            TaskState::Rejected => RunOutcome::Rejected,
            TaskState::Working => RunOutcome::Completed,
            other => {
                return Err(StorageError::Invalid(format!(
                    "a handler transition to {other:?}: only rejected or working"
                )));
            }
        };
        let patch = TaskPatch { answered: status == TaskState::Working && !held, ..patch };
        self.transitions.push(TaskTransition { task_id: answer, status, patch });
        Ok(self)
    }

    fn completed(
        mut self,
        answer: String,
        output: Option<Value>,
        patch: TaskPatch,
        artifact_id: String,
    ) -> Self {
        let artifacts = output.iter().map(|o| artifact(o, artifact_id.clone())).collect();
        self.transitions.push(TaskTransition {
            task_id: answer,
            status: TaskState::Completed,
            patch: TaskPatch { artifacts: Some(artifacts), ..patch },
        });
        self.output = output;
        self
    }
}

/// The metadata of a row answered by the task it was merged into.
pub fn merged_into(task_id: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert(MERGED_INTO_KEY.into(), Value::String(task_id.to_owned()));
    m
}

/// An agent message `message_id` of `task_id` with one text part.
pub fn agent_text(task_id: &str, text: &str, message_id: String) -> a2a::Message {
    agent_message(vec![a2a::Part::text(text)], task_id, message_id)
}

/// The status message `message_id` of a row the worker failed without a run, with
/// `livekit/reason`.
pub fn failed_message(task_id: &str, reason: TaskReason, message_id: String) -> a2a::Message {
    let mut msg = agent_text(task_id, &format!("the task failed: {reason}"), message_id);
    msg.metadata =
        Some([(REASON_KEY.to_owned(), Value::String(reason.as_str().to_owned()))].into());
    msg
}

/// The answer as artifact `artifact_id`: a text part for a string, a data part otherwise.
pub fn artifact(value: &Value, artifact_id: String) -> a2a::Artifact {
    let part = match value.as_str() {
        Some(text) => a2a::Part::text(text),
        None => a2a::Part::data(value.clone()),
    };
    a2a::Artifact {
        artifact_id,
        name: None,
        description: None,
        parts: vec![part],
        metadata: None,
        extensions: None,
    }
}

/// The first artifact's text, or its data.
pub fn artifact_text(record: &TaskRow) -> Option<Value> {
    let first = record.data.artifacts.as_ref()?.first()?;
    first.parts.iter().find_map(|p| match &p.content {
        a2a::PartContent::Text(t) => Some(Value::String(t.clone())),
        a2a::PartContent::Data(d) => Some(d.clone()),
        _ => None,
    })
}

/// The result of a task that was not run here, answered by the task it was merged into when it
/// was.
pub fn result_for(record: TaskRow, thread_id: &str, run_id: Option<&str>) -> TurnResult {
    let answered_by = record
        .data
        .metadata
        .get(MERGED_INTO_KEY)
        .and_then(Value::as_str)
        .unwrap_or(&record.task_id)
        .to_owned();
    TurnResult {
        output: artifact_text(&record),
        answered_by,
        task: record,
        thread_id: thread_id.to_owned(),
        run_id: run_id.map(str::to_owned),
    }
}

/// A failed record the worker could not write, at `updated_at_ms` (Unix milliseconds), its status
/// message `message_id`.
pub fn unpersisted_failed(
    task_id: &str,
    partition_key: &str,
    msg: Option<&Message>,
    reason: TaskReason,
    updated_at_ms: i64,
    message_id: String,
) -> TaskRow {
    let mut metadata = Map::new();
    metadata.insert(REASON_KEY.into(), Value::String(reason.as_str().to_owned()));
    TaskRow {
        task_id: task_id.to_owned(),
        partition_key: partition_key.to_owned(),
        pos: 0,
        name: None,
        message_id: msg.map(|m| m.message_id.clone()),
        status: TaskState::Failed,
        updated_at_ms,
        data: TaskData {
            history: msg.map(|m| vec![m.to_a2a()]).unwrap_or_default(),
            artifacts: None,
            metadata,
            status_message: Some(failed_message(task_id, reason, message_id)),
        },
        internal: None,
    }
}

/// `ChatContext.insert`: after the last item whose `created_at` is not later.
pub fn insert_by_created_at(history: &mut Vec<ItemRow>, item: ItemRow) {
    let created_at = item.created_at();
    let idx = history.iter().rposition(|i| i.created_at() <= created_at).map_or(0, |i| i + 1);
    history.insert(idx, item);
}

/// A failed task's reason for a storage error: the exception name the host raises it as, and its
/// message.
pub fn python_reason(e: &StorageError) -> String {
    match e {
        StorageError::NotFound(m) => format!("ThreadNotFound: {m}"),
        StorageError::VersionConflict { .. } => format!("VersionConflict: {e}"),
        StorageError::NotSerializable(..) => format!("NotSerializable: {e}"),
        StorageError::TooLarge { .. } => format!("TooLarge: {e}"),
        StorageError::Unavailable(m) => format!("StorageUnavailable: {m}"),
        // a refused save the handler raised keeps its own class
        StorageError::Refused(error) => error.to_string(),
        StorageError::Invalid(m) => format!("ValueError: {m}"),
        StorageError::Cancelled(m) => {
            if m.is_empty() {
                "CancelledError".into()
            } else {
                format!("CancelledError: {m}")
            }
        }
        other => format!("StorageError: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::a2a::HandlerOutput;
    use lk_agents_abi::storage::thread::TaskWrite;
    use lk_agents_abi::storage::thread::merge_write;
    use serde_json::json;

    fn msg(id: &str, text: &str) -> Message {
        let raw: a2a::Message = serde_json::from_value(
            json!({"messageId": id, "role": "ROLE_USER", "parts": [{"text": text}]}),
        )
        .unwrap();
        Message::from_a2a(&raw, 1.0, None).unwrap()
    }

    fn ids() -> TurnIds {
        TurnIds {
            assistant_item: "item_a".into(),
            status_message: "msg_s".into(),
            artifact: "art_1".into(),
        }
    }

    fn settled(out: HandlerOutput, stop: Option<Stop>, answer_canceled: bool) -> Settlement {
        let batch = [msg("m1", "where"), msg("m2", "are you")];
        let task_ids = ["AST_1".to_owned(), "AST_2".to_owned()];
        settle(Settle {
            batch: &batch,
            task_ids: &task_ids,
            answer_task: "AST_2",
            user_message: crate::a2a::batch_to_chat_message(&batch, 2.0, "item_u".into()),
            out: &out,
            stop,
            answer_canceled,
            continued: None,
            partition_question: true,
            held: false,
            now: 2.0,
            ids: ids(),
        })
        .unwrap()
    }

    fn statuses(s: &Settlement) -> Vec<(&str, TaskState)> {
        s.transitions.iter().map(|t| (t.task_id.as_str(), t.status)).collect()
    }

    /// What a turn on `AST_running`, which another live source runs, settles to.
    fn held(out: &HandlerOutput) -> Settlement {
        let batch = [msg("m2", "make it Saturday")];
        settle(Settle {
            batch: &batch,
            task_ids: &["AST_receipt".to_owned()],
            answer_task: "AST_running",
            user_message: crate::a2a::batch_to_chat_message(&batch, 2.0, "item_u".into()),
            out,
            stop: None,
            answer_canceled: false,
            continued: None,
            partition_question: true,
            held: true,
            now: 2.0,
            ids: ids(),
        })
        .unwrap()
    }

    /// A turn on a task another live source runs ends nothing: an answer, a question or a raise
    /// is that task's working status, and an interrupt stays on the run.
    #[test]
    fn a_held_turn_writes_nothing_terminal_on_its_task() {
        let answered = HandlerOutput { output: Some(json!("noted")), ..HandlerOutput::default() };
        let asked = HandlerOutput {
            input_required: Some("Which time?".into()),
            ..HandlerOutput::default()
        };
        let raised = HandlerOutput { error: Some("boom".into()), ..HandlerOutput::default() };
        let interrupted = HandlerOutput { interrupted: true, ..HandlerOutput::default() };
        for out in [answered, asked, raised, interrupted] {
            let s = held(&out);

            let ended = s.transitions.iter().any(|t| {
                t.task_id == "AST_running"
                    && (t.status.is_terminal() || t.status == TaskState::InputRequired)
            });
            assert!(!ended, "{out:?}");
            assert!(s.transitions.iter().all(|t| t.patch.ask.is_none()), "{out:?}");
        }
    }

    /// A held raise is said on the task as its working status, and still fails its own run.
    #[test]
    fn a_held_raise_is_its_tasks_working_status() {
        let s = held(&HandlerOutput { error: Some("boom".into()), ..HandlerOutput::default() });

        let task = s.transitions.iter().find(|t| t.task_id == "AST_running").expect("a status");
        assert_eq!(task.status, TaskState::Working);
        let message = task.patch.status_message.as_ref().expect("its error");
        assert_eq!(message.parts[0], a2a::Part::text("boom"));
        assert_eq!(s.outcome, RunOutcome::Failed);
    }

    /// A handler's `Rejected` and `Working` set those task states with their text as the status message; neither completes with an artifact.
    #[test]
    fn a_rejected_or_working_handler_sets_that_state_without_an_artifact() {
        for (status, outcome) in [
            (TaskState::Rejected, RunOutcome::Rejected),
            (TaskState::Working, RunOutcome::Completed),
        ] {
            let out = HandlerOutput {
                output: Some(json!("not for me")),
                status: Some(status),
                ..HandlerOutput::default()
            };
            let s = settled(out, None, false);
            let answer = s.transitions.last().unwrap();
            assert_eq!((answer.task_id.as_str(), answer.status), ("AST_2", status));
            assert_eq!(answer.patch.artifacts, None, "no artifact");
            assert_eq!(answer.patch.answered, status == TaskState::Working, "no run holds it");
            let message = answer.patch.status_message.as_ref().expect("its text");
            assert_eq!(message.parts[0], a2a::Part::text("not for me"));
            assert_eq!((s.outcome, s.output), (outcome, None));
        }
    }

    #[test]
    fn a_turn_settles_each_row_by_how_the_handler_ended() {
        let text = |t: &str| HandlerOutput { output: Some(json!(t)), ..HandlerOutput::default() };
        let done = settled(text("here"), None, false);
        assert_eq!(
            statuses(&done),
            vec![("AST_1", TaskState::Completed), ("AST_2", TaskState::Completed)]
        );
        assert_eq!(done.transitions[0].patch.metadata, Some(merged_into("AST_2")));
        assert_eq!(done.outcome, RunOutcome::Completed);

        let raised = HandlerOutput { error: Some("boom".into()), ..HandlerOutput::default() };
        let failed = settled(raised, None, false);
        assert_eq!(failed.transitions.last().unwrap().status, TaskState::Failed);
        assert_eq!(failed.outcome, RunOutcome::Failed);

        let asked =
            HandlerOutput { input_required: Some("when?".into()), ..HandlerOutput::default() };
        let waiting = settled(asked, None, false);
        let last = waiting.transitions.last().unwrap();
        assert_eq!(last.status, TaskState::InputRequired);
        assert_eq!(last.patch.ask.as_ref().map(|a| a.question.as_str()), Some("when?"));

        let interrupted = settled(HandlerOutput { interrupted: true, ..text("late") }, None, false);
        assert_eq!(interrupted.transitions.last().unwrap().status, TaskState::Canceled);
        // A2A_SEED=3810 (request_answered_once, Inbox): the client's cancel owns the answer row,
        // and the batch's earlier messages still end, merged into it, rather than stay working
        let canceled = settled(text("late"), Some(Stop::ClientCanceled), true);
        assert_eq!(statuses(&canceled), vec![("AST_1", TaskState::Completed)]);
        assert_eq!(canceled.outcome, RunOutcome::Canceled);
        // A2A_SEED=2316: a stop on a client's cancel whose answer row read back
        // uncanceled still ends that row, rather than leave it `working` with no run holding it
        let unseen = settled(text("late"), Some(Stop::ClientCanceled), false);
        assert_eq!(unseen.transitions.last().map(|t| t.status), Some(TaskState::Canceled));
    }
    /// `AST_waiting`, asking "Your name?", and the reply "Ada" naming `task_id`.
    fn asked_name(task_id: Option<&str>) -> (TaskRow, Message) {
        let mut waiting = unpersisted_failed(
            "AST_waiting",
            "desk",
            None,
            TaskReason::NotWritten,
            0,
            "msg_question".into(),
        );
        waiting.status = TaskState::InputRequired;
        waiting.internal = Some(lk_agents_abi::storage::TaskInternal {
            ask: Some(lk_agents_abi::storage::Ask {
                question: "Your name?".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("Ada")]);
        wire.message_id = "answer".into();
        wire.task_id = task_id.map(str::to_owned);
        (waiting, Message::from_a2a(&wire, 0.0, None).unwrap())
    }

    #[test]
    fn a_plain_question_can_continue_its_existing_task() {
        let (waiting, message) = asked_name(Some("AST_waiting"));
        let answer = correlate(Some(&waiting), &message, "AST_receipt", Policy::Queue);
        assert_eq!(answer.answer_task, "AST_waiting");
        assert_eq!(answer.transitions[0].task_id, "AST_receipt");
    }

    /// Only a message naming the waiting task binds to it; any other leaves it waiting.
    #[test]
    fn a_message_that_does_not_name_the_waiting_task_leaves_it_waiting() {
        for named in [None, Some("AST_other")] {
            let (waiting, message) = asked_name(named);
            let answer = correlate(Some(&waiting), &message, "AST_receipt", Policy::Queue);
            assert_eq!(answer.answer_task, "AST_receipt", "{named:?}");
            assert_eq!(answer.transitions, Vec::new(), "{named:?}");
            assert_eq!(answer.continued, None, "{named:?}");
        }
    }

    /// On `live` a change naming a running task joins it: the task answers, still working, with
    /// the change in its history, and the receipt merges into it.
    #[test]
    fn a_message_naming_a_working_task_joins_it() {
        let (mut running, change) = asked_name(Some("AST_waiting"));
        running.status = TaskState::Working;
        running.internal = None;

        let answer = correlate(Some(&running), &change, "AST_receipt", Policy::Live);

        assert_eq!(answer.answer_task, "AST_waiting");
        assert_eq!(answer.continued, None);
        let statuses: Vec<_> =
            answer.transitions.iter().map(|t| (t.task_id.as_str(), t.status)).collect();
        assert_eq!(
            statuses,
            [("AST_receipt", TaskState::Completed), ("AST_waiting", TaskState::Working)]
        );
    }

    /// Off `live` a message naming a running task is refused: it never becomes new work.
    #[test]
    fn a_message_naming_a_working_task_off_live_is_refused() {
        let (mut running, change) = asked_name(Some("AST_waiting"));
        running.status = TaskState::Working;
        running.internal = None;

        for policy in [Policy::Queue, Policy::Batch] {
            let answer = correlate(Some(&running), &change, "AST_receipt", policy);

            assert_eq!((answer.answer_task.as_str(), answer.transitions.len()), ("AST_receipt", 0));
            assert_eq!(answer.refused, Some(Refusal::Running), "{policy:?}");
        }
    }

    /// A reply "two" continuing the pending question "For how many?" of `AST_waiting` by its
    /// `taskId`, through `correlate` and the settlement of a turn that ended with `out` or
    /// `stop`: the continued row, then the reply's receipt, as the commit leaves them.
    fn continued(out: HandlerOutput, stop: Option<Stop>) -> Vec<TaskWrite> {
        let mut waiting = unpersisted_failed(
            "AST_waiting",
            "desk",
            None,
            TaskReason::NotWritten,
            0,
            "msg_question".into(),
        );
        waiting.status = TaskState::InputRequired;
        waiting.message_id = Some("question".into());
        waiting.data.history = vec![msg("question", "book me a table").to_a2a()];
        waiting.data.status_message =
            Some(agent_text("AST_waiting", "For how many?", "msg_question".into()));
        waiting.internal = Some(lk_agents_abi::storage::TaskInternal {
            ask: Some(lk_agents_abi::storage::Ask {
                question: "For how many?".into(),
                ..Default::default()
            }),
            ..Default::default()
        });
        let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("two")]);
        wire.message_id = "answer".into();
        wire.task_id = Some("AST_waiting".into());
        let answer = Message::from_a2a(&wire, 1.0, None).unwrap();
        let receipt = TaskWrite {
            task_id: "AST_receipt".into(),
            status: TaskState::Working,
            message_id: Some("answer".into()),
            name: None,
            data: TaskData { history: vec![answer.to_a2a()], ..TaskData::default() },
            internal: None,
        };
        let mut rows = vec![TaskWrite::from(waiting.clone()), receipt];
        let mut write = |t: TaskTransition| {
            let i = rows.iter().position(|r| r.task_id == t.task_id).unwrap();
            rows[i] = merge_write(&t.task_id, Some(&rows[i]), t.status, t.patch).unwrap();
        };
        let pending = correlate(Some(&waiting), &answer, "AST_receipt", Policy::Queue);
        pending.transitions.iter().cloned().for_each(&mut write);
        let batch = [answer.clone()];
        let settled = settle(Settle {
            batch: &batch,
            task_ids: &["AST_receipt".to_owned()],
            answer_task: &pending.answer_task,
            user_message: crate::a2a::batch_to_chat_message(&batch, 2.0, "item_u".into()),
            out: &out,
            stop,
            answer_canceled: false,
            continued: pending.continued.as_ref(),
            partition_question: true,
            held: false,
            now: 2.0,
            ids: ids(),
        })
        .unwrap();
        settled.transitions.into_iter().for_each(&mut write);
        rows
    }

    /// A2A_SEED=8: a reply continuing a pending question by its `taskId`
    /// stamped its `messageId` on both the receipt and the continued task, and the thread's
    /// unique (partition, message_id) task index refused the whole commit.
    #[test]
    fn a_continuation_keeps_one_task_per_message_and_the_continued_history() {
        let out = HandlerOutput { output: Some(json!("booked")), ..HandlerOutput::default() };
        let rows = continued(out, None);
        let ids: Vec<_> = rows.iter().map(|r| r.message_id.as_deref()).collect();
        assert_eq!(ids, [Some("question"), Some("answer")], "one task per messageId");
        let continued = &rows[0];
        assert_eq!(continued.status, TaskState::Completed);
        let said: Vec<&str> =
            continued.data.history.iter().map(|m| m.message_id.as_str()).collect();
        assert_eq!(said, ["question", "answer"], "the continued task's history accumulates");
    }

    /// A client canceled the reply's receipt mid-turn; the task it continued waits on its question
    /// again, so the person can answer anew (A2A_SEED=2316 left it `working`, nobody running it).
    #[test]
    fn a_canceled_reply_puts_the_continued_question_back() {
        let out = HandlerOutput { output: Some(json!("late")), ..HandlerOutput::default() };
        let rows = continued(out, Some(Stop::ClientCanceled));
        assert_eq!(rows[0].status, TaskState::InputRequired);
        let ask = rows[0].internal.as_ref().and_then(|i| i.ask.as_ref());
        assert_eq!(ask.map(|a| a.question.as_str()), Some("For how many?"));
        let question = rows[0].data.status_message.as_ref().map(|m| m.parts[0].clone());
        assert_eq!(question, Some(a2a::Part::text("For how many?")));
    }
}
