//! Immutable history revisions referenced by compact session routing snapshots.

use std::collections::{BTreeMap, BTreeSet};

use lk_agents_abi::llm::chat_context::protocol::decode_chat_item;
use serde_json::Value;

use crate::persistence::session_state::{conversation, snapshot_value};
use lk_agents_abi::session::InputRequestRef;
use lk_agents_abi::storage::TaskState;
use lk_agents_abi::storage::thread::TaskPatch;
use lk_agents_core::a2a::merged_into;
use lk_agents_core::session::input::{self, Waits};
use lk_agents_storage::{CommitOptions, Committed, ItemRow, Partition, Run, StorageError};

/// The stored session format. A snapshot of another version is refused, never migrated.
const STORAGE_VERSION: u64 = 3;

/// The root frame's history, stored as a reference to the partition's own `items` rows.
const PARTITION_HISTORY: &str = "partition:items";
/// A dialogue list equal to the user and assistant messages of the partition's `items` rows.
const PARTITION_DIALOGUE: &str = "partition:dialogue";

/// The partition's conversation rows as the routing snapshot spells them: the root frame's
/// history and its dialogue. Written in the same transaction as the snapshot that refers to them.
struct PartitionViews {
    history: Value,
    dialogue: Value,
}

impl PartitionViews {
    fn new(items: &[ItemRow]) -> Result<Self, StorageError> {
        let history = items
            .iter()
            .filter(|row| row.stored())
            .map(|row| decode_chat_item(row.payload.clone()).map_err(StorageError::from))
            .collect::<Result<Vec<_>, _>>()?;
        let dialogue = crate::persistence::session_state::dialogue(&history);
        Ok(Self { history: to_value(&history)?, dialogue: to_value(&dialogue)? })
    }

    /// Replaces the root frame's history and dialogues that equal these rows with references.
    fn refer(&self, state: &mut Value) {
        let Some(data) = state.get_mut("state") else { return };
        let root = data.get("root_frame_id").and_then(Value::as_str).map(str::to_owned);
        let refer = |list: Option<&mut Value>, rows: &Value, reference: &str| {
            if let Some(list) = list.filter(|list| **list == *rows) {
                *list = Value::String(reference.to_owned());
            }
        };
        refer(data.get_mut("chat_history"), &self.dialogue, PARTITION_DIALOGUE);
        let Some(frame) = root.and_then(|root| data.get_mut("frames")?.get_mut(root)) else {
            return;
        };
        refer(frame.get_mut("history"), &self.history, PARTITION_HISTORY);
        refer(frame.get_mut("visible_dialogue"), &self.dialogue, PARTITION_DIALOGUE);
    }

    fn resolve(&self, reference: &str) -> Option<&Value> {
        match reference {
            PARTITION_HISTORY => Some(&self.history),
            PARTITION_DIALOGUE => Some(&self.dialogue),
            _ => None,
        }
    }
}

fn to_value(value: &impl serde::Serialize) -> Result<Value, StorageError> {
    serde_json::to_value(value).map_err(|error| invalid(error.to_string()))
}

fn partition_reference(value: &Value) -> bool {
    matches!(value.as_str(), Some(PARTITION_HISTORY | PARTITION_DIALOGUE))
}

/// The key of a value with this JSON: the first 16 bytes of its SHA-256, in hex.
fn value_key(encoded: &str) -> String {
    use sha2::Digest as _;
    let digest = sha2::Sha256::digest(encoded.as_bytes());
    digest[..16].iter().map(|byte| format!("{byte:02x}")).collect()
}

fn invalid(message: impl Into<String>) -> StorageError {
    StorageError::Invalid(message.into())
}

enum SessionContent<'a> {
    Sequence(&'a mut Value),
    Value(&'a mut Value),
}

fn content(state: &mut Value) -> Option<Vec<SessionContent<'_>>> {
    if state.get("kind")?.as_str()? != "conversation" {
        return None;
    }
    let mut content = Vec::new();
    let envelope = state.as_object_mut()?;
    for (field, value) in envelope {
        if field != "state" {
            continue;
        }
        let data = value.as_object_mut()?;
        for (field, value) in data {
            match field.as_str() {
                "chat_history" => content.push(SessionContent::Sequence(value)),
                "frames" => {
                    for frame in value.as_object_mut()?.values_mut() {
                        for (field, value) in frame.as_object_mut()? {
                            if matches!(field.as_str(), "history" | "visible_dialogue") {
                                content.push(SessionContent::Sequence(value));
                            } else if field == "input_requests" {
                                for input in value.as_object_mut()?.values_mut() {
                                    for (field, value) in input.as_object_mut()? {
                                        if matches!(
                                            field.as_str(),
                                            "source_message" | "response_message"
                                        ) && !value.is_null()
                                        {
                                            content.push(SessionContent::Value(value));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "remote_agents" => {
                    for remote in value.as_object_mut()?.values_mut() {
                        for (field, value) in remote.as_object_mut()? {
                            match field.as_str() {
                                "events" => content.push(SessionContent::Sequence(value)),
                                "messages" => {
                                    for message in value.as_object_mut()?.values_mut() {
                                        content.push(SessionContent::Value(message));
                                    }
                                }
                                "tasks" => {
                                    for task in value.as_object_mut()?.values_mut() {
                                        content.push(SessionContent::Value(task.get_mut("task")?));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Some(content)
}

/// `value` with every object's keys sorted: equal content is one JSON text, whatever order its
/// keys were built in.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(fields) => {
            let mut fields: Vec<_> = fields.iter().collect();
            fields.sort_by(|a, b| a.0.cmp(b.0));
            Value::Object(fields.into_iter().map(|(k, v)| (k.clone(), canonical(v))).collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

/// `value` as its key, staged once per write. Equal content has one key, and the database keeps
/// one value per key, so a value is written once however often a snapshot names it.
fn reference(value: &Value, staged: &mut BTreeMap<String, Value>) -> Result<String, StorageError> {
    let encoded =
        serde_json::to_string(&canonical(value)).map_err(|error| invalid(error.to_string()))?;
    let key = value_key(&encoded);
    staged.entry(key.clone()).or_insert_with(|| value.clone());
    Ok(key)
}

/// Payload revisions and ordered item-reference lists are immutable values. Routing stores one
/// list reference per frame, so its size does not grow with the conversation length. The root
/// frame's history equal to `items`, the partition's rows written with this snapshot, refers to
/// those rows instead of copying them.
pub(crate) fn pack(
    state: &Value,
    items: &[ItemRow],
) -> Result<(Value, Vec<(String, Value)>), StorageError> {
    let mut packed = state.clone();
    if content(&mut packed).is_none() {
        return Ok((packed, Vec::new()));
    }
    PartitionViews::new(items)?.refer(&mut packed);
    let content = content(&mut packed).ok_or_else(|| invalid("invalid session content"))?;
    let mut staged = BTreeMap::new();
    for value in content {
        let history = match value {
            SessionContent::Value(value) => {
                *value = Value::String(reference(value, &mut staged)?);
                continue;
            }
            SessionContent::Sequence(value) if partition_reference(value) => continue,
            SessionContent::Sequence(value) => value,
        };
        let values = history.as_array().ok_or_else(|| invalid("invalid session history"))?;
        let references = values
            .iter()
            .map(|value| reference(value, &mut staged).map(Value::String))
            .collect::<Result<_, _>>()?;
        *history = Value::String(reference(&Value::Array(references), &mut staged)?);
    }
    packed
        .as_object_mut()
        .ok_or_else(|| invalid("session state must be an object"))?
        .insert("storage_version".into(), Value::from(STORAGE_VERSION));
    Ok((packed, staged.into_iter().collect()))
}

fn reference_list(value: &Value) -> Result<Vec<String>, StorageError> {
    value
        .as_array()
        .ok_or_else(|| invalid("invalid session history list"))?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid("invalid session item reference"))
        })
        .collect()
}

/// Referenced lists and payloads can be read after routing: their meanings cannot change,
/// and the checkpoint that published the references inserted them in the same transaction.
/// `items` are the partition's rows, read with the snapshot.
pub(crate) async fn hydrate(
    stored: &Partition,
    state: Option<Value>,
    items: &[ItemRow],
) -> Result<Option<Value>, StorageError> {
    let Some(mut state) = state else { return Ok(None) };
    if state.get("storage_version").is_none() {
        return Ok(Some(state));
    }
    if state.get("storage_version") != Some(&Value::from(STORAGE_VERSION)) {
        return Err(invalid("unsupported stored session version"));
    }
    let partition = PartitionViews::new(items)?;
    let mut content =
        content(&mut state).ok_or_else(|| invalid("invalid stored session content"))?;
    content.retain_mut(|value| match value {
        SessionContent::Sequence(value) => {
            match value.as_str().and_then(|r| partition.resolve(r)) {
                Some(rows) => {
                    **value = rows.clone();
                    false
                }
                None => true,
            }
        }
        SessionContent::Value(_) => true,
    });
    let mut keys = BTreeSet::new();
    for value in &content {
        let (SessionContent::Sequence(history) | SessionContent::Value(history)) = value;
        keys.insert(
            history
                .as_str()
                .ok_or_else(|| invalid("invalid session history reference"))?
                .to_owned(),
        );
    }
    let lists = stored.values(&keys).await?;
    let mut item_keys = BTreeSet::new();
    if !keys.iter().all(|key| lists.contains_key(key)) {
        return Err(invalid("session checkpoint references missing content"));
    }
    for value in &content {
        if let SessionContent::Sequence(value) = value {
            let key = value.as_str().ok_or_else(|| invalid("invalid session list reference"))?;
            item_keys.extend(reference_list(&lists[key])?);
        }
    }
    let values = stored.values(&item_keys).await?;
    for value in content {
        let history = match value {
            SessionContent::Value(value) => {
                let key =
                    value.as_str().ok_or_else(|| invalid("invalid session content reference"))?;
                *value = lists[key].clone();
                continue;
            }
            SessionContent::Sequence(value) => value,
        };
        let key = history.as_str().ok_or_else(|| invalid("invalid session history reference"))?;
        let list = lists
            .get(key)
            .ok_or_else(|| invalid("session checkpoint references missing history"))?;
        let items = reference_list(list)?
            .iter()
            .map(|key| {
                values
                    .get(key)
                    .cloned()
                    .ok_or_else(|| invalid("session checkpoint references missing item"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        *history = Value::Array(items);
    }
    state
        .as_object_mut()
        .ok_or_else(|| invalid("invalid stored session state"))?
        .remove("storage_version");
    Ok(Some(state))
}

/// Context staging accounts for routing/refs; history payloads are budgeted as item writes,
/// rather than counted a second time against the application's context-state limit.
pub(crate) fn routing_budget(state: &Value) -> Value {
    let mut routing = state.clone();
    if let Some(content) = content(&mut routing) {
        for value in content {
            match value {
                SessionContent::Value(value) => *value = Value::Null,
                SessionContent::Sequence(value) => {
                    if let Some(values) = value.as_array_mut() {
                        values.clear();
                    }
                }
            }
        }
    }
    routing
}

/// Closes in `state` the answered questions whose every asking task was canceled, and returns them.
async fn withdraw_canceled(
    partition: &Partition,
    state: &mut Value,
    mut answered: Waits,
) -> Result<Waits, StorageError> {
    let mut asking = BTreeSet::new();
    for task_id in answered.values().flatten() {
        if partition.checkpoint(task_id).await? != Some(TaskState::Canceled) {
            asking.insert(task_id.clone());
        }
    }
    answered.retain(|_, tasks| tasks.is_disjoint(&asking));
    if !answered.is_empty()
        && let Some(mut saved) = conversation(state)
    {
        input::withdraw(&mut saved, answered.keys());
        *state = snapshot_value(*saved)?;
    }
    Ok(answered)
}

/// A run whose state is the session's routing snapshot: hydrated as it opens, packed as it
/// writes, its referenced content written once.
pub struct SessionRun {
    run: Run,
    state: Option<Value>,
    /// The open questions of the state as last read or written.
    waits: Waits,
    /// The open questions of the state as this run found it.
    found: Waits,
    /// The tasks whose own turn is still to end them.
    running: Vec<String>,
}

impl SessionRun {
    /// A failed read drops `run`, which ends and releases it.
    pub async fn new(run: Run) -> Result<Self, StorageError> {
        let mut state = hydrate(run.partition(), run.state().cloned(), run.history()).await?;
        let mut waits = Waits::new();
        if let Some(state) = &mut state
            && let Some(saved) = conversation(state)
        {
            waits = input::waits(&saved);
            // the run that saved an answer can end before it checks the task that asked
            withdraw_canceled(run.partition(), state, input::held(&saved)).await?;
        }
        Ok(Self { run, state, found: waits.clone(), waits, running: Vec::new() })
    }

    pub fn state(&self) -> Option<&Value> {
        self.state.as_ref()
    }

    /// Retires the questions of the conversation that their caller never got.
    pub fn retire(&mut self, undelivered: &[InputRequestRef]) -> Result<(), StorageError> {
        if !undelivered.is_empty()
            && let Some(mut saved) = self.state.as_ref().and_then(conversation)
        {
            input::retire(&mut saved, undelivered);
            self.waits = input::waits(&saved);
            self.state = Some(snapshot_value(*saved)?);
        }
        Ok(())
    }

    pub fn set_running(&mut self, tasks: Vec<String>) {
        self.running = tasks;
    }

    pub fn set_state(&mut self, state: Value) {
        self.state = Some(state);
    }

    /// `state` packed against `rows`. Its values are staged unless the stored state is this
    /// same packed state, which already names them all.
    fn stage(&mut self, state: &Value, rows: &[ItemRow]) -> Result<Value, StorageError> {
        let (packed, values) = pack(state, rows)?;
        if self.run.state() != Some(&packed) {
            self.run.stage_values(values);
        }
        Ok(packed)
    }

    /// A task's question is a copy of the one it forwards: the write that closes the original
    /// completes a task that then waits on no open question, merged into the task whose turn closed
    /// it. A task that still runs goes on without its question. Returns the local questions that
    /// the state answers, with the tasks that asked them.
    async fn end_waits(&mut self, state: &Value) -> Result<Waits, StorageError> {
        // a run without the lease writes no state
        let Some(saved) = self.run.lease().and_then(|_| conversation(state)) else {
            return Ok(Waits::new());
        };
        let waits = input::waits(&saved);
        for (task_id, closed_by) in input::ended_waits(&self.waits, &waits, &saved) {
            let written = self.run.tasks().writes().iter().any(|write| write.task_id == task_id);
            if written || self.run.tasks().pending_ask(&task_id).await?.is_none() {
                continue;
            }
            let mut patch = TaskPatch::default();
            if self.running.contains(&task_id) {
                self.run.tasks().write(&task_id, TaskState::Working, patch).await?;
                continue;
            }
            // outside an endpoint, a saved conversation still names its last task
            if let Some(closed_by) = closed_by
                && !self.run.task_id().is_empty()
                && self.run.partition().task(&closed_by).await?.is_some()
            {
                patch.metadata = Some(merged_into(&closed_by));
            }
            self.run.tasks().write(&task_id, TaskState::Completed, patch).await?;
        }
        let answered = input::answered(&self.waits, &saved);
        self.waits = waits;
        Ok(answered)
    }

    /// The history and the routing state, durable without ending the run. Returns the state as
    /// saved: a local question that it answers is closed instead when its task was canceled.
    pub async fn checkpoint(
        &mut self,
        mut state: Value,
        history: Vec<livekit_protocol::agent::chat_context::ChatItem>,
    ) -> Result<Value, StorageError> {
        let rows: Vec<ItemRow> =
            history.iter().cloned().filter_map(|i| i.item.map(ItemRow::new)).collect();
        let answered = self.end_waits(&state).await?;
        let packed = self.stage(&state, &rows)?;
        self.run.checkpoint(packed, history).await?;
        // that write completed the task unless a cancel came first: its row tells which one won
        let canceled = withdraw_canceled(self.run.partition(), &mut state, answered).await?;
        if !canceled.is_empty() {
            let packed = self.stage(&state, &rows)?;
            let history = self.run.history().iter().map(|row| row.payload.clone()).collect();
            self.run.checkpoint(packed, history).await?;
            // a caller that still holds the answer is refused again
            self.waits.extend(canceled);
        }
        self.state = Some(state.clone());
        Ok(state)
    }

    pub async fn commit(&mut self, opts: CommitOptions) -> Result<Committed, StorageError> {
        if let Some(state) = self.state.clone() {
            self.end_waits(&state).await?;
            for write in self.run.tasks().writes_mut() {
                let internal = write.internal.as_mut();
                let Some(outcome) = internal.and_then(|kept| kept.undelivered.last_mut()) else {
                    continue;
                };
                let asked = self.waits.iter().filter(|(question, tasks)| {
                    tasks.contains(&write.task_id) && !self.found.contains_key(*question)
                });
                outcome.questions.extend(asked.map(|(question, _)| question.clone()));
            }
            let rows = self.run.history().to_vec();
            let packed = self.stage(&state, &rows)?;
            self.run.set_state(packed);
        }
        self.run.commit(opts).await
    }
}

impl std::ops::Deref for SessionRun {
    type Target = Run;
    fn deref(&self) -> &Run {
        &self.run
    }
}

impl std::ops::DerefMut for SessionRun {
    fn deref_mut(&mut self) -> &mut Run {
        &mut self.run
    }
}

#[cfg(test)]
#[path = "snapshot_tests.rs"]
mod tests;
