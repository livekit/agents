//! Immutable history revisions referenced by compact session routing snapshots.

use std::collections::{BTreeMap, BTreeSet};

use lk_agents_abi::llm::chat_context::protocol::decode_chat_item;
use serde_json::Value;

use lk_agents_storage::{
    CommitOptions, Committed, ItemRow, Partition, Run, StorageError, shortuuid,
};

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

#[derive(Clone, Default)]
pub(crate) struct SessionItems {
    /// Canonical encoded value -> immutable journal key; shared fork prefixes reuse entries.
    values: BTreeMap<String, String>,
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

impl SessionItems {
    fn reference(
        &mut self,
        value: &Value,
        operation: &str,
        writes: &mut Vec<(String, Value)>,
        referenced: &mut BTreeMap<String, String>,
    ) -> Result<String, StorageError> {
        let encoded = serde_json::to_string(value).map_err(|error| invalid(error.to_string()))?;
        let key = match self.values.get(&encoded) {
            Some(key) => key.clone(),
            None => {
                let key = format!("{operation}/{}", writes.len());
                writes.push((key.clone(), value.clone()));
                self.values.insert(encoded.clone(), key.clone());
                key
            }
        };
        referenced.insert(encoded, key.clone());
        Ok(key)
    }

    /// Payload revisions and ordered item-reference lists are immutable. Routing stores one
    /// list reference per frame, so its size does not grow with the conversation length. The
    /// root frame's history equal to `items`, the partition's rows written with this snapshot,
    /// refers to those rows instead of copying them.
    pub(crate) fn pack(
        &mut self,
        state: &Value,
        operation: &str,
        items: &[ItemRow],
    ) -> Result<(Value, Vec<(String, Value)>), StorageError> {
        let mut packed = state.clone();
        if content(&mut packed).is_none() {
            return Ok((packed, Vec::new()));
        }
        PartitionViews::new(items)?.refer(&mut packed);
        let content = content(&mut packed).ok_or_else(|| invalid("invalid session content"))?;
        let mut writes = Vec::new();
        let mut referenced = BTreeMap::new();
        for value in content {
            let history = match value {
                SessionContent::Value(value) => {
                    let key = self.reference(value, operation, &mut writes, &mut referenced)?;
                    *value = Value::String(key);
                    continue;
                }
                SessionContent::Sequence(value) if partition_reference(value) => continue,
                SessionContent::Sequence(value) => value,
            };
            let values = history.as_array().ok_or_else(|| invalid("invalid session history"))?;
            let mut references = Vec::with_capacity(values.len());
            for value in values {
                references.push(Value::String(self.reference(
                    value,
                    operation,
                    &mut writes,
                    &mut referenced,
                )?));
            }
            let key =
                self.reference(&Value::Array(references), operation, &mut writes, &mut referenced)?;
            *history = Value::String(key);
        }
        self.values = referenced;
        packed
            .as_object_mut()
            .ok_or_else(|| invalid("session state must be an object"))?
            .insert("storage_version".into(), Value::from(STORAGE_VERSION));
        Ok((packed, writes))
    }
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
) -> Result<(Option<Value>, SessionItems), StorageError> {
    let Some(mut state) = state else { return Ok((None, SessionItems::default())) };
    if state.get("storage_version").is_none() {
        return Ok((Some(state), SessionItems::default()));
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
    let mut cache = SessionItems::default();
    for value in &content {
        let (SessionContent::Sequence(value) | SessionContent::Value(value)) = value;
        let key = value.as_str().ok_or_else(|| invalid("invalid session content reference"))?;
        let stored = lists
            .get(key)
            .ok_or_else(|| invalid("session checkpoint references missing content"))?;
        cache.values.insert(
            serde_json::to_string(stored).map_err(|error| invalid(error.to_string()))?,
            key.to_owned(),
        );
    }
    for value in &content {
        if let SessionContent::Sequence(value) = value {
            let key = value.as_str().ok_or_else(|| invalid("invalid session list reference"))?;
            item_keys.extend(reference_list(&lists[key])?);
        }
    }
    let values = stored.values(&item_keys).await?;
    for (key, value) in &values {
        cache.values.insert(
            serde_json::to_string(value).map_err(|error| invalid(error.to_string()))?,
            key.clone(),
        );
    }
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
    Ok((Some(state), cache))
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

/// A run whose state is the session's routing snapshot: hydrated as it opens, packed as it
/// writes, its referenced content written once.
pub struct SessionRun {
    run: Run,
    items: SessionItems,
    state: Option<Value>,
}

impl SessionRun {
    /// A failed read drops `run`, which ends and releases it.
    pub async fn new(run: Run) -> Result<Self, StorageError> {
        let (state, items) = hydrate(run.partition(), run.state().cloned(), run.history()).await?;
        Ok(Self { run, items, state })
    }

    pub fn state(&self) -> Option<&Value> {
        self.state.as_ref()
    }

    pub fn set_state(&mut self, state: Value) {
        self.state = Some(state);
    }

    /// The history and the routing state, durable without ending the run.
    pub async fn checkpoint(
        &mut self,
        state: Value,
        history: Vec<livekit_protocol::agent::chat_context::ChatItem>,
    ) -> Result<(), StorageError> {
        let rows: Vec<ItemRow> =
            history.iter().cloned().filter_map(|i| i.item.map(ItemRow::new)).collect();
        let mut items = self.items.clone();
        let (packed, values) = items.pack(&state, &shortuuid("checkpoint_"), &rows)?;
        self.run.stage_values(values);
        self.run.checkpoint(packed, history).await?;
        self.items = items;
        self.state = Some(state);
        Ok(())
    }

    pub async fn commit(&mut self, opts: CommitOptions) -> Result<Committed, StorageError> {
        if let Some(state) = &self.state {
            let (packed, values) =
                self.items.clone().pack(state, &shortuuid("session_item_"), self.run.history())?;
            self.run.set_state(packed);
            self.run.stage_values(values);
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
