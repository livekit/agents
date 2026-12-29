use lk_agents_abi::a2a::metadata::KIND_KEY;
use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::llm::chat_context::{ChatItem, Role};
use serde_json::{Map, Value};

// The person's own recent words beside a delegated request, so the endpoint can check the
// frontend model's summary against them. Unlike `chat_ctx`, the part belongs to the request:
// a receiver keeps it in the turn, and its model reads it with the request text.

/// The part's `livekit/kind`.
pub const KIND: &str = "caller_turns";
/// The data object's one field: the turns, oldest first.
pub const FIELD: &str = "caller_turns";

/// The last `count` user messages of `items`, as their text, oldest first. Messages without
/// text are skipped, so a silent or non-text turn does not use up the count, and so is a local
/// child's task: the parent model's arguments, not the person's words.
pub fn select(items: &[ChatItem], count: usize) -> Vec<String> {
    let mut turns: Vec<String> = items
        .iter()
        .rev()
        .filter_map(|item| match item {
            ChatItem::Message(message)
                if message.role == Role::User && !crate::delegation::local::is_task(message) =>
            {
                message.raw_text_content().filter(|text| !text.trim().is_empty())
            }
            _ => None,
        })
        .take(count)
        .collect();
    turns.reverse();
    turns
}

/// The data part carrying `turns`, tagged `livekit/kind: caller_turns`.
pub fn to_part(turns: &[String]) -> a2a::Part {
    let mut data = Map::new();
    data.insert(FIELD.into(), turns.iter().cloned().map(Value::String).collect());
    let mut part = a2a::Part::data(Value::Object(data));
    part.metadata = Some([(KIND_KEY.to_owned(), KIND.into())].into());
    part
}

/// The turns of a part's `data` and `metadata`, when it is a caller-turns part. A part that
/// claims the kind with a malformed payload reads as no turns.
pub fn from_data(data: &Value, metadata: Option<&Map<String, Value>>) -> Option<Vec<String>> {
    if metadata.and_then(|m| m.get(KIND_KEY)).and_then(Value::as_str) != Some(KIND) {
        return None;
    }
    data.get(FIELD)?.as_array()?.iter().map(|turn| turn.as_str().map(str::to_owned)).collect()
}

#[cfg(test)]
#[path = "caller_turns_tests.rs"]
mod tests;
