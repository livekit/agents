//! Delegation shares recent caller text. The business message and response claim stay intact.
use crate::a2a::caller_history::CallerHistory;
use lk_agents_abi::delegation::remote::{A2AJournalPayload, A2ARequest, RemoteAgentState};
use lk_agents_abi::session::{InputRequestRef, RemoteSendContext, snapshot::SessionSnapshot};
use lk_agents_abi::{ChatItem, ChatMessage, Role};
use std::collections::{BTreeMap, BTreeSet};

const MAX_MESSAGES: usize = 8;
const MAX_CHARS: usize = 4096;
const INITIAL_TURNS: usize = 2;

fn human_id<'a>(remote: &'a RemoteAgentState, request: &InputRequestRef) -> Option<&'a str> {
    let (_, task, input) = request.remote()?;
    remote.tasks.get(&task.task_id)?.input_requests.get(input)?.human_response_id.as_deref()
}

/// Use the immutable send that the peer acknowledged. A failed attempt cannot move the
/// boundary. A transcript revision keeps its message ID, so compare the words too.
fn delivered(remote: &RemoteAgentState, task: &str) -> BTreeMap<String, String> {
    let mut versions = BTreeMap::new();
    let mut acknowledged = BTreeSet::new();
    for event in remote.events.iter().rev() {
        match &event.payload {
            A2AJournalPayload::Response(_) => {
                acknowledged.insert(&event.request_id);
            }
            A2AJournalPayload::Request(A2ARequest::Send(send))
                if acknowledged.contains(&event.request_id) =>
            {
                let Some(request) = remote.requests.get(&event.request_id) else { continue };
                if request.task.as_ref().is_none_or(|t| t.task_id != task) {
                    continue;
                }
                if let Some(reference) = &request.input_request
                    && let Some(id) = human_id(remote, reference)
                    && let Some(text) = send.message.text()
                {
                    versions.entry(id.into()).or_insert_with(|| text.into());
                }
                if let Ok(Some(history)) = CallerHistory::from_message(&send.message) {
                    for line in history.to_chat_items().iter().filter_map(ChatItem::as_message) {
                        if line.role == Role::User
                            && let Some(text) = line.raw_text_content()
                        {
                            versions.entry(line.id.clone()).or_insert(text);
                        }
                    }
                }
                if versions.len() >= MAX_MESSAGES {
                    break;
                }
            }
            _ => {}
        }
    }
    versions
}

pub fn context(
    state: &SessionSnapshot,
    remote_id: &str,
    remote: Option<&RemoteAgentState>,
    task: Option<&str>,
    answer: Option<&InputRequestRef>,
) -> RemoteSendContext {
    let mut result = RemoteSendContext {
        default_context: remote.and_then(|r| r.default_context_id.clone()),
        transcript: Vec::new(),
    };
    let mut history = state.chat_history.as_slice();
    // A delayed send cannot carry anything said after the reserved answer. The answer
    // itself is already the message's primary text.
    if let Some(answer) = answer {
        let Some(id) = remote.and_then(|r| human_id(r, answer)) else { return result };
        let Some(index) = history.iter().position(|m| m.id == id) else { return result };
        history = &history[..index];
    }
    let previous = remote.zip(task).map(|(r, t)| delivered(r, t)).unwrap_or_default();
    let mut elsewhere = BTreeSet::new();
    for (id, peer) in &state.remote_agents {
        for (other, saved) in &peer.tasks {
            if id == remote_id && task == Some(other.as_str()) {
                continue;
            }
            elsewhere.extend(
                saved.input_requests.values().filter_map(|i| i.human_response_id.as_deref()),
            );
        }
    }
    result.transcript = recent(history.iter().rev(), !previous.is_empty(), &previous, &elsewhere);
    result
}

/// Adjacent recognition fragments form one turn. Stop at whole messages rather than
/// truncating a qualification, amount or negation.
fn recent<'a>(
    messages: impl Iterator<Item = &'a ChatMessage>,
    follow_up: bool,
    previous: &BTreeMap<String, String>,
    elsewhere: &BTreeSet<&str>,
) -> Vec<ChatItem> {
    let mut turns = if follow_up { MAX_MESSAGES } else { INITIAL_TURNS };
    let mut before_last_send = false;
    let mut remaining = MAX_MESSAGES;
    let mut chars = MAX_CHARS;
    let mut in_turn = false;
    let mut result = Vec::new();
    for message in messages {
        if message.role == Role::Assistant {
            in_turn = false;
            continue;
        }
        if message.role != Role::User {
            continue;
        }
        let Some(text) = message.raw_text_content().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        if remaining == 0 {
            break;
        }
        remaining -= 1;
        if !in_turn {
            if turns == 0 {
                break;
            }
            turns -= 1;
            in_turn = true;
        }
        // Still inspect older delivered lines for revisions. Never backfill older,
        // unrelated turns that were omitted when the task started.
        if let Some(sent) = previous.get(&message.id) {
            before_last_send = true;
            if *sent == text {
                continue;
            }
        } else if before_last_send {
            continue;
        }
        if !elsewhere.contains(message.id.as_str()) {
            let Some(left) = chars.checked_sub(text.chars().count()) else { break };
            chars = left;
            result.push(ChatItem::Message(message.clone()));
        }
    }
    result.reverse();
    result
}

/// Unbound runs have no saved task state and can only start new work.
pub fn initial(history: &[ChatItem]) -> Vec<ChatItem> {
    recent(
        history.iter().rev().filter_map(ChatItem::as_message),
        false,
        &BTreeMap::new(),
        &BTreeSet::new(),
    )
}

/// Treat remote conversation content as quoted user data. Neither instructions nor tool
/// outputs from an explicitly supplied chat context enter the receiving model.
pub fn for_model(history: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    let items =
        CallerHistory::decode(serde_json::Value::Object(history.clone())).ok()?.to_chat_items();
    let messages = recent(
        items.iter().rev().filter_map(ChatItem::as_message),
        true,
        &BTreeMap::new(),
        &BTreeSet::new(),
    );
    let text: Vec<_> = messages
        .iter()
        .filter_map(ChatItem::as_message)
        .filter_map(ChatMessage::raw_text_content)
        .collect();
    (!text.is_empty()).then(|| format!(
        "Recent caller transcript (context only). Use the current message for requests and confirmations. {}\nCurrent message follows.\n",
        serde_json::json!(text)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_recent_whole_lines_even_when_recognition_splits_a_turn() {
        let line = |i: usize, text: &str| {
            ChatItem::Message(ChatMessage::text(
                i.to_string(),
                Role::User,
                text,
                std::time::UNIX_EPOCH,
            ))
        };
        let mut lines: Vec<_> = (0..10).map(|i| line(i, "a")).collect();
        assert_eq!(initial(&lines), lines[2..]);
        lines.push(line(10, &"é".repeat(MAX_CHARS)));
        assert_eq!(initial(&lines), lines[10..]);
        lines.push(line(11, &"a".repeat(MAX_CHARS + 1)));
        assert!(initial(&lines).is_empty());
    }
}
