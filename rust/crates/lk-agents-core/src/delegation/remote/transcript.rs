//! Delegation shares recent dialogue. The business message and response claim stay intact.
use crate::a2a::caller_history::{CallerHistory, MAX_CHARS, MAX_MESSAGES};
use lk_agents_abi::delegation::remote::{A2AJournalPayload, A2ARequest, RemoteAgentState};
use lk_agents_abi::session::{InputRequestRef, RemoteSendContext, snapshot::SessionSnapshot};
use lk_agents_abi::{ChatItem, ChatMessage, Role};
use std::collections::{BTreeMap, BTreeSet};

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
                        if matches!(line.role, Role::User | Role::Assistant)
                            && let Some(text) = line.raw_text_content()
                        {
                            versions.entry(line.id.clone()).or_insert(text);
                        }
                    }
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
            for input in saved.input_requests.values() {
                elsewhere.extend(input.human_response_id.as_deref());
                elsewhere.extend(input.presented_message_id.as_deref());
            }
        }
    }
    // A single frontend reply can present questions for more than one task.
    if let Some(saved) = remote.zip(task).and_then(|(r, t)| r.tasks.get(t)) {
        for input in saved.input_requests.values() {
            if let Some(id) = &input.presented_message_id {
                elsewhere.remove(id.as_str());
            }
        }
    }
    // The first shared line bounds the task's history. A later acknowledgement
    // (including an exact answer) can leave earlier lines unsent.
    result.transcript = match history.iter().position(|m| previous.contains_key(&m.id)) {
        Some(start) => follow_up(&history[start..], &previous, &elsewhere),
        None => recent(history.iter().rev(), &elsewhere),
    };
    result
}

/// Deliver unsent lines oldest first. Only lines in an acknowledged payload
/// leave the backlog, so a full window or a failed send cannot skip a detail.
fn follow_up(
    history: &[ChatMessage],
    previous: &BTreeMap<String, String>,
    elsewhere: &BTreeSet<&str>,
) -> Vec<ChatItem> {
    let mut result = Vec::new();
    let mut remaining = MAX_CHARS;
    for message in history {
        if !matches!(message.role, Role::User | Role::Assistant)
            || elsewhere.contains(message.id.as_str())
        {
            continue;
        }
        let Some(text) = message.raw_text_content() else { continue };
        if text.trim().is_empty() || previous.get(&message.id) == Some(&text) {
            continue;
        }
        let len = text.chars().count();
        if len > MAX_CHARS {
            // A single oversized line can never fit. Do not block the rest of the task.
            continue;
        }
        let Some(left) = remaining.checked_sub(len) else { break };
        remaining = left;
        result.push(ChatItem::Message(message.clone()));
        if result.len() == MAX_MESSAGES {
            break;
        }
    }
    result
}

/// Adjacent recognition fragments form one turn. Stop at whole messages rather than
/// truncating a qualification, amount or negation.
fn recent<'a>(
    messages: impl Iterator<Item = &'a ChatMessage>,
    elsewhere: &BTreeSet<&str>,
) -> Vec<ChatItem> {
    let mut turns = INITIAL_TURNS;
    let mut remaining = MAX_MESSAGES;
    let mut chars = MAX_CHARS;
    let mut in_speech = false;
    let mut result = Vec::new();
    for message in messages {
        if !matches!(message.role, Role::User | Role::Assistant) {
            continue;
        }
        let Some(text) = message.raw_text_content().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        if remaining == 0 {
            break;
        }
        remaining -= 1;
        // Only adjacent recognition fragments can extend the oldest caller turn.
        let speech = message.role == Role::User
            && (message.transcript_confidence.is_some()
                || message.metrics.started_speaking_at.is_some());
        if !speech || !in_speech {
            if turns == 0 {
                break;
            }
            if message.role == Role::User {
                turns -= 1;
            }
        }
        in_speech = speech;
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
    recent(history.iter().rev().filter_map(ChatItem::as_message), &BTreeSet::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_acknowledged_answer_does_not_skip_earlier_text_or_a_correction() {
        let line =
            |id: &str, text: &str| ChatMessage::text(id, Role::User, text, std::time::UNIX_EPOCH);
        let lines = [
            line("city", "New York"),
            line("other", "Private answer"),
            line("dates", "May 20"),
            line("answer", "Yes"),
        ];
        let previous =
            BTreeMap::from([("city".into(), "New".into()), ("answer".into(), "Yes".into())]);
        assert_eq!(
            follow_up(&lines, &previous, &BTreeSet::from(["other"])),
            [ChatItem::Message(lines[0].clone()), ChatItem::Message(lines[2].clone())]
        );
    }

    #[test]
    fn a_full_window_defers_the_next_line_but_an_oversized_line_cannot_block_it() {
        let line =
            |id: &str, text: &str| ChatMessage::text(id, Role::User, text, std::time::UNIX_EPOCH);
        let full = "é".repeat(MAX_CHARS);
        let lines = [
            line("first", &full),
            line("too-big", &"x".repeat(MAX_CHARS + 1)),
            line("next", "Next"),
        ];
        let mut previous = BTreeMap::new();
        assert_eq!(
            follow_up(&lines, &previous, &BTreeSet::new()),
            [ChatItem::Message(lines[0].clone())]
        );
        previous.insert("first".into(), full);
        assert_eq!(
            follow_up(&lines, &previous, &BTreeSet::new()),
            [ChatItem::Message(lines[2].clone())]
        );
    }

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
        assert_eq!(initial(&lines), lines[8..]);
        for item in &mut lines {
            item.as_message_mut().unwrap().transcript_confidence = Some(0.9);
        }
        assert_eq!(initial(&lines), lines[2..]);
        lines.push(line(10, "typed"));
        lines.push(line(11, "also typed"));
        assert_eq!(initial(&lines), lines[10..]);
        lines.truncate(10);
        lines.push(line(10, &"é".repeat(MAX_CHARS)));
        assert_eq!(initial(&lines), lines[10..]);
        lines.push(line(11, &"a".repeat(MAX_CHARS + 1)));
        assert!(initial(&lines).is_empty());
    }
}
