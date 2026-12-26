//! Delegation shares recent dialogue. The business message and response claim stay intact.
use crate::a2a::caller_history::{CallerHistory, MAX_CHARS, MAX_MESSAGES, is_frontend_request};
use lk_agents_abi::delegation::remote::{
    A2AJournalPayload, A2ARequest, InputRequest, RemoteAgentState,
};
use lk_agents_abi::session::{InputRequestRef, RemoteSendContext, snapshot::SessionSnapshot};
use lk_agents_abi::{ChatItem, ChatMessage, Role};
use std::collections::{BTreeMap, BTreeSet};

const INITIAL_TURNS: usize = 5;

fn input_request<'a>(
    remote: &'a RemoteAgentState,
    request: &InputRequestRef,
) -> Option<&'a InputRequest> {
    let (_, task, input) = request.remote()?;
    remote.tasks.get(&task.task_id)?.input_requests.get(input)
}

/// Use the immutable send that the peer acknowledged. A failed attempt cannot move the
/// boundary. A transcript revision keeps its message ID, so compare words and interruption.
fn delivered(remote: &RemoteAgentState, task: &str) -> BTreeMap<String, (String, bool)> {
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
                    && let Some(id) =
                        input_request(remote, reference).and_then(|i| i.human_response_id.as_ref())
                    && let Some(text) = send.message.text()
                {
                    versions.entry(id.clone()).or_insert_with(|| (text.into(), false));
                }
                if let Ok(Some(history)) = CallerHistory::from_message(&send.message) {
                    for line in history.to_chat_items().iter().filter_map(ChatItem::as_message) {
                        if matches!(line.role, Role::User | Role::Assistant)
                            && let Some(text) = line.raw_text_content()
                        {
                            let interrupted = line.role == Role::Assistant && line.interrupted;
                            versions.entry(line.id.clone()).or_insert((text, interrupted));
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
        ..Default::default()
    };
    let mut history = state.chat_history.as_slice();
    let mut presentation = None;
    // A delayed send cannot carry anything said after the reserved answer. The answer
    // itself is already the message's primary text.
    if let Some(answer) = answer {
        let Some(input) = remote.and_then(|r| input_request(r, answer)) else { return result };
        let Some(id) = input.human_response_id.as_deref() else { return result };
        let Some(index) = history.iter().position(|m| m.id == id) else { return result };
        result.caller_response =
            history[index].role == Role::User && !is_frontend_request(&history[index]);
        history = &history[..index];
        presentation = input.presented_message_id.as_deref();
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
    let start = history.iter().position(|m| previous.contains_key(&m.id));
    result.transcript = match start {
        Some(start) => follow_up(&history[start..], &previous, &elsewhere),
        None => recent(history.iter().rev(), &elsewhere),
    };
    if let Some(id) = presentation
        && !elsewhere.contains(id)
        && !result.transcript.iter().any(|line| line.id() == id)
        && let Some(index) = history.iter().position(|m| m.id == id && m.role == Role::Assistant)
    {
        include_presentation(&mut result, history, index, start.is_some());
    }
    result
}

/// Keep the exact words the caller answered even when older dialogue fills the send.
/// Make room at the low-priority end, without advancing the task past deferred lines.
fn include_presentation(
    result: &mut RemoteSendContext,
    history: &[ChatMessage],
    index: usize,
    oldest_first: bool,
) {
    let question = &history[index];
    let Some(text) = question.raw_text_content().filter(|s| !s.trim().is_empty()) else { return };
    let len = text.chars().count();
    if len > MAX_CHARS {
        return;
    }
    let lines = &mut result.transcript;
    let chars = |line: &ChatItem| {
        line.as_message().and_then(ChatMessage::raw_text_content).map_or(0, |s| s.chars().count())
    };
    let mut total = len + lines.iter().map(chars).sum::<usize>();
    while lines.len() >= MAX_MESSAGES || total > MAX_CHARS {
        let drop = if oldest_first { lines.len() - 1 } else { 0 };
        total -= chars(&lines.remove(drop));
    }
    let at = lines.partition_point(|line| history[..index].iter().any(|m| m.id == line.id()));
    lines.insert(at, ChatItem::Message(question.clone()));
    result.answer_context_id = Some(question.id.clone());
}

/// Deliver unsent lines oldest first. Only lines in an acknowledged payload
/// leave the backlog, so a full window or a failed send cannot skip a detail.
fn follow_up(
    history: &[ChatMessage],
    previous: &BTreeMap<String, (String, bool)>,
    elsewhere: &BTreeSet<&str>,
) -> Vec<ChatItem> {
    let mut result = Vec::new();
    let mut remaining = MAX_CHARS;
    for message in history {
        if !matches!(message.role, Role::User | Role::Assistant)
            || elsewhere.contains(message.id.as_str())
            || is_frontend_request(message)
        {
            continue;
        }
        let Some(text) = message.raw_text_content() else { continue };
        let interrupted = message.role == Role::Assistant && message.interrupted;
        if text.trim().is_empty()
            || previous.get(&message.id).is_some_and(|(words, was_interrupted)| {
                words == &text && *was_interrupted == interrupted
            })
        {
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
        if is_frontend_request(message) {
            // An upstream request separates speech fragments without using a caller turn.
            in_speech = false;
            continue;
        }
        if !matches!(message.role, Role::User | Role::Assistant) {
            continue;
        }
        let Some(text) = message.raw_text_content().filter(|s| !s.trim().is_empty()) else {
            continue;
        };
        let len = text.chars().count();
        if message.role == Role::Assistant && len > MAX_CHARS {
            // The reply separates speech turns even though it can never fit.
            in_speech = false;
            continue;
        }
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
            let Some(left) = chars.checked_sub(len) else { break };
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
        let previous = BTreeMap::from([
            ("city".into(), ("New".into(), false)),
            ("answer".into(), ("Yes".into(), false)),
        ]);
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
        previous.insert("first".into(), (full, false));
        assert_eq!(
            follow_up(&lines, &previous, &BTreeSet::new()),
            [ChatItem::Message(lines[2].clone())]
        );
    }

    #[test]
    fn a_question_can_displace_multiple_lines_but_cannot_be_truncated() {
        let line = |id: &str, text: &str| {
            ChatMessage::text(id, Role::Assistant, text, std::time::UNIX_EPOCH)
        };
        let history = [
            line("first", "a"),
            line("second", "b"),
            line("third", "c"),
            line("question", &"é".repeat(MAX_CHARS - 1)),
            line("oversized", &"é".repeat(MAX_CHARS + 1)),
        ];
        let mut context = RemoteSendContext {
            transcript: history[..3].iter().cloned().map(ChatItem::Message).collect(),
            ..Default::default()
        };
        include_presentation(&mut context, &history, 4, true);
        assert_eq!(context.transcript.len(), 3);
        assert_eq!(context.answer_context_id, None);
        include_presentation(&mut context, &history, 3, true);
        assert_eq!(
            context.transcript.iter().map(ChatItem::id).collect::<Vec<_>>(),
            ["first", "question"]
        );
        assert_eq!(context.answer_context_id.as_deref(), Some("question"));
    }

    #[test]
    fn oversized_frontend_replies_separate_speech_without_taking_a_slot() {
        let mut history = Vec::new();
        for id in 0..=INITIAL_TURNS {
            let mut speech =
                ChatMessage::text(id.to_string(), Role::User, "speech", std::time::UNIX_EPOCH);
            speech.transcript_confidence = Some(0.8);
            history.push(ChatItem::Message(speech));
            history.push(ChatItem::Message(ChatMessage::text(
                format!("reply-{id}"),
                Role::Assistant,
                "é".repeat(MAX_CHARS + 1),
                std::time::UNIX_EPOCH,
            )));
        }
        let speech: Vec<_> = history.iter().step_by(2).cloned().collect();
        assert_eq!(initial(&history), speech[1..]);
        history.pop();
        for i in INITIAL_TURNS..MAX_MESSAGES {
            let mut fragment =
                ChatMessage::text(format!("more-{i}"), Role::User, "more", std::time::UNIX_EPOCH);
            fragment.transcript_confidence = Some(0.8);
            history.push(ChatItem::Message(fragment));
        }
        let selected = initial(&history);
        assert_eq!(selected.len(), MAX_MESSAGES);
        assert_eq!(selected[0].id(), "1");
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
        let n = MAX_MESSAGES + 2;
        let mut lines: Vec<_> = (0..n).map(|i| line(i, "a")).collect();
        assert_eq!(initial(&lines), lines[n - INITIAL_TURNS..]);
        for item in &mut lines {
            item.as_message_mut().unwrap().transcript_confidence = Some(0.9);
        }
        assert_eq!(initial(&lines), lines[2..]);
        lines.extend((n..n + INITIAL_TURNS).map(|i| line(i, "typed")));
        assert_eq!(initial(&lines), lines[n..]);
        lines.truncate(n);
        lines.push(line(n, &"é".repeat(MAX_CHARS)));
        assert_eq!(initial(&lines), lines[n..]);
        lines.push(line(n + 1, &"a".repeat(MAX_CHARS + 1)));
        assert!(initial(&lines).is_empty());
    }
}
