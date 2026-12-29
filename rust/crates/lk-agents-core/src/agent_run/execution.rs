use lk_agents_abi::llm::chat_context::Extra;
use lk_agents_abi::session::InputRequestRef;
use lk_agents_abi::{ChatItem, ChatMessage, Role};
use serde::{Deserialize, Serialize};

// Conversational identity travels with saved history, independently of invocation ids.

pub(crate) const EXECUTION_KEY: &str = "lk.execution";

#[derive(Serialize, Deserialize)]
struct Execution {
    id: String,
    pending: bool,
    /// The remote question a saved call asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    question: Option<InputRequestRef>,
}

fn stored(extra: &Extra) -> Option<Execution> {
    serde_json::from_value(extra.get(EXECUTION_KEY)?.clone()).ok()
}

/// The execution recorded on a saved item.
pub fn recorded(extra: &Extra) -> Option<String> {
    stored(extra).map(|state| state.id)
}

/// The execution on which a saved call asked a remote question.
pub fn asked(extra: &Extra, question: &InputRequestRef) -> Option<String> {
    stored(extra).filter(|state| state.question.as_ref() == Some(question)).map(|state| state.id)
}

/// The remote question that a saved call asked, with its execution.
pub fn question(extra: &Extra) -> Option<(InputRequestRef, String)> {
    let state = stored(extra)?;
    Some((state.question?, state.id))
}

/// Records the execution a saved item belongs to, and the remote question a call asked.
pub fn record(extra: &mut Extra, id: &str, question: Option<&InputRequestRef>) {
    let state = Execution { id: id.to_owned(), pending: false, question: question.cloned() };
    extra.insert(
        EXECUTION_KEY.into(),
        serde_json::to_value(state).expect("execution identity contains only plain data"),
    );
}

/// The pending conversational identity recorded by the latest user turn.
pub fn pending(history: &[ChatItem]) -> Option<String> {
    pending_turn(history).map(|(_, id)| id)
}

/// The latest user turn's position and identity, when its execution is waiting on the person.
pub fn pending_turn(history: &[ChatItem]) -> Option<(usize, String)> {
    let (at, message) = history.iter().enumerate().rev().find_map(|(at, item)| match item {
        ChatItem::Message(message) if message.role == Role::User => Some((at, message)),
        _ => None,
    })?;
    stored(&message.extra).filter(|state| state.pending).map(|state| (at, state.id))
}

/// The execution of the nearest user message at or before `item_id`: a guess, since a turn can
/// run without a message of its own.
pub fn recorded_by(history: &[ChatItem], item_id: &str) -> Option<String> {
    let at = history.iter().position(|item| item.id() == item_id)?;
    history[..=at].iter().rev().find_map(|item| recorded(&item.as_message()?.extra))
}

/// The transport owns A2A identity. A direct human reply continues the last pending execution;
/// a completed conversation or an unrelated history starts at the supplied invocation id.
pub fn bind(
    message: &mut ChatMessage,
    history: &[ChatItem],
    transport_id: Option<&str>,
    invocation_id: &str,
) -> String {
    let execution = transport_id
        .map(str::to_owned)
        .or_else(|| recorded(&message.extra))
        .or_else(|| pending(history))
        .unwrap_or_else(|| invocation_id.to_owned());
    record(&mut message.extra, &execution, None);
    execution
}

pub(super) fn settle(message: &mut ChatMessage, pending: bool) {
    if let Some(mut state) = stored(&message.extra) {
        state.pending = pending;
        message.extra.insert(
            EXECUTION_KEY.into(),
            serde_json::to_value(state).expect("execution identity contains only plain data"),
        );
    }
}
