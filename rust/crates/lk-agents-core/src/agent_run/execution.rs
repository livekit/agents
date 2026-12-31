use lk_agents_abi::llm::chat_context::Extra;
use lk_agents_abi::session::InputRequestRef;
use lk_agents_abi::{ChatItem, ChatMessage, Role};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

// Conversational identity travels with saved history, independently of invocation ids.

pub(crate) const EXECUTION_KEY: &str = "lk.execution";
/// On the message that presented remote questions, or the latest reply when none did: every
/// execution each one was asked on.
pub(crate) const ASKED_BY_KEY: &str = "lk.asked_by";

#[derive(Serialize, Deserialize)]
struct Execution {
    id: String,
    pending: bool,
    /// The remote question a saved call asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    question: Option<InputRequestRef>,
}

#[derive(Serialize, Deserialize)]
struct AskedBy {
    question: InputRequestRef,
    executions: BTreeSet<String>,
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

/// Records the execution a saved item belongs to, and the remote question a call asked.
pub fn record(extra: &mut Extra, id: &str, question: Option<&InputRequestRef>) {
    let state = Execution { id: id.to_owned(), pending: false, question: question.cloned() };
    extra.insert(
        EXECUTION_KEY.into(),
        serde_json::to_value(state).expect("execution identity contains only plain data"),
    );
}

fn presented(extra: &Extra) -> Vec<AskedBy> {
    let saved = extra.get(ASKED_BY_KEY).cloned();
    saved.and_then(|saved| serde_json::from_value(saved).ok()).unwrap_or_default()
}

/// The executions a message keeps for a remote question.
pub fn kept(extra: &Extra, question: &InputRequestRef) -> BTreeSet<String> {
    let mut saved = presented(extra).into_iter();
    saved
        .find(|asked| asked.question == *question)
        .map(|asked| asked.executions)
        .unwrap_or_default()
}

/// Keeps every execution of a remote question on a message.
pub fn keep(extra: &mut Extra, question: InputRequestRef, executions: BTreeSet<String>) {
    let mut saved = presented(extra);
    saved.retain(|asked| asked.question != question);
    saved.push(AskedBy { question, executions });
    extra.insert(
        ASKED_BY_KEY.into(),
        serde_json::to_value(saved).expect("execution identity contains only plain data"),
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
