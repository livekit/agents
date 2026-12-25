//! What the frontend model, and a remote agent that takes a changed request, read about remote
//! work. The peer's raw A2A task ID is named wherever the model may target that task (continue,
//! correct, cancel); it is never meant to be spoken.

use lk_agents_abi::a2a_protocol::{Message, PartContent, Role};
use serde_json::Value;

/// The longest original request quoted beside a task ID.
const REQUEST_CHARS: usize = 120;

/// The longest earlier request quoted to the remote agent that takes its replacement.
const REPLACED_CHARS: usize = 1000;

/// Said with every presentation that carries task IDs.
pub const IDS_ARE_NOT_SPOKEN: &str =
    "Task IDs are only for your tool calls: never say them to the person. ";

/// The fact that releases a call delegated to a local agent: it has no remote task to target.
pub const LOCAL_RUNNING: &str =
    "The request is running. Its progress, questions and result arrive separately.";

/// A one-line description of the work: its request text, else its business arguments.
pub fn request_summary(arguments: &Value) -> String {
    let text = match arguments.get("request") {
        Some(Value::String(request)) => request.clone(),
        _ => {
            let mut arguments = arguments.clone();
            if let Some(object) = arguments.as_object_mut() {
                object.remove("task_id");
            }
            arguments.to_string()
        }
    };
    summary(&text)
}

/// `text` on one line, short enough to stand beside a task ID.
fn summary(text: &str) -> String {
    cut(&text.split_whitespace().collect::<Vec<_>>().join(" "), REQUEST_CHARS)
}

fn cut(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_owned(),
    }
}

/// Everything the caller told a task, in order: its request and the answers after it, without
/// the caller's conversation.
pub(super) fn caller_messages(messages: &[Message]) -> String {
    (messages.iter())
        .filter(|message| message.role == Role::User)
        .flat_map(|message| &message.parts)
        .filter(|part| !crate::a2a::is_chat_ctx_part(part))
        .filter_map(|part| match &part.content {
            PartContent::Text(text) => Some(text.clone()),
            PartContent::Data(data) => Some(data.to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Sent with a request that changes the one of a task no longer running, whose messages these are.
pub fn changes(messages: &[Message]) -> String {
    format!(
        "This changes an earlier request to you, which no longer runs: \"{}\". Treat both as one \
         request; where they differ, the newer words win.",
        cut(&caller_messages(messages), REPLACED_CHARS)
    )
}

/// The output of a call that a running task already covers.
pub fn covered(messages: &[Message]) -> String {
    format!(
        "Nothing was sent: a running task already covers this request (\"{}\"). Its result \
         arrives through its original call. If the person asked for something different, call \
         again and say what is different.",
        summary(&caller_messages(messages))
    )
}

/// The error of a change whose running task is not confirmed stopped.
pub const NOT_REPLACED: &str = "It is not confirmed that the running task stopped, so this \
     change was not sent. Tell the person; call again with their whole request only if they ask.";

/// The error of a request that failed after its earlier task was cancelled for it.
pub const UNCONFIRMED_AFTER_CANCEL: &str = "The earlier task was cancelled, and it is not \
     confirmed that this request reached the remote agent. Tell the person; call again with \
     their whole request only if they ask.";

/// The fact that releases a call's step while the remote works. `task_id` is `None` until the
/// peer assigns one the work can be targeted by; `replaced` is the task cancelled for it.
pub fn running(task_id: Option<&str>, request: &str, replaced: Option<&str>) -> String {
    let mut fact = match task_id.filter(|id| !id.is_empty()) {
        Some(id) => format!(
            "Remote task {id} is running ({request:?}). Its progress, questions and result \
             arrive separately. To continue, correct or cancel this work, pass task_id \
             {id:?}; never say the ID to the person."
        ),
        None => format!(
            "The remote request ({request:?}) was sent, but the remote agent has not given it a \
             task ID yet, so it cannot be continued or cancelled by ID. Its progress, questions \
             and result arrive separately."
        ),
    };
    if let Some(old) = replaced {
        fact.push_str(&format!(
            " It replaces remote task {old}, which was cancelled; say nothing of that task."
        ));
    }
    fact
}

/// Appended to a remote question's recorded output: the task that asked it.
pub fn asked_by(task_id: &str) -> String {
    format!(
        "\nAsked by remote task {task_id}: to answer, correct or cancel it, pass task_id \
         {task_id:?}; never say the ID to the person."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_running_fact_names_the_raw_task_id_and_its_request() {
        let fact = running(Some("AT_export-7"), "Export the March invoices", None);
        assert!(fact.contains("Remote task AT_export-7 is running"), "{fact}");
        assert!(fact.contains("\"Export the March invoices\""), "{fact}");
        assert!(fact.contains("task_id \"AT_export-7\""), "{fact}");
        assert!(fact.contains("never say the ID"), "{fact}");
    }

    #[test]
    fn before_the_peer_assigns_an_id_the_fact_says_so() {
        for missing in [None, Some("")] {
            let fact = running(missing, "Export", None);
            assert!(fact.contains("has not given it a task ID yet"), "{fact}");
            assert!(!fact.contains("task_id"), "{fact}");
        }
    }

    #[test]
    fn the_request_summary_is_one_bounded_line_without_routing() {
        assert_eq!(request_summary(&json!({"request": "Book\n a  flight"})), "Book a flight");
        assert_eq!(
            request_summary(&json!({"payer": "acme", "task_id": "t"})),
            r#"{"payer":"acme"}"#
        );
        let long = request_summary(&json!({"request": "é".repeat(300)}));
        assert_eq!(long.chars().count(), REQUEST_CHARS + 3);
    }
}
