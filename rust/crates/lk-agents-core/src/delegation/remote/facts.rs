//! What the frontend model reads about remote work. The peer's raw A2A task ID is named wherever
//! the model may target that task (continue, correct, cancel); it is never meant to be spoken.

use serde_json::Value;

/// The longest original request quoted beside a task ID.
const REQUEST_CHARS: usize = 120;

/// Said with every presentation that carries task IDs.
pub const IDS_ARE_NOT_SPOKEN: &str =
    "Task IDs are only for your tool calls: never say them to the person. ";

/// The fact that releases a call delegated to a local agent: it has no remote task to target.
pub const LOCAL_RUNNING: &str =
    "The request is running. Its progress, questions and result arrive separately.";

/// The fact that answers a repeated request: the earlier call carries its work.
pub const ALREADY_TRACKED: &str = "This request is already tracked by the existing remote task; \
     progress, questions and result arrive through its original call.";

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
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(REQUEST_CHARS) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line,
    }
}

/// The fact that releases a call's step while the remote works. `task_id` is `None` while the
/// peer has not assigned one: the work cannot be targeted until it does.
pub fn running(task_id: Option<&str>, request: &str) -> String {
    match task_id.filter(|id| !id.is_empty()) {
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
    }
}

/// What the model reads when a follow-up names a task that has ended, refused here or by the peer.
pub const ENDED: &str = "Nothing reached that task: it has ended. Call this tool again with the \
     same request and no task_id.";

/// What the model reads when the peer refused a follow-up because its task is running.
pub const RUNNING_NOT_TAKEN: &str = "Nothing reached the task and the change was not made: the \
     task is running, and the remote agent takes one message at a time. Send the change again \
     when the task asks a question or ends. Whatever the task produces still arrives through its \
     original call.";

/// What the model reads when the remote task refused a follow-up before taking it, for the
/// peer's `reason`: a reason it does not recognise is quoted.
pub fn not_taken(reason: &str) -> String {
    use crate::a2a::Refusal;
    match Refusal::of_reason(reason) {
        Some(Refusal::Running) => RUNNING_NOT_TAKEN.into(),
        Some(Refusal::Ended) => ENDED.into(),
        _ => format!(
            "The remote task did not take this message ({reason}); nothing reached it. Whatever \
             the task produces still arrives through its original call."
        ),
    }
}

/// Appended to a remote question's recorded output: the task that asked it.
pub fn asked_by(task_id: &str) -> String {
    format!(
        "\nAsked by remote task {task_id}: to answer, correct or cancel it, pass task_id \
         {task_id:?}; never say the ID to the person."
    )
}

/// What the model reads when the person answers a question whose task has ended: the
/// recognition note, or with `refused` the refusal of a call that forwards that answer.
pub fn withdrawn_answer(
    question: &str,
    state: &lk_agents_abi::a2a_protocol::TaskState,
    refused: bool,
) -> String {
    use lk_agents_abi::a2a_protocol::TaskState;
    let end = match state {
        TaskState::Canceled => "was canceled",
        TaskState::Failed => "failed",
        TaskState::Rejected => "was rejected",
        _ => "already finished",
    };
    let withdrawn =
        format!("a question that no longer applies (\"{question}\"): its request {end}");
    if refused {
        format!(
            "This call forwards the answer to {withdrawn}, so the answer was not sent. Explain \
             this to the person; start new work for it only if they ask."
        )
    } else {
        format!(
            "This human message answers {withdrawn}, so the answer cannot be applied. Explain \
             this to the person; do not forward the answer, and start new work for it only if \
             they ask."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_running_fact_names_the_raw_task_id_and_its_request() {
        let fact = running(Some("AT_export-7"), "Export the March invoices");
        assert!(fact.contains("Remote task AT_export-7 is running"), "{fact}");
        assert!(fact.contains("\"Export the March invoices\""), "{fact}");
        assert!(fact.contains("task_id \"AT_export-7\""), "{fact}");
        assert!(fact.contains("never say the ID"), "{fact}");
    }

    #[test]
    fn before_the_peer_assigns_an_id_the_fact_says_so() {
        for missing in [None, Some("")] {
            let fact = running(missing, "Export");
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

    #[test]
    fn a_withdrawn_answer_quotes_the_question_as_written_and_says_who_carried_it() {
        let canceled = lk_agents_abi::a2a_protocol::TaskState::Canceled;
        let note = withdrawn_answer("Which \"day\"?", &canceled, false);
        assert!(note.starts_with("This human message answers a question that no longer applies"));
        assert!(note.contains(r#""Which "day"?""#), "{note}");
        let refusal = withdrawn_answer("Which day?", &canceled, true);
        assert!(refusal.starts_with("This call forwards"), "{refusal}");
        assert!(refusal.contains("was canceled"), "{refusal}");
    }

    #[test]
    fn a_running_refusal_says_the_change_was_not_made_and_when_to_send_it() {
        assert_eq!(
            not_taken(crate::a2a::Refusal::Running.reason()),
            "Nothing reached the task and the change was not made: the task is running, and the \
             remote agent takes one message at a time. Send the change again when the task asks \
             a question or ends. Whatever the task produces still arrives through its original \
             call."
        );
    }

    #[test]
    fn an_ended_refusal_says_to_call_again_without_task_id() {
        assert_eq!(
            not_taken(crate::a2a::Refusal::Ended.reason()),
            "Nothing reached that task: it has ended. Call this tool again with the same request \
             and no task_id."
        );
    }

    #[test]
    fn an_unrecognised_refusal_quotes_the_peers_reason() {
        assert_eq!(
            not_taken("busy"),
            "The remote task did not take this message (busy); nothing reached it. Whatever the \
             task produces still arrives through its original call."
        );
    }
}
