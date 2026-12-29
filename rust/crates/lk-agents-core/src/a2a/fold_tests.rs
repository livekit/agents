use a2a::{
    Artifact, Part, StreamResponse, Task, TaskArtifactUpdateEvent, TaskState, TaskStatus,
    TaskStatusUpdateEvent,
};
use lk_agents_abi::a2a_protocol as a2a;

use super::fold;

fn status(state: TaskState) -> TaskStatus {
    TaskStatus { state, message: None, timestamp: None }
}

fn text(text: &str) -> Part {
    serde_json::from_value(serde_json::json!({"text": text})).unwrap()
}

fn artifact(id: &str, text_: &str) -> Artifact {
    Artifact {
        artifact_id: id.into(),
        name: None,
        description: None,
        parts: vec![text(text_)],
        metadata: None,
        extensions: None,
    }
}

fn update(id: &str, text_: &str, append: bool) -> StreamResponse {
    StreamResponse::ArtifactUpdate(TaskArtifactUpdateEvent {
        task_id: "AST_1".into(),
        context_id: "AT_1".into(),
        artifact: artifact(id, text_),
        append: Some(append),
        last_chunk: None,
        metadata: None,
    })
}

fn submitted() -> StreamResponse {
    StreamResponse::Task(Task {
        id: "AST_1".into(),
        context_id: "AT_1".into(),
        status: status(TaskState::Submitted),
        artifacts: None,
        history: None,
        metadata: None,
    })
}

fn texts(task: &Task, id: &str) -> Vec<String> {
    let artifact = task.artifacts.as_ref().unwrap().iter().find(|a| a.artifact_id == id).unwrap();
    artifact
        .parts
        .iter()
        .map(|part| serde_json::to_value(part).unwrap()["text"].as_str().unwrap().to_owned())
        .collect()
}

/// A task's stream folds into the task as it stands: its latest status, and its artifacts with
/// their chunks appended in order, a replaced one replaced.
#[test]
fn a_stream_folds_into_the_task_as_it_stands() {
    let mut task = None;
    fold(&mut task, submitted());
    fold(
        &mut task,
        StreamResponse::StatusUpdate(TaskStatusUpdateEvent {
            task_id: "AST_1".into(),
            context_id: "AT_1".into(),
            status: status(TaskState::Working),
            metadata: None,
        }),
    );
    fold(&mut task, update("answer", "Hel", false));
    fold(&mut task, update("answer", "lo", true));
    fold(&mut task, update("draft", "first", false));
    fold(&mut task, update("draft", "second", false));
    let task = task.unwrap();
    assert_eq!(task.status.state, TaskState::Working);
    assert_eq!(texts(&task, "answer"), ["Hel", "lo"]);
    assert_eq!(texts(&task, "draft"), ["second"]);
}

/// A task event starts the task over but keeps the artifacts it does not restate; events before
/// any task event say nothing.
#[test]
fn a_task_event_restarts_the_task_and_keeps_its_artifacts() {
    let mut task = None;
    fold(&mut task, update("answer", "lost", false));
    assert!(task.is_none());
    fold(&mut task, submitted());
    fold(&mut task, update("answer", "kept", false));
    fold(&mut task, submitted());
    let task = task.unwrap();
    assert_eq!(task.status.state, TaskState::Submitted);
    assert_eq!(texts(&task, "answer"), ["kept"]);
}

/// A status's metadata, as an outcome's delivery, joins the task's.
#[test]
fn a_status_brings_its_metadata_to_the_task() {
    let mut task = None;
    fold(&mut task, submitted());
    let metadata = [("delivery".to_owned(), serde_json::json!("verbatim"))].into_iter().collect();
    fold(
        &mut task,
        StreamResponse::StatusUpdate(TaskStatusUpdateEvent {
            task_id: "AST_1".into(),
            context_id: "AT_1".into(),
            status: status(TaskState::Completed),
            metadata: Some(metadata),
        }),
    );
    let task = task.unwrap();
    assert_eq!(task.metadata.unwrap()["delivery"], "verbatim");
}
