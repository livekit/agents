use super::*;

#[test]
fn silent_progress_remains_sdk_working_status_without_a_conversational_wakeup() {
    for reply_required in [false, true] {
        let event = progress_with_policy(
            "task",
            "conversation",
            "Looking up rooms".into(),
            "status".into(),
            0,
            reply_required,
        );
        let StreamResponse::StatusUpdate(update) = event else { panic!("a Working status") };
        assert_eq!(update.status.state, TaskState::Working);
        let message = update.status.message.unwrap();
        assert_eq!(message.message_id, "status");
        assert_eq!(message.task_id.as_deref(), Some("task"));
        assert_eq!(message.context_id.as_deref(), Some("conversation"));
        assert_eq!(message.parts, vec![Part::text("Looking up rooms")]);
        let flagged = message
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.get(lk_agents_abi::a2a::metadata::PROGRESS_KEY))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        assert_eq!(flagged, reply_required);
    }
}

/// The answer replaces streamed text that differs from it; the same text is only closed.
#[test]
fn the_final_answer_takes_the_place_of_other_streamed_text() {
    let finish = |streamed: &str, answer: serde_json::Value| {
        let mut publication = Publication::new("art_stream".into());
        publication.announce("task", "conversation", 0);
        let token = TurnEvent::Token { task_id: "task".into(), delta: streamed.into() };
        publication.event(&token, "conversation", String::new(), 0).unwrap();
        let mut row = lk_agents_abi::storage::thread::TaskWrite {
            task_id: "task".into(),
            status: lk_agents_abi::storage::TaskState::Completed,
            message_id: None,
            name: None,
            data: Default::default(),
            internal: None,
        }
        .row("partition");
        row.data.artifacts = Some(vec![crate::a2a::outcome::artifact(&answer, "art_saved".into())]);
        let result = TurnResult {
            task: row,
            output: Some(answer),
            thread_id: "conversation".into(),
            answered_by: "task".into(),
            run_id: None,
            overtaken: false,
        };
        let mut events = publication.finish(&result, "conversation", 0);
        assert_eq!(events.len(), 2, "the answer, then the status");
        events.remove(0)
    };
    assert_eq!(
        finish("Saturday", "Saturday".into()),
        artifact("task", "conversation", "art_stream", None, true, true)
    );
    assert_eq!(
        finish("Friday", "Saturday".into()),
        artifact("task", "conversation", "art_stream", Some("Saturday".into()), false, true)
    );
    let StreamResponse::ArtifactUpdate(data) = finish("One moment.", serde_json::json!({"day": 6}))
    else {
        panic!("an artifact")
    };
    assert_eq!((data.artifact.artifact_id.as_str(), data.append), ("art_stream", Some(false)));
    assert_eq!(data.artifact.parts, vec![Part::data(serde_json::json!({"day": 6}))]);
}

/// Text of an overtaken turn goes when the outcome has no answer; a lone turn's text stays.
#[test]
fn an_outcome_without_an_answer_clears_overtaken_text() {
    use lk_agents_abi::storage::TaskState;
    let finish = |status: TaskState, overtaken: bool| {
        let mut publication = Publication::new("art_stream".into());
        publication.announce("task", "conversation", 0);
        let token = TurnEvent::Token { task_id: "task".into(), delta: "Friday".into() };
        publication.event(&token, "conversation", String::new(), 0).unwrap();
        let row = lk_agents_abi::storage::thread::TaskWrite {
            task_id: "task".into(),
            status,
            message_id: None,
            name: None,
            data: Default::default(),
            internal: None,
        }
        .row("partition");
        let result = crate::a2a::outcome::result_for(row, "conversation", None);
        publication.finish(&TurnResult { overtaken, ..result }, "conversation", 0)
    };
    for status in [TaskState::Completed, TaskState::InputRequired, TaskState::Failed] {
        assert_eq!(
            finish(status, true)[0],
            artifact("task", "conversation", "art_stream", Some(String::new()), false, true)
        );
        assert_eq!(finish(status, false).len(), 1, "only the status");
    }
}
