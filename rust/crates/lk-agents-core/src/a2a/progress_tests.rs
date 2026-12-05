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

#[test]
fn an_answer_unlike_its_streamed_text_replaces_it() {
    let mut publication = Publication::new("art_stream".into());
    let mut events: Vec<_> = publication.announce("task", "trip", 0).into_iter().collect();
    for delta in ["Searching.", "Booked."] {
        let token = TurnEvent::Token { task_id: "task".into(), delta: delta.into() };
        events.extend(publication.event(&token, "trip", "msg".into(), 0));
    }
    let mut row = TaskRow {
        task_id: "task".into(),
        partition_key: "desk".into(),
        pos: 1,
        name: None,
        message_id: None,
        status: StoredState::Completed,
        updated_at_ms: 0,
        data: Default::default(),
        internal: None,
    };
    let answer = crate::a2a::outcome::artifact(&"Booked.".into(), "art_1".into());
    row.data.artifacts = Some(vec![answer]);
    events.extend(publication.finish(&crate::a2a::result_for(row, "trip", None), "trip", 0));

    let mut reply = crate::a2a::client::ReplyState::new(None);
    let settled = events.into_iter().filter_map(|event| reply.accept(event).unwrap()).last();

    assert_eq!(settled.unwrap().text, "Booked.");
}
