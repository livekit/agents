use super::*;
use lk_agents_net::clock::RealClock;

fn input(id: &str) -> proto::SessionRequest {
    proto::SessionRequest {
        request_id: id.into(),
        request: Some(Request::RunInput(proto::session_request::RunInput { text: id.into() })),
    }
}

fn last(s: &Session) -> &proto::SessionResponse {
    let Some(Message::Response(reply)) = &s.outbox.last().unwrap().message else {
        panic!("missing reply")
    };
    reply
}

#[test]
fn lost_continuation_does_not_pin_the_next_input_to_a_terminal_task() {
    let mut s = Session::new("desk".into(), Arc::new(RealClock::new()));
    assert_eq!(s.request(input("first")).unwrap().task_id, None);
    let question = s
        .update(TaskUpdate {
            state: TaskState::InputRequired,
            text: "Email?".into(),
            progress: false,
            task_id: "waiting".into(),
            context_id: "thread".into(),
            metadata: Default::default(),
            artifacts: vec![],
        })
        .unwrap();
    let Outcome::Done(question) = question else { panic!("expected a question") };
    s.finish(vec![], question);
    assert_eq!(s.request(input("answer")).unwrap().task_id.as_deref(), Some("waiting"));
    s.finish(vec![], Err("lost final reply".into()));
    assert_eq!(last(&s).request_id, "answer");
    assert_eq!(last(&s).error.as_deref(), Some("lost final reply"));
    assert_eq!(s.request(input("next")).unwrap().task_id, None);
    s.finish(vec![], Ok("ok".into()));
    assert!(last(&s).error.is_none());
}

#[test]
fn busy_input_does_not_replace_the_active_request() {
    let mut s = Session::new("desk".into(), Arc::new(RealClock::new()));
    assert!(s.request(input("first")).is_some());
    assert!(s.request(input("second")).is_none());
    assert_eq!(last(&s).request_id, "second");
    assert!(last(&s).error.is_some());
    s.finish(vec![], Ok("done".into()));
    assert_eq!(last(&s).request_id, "first");
    assert!(last(&s).error.is_none());
}

#[test]
fn announcements_are_bounded_before_the_turn_finishes() {
    let mut s = Session::new("desk".into(), Arc::new(RealClock::new()));
    assert!(s.request(input("first")).is_some());
    for i in 0..8 {
        s.message(Role::Assistant, "x".repeat(600_000)).unwrap();
        s.outbox.clear();
        let expected = if i == 0 { 2 } else { 1 };
        assert_eq!(s.history.groups.len(), expected);
        assert_eq!(s.turn.as_ref().unwrap().messages.groups.len(), expected);
    }
    s.finish(vec![], Ok("done".into()));
    let Some(Response::RunInput(result)) = &last(&s).response else { panic!("missing result") };
    assert_eq!(result.items.len(), 2);
    assert!(last(&s).error.is_none());
}

#[test]
fn oversized_announcement_fails_only_the_current_request() {
    let mut s = Session::new("desk".into(), Arc::new(RealClock::new()));
    assert!(s.request(input("first")).is_some());
    let result = s
        .update(TaskUpdate {
            state: TaskState::Working,
            progress: true,
            task_id: "task".into(),
            context_id: "thread".into(),
            text: String::new(),
            metadata: [("livekit/verbatim".into(), "x".repeat(MAX_MESSAGE_SIZE).into())]
                .into_iter()
                .collect(),
            artifacts: vec![],
        })
        .unwrap();
    let Outcome::Cancel { task, error } = result else { panic!("expected cancellation") };
    assert_eq!(task.id, "task");
    assert_eq!(task.context_id, "thread");
    s.finish(vec![], Err(error));
    assert_eq!(last(&s).request_id, "first");
    assert_eq!(last(&s).error.as_deref(), Some("console message exceeds 1 MiB"));
    assert!(s.request(input("next")).is_some());
}

#[test]
fn disconnect_during_a_turn_is_clean_but_invalid_frames_fail() {
    use std::io::ErrorKind;
    for kind in [ErrorKind::BrokenPipe, ErrorKind::UnexpectedEof] {
        assert!(super::super::connected_result(Err(kind.into())).is_ok());
    }
    assert!(super::super::connected_result(Err(ErrorKind::InvalidData.into())).is_err());
}

#[test]
fn a_turn_keeps_its_messages_when_a_tool_pair_evicts_the_prompt() {
    for output_size in [100, 600_000] {
        let mut s = Session::new("desk".into(), Arc::new(RealClock::new()));
        s.request(input("previous")).unwrap();
        s.finish(vec![], Ok("earlier".into()));

        let req = proto::SessionRequest {
            request_id: "current".into(),
            request: Some(Request::RunInput(proto::session_request::RunInput {
                text: "x".repeat(500_000),
            })),
        };
        let prompt = s.request(req).unwrap();
        s.record(Arc::from([
            Item { item: Some(Kind::FunctionCall(Default::default())) },
            Item {
                item: Some(Kind::FunctionCallOutput(proto::FunctionCallOutput {
                    output: "y".repeat(output_size),
                    ..Default::default()
                })),
            },
        ]));
        s.finish(vec![], Ok("done".into()));

        let Some(Response::RunInput(result)) = &last(&s).response else { panic!("missing result") };
        assert!(last(&s).error.is_none());
        let Some(Kind::Message(first)) = &result.items[0].item else { panic!("missing prompt") };
        assert_eq!(first.id, prompt.message_id);
        if output_size == 100 {
            assert_eq!(result.items.len(), 4);
            assert!(matches!(result.items[1].item, Some(Kind::FunctionCall(_))));
            assert!(matches!(result.items[2].item, Some(Kind::FunctionCallOutput(_))));
        } else {
            assert_eq!(result.items.len(), 2);
            assert!(s.history.omitted);
        }
        assert!(matches!(result.items.last().unwrap().item, Some(Kind::Message(_))));
    }
}
