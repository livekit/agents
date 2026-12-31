use super::*;
use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::delegation::remote::{A2ARequest, A2AResponse, RemoteCommand, RemoteInput};
use lk_agents_abi::session::SessionInputCommand;
use lk_agents_abi::{ChatMessage, FunctionCall, Role};
use serde_json::json;
use std::time::UNIX_EPOCH;

const REMOTE: &str = "travel";
const ENDPOINT: &str = "https://travel.test";

fn message(id: &str, role: Role, text: &str) -> ChatMessage {
    ChatMessage::text(id, role, text, UNIX_EPOCH)
}

fn apply(state: &mut SessionSnapshot, input: RemoteInput) -> Option<InputRequestRef> {
    crate::session::remote::apply(
        state,
        RemoteCommand { remote_id: REMOTE.into(), endpoint: ENDPOINT.into(), input },
    )
    .unwrap()
}

fn send(id: &str, text: &str, reference: Option<InputRequestRef>) -> RemoteInput {
    let target = reference.as_ref().map(|reference| reference.remote().unwrap().1);
    RemoteInput::Prepare {
        request_id: id.into(),
        request: A2ARequest::Send(
            serde_json::from_value(json!({
                "message":{"messageId":id, "role":"ROLE_USER", "parts":[{"text":text}],
                    "taskId":target.map(|task| &task.task_id),
                    "contextId":target.map(|task| &task.context_id)}
            }))
            .unwrap(),
        ),
        streaming: true,
        origin: None,
        input_request: reference,
        control_scope: None,
    }
}

fn observe(state: &mut SessionSnapshot, value: serde_json::Value) -> Option<InputRequestRef> {
    apply(
        state,
        RemoteInput::Response {
            request_id: "start".into(),
            response: Box::new(A2AResponse::Stream(serde_json::from_value(value).unwrap())),
        },
    )
}

fn question(source: &str, text: &str) -> serde_json::Value {
    json!({"task":{"id":"flight", "contextId":"trip", "status":{
        "state":"TASK_STATE_INPUT_REQUIRED", "message":{
            "messageId":source, "role":"ROLE_AGENT", "parts":[{"text":text}]}
    }}})
}

fn reserved() -> (SessionSnapshot, InputRequestRef) {
    let mut state = SessionSnapshot::new("session".into(), "execution".into(), "desk".into());
    apply(&mut state, send("start", "Find a flight to Rome", None));
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "start".into() });
    let reference = observe(&mut state, question("question_1", "Which day?")).unwrap();
    state.chat_history.push(message("presentation", Role::Assistant, "Which day would you fly?"));
    crate::session::input::apply(
        &mut state,
        vec![SessionInputCommand::Presented {
            requests: vec![reference.clone()],
            message_id: "presentation".into(),
        }],
    )
    .unwrap();
    state.chat_history.push(message("human", Role::User, "Friday. Also find a hotel."));
    crate::session::input::apply(
        &mut state,
        vec![SessionInputCommand::Respond {
            requests: vec![reference.clone()],
            message_id: "human".into(),
        }],
    )
    .unwrap();
    (state, reference)
}

fn routing(state: &SessionSnapshot, text: &str) -> CallRoutingRequest {
    request(state, REMOTE, ENDPOINT, json!({"request":text}), None, &offered(state)).unwrap()
}

#[test]
fn one_human_turn_can_answer_a_flight_and_start_a_hotel_without_substituting_the_reserved_answer() {
    let (state, reference) = reserved();
    let original = state.clone();
    let hotel = routing(&state, "Find a hotel in Rome");
    assert_eq!(admit(&state, &hotel, Some(Ok(CallRoute::New))).unwrap(), CallAdmission::New);
    let flight = routing(&state, "Friday");
    assert_eq!(
        admit(&state, &flight, Some(Ok(CallRoute::Respond(reference.clone())))).unwrap(),
        CallAdmission::Respond {
            request: reference.clone(),
            message: Box::new(message("human", Role::User, "Friday. Also find a hotel.")),
        }
    );
    let task = reference.remote().unwrap().1.clone();
    assert_eq!(
        admit(&state, &flight, Some(Ok(CallRoute::Continue(task.clone())))).unwrap(),
        CallAdmission::Continue(task)
    );
    assert_eq!(state, original, "classification does not itself consume a held answer");
    assert_eq!(hotel.proposed, json!({"request":"Find a hotel in Rome"}));
}

#[test]
fn a_side_question_and_working_task_correction_continue_without_claiming_input() {
    let (mut state, reference) = reserved();
    let task = reference.remote().unwrap().1.clone();
    let request = routing(&state, "Why do you need the date?");
    assert_eq!(
        admit(&state, &request, Some(Ok(CallRoute::Continue(task.clone())))).unwrap(),
        CallAdmission::Continue(task.clone())
    );
    observe(
        &mut state,
        json!({"task":{"id":"flight", "contextId":"trip", "status":{
            "state":"TASK_STATE_WORKING"
        }}}),
    );
    let request = routing(&state, "Saturday, not Friday");
    assert!(request.candidates[0].responses.is_empty());
    assert_eq!(request.candidates[0].state, a2a::TaskState::Working);
    assert!(
        request.candidates[0]
            .messages
            .iter()
            .any(|message| { message.text() == Some("Find a flight to Rome") }),
        "a limited peer snapshot retains the initial request's intent"
    );
    assert_eq!(
        admit(&state, &request, Some(Ok(CallRoute::Continue(task.clone())))).unwrap(),
        CallAdmission::Continue(task)
    );
}

#[test]
fn explicit_task_selection_does_not_implicitly_consume_its_latest_held_answer() {
    let (state, reference) = reserved();
    let task = reference.remote().unwrap().1.clone();
    let request = request(
        &state,
        REMOTE,
        ENDPOINT,
        json!({"request":"Why this date?"}),
        Some("flight"),
        &offered(&state),
    )
    .unwrap();
    assert_eq!(
        admit(&state, &request, Some(Ok(CallRoute::Continue(task.clone())))).unwrap(),
        CallAdmission::Continue(task)
    );
    assert!(admit(&state, &request, Some(Ok(CallRoute::New))).is_err());
    assert!(
        admit(
            &state,
            &request,
            Some(Ok(CallRoute::Continue(RemoteTaskRef {
                task_id: "foreign".into(),
                context_id: "trip".into(),
            })))
        )
        .is_err()
    );
    assert!(super::request(&state, REMOTE, "https://foreign.test", json!({}), None, &[]).is_err());
}

#[test]
fn a_stale_model_turn_cannot_answer_a_replacement_question_or_revised_human_words() {
    let (mut state, reference) = reserved();
    let captured = routing(&state, "Friday");
    state.chat_history.last_mut().unwrap().content =
        message("human", Role::User, "Saturday").content;
    assert!(admit(&state, &captured, Some(Ok(CallRoute::Respond(reference.clone())))).is_err());
    state.chat_history.last_mut().unwrap().content =
        message("human", Role::User, "Friday. Also find a hotel.").content;
    let replacement = observe(&mut state, question("question_2", "What budget?")).unwrap();
    assert_ne!(reference, replacement);
    assert!(admit(&state, &captured, Some(Ok(CallRoute::Respond(reference)))).is_err());
    let task = &state.remote_agents[REMOTE].tasks["flight"];
    assert_eq!(task.input_requests[replacement.remote().unwrap().2].state, InputRequestState::Open);
    let before_question =
        request(&state, REMOTE, ENDPOINT, json!({"request":"Friday"}), None, &[]).unwrap();
    assert!(
        before_question.candidates[0].responses.is_empty(),
        "execution-time state cannot manufacture a model-turn input offer"
    );
}

#[test]
fn a_question_presented_while_the_detector_waits_is_not_offered_to_its_frontend_turn() {
    let (mut state, _) = reserved();
    let captured = offered(&state);
    let human = state.chat_history.last().unwrap().clone();
    let later = observe(&mut state, question("question_2", "What budget?")).unwrap();
    state.chat_history.push(message("later_prompt", Role::Assistant, "What is your budget?"));
    crate::session::input::apply(
        &mut state,
        vec![SessionInputCommand::Presented {
            requests: vec![later.clone()],
            message_id: "later_prompt".into(),
        }],
    )
    .unwrap();
    assert!(offered(&state).iter().any(|candidate| candidate.reference == later));
    let admitted = crate::session::input::route(
        &mut state,
        &human,
        &captured,
        Some(Ok(lk_agents_abi::session::InputRoute::NoMatch)),
    )
    .unwrap();
    assert!(admitted.offered.is_empty(), "an older human turn must not gain the new occurrence");
    assert!(refresh_offered(&state, &captured).is_empty());
}

#[test]
fn a_forwarded_answer_is_recognized_once_while_the_same_turn_can_still_start_new_work() {
    let (mut state, reference) = reserved();
    let captured = routing(&state, "Friday");
    apply(&mut state, send("answer", "Friday. Also find a hotel.", Some(reference.clone())));
    let expected = CallAdmission::AlreadyForwarded { task: reference.remote().unwrap().1.clone() };
    assert_eq!(
        admit(&state, &captured, Some(Ok(CallRoute::Respond(reference.clone())))).unwrap(),
        expected
    );
    let fresh_turn = routing(&state, "Friday");
    assert_eq!(
        admit(&state, &fresh_turn, Some(Ok(CallRoute::Respond(reference.clone())))).unwrap(),
        expected
    );
    let hotel = routing(&state, "Find a hotel in Rome");
    assert_eq!(admit(&state, &hotel, Some(Ok(CallRoute::New))).unwrap(), CallAdmission::New);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "answer".into() });
    apply(
        &mut state,
        RemoteInput::Response {
            request_id: "answer".into(),
            response: Box::new(A2AResponse::Stream(
                serde_json::from_value(json!({"task":{
                    "id":"flight", "contextId":"trip", "status":{"state":"TASK_STATE_COMPLETED"}
                }}))
                .unwrap(),
            )),
        },
    );
    let after_completion = routing(&state, "Friday");
    assert_eq!(after_completion.candidates[0].state, a2a::TaskState::Completed);
    assert_eq!(
        admit(&state, &after_completion, Some(Ok(CallRoute::Respond(reference.clone())))).unwrap(),
        expected
    );
    let forwarded = offered(&state);
    assert!(request(&state, REMOTE, ENDPOINT, json!({}), Some("flight"), &forwarded).is_err());
    assert!(super::request(&state, REMOTE, ENDPOINT, json!({}), Some("flight"), &[]).is_err());
    state.chat_history.push(message("later", Role::User, "Another trip"));
    let next = super::request(&state, REMOTE, ENDPOINT, json!({}), Some("flight"), &[]).unwrap();
    assert_eq!(without_classifier(&next), CallRoute::New);
    assert!(next.candidates.is_empty());
    assert!(
        routing(&state, "Find another flight").candidates.is_empty(),
        "forwarded-response offers do not leak into later human turns"
    );
}

#[test]
fn a_spoken_correction_is_not_offered_the_answer_an_earlier_turn_already_sent() {
    let (mut state, reference) = reserved();
    apply(&mut state, send("answer", "Friday. Also find a hotel.", Some(reference.clone())));
    // A preemptive voice reply plans against words not yet committed to the snapshot.
    let correction = message("correction", Role::User, "Actually make it Saturday");
    assert!(offered_to(&state, &correction).is_empty(), "preparation owns the answer");
    assert_eq!(offered(&state)[0].reference, reference);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "answer".into() });
    assert!(
        offered(&state).iter().any(|candidate| candidate.reference == reference),
        "the snapshot's latest turn still recognizes its own forwarded answer"
    );
    assert!(
        offered_to(&state, &correction).is_empty(),
        "the correction travels as task work, not as a duplicate of the sent answer"
    );
}

#[test]
fn model_verdicts_can_select_only_offered_task_and_response_indices() {
    let (state, reference) = reserved();
    let request = routing(&state, "Friday");
    assert_eq!(
        parse(r#"{"action":"respond","candidate":0,"response":0}"#, &request).unwrap(),
        CallRoute::Respond(reference)
    );
    assert_eq!(
        parse(r#"{"action":"new","candidate":null,"response":null}"#, &request).unwrap(),
        CallRoute::New
    );
    assert_eq!(
        parse(r#"{"action":"unclear","candidate":null,"response":null}"#, &request).unwrap(),
        CallRoute::Unclear
    );
    for invalid in [
        r#"{"action":"new","candidate":0,"response":null}"#,
        r#"{"action":"continue","candidate":0,"response":0}"#,
        r#"{"action":"respond","candidate":0,"response":null}"#,
        r#"{"action":"respond","candidate":1,"response":0}"#,
        r#"{"action":"respond","candidate":0,"response":1}"#,
        r#"{"action":"respond","candidate":-1,"response":0}"#,
        r#"{"action":"respond","candidate":0,"response":0,"input_request_id":"flight/input_0"}"#,
        r#"{"action":"continue","task_id":"flight"}"#,
    ] {
        assert!(parse(invalid, &request).is_err(), "{invalid}");
    }
    let prompt: serde_json::Value = serde_json::from_str(&prompt(&request)).unwrap();
    assert_eq!(
        prompt["candidates"][0]["responses"][0]["held_response"],
        "Friday. Also find a hotel."
    );
    assert!(!prompt.to_string().contains("input_0"));
    assert!(admit(&state, &request, Some(Ok(CallRoute::Unclear))).is_err());
    assert!(admit(&state, &request, None).is_err());
}

#[test]
fn an_answer_verdict_continues_a_task_that_holds_no_answer() {
    let (state, reference) = reserved();
    let mut request = routing(&state, "Friday");
    let task = reference.remote().unwrap().1.clone();
    let verdicts = [
        r#"{"action":"respond","candidate":0,"response":0}"#,
        r#"{"action":"respond","candidate":0,"response":null}"#,
    ];
    request.candidates[0].responses.clear();
    for selected in [None, Some(task.clone())] {
        request.selected_task = selected;
        for verdict in verdicts {
            assert_eq!(parse(verdict, &request).unwrap(), CallRoute::Answer(task.clone()));
        }
    }
    request.selected_task = Some(RemoteTaskRef { task_id: "another".into(), ..task });
    assert!(parse(verdicts[0], &request).is_err(), "an explicit task is the only destination");
}

#[test]
fn owner_authored_captures_overwrite_model_metadata_and_survive_function_call_roundtrips() {
    let (state, _) = reserved();
    let offered = offered(&state);
    let mut call = FunctionCall {
        id: "call".into(),
        call_id: "wire".into(),
        arguments: "{}".into(),
        name: "travel".into(),
        created_at: UNIX_EPOCH,
        extra: [(INPUT_OFFERS_KEY.into(), json!({"request_id":"invented"}))].into_iter().collect(),
        group_id: None,
    };
    capture_offers(&mut call, &offered);
    let restored: FunctionCall =
        serde_json::from_value(serde_json::to_value(&call).unwrap()).unwrap();
    assert_eq!(captured_offers(&restored).unwrap(), offered);
    call.extra.insert(INPUT_OFFERS_KEY.into(), json!({"request_id":"invented"}));
    assert!(captured_offers(&call).is_err());
}

/// The flight search while it still runs.
fn running() -> (SessionSnapshot, CallRoutingRequest) {
    let (mut state, _) = reserved();
    observe(&mut state, status("TASK_STATE_WORKING"));
    let request = routing(&state, "Find a flight to Rome");
    (state, request)
}

fn status(state: &str) -> serde_json::Value {
    json!({"task":{"id":"flight", "contextId":"trip", "status":{"state":state}}})
}

fn skip(request: &CallRoutingRequest) -> Result<CallRoute, lk_agents_abi::errors::Invalid> {
    parse(r#"{"action":"skip", "candidate":0, "response":null}"#, request)
}

#[test]
fn a_skip_is_admitted_even_when_its_task_ends_while_the_model_judges() {
    let (mut state, request) = running();
    let task = request.candidates[0].task.clone();
    let route = skip(&request).unwrap();
    assert_eq!(route, CallRoute::Skip(task.clone()));

    for ended in [false, true] {
        if ended {
            observe(&mut state, status("TASK_STATE_COMPLETED"));
        }
        let admission = admit(&state, &request, Some(Ok(route.clone()))).unwrap();
        assert_eq!(admission, CallAdmission::Skip(task.clone()));
    }
}

#[test]
fn a_skip_of_a_task_that_waits_for_input_continues_it() {
    let (state, _) = reserved();
    let request = routing(&state, "Saturday");
    let task = request.candidates[0].task.clone();
    assert_eq!(skip(&request).unwrap(), CallRoute::Continue(task));
}

#[test]
fn a_tasks_messages_are_offered_in_the_order_they_were_sent_and_received() {
    let (mut state, reference) = reserved();
    apply(&mut state, send("answer", "Friday. Also find a hotel.", Some(reference)));
    observe(&mut state, question("another", "Window or aisle?"));
    let request = routing(&state, "Window");
    let texts: Vec<_> = request.candidates[0].messages.iter().map(|m| m.text().unwrap()).collect();
    assert_eq!(
        texts,
        ["Find a flight to Rome", "Which day?", "Friday. Also find a hotel.", "Window or aisle?"]
    );
}

#[test]
fn a_new_verdict_for_a_named_task_continues_it_or_is_new_work_once_it_ended() {
    let (mut state, reference) = reserved();
    let task = reference.remote().unwrap().1.clone();
    let mut request = routing(&state, "Use the card ending in 7334");
    request.selected_task = Some(task.clone());
    let route = parse(r#"{"action":"new","candidate":null,"response":null}"#, &request).unwrap();
    assert_eq!(route, CallRoute::Continue(task.clone()));
    let admitted = |state: &SessionSnapshot| admit(state, &request, Some(Ok(route.clone())));
    assert_eq!(admitted(&state).unwrap(), CallAdmission::Continue(task));
    observe(&mut state, status("TASK_STATE_COMPLETED"));
    assert_eq!(admitted(&state).unwrap(), CallAdmission::New);
}

#[test]
fn an_ended_task_is_new_work_when_named_and_when_it_ends_while_the_model_judges() {
    let (mut state, judged) = running();
    let task = judged.candidates[0].task.clone();
    state.chat_history.push(message("later", Role::User, "Saturday"));
    let named = |state: &SessionSnapshot, offered: &[InputCandidate]| {
        request(state, REMOTE, ENDPOINT, json!({"request":"Saturday"}), Some("flight"), offered)
    };
    for end in ["COMPLETED", "FAILED", "CANCELED", "REJECTED"] {
        let mut state = state.clone();
        observe(&mut state, status(&format!("TASK_STATE_{end}")));
        let call = named(&state, &[]).unwrap();
        assert_eq!((call.selected_task.as_ref(), call.candidates.len()), (None, 0), "{end}");
        let route = Some(Ok(CallRoute::Continue(task.clone())));
        assert_eq!(admit(&state, &judged, route).unwrap(), CallAdmission::New, "{end}");
    }

    // the words held as the answer to the task's own question are not a request of their own
    let (reserved, _) = reserved();
    let held = offered(&reserved);
    observe(&mut state, status("TASK_STATE_COMPLETED"));
    let refused = named(&state, &held).unwrap_err();
    assert!(refused.to_string().contains(crate::session::remote::TASK_ENDED), "{refused}");
}

/// What a verdict on a task that its forwarded answer has ended is admitted as. The answer keeps
/// the ended task among the candidates.
fn admitted_on_an_ended_candidate(verdict: &str) -> CallAdmission {
    let (mut state, reference) = reserved();
    apply(&mut state, send("answer", "Friday. Also find a hotel.", Some(reference)));
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "answer".into() });
    let ended = serde_json::from_value(status("TASK_STATE_COMPLETED")).unwrap();
    let response = Box::new(A2AResponse::Stream(ended));
    apply(&mut state, RemoteInput::Response { request_id: "answer".into(), response });
    let request = routing(&state, "One person");
    assert_eq!(request.candidates[0].state, a2a::TaskState::Completed);
    admit(&state, &request, Some(Ok(parse(verdict, &request).unwrap()))).unwrap()
}

#[test]
fn continuing_an_ended_candidate_is_new_work() {
    let verdict = r#"{"action":"continue", "candidate":0, "response":null}"#;
    assert_eq!(admitted_on_an_ended_candidate(verdict), CallAdmission::New);
}

#[test]
fn skipping_an_ended_candidate_sends_nothing() {
    let verdict = r#"{"action":"skip", "candidate":0, "response":null}"#;
    assert!(matches!(admitted_on_an_ended_candidate(verdict), CallAdmission::Skip(_)));
}

#[test]
fn an_answer_whose_task_ends_before_it_is_sent_reads_that_the_task_ended() {
    let (mut state, reference) = reserved();
    let judged = routing(&state, "Saturday");
    observe(&mut state, status("TASK_STATE_COMPLETED"));
    let refused = admit(&state, &judged, Some(Ok(CallRoute::Respond(reference)))).unwrap_err();
    assert!(refused.to_string().contains(crate::session::remote::TASK_ENDED), "{refused}");
}

#[test]
fn an_answer_in_the_calls_own_words_follows_an_open_task_and_is_refused_by_an_ended_one() {
    let (mut state, judged) = running();
    let task = judged.candidates[0].task.clone();
    let route = parse(r#"{"action":"respond","candidate":0,"response":null}"#, &judged).unwrap();
    let admitted = admit(&state, &judged, Some(Ok(route.clone()))).unwrap();
    assert_eq!(admitted, CallAdmission::Continue(task));
    observe(&mut state, status("TASK_STATE_COMPLETED"));
    let refused = admit(&state, &judged, Some(Ok(route))).unwrap_err();
    assert!(refused.to_string().contains(crate::session::remote::TASK_ENDED), "{refused}");
}

#[test]
fn a_skip_of_a_task_whose_question_was_not_heard_leaves_the_question() {
    let (mut state, _) = reserved();
    observe(&mut state, question("question_2", "Which airport?"));
    let request = routing(&state, "Is it booked?");
    let task = request.candidates[0].task.clone();
    assert_eq!(skip(&request).unwrap(), CallRoute::Skip(task));
}

#[test]
fn transcript_tracks_accepted_versions_per_task_and_retries_undelivered_lines() {
    use crate::a2a::caller_history::{CallerHistory, HistorySharing};
    use crate::delegation::remote::transcript;
    use lk_agents_abi::ChatItem;
    use lk_agents_abi::delegation::remote::RemoteFailure;
    let mut state = SessionSnapshot::new("session".into(), "execution".into(), "desk".into());
    let words = |state: &SessionSnapshot, task: &str| {
        transcript::context(state, REMOTE, state.remote_agents.get(REMOTE), Some(task), None)
            .transcript
            .into_iter()
            .map(|item| item.as_message().unwrap().raw_text_content().unwrap())
            .collect::<Vec<_>>()
    };
    state.chat_history.extend([
        message("old", Role::User, "Private topic"),
        message("desk", Role::Assistant, "Where from?"),
        message("city", Role::User, "From New"),
        message("airport", Role::User, "Either airport"),
    ]);
    let prepare = |id: &str, lines: &[ChatMessage]| {
        let mut input = send(id, "Find flights", None);
        let RemoteInput::Prepare { request: A2ARequest::Send(request), .. } = &mut input else {
            unreachable!()
        };
        if id != "start" {
            request.message.task_id = Some("flight".into());
            request.message.context_id = Some("trip".into());
        }
        let items: Vec<_> = lines.iter().cloned().map(ChatItem::Message).collect();
        let history =
            CallerHistory::from_chat_items(&items, None, &HistorySharing::default()).unwrap();
        request.message.parts.push(history.to_part().unwrap());
        input
    };
    let start = prepare("start", &state.chat_history[2..]);
    apply(&mut state, start);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "start".into() });
    observe(&mut state, question("question", "Where to?"));
    assert!(words(&state, "flight").is_empty());
    state.chat_history[2] = message("city", Role::User, "From New York");
    state.chat_history.push(message("destination", Role::User, "West Coast"));
    assert_eq!(words(&state, "flight"), ["From New York", "West Coast"]);
    let changed = [state.chat_history[2].clone(), state.chat_history[4].clone()];
    let attempt = prepare("attempt", &changed);
    apply(&mut state, attempt);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "attempt".into() });
    apply(
        &mut state,
        RemoteInput::Error {
            request_id: "attempt".into(),
            error: RemoteFailure::Protocol { message: "no acknowledgement".into() },
        },
    );
    assert_eq!(words(&state, "flight"), ["From New York", "West Coast"]);
    apply(&mut state, prepare("retry", &changed));
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "retry".into() });
    apply(
        &mut state,
        RemoteInput::Response {
            request_id: "retry".into(),
            response: Box::new(A2AResponse::Stream(
                serde_json::from_value(question("dates", "Which day?")).unwrap(),
            )),
        },
    );
    assert!(words(&state, "flight").is_empty());
    let recent = ["Private topic", "Where from?", "From New York", "Either airport", "West Coast"];
    assert_eq!(words(&state, "hotel"), recent, "new work gets lines that another task has");
}

#[test]
fn a_matched_answer_and_its_question_go_even_when_older_lines_fill_the_window() {
    use crate::a2a::caller_history::{CallerHistory, HistorySharing, MAX_MESSAGES};
    use crate::delegation::remote::transcript;
    use lk_agents_abi::ChatItem;

    let mut state = SessionSnapshot::new("session".into(), "execution".into(), "desk".into());
    let first = message("city", Role::User, "From New York");
    let history = CallerHistory::from_chat_items(
        &[ChatItem::Message(first.clone())],
        None,
        &HistorySharing::default(),
    )
    .unwrap();
    state.chat_history.push(first);
    let mut start = send("start", "Find flights", None);
    let RemoteInput::Prepare { request: A2ARequest::Send(request), .. } = &mut start else {
        unreachable!()
    };
    request.message.parts.push(history.to_part().unwrap());
    apply(&mut state, start);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "start".into() });
    let reference = observe(&mut state, question("confirm", "Book it?")).unwrap();
    for i in 1..=MAX_MESSAGES {
        state.chat_history.push(message(&i.to_string(), Role::User, "Earlier detail"));
    }
    state.chat_history.extend([
        message("question", Role::Assistant, "Book the May 19 return?"),
        message("answer", Role::User, "Yes"),
        message("later", Role::Assistant, "Another topic"),
    ]);
    crate::session::input::apply(
        &mut state,
        vec![
            SessionInputCommand::Presented {
                requests: vec![reference.clone()],
                message_id: "question".into(),
            },
            SessionInputCommand::Respond {
                requests: vec![reference.clone()],
                message_id: "answer".into(),
            },
        ],
    )
    .unwrap();
    let context = transcript::context(
        &state,
        REMOTE,
        state.remote_agents.get(REMOTE),
        Some("flight"),
        Some(&reference),
    );
    let mut sent: Vec<_> = (1..MAX_MESSAGES - 1).map(|i| i.to_string()).collect();
    sent.extend(["question".into(), "answer".into()]);
    assert_eq!(context.transcript.iter().map(ChatItem::id).collect::<Vec<_>>(), sent);

    let mut answer = send("reply", "Yes", Some(reference));
    let RemoteInput::Prepare { request: A2ARequest::Send(request), .. } = &mut answer else {
        unreachable!()
    };
    request.message.parts.push(CallerHistory::delegation_part(&context).unwrap());
    let mut incoming = crate::a2a::Message::from_a2a(&request.message, 0., None).unwrap();
    incoming.channel = crate::a2a::DELEGATION_CHANNEL.into();
    let mut saved = Vec::new();
    let notes = crate::a2a::caller_history::model_context(&[incoming], &mut saved);
    assert!(notes[0].1.contains(r#"{"frontend":"Book the May 19 return?"},{"caller":"Yes"}]"#));
    // They go again after the older lines, so the task never saves them out of order.
    assert_eq!(saved.last().unwrap().id, (MAX_MESSAGES - 2).to_string());

    apply(&mut state, answer);
    apply(&mut state, RemoteInput::DispatchStarted { request_id: "reply".into() });
    apply(
        &mut state,
        RemoteInput::Response {
            request_id: "reply".into(),
            response: Box::new(A2AResponse::Stream(
                serde_json::from_value(question("next", "Anything else?")).unwrap(),
            )),
        },
    );
    let next =
        transcript::context(&state, REMOTE, state.remote_agents.get(REMOTE), Some("flight"), None);
    let (a, b) = ((MAX_MESSAGES - 1).to_string(), MAX_MESSAGES.to_string());
    assert_eq!(
        next.transcript.iter().map(ChatItem::id).collect::<Vec<_>>(),
        [&a, &b, "question", "answer", "later"]
    );
}

#[test]
fn transcript_ends_with_the_matched_answer_and_skips_another_tasks_answer() {
    use crate::delegation::remote::transcript;
    let (mut state, reference) = reserved();
    state.chat_history.insert(0, message("city", Role::User, "From New York"));
    state.chat_history.push(message("later", Role::User, "New topic"));
    let context = |task, answer| {
        transcript::context(&state, REMOTE, state.remote_agents.get(REMOTE), task, answer)
            .transcript
            .into_iter()
            .map(|item| item.as_message().unwrap().id.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(context(Some("flight"), Some(&reference)), ["city", "presentation", "human"]);
    assert_eq!(context(Some("hotel"), None), ["city", "later"]);
}

#[test]
fn a_frontend_line_is_resent_when_only_its_interruption_status_changes() {
    use crate::a2a::caller_history::{CallerHistory, HistorySharing};
    use crate::delegation::remote::transcript;
    use lk_agents_abi::ChatItem;

    let mut conversation =
        SessionSnapshot::new("session".into(), "execution".into(), "desk".into());
    let mut frontend = message("question", Role::Assistant, "Is Friday okay?");
    frontend.interrupted = true;
    let original = CallerHistory::from_chat_items(
        &[ChatItem::Message(frontend.clone())],
        None,
        &HistorySharing::default(),
    )
    .unwrap();
    let mut start = send("start", "Find flights", None);
    let RemoteInput::Prepare { request: A2ARequest::Send(request), .. } = &mut start else {
        unreachable!()
    };
    request.message.parts.push(original.to_part().unwrap());
    apply(&mut conversation, start);
    apply(&mut conversation, RemoteInput::DispatchStarted { request_id: "start".into() });
    observe(&mut conversation, question("remote", "Which date?"));

    frontend.interrupted = false;
    conversation.chat_history.push(frontend.clone());
    let updated = transcript::context(
        &conversation,
        REMOTE,
        conversation.remote_agents.get(REMOTE),
        Some("flight"),
        None,
    );
    assert_eq!(updated.transcript, [ChatItem::Message(frontend)]);
}
