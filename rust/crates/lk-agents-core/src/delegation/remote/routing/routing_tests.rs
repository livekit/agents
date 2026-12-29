use super::*;
use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::delegation::remote::{A2AResponse, RemoteCommand, RemoteInput};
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
    state.chat_history.push(message("later", Role::User, "Another trip"));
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
fn an_ended_task_is_new_work_when_named_and_when_it_ends_while_the_model_judges() {
    let (mut state, judged) = running();
    let task = judged.candidates[0].task.clone();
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
fn an_id_no_remote_has_saved_names_nothing_while_another_remotes_task_is_refused() {
    let (mut state, _) = running();
    let named = |state: &SessionSnapshot, id: &str| {
        request(state, "hotels", "https://hotels.test", json!({}), Some(id), &[])
    };
    assert_eq!(named(&state, "f_12345").unwrap().selected_task, None);
    let refused = named(&state, "flight").unwrap_err();
    assert!(refused.to_string().contains("belongs to another remote agent"), "{refused}");

    // a task that retention removed is no longer saved anywhere
    state.remote_agents.get_mut(REMOTE).unwrap().tasks.remove("flight");
    assert_eq!(named(&state, "flight").unwrap().selected_task, None);
}
