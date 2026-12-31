use super::*;

fn refunds() -> ExpertTool {
    ExpertTool::remote("https://back.office/agents/refunds", "refunds", Some(0))
}

fn floor(tools: &[ExpertTool]) -> Floor<'_> {
    Floor { tools, free: true, task: false }
}

fn opened() -> Experts {
    let mut experts = unrecorded();
    experts.recorded("call_1");
    experts
}

fn unrecorded() -> Experts {
    let mut experts = Experts::default();
    assert!(experts.open("call_1", refunds()));
    experts
}

fn question(request_id: &str) -> Presentation {
    asked("call_1", request_id, "What email should receive the receipt?")
}

fn asked(output_id: &str, request_id: &str, question: &str) -> Presentation {
    Presentation::Questions(vec![Question {
        output_id: output_id.into(),
        request_id: request_id.into(),
        question: question.into(),
        verbatim: false,
    }])
}

fn ask(experts: &mut Experts, request_id: &str) -> bool {
    experts.ask("call_1", request_id, "What email should receive the receipt?".into(), false, None)
}

fn pending(request_id: &str) -> PendingRequest {
    PendingRequest { output_id: "call_1".into(), request_id: request_id.into() }
}

#[test]
fn an_answered_queued_question_is_withdrawn_without_losing_another_question() {
    let tools = [refunds()];
    let mut experts = opened();
    let reference = InputRequestRef::RemoteTask {
        remote_id: "refunds".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            context_id: "conversation".into(),
            task_id: "refund".into(),
        },
        request_id: "input_1".into(),
    };
    experts.ask("call_1", "r1", "Which day?".into(), false, Some(reference.clone()));
    experts.open("call_2", refunds());
    experts.recorded("call_2");
    experts.ask("call_2", "r2", "Which seat?".into(), false, None);
    // Shared admission can recognize an earlier presented occurrence before its live
    // question regains the foreground. It must not be asked again after the handoff.
    experts.reserve(
        reference.clone(),
        lk_agents_abi::ChatMessage::text(
            "human",
            lk_agents_abi::Role::User,
            "Friday",
            std::time::UNIX_EPOCH,
        ),
    );
    assert_eq!(experts.take_responses(floor(&tools)).len(), 1);
    assert!(experts.waits_for(&reference), "dispatch is not a delivery receipt");
    assert_eq!(experts.next(floor(&tools)), None, "a second question overtook the send");
    assert_eq!(experts.response_queued(&reference), [pending("r1")]);
    // The answered expert acknowledges with a silent working update.
    experts.progress("call_1", 1, String::new());
    assert_eq!(experts.next(floor(&tools)), Some(asked("call_2", "r2", "Which seat?")));
}

#[test]
fn a_late_speech_receipt_keeps_the_occurrence_it_actually_presented() {
    let tools = [refunds()];
    let mut experts = opened();
    let reference = |request: &str| InputRequestRef::RemoteTask {
        remote_id: "refunds".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            context_id: "conversation".into(),
            task_id: "refund".into(),
        },
        request_id: request.into(),
    };
    experts.ask("call_1", "r1", "Which email?".into(), false, Some(reference("input_1")));
    let Some(Presentation::Questions(questions)) = experts.next(floor(&tools)) else {
        panic!("the first question was not offered");
    };
    experts.presenting(SpeechId(1), questions);

    experts.ask("call_1", "r2", "Which address?".into(), false, Some(reference("input_2")));
    let heard = experts.delivered(SpeechId(1));
    assert_eq!(experts.reference(&heard[0]), Some(&reference("input_1")));
    let Some(Presentation::Questions(questions)) = experts.next(floor(&tools)) else {
        panic!("the replacement was not offered");
    };
    experts.presenting(SpeechId(2), questions);
    let heard = experts.delivered(SpeechId(2));
    assert_eq!(experts.reference(&heard[0]), Some(&reference("input_2")));
    assert!(experts.delivered(SpeechId(2)).is_empty());
}

#[test]
fn an_admitted_response_waits_for_its_remote_tool_and_cannot_answer_a_newer_request() {
    let mut experts = opened();
    let reference = |request: &str| InputRequestRef::RemoteTask {
        remote_id: "refunds".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            context_id: "conversation".into(),
            task_id: "refund".into(),
        },
        request_id: request.into(),
    };
    let message = lk_agents_abi::ChatMessage::text(
        "human",
        lk_agents_abi::Role::User,
        "Friday",
        std::time::UNIX_EPOCH,
    );
    experts.ask("call_1", "r1", "Which date?".into(), false, Some(reference("input_1")));
    experts.next(floor(&[refunds()]));
    experts.observe(floor(&[]));
    experts.reserve(reference("input_1"), message.clone());
    assert!(experts.take_responses(floor(&[])).is_empty());
    let mut restored: Experts =
        serde_json::from_value(serde_json::to_value(&experts).unwrap()).unwrap();
    restored.reserve(reference("input_1"), message.clone());
    assert!(restored.take_responses(floor(&[refunds()])).is_empty());
    let mut replacement = refunds();
    replacement.remote_scope = Some(1);
    assert!(experts.take_responses(floor(&[replacement])).is_empty());
    assert!(!experts.forwarding(&reference("input_1")));
    let mut renamed = refunds();
    renamed.name = "another_name".into();
    assert_eq!(
        experts.take_responses(floor(&[renamed])),
        [(reference("input_1"), message.clone())]
    );
    assert!(experts.forwarding(&reference("input_1")));
    assert!(experts.take_responses(floor(&[refunds()])).is_empty());
    experts.answer(&pending("r1")).unwrap();
    assert!(experts.take_responses(floor(&[refunds()])).is_empty());
    experts.ask("call_1", "r2", "Which address?".into(), false, Some(reference("input_2")));
    experts.reserve(reference("input_1"), message);
    assert!(experts.take_responses(floor(&[refunds()])).is_empty());
    assert!(experts.answer(&pending("r1")).is_err());
}

#[test]
fn an_unspoken_question_is_available_for_representing() {
    let tools = [refunds()];
    let mut experts = opened();
    assert!(ask(&mut experts, "r1"));
    let Some(Presentation::Questions(questions)) = experts.next(floor(&tools)) else {
        panic!("the question was not offered");
    };
    experts.presenting(SpeechId(1), questions);
    experts.presentation_ended(SpeechId(1), true);
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
}

#[test]
fn a_silent_standalone_question_waits_for_the_next_turn() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    let Some(Presentation::Questions(questions)) = experts.next(floor(&tools)) else {
        panic!("expected a question");
    };
    experts.presenting(SpeechId(1), questions);
    experts.presentation_ended(SpeechId(1), false);
    assert_eq!(experts.next(floor(&tools)), None);
    assert!(experts.collect(floor(&tools)).is_empty());
    let retry = experts.for_turn(floor(&tools), |_| true);
    assert_eq!(question("r1"), Presentation::Questions(retry));
}

#[test]
fn a_tool_follow_up_drops_a_replaced_question_without_consuming_its_replacement() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    let pending = experts.for_turn(floor(&tools), |_| true);
    experts.presenting(SpeechId(1), pending);
    experts.person_turn();
    experts.ask("call_1", "r2", "Which address?".into(), false, None);
    experts.retain_unanswered(SpeechId(1));
    assert!(experts.questions(SpeechId(1)).is_empty());
    assert!(experts.delivered(SpeechId(1)).is_empty());
    assert_eq!(experts.next(floor(&tools)), Some(asked("call_1", "r2", "Which address?")));
}

#[test]
fn progress_waits_for_its_call_and_the_floor_and_superseded_progress_is_coalesced() {
    let tools = [refunds()];
    let mut experts = unrecorded();
    assert!(experts.progress("call_1", 1, "Looking up the booking".into()));
    assert!(experts.progress("call_1", 2, "Refund approved, issuing it".into()));
    assert_eq!(experts.next(floor(&tools)), None, "the call has no output on the record");
    experts.recorded("call_1");
    let busy = Floor { free: false, ..floor(&tools) };
    assert_eq!(experts.next(busy), None);
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Progress(vec![Update {
            output_id: "call_1".into(),
            text: "Refund approved, issuing it".into()
        }]))
    );
    assert_eq!(experts.next(floor(&tools)), None);
}

#[test]
fn events_reach_only_an_agent_exposing_the_configured_remote_tool() {
    let mut experts = opened();
    assert!(experts.progress("call_1", 1, "Working on it".into()));
    // The same model-visible name on another endpoint is not this expert's tool.
    let lookalike = [ExpertTool::remote("https://elsewhere/agents/refunds", "refunds", Some(0))];
    assert_eq!(experts.next(floor(&lookalike)), None);
    assert_eq!(experts.next(floor(&[])), None);
    // A different configured agent exposing the same remote tool presents it.
    let replacement =
        [ExpertTool::remote("https://back.office/agents/refunds", "refunds", Some(0))];
    assert!(matches!(experts.next(floor(&replacement)), Some(Presentation::Progress(_))));
}

#[test]
fn a_question_owns_the_reply_destination_and_takes_exactly_one_answer() {
    let tools = [refunds()];
    let mut experts = opened();
    assert_eq!(experts.collect(floor(&tools)), []);
    assert!(ask(&mut experts, "r1"));
    // Recorded before it is presented: nothing to forward until it is asked.
    assert_eq!(experts.collect(floor(&tools)), []);
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
    assert_eq!(experts.collect(floor(&tools)), [pending("r1")]);
    assert_eq!(experts.answer(&pending("r1")), Ok(()));
    assert_eq!(experts.answer(&pending("r1")), Err(Stale));
    assert_eq!(experts.collect(floor(&tools)), []);
}

#[test]
fn a_voice_task_owns_the_interaction_and_the_question_is_presented_again_after_it() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    experts.next(floor(&tools));
    let task = Floor { task: true, ..floor(&tools) };
    assert!(experts.progress("call_1", 1, "Still working".into()));
    assert_eq!(experts.collect(task), []);
    assert_eq!(experts.next(task), None);
    // The task returned its caller: the same request is restored, then answered.
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
    assert_eq!(experts.collect(floor(&tools)), [pending("r1")]);
}

#[test]
fn a_question_asked_before_switching_to_an_agent_without_its_tool_is_suspended() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    experts.next(floor(&tools));
    // The replacement cannot interact with the expert: its turns are not forwarded.
    experts.observe(floor(&[]));
    assert_eq!(experts.collect(floor(&[])), []);
    // Back to an eligible agent: the question is re-presented before any answer is forwarded.
    assert_eq!(experts.collect(floor(&tools)), []);
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
    assert_eq!(experts.collect(floor(&tools)), [pending("r1")]);
}

#[test]
fn duplicate_events_are_never_presented_twice_nor_resolve_the_call_twice() {
    let tools = [refunds()];
    let mut experts = unrecorded();
    assert!(!experts.open("call_1", refunds()));
    assert!(experts.progress("call_1", 1, "Working".into()));
    experts.next(floor(&tools));
    assert!(!experts.progress("call_1", 1, "Working".into()));
    ask(&mut experts, "r1");
    assert!(!ask(&mut experts, "r1"));
    let done = ToolOutcome::Value {
        text: "Refunded".into(),
        reply_required: true,
        verbatim: false,
        more: None,
    };
    assert!(experts.outcome("call_1", done.clone()));
    assert!(!experts.outcome("call_1", done.clone()));
    assert!(!experts.outcome("call_9", done.clone()));
    experts.recorded("call_1");
    assert_eq!(experts.pending_output("call_1", "working"), Some(done));
    assert_eq!(experts.pending_output("call_1", "working"), None);
}

#[test]
fn an_ended_task_is_shown_once_its_result_is_on_the_record_and_said_if_exact() {
    for verbatim in [false, true] {
        let tools = [refunds()];
        let mut experts = opened();
        experts.recorded("call_1");
        assert_eq!(experts.ended_task("call_1", floor(&tools)), None, "it still runs");
        let text = "Refunded".into();
        experts.outcome(
            "call_1",
            ToolOutcome::Value { text, reply_required: true, verbatim, more: None },
        );
        assert_eq!(experts.ended_task("call_1", floor(&tools)), None, "its output is not written");
        experts.pending_output("call_1", "working");
        if verbatim {
            assert_eq!(experts.ended_task("call_1", floor(&tools)), None, "it is not said yet");
            assert_eq!(
                experts.next(floor(&tools)),
                Some(Presentation::Verbatim("Refunded".into()))
            );
        }
        assert_eq!(experts.ended_task("call_1", floor(&tools)), Some((1, &tools[0])));
        assert_eq!(experts.ended_task("call_1", floor(&[])), None, "this agent has no such tool");
        experts.open("call_2", refunds());
        assert_eq!(experts.ended_task("call_1", floor(&tools)), None, "other work still runs");
    }
}

#[test]
fn a_settled_or_superseded_question_cannot_receive_a_late_answer() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    experts.next(floor(&tools));
    // The expert asks again: the first question can no longer be answered.
    assert!(ask(&mut experts, "r2"));
    assert_eq!(experts.answer(&pending("r1")), Err(Stale));
    experts.next(floor(&tools));
    // The application cancels: the pending question goes with it, and nothing is presented.
    assert!(experts.cancel("call_1"));
    assert_eq!(experts.answer(&pending("r2")), Err(Stale));
    assert!(!experts.outcome("call_1", ToolOutcome::Cancelled));
    assert_eq!(experts.next(floor(&tools)), None);
}

#[test]
fn a_checkpointed_response_retires_only_its_exact_question_even_after_agent_switches() {
    use lk_agents_abi::delegation::remote::RemoteTaskRef;
    use lk_agents_abi::session::InputRequestRef;
    let tools = [refunds()];
    let mut experts = opened();
    let reference = InputRequestRef::RemoteTask {
        remote_id: "refunds".into(),
        task: RemoteTaskRef { context_id: "trip".into(), task_id: "refund".into() },
        request_id: "refund/input_1".into(),
    };
    assert!(experts.ask("call_1", "r1", "Which booking?".into(), false, Some(reference.clone())));
    experts.next(floor(&tools));
    let mut stale = reference.clone();
    let InputRequestRef::RemoteTask { request_id, .. } = &mut stale else { unreachable!() };
    *request_id = "refund/input_0".into();
    assert!(experts.response_queued(&stale).is_empty());
    assert_eq!(experts.collect(floor(&tools)), [pending("r1")]);
    assert_eq!(experts.response_queued(&reference), [pending("r1")]);
    experts.observe(floor(&[]));
    assert_eq!(
        experts.next(floor(&tools)),
        None,
        "an admitted response cannot prompt its old question again"
    );
    assert!(experts.ask("call_1", "r2", "What budget?".into(), false, Some(stale)));
    assert!(
        experts.response_queued(&reference).is_empty(),
        "a late admission cannot retire a replacement question"
    );
    assert_eq!(experts.next(floor(&tools)), Some(asked("call_1", "r2", "What budget?")));
}

#[test]
fn retained_records_restore_without_presenting_a_delivered_occurrence_again() {
    let tools = [refunds()];
    let mut experts = opened();
    experts.progress("call_1", 1, "Working".into());
    experts.next(floor(&tools));
    ask(&mut experts, "r1");
    let saved = serde_json::to_value(&experts).unwrap();
    let mut restored: Experts = serde_json::from_value(saved).unwrap();
    // A replayed delivery after the restore is a duplicate; the queued question is presented once.
    assert!(!restored.progress("call_1", 1, "Working".into()));
    assert!(!ask(&mut restored, "r1"));
    assert_eq!(restored.next(floor(&tools)), Some(question("r1")));
    assert_eq!(restored.next(floor(&tools)), None);
}

/// The newest call is saved, and a record saved without it keeps the outcome on its first call.
#[test]
fn a_saved_record_keeps_its_newest_call() {
    let mut experts = opened();
    experts.forwarded("call_1", "call_2".into());
    let mut saved = serde_json::to_value(&experts).unwrap();
    for outcome_on in ["call_2", "call_1"] {
        let mut restored: Experts = serde_json::from_value(saved.clone()).unwrap();
        restored.outcome("call_1", ToolOutcome::Failed("Refund declined".into()));
        assert_eq!(restored.written_on("call_1").0, outcome_on);
        saved["delegations"]["call_1"].as_object_mut().unwrap().remove("newest");
    }
}

#[test]
fn an_outcome_resolves_the_originating_call_only_once_its_pending_output_is_recorded() {
    let tools = [refunds()];
    let mut experts = unrecorded();
    experts.outcome("call_1", ToolOutcome::Failed("Refund declined".into()));
    assert_eq!(experts.next(floor(&tools)), None);
    assert_eq!(experts.pending_output("call_1", "working"), None);
    assert!(experts.recorded("call_1").is_some());
    assert_eq!(
        experts.pending_output("call_1", "working"),
        Some(ToolOutcome::Failed("Refund declined".into()))
    );
    assert!(experts.recorded("call_1").is_none());
    assert_eq!(experts.next(floor(&tools)), None, "the deferred tool reply tells it");
}

#[test]
fn exact_outputs_keep_order_and_receipts_when_later_progress_and_results_overtake_announcements() {
    use crate::agent_session::{RequestId, SpeechCall};
    let tools = [refunds()];
    let mut experts = unrecorded();
    let first = SpeechCall { id: RequestId(50), speech: SpeechId(50) };
    let second = SpeechCall { id: RequestId(51), speech: SpeechId(51) };
    assert!(experts.exact("call_1", 1, "Reference ABC.".into(), Some(first.clone())));
    for occurrence in 2..12 {
        assert!(experts.progress("call_1", occurrence, format!("obsolete progress {occurrence}")));
    }
    assert!(experts.exact("call_1", 12, "Refund confirmed.".into(), Some(second.clone())));
    assert!(ask(&mut experts, "question"));
    let done = ToolOutcome::Value {
        text: "The business task completed.".into(),
        reply_required: true,
        verbatim: false,
        more: None,
    };
    assert!(experts.outcome("call_1", done));
    assert_eq!(experts.next(floor(&tools)), None, "source ownership is not recorded yet");
    experts.recorded("call_1");
    assert_eq!(
        experts.next(floor(&[])),
        None,
        "an unrelated agent cannot present exact expert output"
    );
    assert_eq!(
        experts.next(Floor { tools: &tools, free: true, task: true }),
        None,
        "a foreground VoiceTask keeps its floor"
    );
    for (text, call) in [("Reference ABC.", first), ("Refund confirmed.", second)] {
        assert_eq!(
            experts.next(floor(&tools)),
            Some(Presentation::Exact {
                output_id: "call_1".into(),
                text: text.into(),
                call: Some(call),
            })
        );
    }
    assert_eq!(experts.next(floor(&tools)), None, "an exact output cannot be presented twice");
}

#[test]
fn stable_remote_identity_reaches_a_replacement_agent_after_its_model_tool_is_renamed() {
    let mut experts = Experts::default();
    experts.open("original", ExpertTool::remote("flights-primary", "old_flight_tool", Some(0)));
    experts.recorded("original");
    assert!(experts.progress("original", 1, "Still searching".into()));
    let other_config = [ExpertTool::remote("flights-backup", "old_flight_tool", Some(0))];
    assert_eq!(experts.next(floor(&other_config)), None);
    let replacement = [ExpertTool::remote("flights-primary", "search_flights", Some(0))];
    assert!(matches!(experts.next(floor(&replacement)), Some(Presentation::Progress(_))));
}

#[test]
fn remote_ids_cannot_alias_local_agent_tool_identity() {
    let mut experts = Experts::default();
    experts.open("local-output", ExpertTool::local("helper", "help"));
    experts.recorded("local-output");
    assert!(experts.progress("local-output", 1, "Local work".into()));
    let remote_lookalike = [ExpertTool::remote("agent:helper", "help", Some(0))];
    assert_eq!(experts.next(floor(&remote_lookalike)), None);
    let local = [ExpertTool::local("helper", "help")];
    assert!(matches!(experts.next(floor(&local)), Some(Presentation::Progress(_))));
}

#[test]
fn a_refused_verbatim_question_keeps_its_reference_and_retries_the_same_occurrence() {
    let tools = [refunds()];
    let mut experts = opened();
    let reference =
        InputRequestRef::Agent { agent_id: "root".into(), request_id: "native-question".into() };
    assert!(experts.ask(
        "call_1",
        "r1",
        "Confirm the exact action?".into(),
        true,
        Some(reference.clone())
    ));
    let first = experts.next(floor(&tools)).unwrap();
    let request = pending("r1");
    let Presentation::Questions(questions) = &first else { panic!("expected a question") };
    experts.defer_question(&questions[0], true);
    assert_eq!(experts.reference(&request), Some(&reference));
    assert!(experts.waits_for(&reference));
    assert!(
        experts.collect(floor(&tools)).is_empty(),
        "an unheard question cannot own the next reply"
    );
    let second = experts.next(floor(&tools)).unwrap();
    assert_eq!(first, second, "retry preserves exact source and question identity");
    assert_eq!(experts.reference(&request), Some(&reference));
}

fn exports() -> ExpertTool {
    ExpertTool::remote("https://back.office/agents/exports", "exports", Some(0))
}

fn export_question(output_id: &str, request_id: &str, question: &str) -> Question {
    Question {
        output_id: output_id.into(),
        request_id: request_id.into(),
        question: question.into(),
        verbatim: false,
    }
}

fn exports_pending(output_id: &str, request_id: &str) -> PendingRequest {
    PendingRequest { output_id: output_id.into(), request_id: request_id.into() }
}

/// Two exports are started; each asks before the frontend gets the floor.
fn two_exports_asking(sales: &str, stock: &str) -> Experts {
    let mut experts = Experts::default();
    experts.open("sales", exports());
    experts.open("stock", exports());
    experts.recorded("sales");
    experts.recorded("stock");
    experts.ask("sales", "s1", sales.into(), false, None);
    experts.ask("stock", "k1", stock.into(), false, None);
    experts
}

#[test]
fn questions_waiting_together_are_asked_together_and_each_takes_a_reply() {
    let tools = [exports()];
    let mut experts = two_exports_asking("Normal or high priority?", "Normal or high priority?");
    // The frontend asks both at the first opportunity: neither waits on the other's answer,
    // so the person's "high" has two candidates and response routing can ask which one.
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![
            export_question("sales", "s1", "Normal or high priority?"),
            export_question("stock", "k1", "Normal or high priority?"),
        ]))
    );
    assert_eq!(
        experts.collect(floor(&tools)),
        [exports_pending("sales", "s1"), exports_pending("stock", "k1")]
    );
    assert_eq!(experts.next(floor(&tools)), None, "an asked question is not asked again");
}

#[test]
fn a_partial_answer_leaves_the_other_question_open_without_asking_it_again() {
    let tools = [exports()];
    let mut experts = two_exports_asking("Normal or high priority?", "Which quarter?");
    experts.next(floor(&tools));
    // "High" was routed to the sales export only.
    experts.person_turn();
    experts.answer(&exports_pending("sales", "s1")).unwrap();
    assert_eq!(experts.collect(floor(&tools)), [exports_pending("stock", "k1")]);
    assert_eq!(experts.next(floor(&tools)), None, "the open quarter question is not repeated");
    // Then "Q3" answers the stock export.
    experts.answer(&exports_pending("stock", "k1")).unwrap();
    assert_eq!(experts.collect(floor(&tools)), []);
}

#[test]
fn a_question_arriving_while_another_is_open_is_asked_at_the_next_free_floor() {
    let tools = [exports()];
    let mut experts = Experts::default();
    experts.open("sales", exports());
    experts.open("stock", exports());
    experts.recorded("sales");
    experts.recorded("stock");
    experts.ask("sales", "s1", "Normal or high priority?".into(), false, None);
    experts.next(floor(&tools));
    experts.ask("stock", "k1", "Which quarter?".into(), false, None);
    let busy = Floor { free: false, ..floor(&tools) };
    assert_eq!(experts.next(busy), None, "a question still waits for the floor");
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question("stock", "k1", "Which quarter?")])),
        "an unanswered question does not hold back another task's question"
    );
    assert_eq!(
        experts.collect(floor(&tools)),
        [exports_pending("sales", "s1"), exports_pending("stock", "k1")]
    );
}

#[test]
fn an_unheard_group_is_offered_again_together_and_its_receipt_presents_each_source() {
    let tools = [exports()];
    let reference = |request: &str| InputRequestRef::Agent {
        agent_id: "desk".into(),
        request_id: request.into(),
    };
    let mut experts = Experts::default();
    experts.open("sales", exports());
    experts.open("stock", exports());
    experts.recorded("sales");
    experts.recorded("stock");
    experts.ask("sales", "s1", "Normal or high priority?".into(), false, Some(reference("s")));
    experts.ask("stock", "k1", "Which quarter?".into(), false, Some(reference("k")));
    let group = experts.next(floor(&tools));
    let Some(Presentation::Questions(both)) = group.clone() else { panic!("expected questions") };
    experts.presenting(SpeechId(1), both.clone());
    experts.presentation_ended(SpeechId(1), true);
    assert_eq!(experts.collect(floor(&tools)), [], "unheard questions take no reply");
    assert_eq!(experts.next(floor(&tools)), group);
    experts.presenting(SpeechId(2), both);
    let heard = experts.delivered(SpeechId(2));
    assert_eq!(experts.reference(&heard[0]), Some(&reference("s")));
    assert_eq!(experts.reference(&heard[1]), Some(&reference("k")));
}

#[test]
fn a_verbatim_question_is_asked_alone_and_word_for_word() {
    let tools = [exports()];
    let mut experts = Experts::default();
    experts.open("sales", exports());
    experts.open("stock", exports());
    experts.recorded("sales");
    experts.recorded("stock");
    experts.ask("sales", "s1", "Say CONFIRM to export.".into(), true, None);
    experts.ask("stock", "k1", "Which quarter?".into(), false, None);
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![Question {
            verbatim: true,
            ..export_question("sales", "s1", "Say CONFIRM to export.")
        }]))
    );
    experts.person_turn();
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question("stock", "k1", "Which quarter?")]))
    );
}

#[test]
fn a_burst_of_progress_across_tasks_is_one_summary_behind_exact_output() {
    let tools = [exports()];
    let mut experts = Experts::default();
    experts.open("sales", exports());
    experts.open("stock", exports());
    experts.progress("sales", 1, "Collecting rows".into());
    experts.exact("stock", 1, "Reference 42.".into(), None);
    experts.progress("stock", 2, "Collecting stock".into());
    experts.progress("sales", 2, "Rendering the PDF".into());
    experts.recorded("sales");
    experts.recorded("stock");
    // The stock update waits behind its own exact output; the sales updates coalesce.
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Progress(vec![Update {
            output_id: "sales".into(),
            text: "Rendering the PDF".into()
        }]))
    );
    assert!(matches!(experts.next(floor(&tools)), Some(Presentation::Exact { .. })));
    experts.progress("sales", 3, "Uploading".into());
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Progress(vec![
            Update { output_id: "stock".into(), text: "Collecting stock".into() },
            Update { output_id: "sales".into(), text: "Uploading".into() },
        ]))
    );
}

fn value(text: &str) -> ToolOutcome {
    ToolOutcome::Value { text: text.into(), reply_required: true, verbatim: false, more: None }
}

/// `count` exports tasks, each started and recorded by one frontend turn.
fn exports_running(count: usize) -> Experts {
    let mut experts = Experts::default();
    for task in 0..count {
        let id = format!("export_{task}");
        experts.open(&id, exports());
        experts.recorded(&id);
    }
    experts
}

#[test]
fn failed_question_audio_waits_for_a_new_output_but_interruptions_do_not() {
    let tools = [refunds()];
    let mut experts = opened();
    ask(&mut experts, "r1");
    for n in 1..=4 {
        let Some(Presentation::Questions(questions)) = experts.next(floor(&tools)) else {
            panic!("expected the unheard question");
        };
        experts.presenting(SpeechId(n), questions);
        if n > 2 {
            experts.output_failed(SpeechId(n));
        }
        experts.presentation_ended(SpeechId(n), true);
    }
    assert_eq!(experts.next(floor(&tools)), None);
    experts.output_replaced();
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
}

#[test]
fn a_result_is_offered_after_its_own_exact_text_by_an_agent_with_its_tool() {
    let tools = [exports()];
    let open = floor(&tools);
    let mut experts = exports_running(2);
    experts.exact("export_0", 1, "Reference 42.".into(), None);
    experts.outcome("export_0", value("Sales exported"));
    experts.outcome("export_1", value("Stock exported"));
    assert!(!experts.offers("export_0", open), "its exact text comes first");
    assert!(experts.offers("export_1", open));
    assert!(!experts.offers("export_1", floor(&[])), "the agent does not have its tool");
    assert!(matches!(experts.next(open), Some(Presentation::Exact { .. })));
    assert!(experts.offers("export_0", open));
}

#[test]
fn an_unheard_announcement_overtaken_by_a_question_is_withdrawn_and_others_keep_their_update() {
    let tools = [exports()];
    let mut experts = exports_running(2);
    experts.progress("export_0", 1, "Still collecting sales rows".into());
    experts.progress("export_1", 1, "Collecting stock".into());
    let Some(Presentation::Progress(updates)) = experts.next(floor(&tools)) else {
        panic!("progress is announced first");
    };
    experts.announcing(SpeechId(1), updates);
    // While that announcement is still being generated, export_0 asks.
    experts.ask("export_0", "q", "Which region?".into(), false, None);
    assert_eq!(experts.overtaken("export_0"), [SpeechId(1)]);
    assert_eq!(experts.overtaken("export_1"), [SpeechId(1)]);
    experts.withdraw_announcement(SpeechId(1));
    experts.presentation_ended(SpeechId(1), true);
    assert_eq!(
        experts.overtaken("export_0"),
        [],
        "a withdrawn announcement is not overtaken twice"
    );
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question("export_0", "q", "Which region?")])),
        "the stale progress is not spoken before or after the question"
    );
    // The stock update waits for the person's turn, then is announced once.
    assert_eq!(experts.next(floor(&tools)), None);
    experts.person_turn();
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Progress(vec![Update {
            output_id: "export_1".into(),
            text: "Collecting stock".into()
        }]))
    );
    assert_eq!(experts.next(floor(&tools)), None);
}

#[test]
fn an_unheard_announcement_overtaken_by_its_result_is_withdrawn() {
    let tools = [exports()];
    let mut experts = exports_running(1);
    experts.progress("export_0", 1, "Still rendering".into());
    let Some(Presentation::Progress(updates)) = experts.next(floor(&tools)) else {
        panic!("progress is announced first");
    };
    experts.announcing(SpeechId(1), updates);
    experts.outcome("export_0", value("Exported"));
    assert_eq!(experts.overtaken("export_0"), [SpeechId(1)]);
    experts.withdraw_announcement(SpeechId(1));
    experts.presentation_ended(SpeechId(1), true);
    assert_eq!(experts.next(floor(&tools)), None, "the finished task's progress is not re-queued");
}

fn expert(name: &str) -> ExpertTool {
    ExpertTool::remote(&format!("https://back.office/agents/{name}"), name, Some(0))
}

fn trip_question(output_id: &str, question: &str) -> Question {
    export_question(output_id, &format!("{output_id}_q"), question)
}

fn trip_pending(output_id: &str) -> PendingRequest {
    exports_pending(output_id, &format!("{output_id}_q"))
}

/// Flights, payments and two hotel searches each ask before the frontend gets the floor.
fn five_questions() -> (Vec<ExpertTool>, Experts) {
    let tools = vec![expert("flights"), expert("hotels"), expert("payments"), expert("cars")];
    let mut experts = Experts::default();
    for (output_id, tool, question) in [
        ("flight", "flights", "What date would you like to fly?"),
        ("hotel", "hotels", "What is your nightly budget?"),
        ("payment", "payments", "Should I charge the card on file?"),
        ("hotel_2", "hotels", "How many rooms?"),
        ("car", "cars", "Which car size?"),
    ] {
        experts.open(output_id, expert(tool));
        experts.recorded(output_id);
        experts.ask(output_id, &format!("{output_id}_q"), question.into(), false, None);
    }
    (tools, experts)
}

#[test]
fn five_waiting_questions_are_paced_one_expert_at_a_time_in_arrival_order() {
    let (tools, mut experts) = five_questions();
    let open = floor(&tools);
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![trip_question(
            "flight",
            "What date would you like to fly?"
        )])),
        "unrelated questions are not one utterance"
    );
    assert_eq!(experts.next(open), None, "the person gets a chance to answer first");
    experts.person_turn();
    experts.answer(&trip_pending("flight")).unwrap();
    experts.outcome("flight", value("Done"));
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![
            trip_question("hotel", "What is your nightly budget?"),
            trip_question("hotel_2", "How many rooms?"),
        ])),
        "the same expert's questions are asked together"
    );
    experts.person_turn();
    experts.answer(&trip_pending("hotel")).unwrap();
    experts.outcome("hotel", value("Done"));
    experts.answer(&trip_pending("hotel_2")).unwrap();
    experts.outcome("hotel_2", value("Done"));
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![trip_question(
            "payment",
            "Should I charge the card on file?"
        )]))
    );
    experts.person_turn();
    experts.answer(&trip_pending("payment")).unwrap();
    experts.outcome("payment", value("Done"));
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![trip_question("car", "Which car size?")]))
    );
}

#[test]
fn the_person_hears_at_most_two_questions_before_their_turn() {
    let tools = [exports()];
    let mut experts = exports_running(3);
    for task in 0..3 {
        let id = format!("export_{task}");
        experts.ask(&id, "q", format!("Format for export {task}?"), false, None);
    }
    let Some(Presentation::Questions(first)) = experts.next(floor(&tools)) else {
        panic!("questions are asked");
    };
    assert_eq!(first.len(), 2);
    assert_eq!(experts.next(floor(&tools)), None, "the third waits for the person's turn");
    experts.person_turn();
    for q in &first {
        experts.answer(&exports_pending(&q.output_id, "q")).unwrap();
        experts.outcome(&q.output_id, value("Exported"));
    }
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question(
            "export_2",
            "q",
            "Format for export 2?"
        )]))
    );
}

#[test]
fn a_late_question_of_the_same_expert_follows_only_within_the_turns_two_questions() {
    let tools = [exports()];
    let mut experts = exports_running(3);
    experts.ask("export_0", "q", "Format for export 0?".into(), false, None);
    experts.next(floor(&tools));
    experts.ask("export_1", "q", "Format for export 1?".into(), false, None);
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question(
            "export_1",
            "q",
            "Format for export 1?"
        )]))
    );
    experts.ask("export_2", "q", "Format for export 2?".into(), false, None);
    assert_eq!(experts.next(floor(&tools)), None, "a third question waits for the person");
}

#[test]
fn a_late_verbatim_question_waits_for_the_persons_turn() {
    let tools = [exports()];
    let open = floor(&tools);
    let mut experts = exports_running(2);
    experts.ask("export_0", "q", "Which region?".into(), false, None);
    assert_eq!(experts.next(open), Some(asked("export_0", "q", "Which region?")));

    experts.ask("export_1", "confirm", "Confirm export?".into(), true, None);
    assert_eq!(experts.next(open), None, "the idle loop must yield to the person");

    experts.person_turn();
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![Question {
            verbatim: true,
            ..export_question("export_1", "confirm", "Confirm export?")
        }]))
    );
}

#[test]
fn a_passed_verbatim_question_waits_for_a_turn_after_the_next_prompt() {
    let tools = [exports()];
    let open = floor(&tools);
    let mut experts = exports_running(2);
    experts.ask("export_0", "confirm", "Confirm export?".into(), true, None);
    let first = experts.next(open).unwrap();
    experts.person_turn();
    experts.ask("export_1", "q", "Which region?".into(), false, None);
    assert_eq!(experts.next(open), Some(asked("export_1", "q", "Which region?")));
    assert_eq!(experts.next(open), None, "a due reminder must still be asked alone");
    experts.person_turn();
    assert_eq!(experts.next(open), Some(first));
}

#[test]
fn progress_waits_for_an_asked_question_and_never_joins_its_prompt() {
    let tools = [exports()];
    let mut experts = exports_running(2);
    experts.progress("export_1", 1, "Collecting stock".into());
    experts.ask("export_0", "q", "Which region?".into(), false, None);
    // The earlier progress is a presentation of its own, never added to a prompt.
    assert!(matches!(experts.next(floor(&tools)), Some(Presentation::Progress(_))));
    assert_eq!(
        experts.next(floor(&tools)),
        Some(Presentation::Questions(vec![export_question("export_0", "q", "Which region?")]))
    );
    experts.progress("export_1", 2, "Uploading stock".into());
    assert_eq!(experts.next(floor(&tools)), None, "routine progress waits for the person");
    experts.person_turn();
    assert!(matches!(experts.next(floor(&tools)), Some(Presentation::Progress(_))));
}

#[test]
fn an_answered_tasks_follow_up_goes_first_once_without_starving_the_others() {
    let tools = [expert("flights"), expert("hotels")];
    let open = floor(&tools);
    let mut experts = Experts::default();
    experts.open("flight", expert("flights"));
    experts.recorded("flight");
    experts.open("hotel", expert("hotels"));
    experts.recorded("hotel");
    experts.ask("flight", "f1", "What date?".into(), false, None);
    experts.ask("hotel", "h1", "What budget?".into(), false, None);
    let asks = |output_id: &str, request_id: &str, question: &str| {
        Some(Presentation::Questions(vec![export_question(output_id, request_id, question)]))
    };
    assert_eq!(experts.next(open), asks("flight", "f1", "What date?"));
    experts.person_turn();
    experts.answer(&exports_pending("flight", "f1")).unwrap();
    assert_eq!(experts.next(open), None, "the hotel waits until flights responds to the answer");
    // Flights asks a follow-up right after the answer: it goes ahead of the waiting hotel.
    experts.ask("flight", "f2", "Morning or evening?".into(), false, None);
    assert_eq!(experts.next(open), asks("flight", "f2", "Morning or evening?"));
    experts.person_turn();
    experts.answer(&exports_pending("flight", "f2")).unwrap();
    // A second follow-up in a row does not jump the line again.
    experts.ask("flight", "f3", "Window or aisle?".into(), false, None);
    assert_eq!(experts.next(open), asks("hotel", "h1", "What budget?"));
    experts.person_turn();
    experts.answer(&exports_pending("hotel", "h1")).unwrap();
    // The hotel task never responds; the person's next turn ends the wait.
    experts.person_turn();
    assert_eq!(experts.next(open), asks("flight", "f3", "Window or aisle?"));
}

#[test]
fn a_passed_question_stays_open_is_not_repeated_at_once_and_newer_tasks_do_not_starve_it() {
    let tools = [expert("flights"), expert("hotels"), expert("payments")];
    let open = floor(&tools);
    let mut experts = Experts::default();
    experts.open("flight", expert("flights"));
    experts.recorded("flight");
    experts.ask("flight", "flight_q", "What date would you like to fly?".into(), false, None);
    let flight =
        Presentation::Questions(vec![trip_question("flight", "What date would you like to fly?")]);
    assert_eq!(experts.next(open), Some(flight.clone()));
    // The person changes topic: the question is passed, not answered.
    experts.person_turn();
    assert_eq!(experts.next(open), None, "a passed question is not asked again at once");
    assert_eq!(experts.collect(open), [trip_pending("flight")], "it stays open for an answer");
    // Two newer tasks ask.
    experts.open("hotel", expert("hotels"));
    experts.recorded("hotel");
    experts.ask("hotel", "hotel_q", "What is your nightly budget?".into(), false, None);
    experts.open("payment", expert("payments"));
    experts.recorded("payment");
    experts.ask("payment", "payment_q", "Should I charge the card?".into(), false, None);
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![trip_question("hotel", "What is your nightly budget?")]))
    );
    experts.person_turn();
    experts.answer(&trip_pending("hotel")).unwrap();
    experts.outcome("hotel", value("Done"));
    // One prompt later the passed question is due again, ahead of the newer payment task.
    assert_eq!(experts.next(open), Some(flight));
    experts.person_turn();
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![trip_question("payment", "Should I charge the card?")]))
    );
    experts.person_turn();
    experts.answer(&trip_pending("payment")).unwrap();
    experts.outcome("payment", value("Done"));
    // Passed twice: open for an answer, but not asked a third time.
    assert_eq!(experts.next(open), None);
    assert_eq!(experts.collect(open), [trip_pending("flight")]);
    experts.answer(&trip_pending("flight")).unwrap();
    experts.outcome("flight", value("Done"));
    assert_eq!(experts.collect(open), []);
}

#[test]
fn a_silent_answered_task_holds_other_questions_only_until_its_window_passes() {
    let tools = [expert("flights"), expert("hotels")];
    let open = floor(&tools);
    let mut experts = Experts::default();
    experts.open("flight", expert("flights"));
    experts.recorded("flight");
    experts.open("hotel", expert("hotels"));
    experts.recorded("hotel");
    experts.ask("flight", "f1", "What date?".into(), false, None);
    experts.ask("hotel", "h1", "What budget?".into(), false, None);
    experts.next(open);
    experts.person_turn();
    experts.answer(&exports_pending("flight", "f1")).unwrap();
    assert_eq!(experts.next(open), None, "the hotel waits for the flight's follow-up");
    // The flight task stays silent past the window: the hotel question goes ahead.
    experts.follow_up_window_closed();
    assert_eq!(
        experts.next(open),
        Some(Presentation::Questions(vec![export_question("hotel", "h1", "What budget?")]))
    );
    // A late follow-up takes its place in line instead of jumping ahead.
    experts.person_turn();
    experts.open("car", expert("hotels"));
    experts.recorded("car");
    experts.ask("car", "c1", "Which car?".into(), false, None);
    experts.ask("flight", "f2", "Morning or evening?".into(), false, None);
    let Some(Presentation::Questions(next)) = experts.next(open) else {
        panic!("a question is asked");
    };
    assert_eq!(next[0].output_id, "car", "the late follow-up did not keep its head start");
}

#[test]
fn a_remote_question_names_the_task_that_asked_it() {
    let mut experts = opened();
    let reference = InputRequestRef::RemoteTask {
        remote_id: "refunds".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            context_id: "conversation".into(),
            task_id: "AT_refund-9".into(),
        },
        request_id: "input_1".into(),
    };
    experts.ask("call_1", "r1", "Which day?".into(), false, Some(reference));
    experts.open("call_2", refunds());
    experts.recorded("call_2");
    experts.ask("call_2", "r2", "Which seat?".into(), false, None);
    assert_eq!(experts.asking_task("call_1", "r1"), Some("AT_refund-9"));
    assert_eq!(experts.asking_task("call_2", "r2"), None, "a local question has no remote task");
}

#[test]
fn a_turn_and_an_idle_reply_share_delivery_and_ordering() {
    let tools = [exports()];
    let busy = Floor { free: false, ..floor(&tools) };
    let ids = |questions: &[Question]| -> Vec<_> {
        questions.iter().map(|q| q.output_id.clone()).collect()
    };
    let mut experts = exports_running(2);
    experts.ask("export_0", "region", "Which region?".into(), false, None);
    experts.ask("export_1", "format", "Which format?".into(), false, None);
    let questions = experts.for_turn(busy, |id| id != "export_1");
    assert_eq!(ids(&questions), ["export_0"]);
    experts.presenting(SpeechId(1), questions);
    experts.person_turn();
    experts.presentation_ended(SpeechId(1), true);
    assert_eq!(experts.next(busy), None);
    assert_eq!(experts.next(floor(&[refunds()])), None);
    assert_eq!(experts.next(Floor { task: true, ..floor(&tools) }), None);
    let retry = experts.for_turn(busy, |_| true);
    assert_eq!(ids(&retry), ["export_0", "export_1"]);
    experts.presenting(SpeechId(2), retry);
    experts.person_turn();
    assert_eq!(experts.delivered(SpeechId(2)).len(), 2);
    experts.presentation_ended(SpeechId(2), true);
    assert!(experts.for_turn(busy, |_| true).is_empty());
    assert_eq!(experts.next(floor(&tools)), None);
}

#[test]
fn ordered_output_and_verbatim_questions_stay_on_the_idle_floor() {
    let tools = [exports()];
    let mut experts = exports_running(2);
    experts.exact("export_0", 1, "Reference".into(), None);
    experts.ask("export_1", "q", "Confirm?".into(), true, None);
    assert!(experts.for_turn(floor(&tools), |_| true).is_empty());
    assert!(matches!(experts.next(floor(&tools)), Some(Presentation::Exact { .. })));
    assert!(matches!(experts.next(floor(&tools)), Some(Presentation::Questions(_))));
}

#[test]
fn a_question_waits_for_the_tool_output_that_will_carry_it() {
    let tools = [refunds()];
    let mut experts = unrecorded();
    ask(&mut experts, "r1");
    assert_eq!(experts.next(floor(&tools)), None);
    experts.recorded("call_1");
    assert_eq!(experts.next(floor(&tools)), Some(question("r1")));
}
