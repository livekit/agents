//! Ungated AMD (`gate_replies=False`, spec §17): no reply decisions, every machine stage handled
//! by the application, and, when the server detects turns, each final transcript a turn. Python:
//! the "Ungated AMD" region of `tests/test_amd.py` on `main`.

use super::harness::*;
use super::*;
use crate::amd::{DetachCancel, TurnEnd};
use serde_json::json;

fn ungated() -> AmdOptions {
    AmdOptions { gate_replies: false, ..AmdOptions::default() }
}

/// A run that heard at attach that the server detects turns, then started listening.
fn server_side(setup: AmdSetup) -> H {
    let mut h = H::with_setup(ungated(), setup);
    h.observe(AmdObservation::TurnDetection { server: true });
    h.busy(false);
    h.step(In::Callee(Callee::Answered));
    h
}

fn amd_stt() -> AmdSetup {
    AmdSetup { amd_stt: true, ..setup() }
}

/// The text the latest request classifies: its last user message, as the classifier reads it.
fn classified(h: &H) -> String {
    let request = h.requests().pop().expect("a classifier request");
    match request.history.last() {
        Some(ClassifierItem::User { transcript, .. }) => transcript.for_classifier(),
        other => panic!("the request ends with {other:?}, not its turn"),
    }
}

/// The classifier answers the latest request with `category`.
fn answer_latest(h: &mut H, category: Category) {
    let req = h.requests().pop().expect("a classifier request").req;
    h.respond(req, Ok(Classification { category, inference_duration: Duration::ZERO }));
}

fn reply_answers(h: &H) -> Vec<AmdAnswer> {
    h.answers()
        .into_iter()
        .filter(|a| matches!(a, AmdAnswer::ReplyDecided { .. } | AmdAnswer::InsertUserItem { .. }))
        .collect()
}

/// A run that heard the session's turn detection at attach, then started listening.
fn started(server: bool, setup: AmdSetup) -> H {
    let mut h = H::with_setup(ungated(), setup);
    h.observe(AmdObservation::TurnDetection { server });
    h.observe(AmdObservation::AgentBusy { busy: false, at: h.now });
    h.step(In::Callee(Callee::Answered));
    h
}

fn with_amd_stt(session_stt: bool) -> AmdSetup {
    AmdSetup { session_stt, amd_stt: true, ..setup() }
}

fn decided(h: &H) -> usize {
    (h.answers().iter()).filter(|a| matches!(a, AmdAnswer::ReplyDecided { .. })).count()
}

// ---- Completion (spec §17.4) ----

/// `uncertain` and `wait` keep the run active and the stage `uncertain`; the next `human`
/// completes it. Python: `test_ungated_amd_keeps_listening_until_a_human_or_a_machine`.
#[test]
fn test_ungated_amd_keeps_listening_until_a_human_or_a_machine() {
    for category in [Category::Uncertain, Category::Wait] {
        let mut h = H::started(ungated());
        h.turn("One moment.", category);
        assert_eq!(*h.amd.lifecycle(), Lifecycle::Active, "{category:?}");
        assert!(h.detaches().is_empty(), "{category:?}");
        let second = h.commit("Hello, who is this?");
        assert_eq!(h.request_for(second).stage, Stage::Uncertain, "{category:?}");
        assert_eq!(h.request_for(second).turn_id, 2);
        h.classify(second, Category::Human);
        let outcome = h.outcome();
        assert_eq!((outcome.category, outcome.reason), (Stage::Human, AmdReason::Finished));
        assert!(reply_answers(&h).is_empty(), "{category:?}: no decision for any turn");
    }
}

/// Every machine stage is the application's: the first `human` or machine prediction completes
/// the run as `finished` with that category, whatever the stage instructions are, and no menu
/// is extracted (spec §17.4). Gated AMD with the built-in instructions would stay in the machine
/// stage and reply.
#[test]
fn ungated_amd_completes_at_the_first_human_or_machine_prediction() {
    let none = AmdOptions {
        screening_instructions: None,
        voicemail_instructions: None,
        ivr_instructions: None,
        human_instructions: None,
        machine_silence_threshold: Duration::ZERO,
        ..ungated()
    };
    let cases = [
        (Category::Human, Stage::Human),
        (Category::MachineScreening, Stage::MachineScreening),
        (Category::MachineVm, Stage::MachineVm),
        (Category::MachineIvr, Stage::MachineIvr),
        (Category::MachineUnavailable, Stage::MachineUnavailable),
    ];
    for options in [ungated(), none] {
        for (category, stage) in cases {
            let mut h = H::started(options.clone());
            h.turn("Hi, you have reached the clinic.", category);
            assert_eq!(h.detaches().len(), 1, "{category:?}: completes at once");
            let outcome = h.outcome();
            assert_eq!((outcome.category, outcome.reason), (stage, AmdReason::Finished));
            assert_eq!(h.last_prediction().stage, stage);
            assert!(h.menu_requests().is_empty(), "{category:?}: no menu extraction");
            assert!(reply_answers(&h).is_empty(), "{category:?}: no decision, no user item");
        }
    }
}

/// The run decides no reply on any path: not for a turn committed before it listens, not for a
/// `wait` or `uncertain` turn, not for the turn that completes it; and it inserts no user item
/// on a realtime session. Instructions, DTMF and the silence hold never leave it.
#[test]
fn ungated_amd_sends_no_reply_decision_or_user_item() {
    let realtime = AmdSetup { insert_user_items: true, ..setup() };
    let mut h = H::with_setup(ungated(), realtime.clone());
    h.commit("hello?");
    h.busy(false);
    h.step(In::Callee(Callee::Answered));
    h.turn("Please hold.", Category::Wait);
    h.turn("Hello?", Category::Uncertain);
    h.turn("Please leave a message after the tone.", Category::MachineVm);
    h.finish();
    assert!(reply_answers(&h).is_empty(), "{:?}", h.answers());
}

/// The limits complete the run as usual (spec §17.4): three consecutive `uncertain` predictions,
/// with no decision on the way.
#[test]
fn the_limits_still_complete_ungated_amd() {
    let mut h = H::started(ungated());
    for text in ["Hello.", "Hi.", "Yes."] {
        h.turn(text, Category::Uncertain);
    }
    let outcome = h.outcome();
    assert_eq!(outcome.reason, AmdReason::MaxUncertainTurns);
    assert!(reply_answers(&h).is_empty());
}

#[test]
fn ungated_completion_cancels_no_speech() {
    for category in
        [Category::Human, Category::MachineVm, Category::MachineScreening, Category::MachineIvr]
    {
        let mut h = started(false, setup());
        let turn = h.turn("leave a message", category);
        assert_eq!(decided(&h), 0, "{category:?}: an ungated run decides no reply");
        let AmdAnswer::Detach { cancel, .. } = h.detach() else { unreachable!() };
        assert_eq!(cancel, DetachCancel::Keep, "{category:?}: completion cancels no speech");
        // no menu extraction and no voicemail tracking
        assert!(h.menu_requests().is_empty(), "{category:?}");
        h.ended(turn, TurnEnd::Replied);
        let outcome = h.outcome();
        assert_eq!(outcome.reason, AmdReason::Finished, "{category:?}");
        assert_eq!(outcome.category, category.stage().unwrap(), "{category:?}");
    }
}

#[test]
fn test_ungated_amd_ignores_an_agent_change_and_inserts_no_user_item() {
    let setup = AmdSetup { insert_user_items: true, ..setup() };
    let mut h = started(false, setup);
    let turn = h.commit_with(Commit { agent: "other".to_owned(), ..Commit::text("hello?") });
    h.classify(turn, Category::Uncertain);
    assert!(h.detaches().is_empty(), "an ungated run allows the agent to change");
    let inserted = h.answers().into_iter().any(|a| matches!(a, AmdAnswer::InsertUserItem { .. }));
    assert!(!inserted, "the session keeps its own words");
}

// ---- Turns with client-side turn detection (spec §17.3) ----

/// A session final ends no turn: the session's end of turn does, with the committed words, and
/// the session's and AMD's transcripts of a turn are paired as with the gate. Python:
/// `test_ungated_amd_takes_the_end_of_turn_of_the_session`,
/// `test_ungated_amd_pairs_the_session_and_amd_transcripts_of_a_turn`.
#[test]
fn test_ungated_amd_pairs_the_session_and_amd_transcripts_of_a_turn() {
    let mut h = H::started_with(ungated(), amd_stt());
    h.session_final("Hello.");
    h.advance(ms(2_000));
    assert!(h.requests().is_empty(), "a final ends no turn");
    let turn = h.commit("Hello.");
    h.advance(LATE_AMD_FINAL_WAIT - ms(100));
    h.amd_final("Hello?");
    let request = h.request_for(turn);
    assert_eq!(request.turn_id, 1);
    let text = classified(&h);
    let decoded: serde_json::Value = serde_json::from_str(&text).expect("the dual format");
    assert_eq!(decoded, json!({ "transcript_1": "Hello.", "transcript_2": "Hello?" }));
    h.classify(turn, Category::Uncertain);
    assert!(reply_answers(&h).is_empty(), "the session replied without a decision");
}

#[test]
fn test_ungated_amd_takes_a_manual_commit_without_session_stt() {
    let mut h = started(false, with_amd_stt(false));
    h.observe(AmdObservation::ManualCommit { at: h.now, interim: None });
    assert!(h.requests().is_empty(), "the turn waits for its AMD final");
    h.amd_final("Please leave a message.");
    let request = h.requests().pop().expect("the late AMD final classifies the turn");
    assert_eq!(user_turns(&request), [(1, "Please leave a message.".to_owned())]);
}

/// A realtime commit with session STT is a turn of the finals the run heard and the interim the
/// commit took, as `main`'s commit promotes the interim and ends the turn with it.
#[test]
fn a_manual_commit_with_session_stt_takes_its_interim() {
    let mut h = started(false, setup());
    h.session_final("Hello,");
    h.observe(AmdObservation::ManualCommit { at: h.now, interim: Some("who is this?".into()) });
    assert_eq!(classified(&h), "Hello, who is this?");
    assert_eq!(h.requests()[0].turn_id, 1);
}

/// With session STT, a commit that took no words is no turn, as `main`'s end of turn ends none:
/// it leaves the older turn's late-final wait and the speech it heard to the next turn.
#[test]
fn a_manual_commit_with_session_stt_and_no_words_is_no_turn() {
    let mut h = started(false, with_amd_stt(true));
    let first = h.commit("Hello.");
    let wait = h.armed(AmdTimer::LateFinal(first)).expect("the turn waits for its AMD final");
    h.speech_started(h.now);
    h.advance(ms(100));
    h.speech_ended(h.now);
    h.observe(AmdObservation::ManualCommit { at: h.now, interim: Some(String::new()) });
    assert!(h.requests().is_empty() && h.predictions().is_empty(), "no turn");
    h.amd_final("Hello?");
    assert!(h.now <= wait);
    let decoded: serde_json::Value = serde_json::from_str(&classified(&h)).expect("dual format");
    assert_eq!(decoded, json!({ "transcript_1": "Hello.", "transcript_2": "Hello?" }));
    answer_latest(&mut h, Category::Uncertain);
    h.session_final("Who is this?");
    h.observe(AmdObservation::ManualCommit { at: h.now, interim: Some(String::new()) });
    h.advance(LATE_AMD_FINAL_WAIT);
    let request = h.requests().pop().expect("the next commit with words is a turn");
    assert_eq!(request.turn_id, 2);
    assert_eq!(request.speech_duration, ms(100), "the speech the empty commit heard");
}

/// Empty turns committed while a request runs get its result in commit order, whether the
/// session names them or the run keys them itself from `OWN_TURNS`, as `main` sends them.
#[test]
fn reused_predictions_follow_the_commit_order() {
    let mut h = started(false, with_amd_stt(false));
    h.commit("");
    h.amd_final("Hello?");
    assert_eq!(h.requests().len(), 1, "the first turn is classified");
    h.observe(AmdObservation::ManualCommit { at: h.now, interim: None });
    h.commit("");
    h.advance(LATE_AMD_FINAL_WAIT);
    assert!(h.predictions().is_empty(), "the empty turns wait for the request");
    answer_latest(&mut h, Category::Uncertain);
    let order: Vec<_> = h.predictions().iter().map(|p| (p.turn_id, p.reason)).collect();
    let reused = AmdReason::Reused;
    assert_eq!(order, [(1, AmdReason::Prediction), (2, reused), (3, reused)]);
}

// ---- Turns with server-side turn detection (spec §17.3) ----

/// Each AMD final is a turn, classified at once and alone, though the session has an STT too; a
/// session final makes no turn beside it. Python:
/// `test_ungated_amd_classifies_each_final_without_client_side_turn_detection[amd_stt]`.
#[test]
fn each_amd_final_is_a_turn_when_the_server_detects_turns() {
    let mut h = server_side(amd_stt());
    let greeting = "Hi, you have reached Sam. Leave a message.";
    h.amd_final(greeting);
    assert_eq!(h.requests().len(), 1, "classified when it arrives");
    assert_eq!(classified(&h), greeting, "one transcript: AMD's alone");
    h.session_final(greeting);
    h.advance(ms(1_000));
    assert_eq!(h.requests().len(), 1, "the session final makes no turn");
    answer_latest(&mut h, Category::MachineVm);
    let prediction = h.last_prediction();
    assert_eq!((prediction.turn_id, prediction.category), (1, Category::MachineVm));
    let outcome = h.outcome();
    assert_eq!((outcome.category, outcome.reason), (Stage::MachineVm, AmdReason::Finished));
}

/// Without AMD STT, each session final is a turn: the session STT's, or the realtime model's
/// transcription, which the session reports alike. A blank final is none. Python:
/// `test_ungated_amd_classifies_each_final_without_client_side_turn_detection[model]`,
/// `test_ungated_amd_classifies_the_session_stt_final_without_model_transcription`.
#[test]
fn each_session_final_is_a_turn_without_amd_stt() {
    let mut h = server_side(setup());
    h.session_final("Hello?");
    assert_eq!(h.requests().len(), 1);
    assert_eq!(classified(&h), "Hello?");
    assert_eq!(h.requests()[0].turn_id, 1);
    answer_latest(&mut h, Category::Uncertain);
    h.session_final("Who is this?");
    assert_eq!(h.requests().len(), 2);
    assert_eq!(h.requests()[1].turn_id, 2);
    assert_eq!(classified(&h), "Who is this?");
    assert_eq!(h.reasons(), [(1, AmdReason::Prediction)]);
}

/// An end of turn, should one arrive while the server detects turns, ends no turn.
#[test]
fn an_end_of_turn_makes_no_turn_when_the_server_detects_turns() {
    let mut h = server_side(setup());
    h.commit("Hello?");
    h.advance(ms(1_000));
    assert!(h.requests().is_empty(), "only finals make turns");
}

/// After AMD's STT fails, the session finals are classified; one from before the failure is not
/// (spec §17.3, §6.3). Python: `test_ungated_amd_classifies_the_session_final_after_its_stt_fails`.
#[test]
fn after_amd_stt_fails_the_session_finals_are_turns() {
    let mut h = server_side(amd_stt());
    h.amd_final("Hello?");
    assert_eq!(classified(&h), "Hello?", "one transcript, though the session has an STT too");
    answer_latest(&mut h, Category::Uncertain);
    h.session_final("Are you there?");
    h.step(In::SttFailed);
    h.session_final("Who is this?");
    let request = h.requests().pop().expect("the session final is a turn");
    assert_eq!(request.turn_id, 2);
    assert_eq!(classified(&h), "Who is this?", "the final from before the failure is not");
}

/// A newer final cancels the request of the final before it (spec §18).
#[test]
fn a_newer_final_cancels_the_pending_request() {
    let mut h = server_side(amd_stt());
    h.amd_final("Hi,");
    h.amd_final("you have reached Sam.");
    assert_eq!(h.requests().len(), 2);
    assert_eq!(h.cancelled(), [h.requests()[0].req]);
}

/// A late AMD final goes to the turn that just ended, not to a turn of its own; the next final
/// is one (`AMDTranscriber` emits each final "except a late final that goes to a turn that
/// already ended"). Python: `test_the_transcriber_emits_a_final_only_for_the_open_turn`.
#[test]
fn test_the_transcriber_emits_a_final_only_for_the_open_turn() {
    let mut h = H::started_with(ungated(), amd_stt());
    let turn = h.commit("Sam Lee speaking.");
    h.observe(AmdObservation::TurnDetection { server: true });
    h.amd_final("Sam Lee speaking.");
    assert_eq!(h.requests().len(), 1, "the late final completes the ended turn's request");
    assert_eq!(h.request_for(turn).turn_id, 1);
    h.advance(ms(1_000));
    h.amd_final("Yes, that works.");
    assert_eq!(h.requests().len(), 2, "the next final is a turn");
    assert_eq!(h.requests()[1].turn_id, 2);
    assert_eq!(classified(&h), "Yes, that works.");
}

#[test]
fn test_ungated_amd_classifies_each_amd_final_with_server_side_turn_detection() {
    let mut h = started(true, with_amd_stt(true));
    // a session final is not classified while AMD's STT works
    h.session_final("hi");
    assert!(h.requests().is_empty());
    h.amd_final("You've reached Sam.");
    h.amd_final("Leave a message.");
    let requests = h.requests();
    assert_eq!(requests.len(), 2, "each AMD final is a turn");
    // AMD entered with server-side detection: one transcript, AMD's
    assert_eq!(
        user_turns(&requests[1]),
        [(1, "You've reached Sam.".to_owned()), (2, "Leave a message.".to_owned())]
    );
    assert!(requests[1].turn.0 > OWN_TURNS, "a turn the session does not name");
    assert_eq!(h.cancelled(), [requests[0].req], "a newer final cancels the older request");
    // an end of turn is not a turn with server-side detection
    h.commit("Leave a message.");
    assert_eq!(h.requests().len(), 2);
    h.classify(requests[1].turn, Category::MachineVm);
    assert_eq!(h.outcome().category, Stage::MachineVm);
}

// ---- The server's turn detection is read live (spec §17.3) ----

/// When the session reports that the server now detects turns, a session final that waited for
/// an end of turn joins the first turn after the switch. Python:
/// `test_ungated_amd_follows_a_handoff_to_another_turn_detection`. v2.0 refuses a handoff that
/// changes the realtime model's detection, so the machine is driven with the session's report.
#[test]
fn test_ungated_amd_follows_a_handoff_to_another_turn_detection() {
    // The session reports at attach that this agent's turns end at the client, as `main`
    // asserts with `not detector._server_turn_detection`.
    let mut h = started(false, setup());
    h.session_final("Hello?");
    h.advance(ms(1_000));
    assert!(h.requests().is_empty(), "the session ends the turns");
    h.observe(AmdObservation::TurnDetection { server: true });
    h.session_final("Who is this?");
    assert_eq!(h.requests().len(), 1, "each final is a turn now");
    assert_eq!(classified(&h), "Hello? Who is this?");
    assert_eq!(h.requests()[0].turn_id, 1);
    assert_eq!(*h.amd.lifecycle(), Lifecycle::Active);
}

/// After the server stops detecting turns, the session's end of turn makes the turns again, but
/// the transcripts stay as at entry: AMD's alone. Python:
/// `test_ungated_amd_keeps_its_transcripts_after_a_handoff_to_client_side_turn_detection`.
#[test]
fn test_ungated_amd_keeps_its_transcripts_after_a_handoff_to_client_side_turn_detection() {
    let mut h = server_side(amd_stt());
    h.observe(AmdObservation::TurnDetection { server: false });
    let turn = h.commit("Hello.");
    h.amd_final("Hello?");
    assert_eq!(h.request_for(turn).turn_id, 1);
    assert_eq!(classified(&h), "Hello?", "not the session's words beside AMD's");
}

#[test]
fn test_ungated_amd_follows_a_handoff_and_keeps_its_transcripts() {
    // entered with client-side detection: both transcripts
    let mut h = started(false, with_amd_stt(true));
    h.observe(AmdObservation::TurnDetection { server: true });
    h.amd_final("Hello?");
    let request = h.requests().pop().expect("the AMD final is a turn after the handoff");
    let dual = TurnTranscript { session: Some(String::new()), amd: Some("Hello?".to_owned()) };
    assert_eq!(user_turns(&request), [(1, dual.for_classifier())]);

    // entered with server-side detection: AMD's transcript alone, also after the handoff back
    let mut h = started(true, with_amd_stt(true));
    h.observe(AmdObservation::TurnDetection { server: false });
    h.session_final("Hello?");
    h.commit("Hello?");
    h.advance(LATE_AMD_FINAL_WAIT);
    assert!(h.requests().is_empty(), "the turn has only AMD's transcript, which is empty");
    h.amd_final("Hi there.");
    h.commit("Hi there.");
    let request = h.requests().pop().expect("the end of turn is a turn again");
    assert_eq!(user_turns(&request), [(2, "Hi there.".to_owned())]);
}
