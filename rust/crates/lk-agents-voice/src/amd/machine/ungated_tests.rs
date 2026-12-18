//! An ungated run (`gate_replies=False`, spec §17): it decides no reply, completes at the first
//! `human` or machine prediction, and takes its turns at the session's end of turn or, with
//! server-side turn detection, at each final.

use super::harness::*;
use super::*;
use crate::amd::{AmdAnswer, AmdObservation, DetachCancel, TurnEnd};

fn ungated() -> AmdOptions {
    AmdOptions { gate_replies: false, ..AmdOptions::default() }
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

#[test]
fn test_ungated_amd_completes_at_the_first_machine_prediction_and_cancels_nothing() {
    for category in [Category::MachineVm, Category::MachineScreening, Category::MachineIvr] {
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
fn test_ungated_amd_keeps_listening_until_a_human_or_a_machine() {
    let mut h = started(false, setup());
    h.turn("hold please", Category::Wait);
    h.turn("hmm", Category::Uncertain);
    assert!(h.detaches().is_empty(), "wait and uncertain keep the run active");
    assert!(h.last_prediction().stage == Stage::Uncertain);
    h.turn("hello, this is Sam", Category::Human);
    assert_eq!(decided(&h), 0, "no turn is denied, a wait one included");
    let AmdAnswer::Detach { cancel, .. } = h.detach() else { unreachable!() };
    assert_eq!(cancel, DetachCancel::Keep);
    assert_eq!(h.outcome().category, Stage::Human);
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

#[test]
fn test_ungated_amd_classifies_the_session_final_after_its_stt_fails() {
    let mut h = started(true, with_amd_stt(true));
    h.step(In::SttFailed);
    h.session_final("Hello?");
    let request = h.requests().pop().expect("the session final is a turn");
    assert_eq!(user_turns(&request), [(1, "Hello?".to_owned())]);
}

#[test]
fn test_ungated_amd_classifies_the_session_final_without_amd_stt() {
    let mut h = started(true, setup());
    h.session_final("Hello?");
    let request = h.requests().pop().expect("the session final is a turn");
    assert_eq!(user_turns(&request), [(1, "Hello?".to_owned())]);
}

#[test]
fn test_ungated_amd_takes_a_manual_commit_without_session_stt() {
    let mut h = started(false, with_amd_stt(false));
    h.observe(AmdObservation::ManualCommit { at: h.now });
    assert!(h.requests().is_empty(), "the turn waits for its AMD final");
    h.amd_final("Please leave a message.");
    let request = h.requests().pop().expect("the late AMD final classifies the turn");
    assert_eq!(user_turns(&request), [(1, "Please leave a message.".to_owned())]);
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
