//! Ungated AMD (`gate_replies=False`, spec §17): the run only listens and classifies. Each story
//! names the `tests/test_amd.py` scenario on `main` it ports, and asserts what the caller would
//! notice: the session replies as it does without AMD, and the run completes at the first `human`
//! or machine prediction.

use super::{Call, detecting, listening};
use lk_agents_fuzz::fakes::amd::{AmdSetup, VOICEMAIL};
use lk_agents_fuzz::input::{AmdSays, AmdVerdict, Input};
use lk_agents_fuzz::record::amd_run::AskKind;
use lk_agents_voice::amd::events::{AmdReason, Stage};
use lk_agents_voice::trace::{AnswerDrop, GateStep, Step};

const LINE: &str = "Hi, this is the clinic calling.";
const GREETING: &str = "You've reached Sam, please leave a message";

fn ungated() -> AmdSetup {
    let mut setup = AmdSetup::default();
    setup.options.gate_replies = false;
    setup
}

/// A voicemail greeting is answered before its prediction, the `machine-vm` prediction completes
/// the run with `finished`, and the reply plays on. Python:
/// `test_ungated_amd_takes_the_end_of_turn_of_the_session`,
/// `test_ungated_amd_keeps_listening_until_a_human_or_a_machine`.
#[test]
fn an_ungated_run_classifies_while_the_session_replies() {
    let call = Call::run(detecting(ungated()), async |call| {
        call.enter().await;
        call.says(GREETING).await;
        call.advance(100).await;
        assert!(!call.asked(GREETING).is_empty(), "the reply is asked before any prediction");
        call.model_answers(LINE).await;
        call.advance(100).await;
        call.classifier_says(AmdSays::Voicemail).await;
        call.advance(3_000).await;
    });
    let outcome = call.outcomes().pop().expect("the run completed");
    assert_eq!((outcome.category, outcome.reason), (Stage::MachineVm, AmdReason::Finished));
    assert!(call.heard_reply(GREETING).is_some(), "the session's reply was heard");
    assert!(call.asked(GREETING).iter().all(|q| !q.carries(VOICEMAIL)), "no stage instructions");
    assert!(call.amd_asks_of(AskKind::Menu).is_empty());
    let failures = call.failures();
    assert!(failures.is_empty(), "{failures:?}");
}

/// A `wait` prediction denies nothing, and an `uncertain` one keeps the run listening. Python:
/// `test_ungated_amd_denies_no_reply_after_a_wait_prediction`.
#[test]
fn an_ungated_wait_denies_no_reply() {
    let call = Call::run(detecting(ungated()), async |call| {
        call.enter().await;
        call.says("please hold").await;
        call.classifier_says(AmdSays::Wait).await;
        call.advance(100).await;
        call.model_answers(LINE).await;
        call.advance(3_000).await;
        call.says("hmm").await;
        call.classifier_says(AmdSays::Uncertain).await;
        call.advance(100).await;
        call.model_answers(LINE).await;
        call.advance(3_000).await;
    });
    assert!(call.outcomes().is_empty(), "wait and uncertain keep the run listening");
    assert!(call.heard_reply("please hold").is_some(), "the wait turn is answered");
    assert!(call.heard_reply("hmm").is_some());
    let failures = call.failures();
    assert!(failures.is_empty(), "{failures:?}");
}

/// The scripted answerer's decisions for an ungated run are dropped: a denial stops nothing.
#[test]
fn an_ungated_runs_decisions_are_dropped() {
    let call = Call::run(listening(), async |call| {
        call.send(Input::AmdAttach { gate_replies: false }).await;
        call.send(Input::AmdActivate { opening: None }).await;
        call.says("hello who is this").await;
        call.decide(AmdVerdict::Deny).await;
        call.model_answers(LINE).await;
        call.advance(3_000).await;
        call.detach(AmdVerdict::Allow, true).await;
        call.advance(1_000).await;
    });
    let dropped = call.run.record.journal().iter().any(|(_, step)| {
        matches!(step, Step::Gate(GateStep::AnswerDropped { why: AnswerDrop::Ungated, .. }))
    });
    assert!(dropped, "the decision was dropped");
    assert!(call.heard_reply("hello who is this").is_some(), "the turn was answered");
    let failures = call.failures();
    assert!(failures.is_empty(), "{failures:?}");
}
