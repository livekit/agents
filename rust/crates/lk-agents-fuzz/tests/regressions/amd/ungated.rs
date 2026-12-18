//! Ungated AMD (`gate_replies=False`, spec §17) on a call: the real executor classifies, the
//! session replies as it does without AMD, and a server that detects turns makes each AMD final
//! a turn. Each story names the `tests/test_amd.py` scenario on `main` it ports, and every story
//! passes the run's contracts, the AMD rules included, which must read the run's mode.

use super::{Call, detecting, listening};
use lk_agents_fuzz::drive::{RealtimeSetup, Setup};
use lk_agents_fuzz::fakes::RealtimeDelays;
use lk_agents_fuzz::fakes::amd::{AmdSetup, VOICEMAIL, options};
use lk_agents_fuzz::input::{
    AmdSays, AmdVerdict, Count, Input, Millis, Ref, RtEvent, Stt, UserText,
};
use lk_agents_fuzz::record::amd_run::AskKind;
use lk_agents_fuzz::record::{Detail, Kind};
use lk_agents_voice::amd::events::{AmdReason, Stage};
use lk_agents_voice::amd::options::AmdOptions;
use lk_agents_voice::trace::{AnswerDrop, GateStep, Step};

const LINE: &str = "Hi, this is the clinic calling.";

/// AMD that only listens and classifies, with the DST's stage instructions, which it ignores.
fn ungated() -> AmdSetup {
    AmdSetup { options: AmdOptions { gate_replies: false, ..options() }, ..AmdSetup::default() }
}

impl Call {
    /// AMD's own recognition stream, while it is open.
    fn ungated_amd_stream(&self) -> Ref<Stt> {
        let live = self.run.record.live().of(Kind::Stt);
        let nth = (self.run.record.resources(Kind::Stt))
            .filter(|r| matches!(r.detail(), Detail::AmdStt { .. }) && live.contains(&r.nth()))
            .map(|r| r.nth())
            .last()
            .expect("AMD's recogniser is open");
        Ref::new(nth)
    }

    /// The words of each classification, in order.
    fn ungated_classified(&self) -> Vec<String> {
        (self.amd_asks_of(AskKind::Classify).into_iter())
            .filter_map(|a| a.messages.last().map(|m| m.text.clone()))
            .collect()
    }

    fn entered(&self) -> bool {
        let answers = self.run.record.amd_run().enter_answers().to_vec();
        answers.len() == 1 && answers[0].1.is_ok()
    }

    fn assert_contracts(&self) {
        let failures = self.failures();
        assert!(failures.is_empty(), "{failures:#?}");
    }
}

/// The session ends the turn and asks the model for its reply before AMD has a prediction; the
/// first machine prediction completes AMD as `finished`, the reply is heard to its end, and no
/// stage instructions reach the model. Python: `test_ungated_amd_takes_the_end_of_turn_of_the_session`,
/// `test_ungated_amd_leaves_replies_and_handoffs_to_the_session`.
#[test]
fn the_reply_does_not_wait_and_the_first_machine_completes() {
    let words = "please leave a message after the tone";
    let mut early = Vec::new();
    let call = Call::run(detecting(ungated()), async |call| {
        call.enter().await;
        call.says(words).await;
        assert!(call.open_ask(AskKind::Classify).is_some(), "the turn is classified");
        // The session's preemptive request counts: ungated, it is the reply (`main`'s
        // `test_ungated_amd_keeps_the_preemptive_reply_of_the_session`).
        early = call.asked(words).iter().map(|q| q.chat).collect();
        assert!(!early.is_empty(), "the reply is asked before the prediction");
        call.model_answers(LINE).await;
        call.classifier_says(AmdSays::Voicemail).await;
        call.advance(3_000).await;
    });
    let outcome = call.outcome_of_ungated();
    assert_eq!((outcome.category, outcome.reason), (Stage::MachineVm, AmdReason::Finished));
    let heard = call.heard_requests(words);
    assert_eq!(heard.len(), 1, "the reply is heard: completion cancels no speech");
    assert!(early.contains(&heard[0].chat), "the reply heard is the one asked before");
    assert!(!heard[0].carries(VOICEMAIL), "AMD adds no stage instructions");
    assert!(call.amd_asks_of(AskKind::Menu).is_empty(), "no menu extraction");
    call.assert_contracts();
}

/// A `wait` prediction denies no reply: the next turn is answered and classified too. Python:
/// `test_ungated_amd_denies_no_reply_after_a_wait_prediction`,
/// `test_ungated_amd_keeps_listening_until_a_human_or_a_machine`.
#[test]
fn a_wait_turn_denies_no_reply_and_the_next_human_completes() {
    let call = Call::run(detecting(ungated()), async |call| {
        call.enter().await;
        call.says("one moment please").await;
        call.model_answers(LINE).await;
        call.classifier_says(AmdSays::Wait).await;
        call.advance(3_000).await;
        call.says("hello who is this").await;
        call.model_answers(LINE).await;
        call.classifier_says(AmdSays::Human).await;
        call.advance(3_000).await;
    });
    assert_eq!(call.heard_requests("one moment please").len(), 1);
    assert_eq!(call.heard_requests("hello who is this").len(), 1);
    assert_eq!(call.ungated_classified(), ["one moment please", "hello who is this"]);
    let outcome = call.outcome_of_ungated();
    assert_eq!((outcome.category, outcome.reason), (Stage::Human, AmdReason::Finished));
    assert_eq!(outcome.last_prediction.map(|p| p.turn_id), Some(2));
    call.assert_contracts();
}

/// An `uncertain` prediction keeps the run listening, and its turn is answered. Python:
/// `test_ungated_amd_denies_no_reply_after_a_wait_prediction`.
#[test]
fn an_uncertain_turn_keeps_the_run_listening() {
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
    call.assert_contracts();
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
    call.assert_contracts();
}

/// A realtime model whose server detects turns and answers them itself: AMD enters, classifies
/// each AMD final when it arrives, before the server's turn ends, and the model's own
/// transcript of the turn makes no second turn. Python:
/// `test_ungated_amd_classifies_each_final_without_client_side_turn_detection[amd_stt]`.
#[test]
fn each_amd_final_is_a_turn_when_the_server_detects_turns() {
    let greeting = "hi you have reached sam leave a message";
    let setup = Setup {
        realtime: Some(RealtimeSetup {
            turn_detection: true,
            tool_calls: Some(0),
            user_transcription: true,
            delays: RealtimeDelays { transcription: Some(500), ..Default::default() },
            ..RealtimeSetup::default()
        }),
        ..detecting(AmdSetup { own_stt: true, ..ungated() })
    };
    let call = Call::run(setup, async |call| {
        call.enter().await;
        assert!(call.entered(), "{:?}", call.run.record.amd_run().enter_answers());
        let stream = call.ungated_amd_stream();
        let utterance = Ref::new(call.utterances);
        call.utterances += 1;
        call.send(Input::SttStart { stt: stream }).await;
        call.send(Input::MicFrames { mic: Ref::new(0), chunks: Count(30) }).await;
        call.send(Input::RealtimeEvent { socket: Ref::new(0), event: RtEvent::SpeechStarted })
            .await;
        call.advance(300).await;
        let text = UserText(greeting.into());
        call.send(Input::SttFinal { utterance, text, speaker: None }).await;
        call.send(Input::SttEnd { utterance }).await;
        call.advance(10).await;
        assert!(call.open_ask(AskKind::Classify).is_some(), "classified before the turn ends");
        call.send(Input::RealtimeEvent { socket: Ref::new(0), event: RtEvent::SpeechStopped })
            .await;
        call.send(Input::Advance { ms: Millis(1_000) }).await;
        call.classifier_says(AmdSays::Voicemail).await;
        call.advance(3_000).await;
    });
    assert_eq!(call.ungated_classified(), [greeting], "one turn, AMD's words alone");
    let outcome = call.outcome_of_ungated();
    assert_eq!((outcome.category, outcome.reason), (Stage::MachineVm, AmdReason::Finished));
    call.assert_contracts();
}

impl Call {
    fn outcome_of_ungated(&self) -> lk_agents_voice::amd::events::Outcome {
        let outcomes = self.outcomes();
        assert_eq!(outcomes.len(), 1, "execute() returned once: {outcomes:?}");
        outcomes[0].clone()
    }
}
