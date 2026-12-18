//! An ungated run's observer (spec §17.2): the session reports what it reports to a gated run
//! where it exists without a gate, and otherwise behaves as without AMD, except that it discards
//! participant audio until `Activated`.

use super::realtime_tests::{self as rt, CLIENT_SIDE, Model};
use super::tests::{answer, authorized, commit, driver, host, observations, steps, user_items};
use super::*;
use crate::agent_session::{Command, SpeechCall, SpeechCommand};
use crate::trace::Step;

/// The pipeline tests' run.
const RUN: AmdRunId = AmdRunId(7);
/// The realtime tests' run.
const RT_RUN: AmdRunId = AmdRunId(9);

fn attach(run: AmdRunId, amd_stt: bool) -> Command {
    let dtmf_tool = super::rule_tests::dtmf_tool();
    Command::Amd(AmdCommand::Attach { run, dtmf_tool, amd_stt, gate_replies: false, call: None })
}

fn refusal(driver: &mut VoiceDriver, amd_stt: bool) -> Option<AmdAttachRefused> {
    driver.amd_attach_refusal(amd_stt, false)
}

fn say(text: &str) -> Command {
    Command::Speech(SpeechCommand::Say {
        text: crate::agent_session::SayText::Text(text.into()),
        allow_interruptions: None,
        add_to_chat_ctx: true,
        call: None::<SpeechCall>,
    })
}

fn created(effects: &[VoiceEffect]) -> usize {
    (observations(effects).into_iter())
        .filter(|o| {
            matches!(o, AmdObservation::Speech { event: SpeechObservation::Created { .. }, .. })
        })
        .count()
}

// Catches: an ungated run that holds authorization, forces interruptions, refuses `say()`, or
// takes a decision; and one that hears participant audio before `Activated` (spec §17.2).
#[test]
fn an_ungated_run_observes_without_holding_or_changing_the_session() {
    let mut driver = driver(false);
    let interruptible = driver.session.config.effective.turn.interruption.enabled();
    driver.session.config.effective.turn.interruption.enabled = Some(false);
    let effects = host(&mut driver, 0, attach(RUN, false));
    assert!(observations(&effects).contains(&&AmdObservation::TurnDetection { server: false }));
    assert!(driver.input.amd_discard, "audio is discarded until Activated");
    assert!(!steps(&effects).any(|s| matches!(s, Step::Speech(SpeechStep::AuthorizationHeld(_)))));
    assert_eq!(
        driver.session.config.effective.turn.interruption.enabled,
        Some(false),
        "an ungated run keeps the interruption settings (default {interruptible})"
    );

    // `say()` works and plays before any prediction.
    let effects = host(&mut driver, 0, say("hi"));
    assert_eq!(created(&effects), 1, "the run still watches the speech");
    assert_eq!(authorized(&effects).len(), 1, "nothing holds it");

    answer(&mut driver, 5, AmdAnswer::Activated { run: RUN, opening: None });
    assert!(!driver.input.amd_discard, "audio flows from Activated");
}

// Catches: an ungated turn parked for a decision, a decision or inserted item applied, or the
// turn's end and reply reported as a gated turn's (spec §17.2).
#[test]
fn an_ungated_turn_replies_as_without_amd_and_drops_decisions() {
    let mut driver = driver(false);
    host(&mut driver, 0, attach(RUN, false));
    answer(&mut driver, 0, AmdAnswer::Activated { run: RUN, opening: None });
    let effects = commit(&mut driver, 1, "hello?");
    let observed = observations(&effects);
    assert!(observed.iter().any(|o| matches!(o,
        AmdObservation::TurnCommitted { turn: TurnId(1), transcript, bound: true, .. }
            if transcript == "hello?")));
    assert!(
        !observed.iter().any(|o| matches!(
            o,
            AmdObservation::TurnEnded { .. } | AmdObservation::ReplyCreated { .. }
        )),
        "the turn is the session's own: {observed:?}"
    );
    assert_eq!(authorized(&effects).len(), 1, "the reply plays without a decision");
    assert_eq!(user_items(&driver), ["hello?"]);

    let deny = ReplyDecision::deny();
    let effects = answer(
        &mut driver,
        10,
        AmdAnswer::ReplyDecided { run: RUN, turn: TurnId(1), decision: deny },
    );
    let insert = AmdAnswer::InsertUserItem { run: RUN, turn: TurnId(1), text: "hello?".into() };
    let mut dropped = effects;
    dropped.extend(answer(&mut driver, 10, insert));
    let ungated = steps(&dropped)
        .filter(|s| {
            matches!(s, Step::Gate(GateStep::AnswerDropped { why: AnswerDrop::Ungated, .. }))
        })
        .count();
    assert_eq!(ungated, 2, "a decision and an inserted item are dropped");
    assert_eq!(user_items(&driver), ["hello?"]);
}

// Catches: an ungated `Detach` that cancels a speech, restores settings it never set, or leaves
// the observer installed (spec §17.2: completion cancels no speech).
#[test]
fn an_ungated_detach_cancels_nothing_and_removes_the_observer() {
    let mut driver = driver(false);
    driver.session.outputs.audio = None;
    host(&mut driver, 0, attach(RUN, false));
    let opening = Some(Opening::Text("Hello, this is Ada calling.".into()));
    let effects = answer(&mut driver, 0, AmdAnswer::Activated { run: RUN, opening });
    let [speech] = authorized(&effects)[..] else { panic!("the opening plays: {effects:?}") };
    let detach = AmdAnswer::Detach {
        run: RUN,
        pending: ReplyDecision::deny(),
        cancel: DetachCancel::ForbidReplies,
    };
    let effects = answer(&mut driver, 10, detach);
    assert!(driver.activity.gate.is_none());
    assert!(observations(&effects).contains(&&AmdObservation::Detached { run: RUN }));
    let handle = driver.activity.speech_scheduler.speech(speech);
    assert!(handle.is_some_and(|h| !h.interrupted()), "the opening is not cancelled");
}

// Catches: the gated entry checks applied to an ungated run, or its own realtime checks missing
// (spec §17.1).
#[test]
fn an_ungated_realtime_run_needs_a_transcript() {
    let server = Model { vad_disabled: false, ..CLIENT_SIDE };
    let no_tools =
        Model { per_response_tool_choice: false, auto_tool_reply_generation: true, ..server };
    // The model's user transcription is enough with server-side detection.
    assert_eq!(refusal(&mut rt::rt_driver(no_tools, false), false), None);
    let silent = Model { user_transcription: false, ..no_tools };
    assert_eq!(
        refusal(&mut rt::rt_driver(silent, false), false),
        Some(AmdAttachRefused::RealtimeNoTranscript)
    );
    assert_eq!(refusal(&mut rt::rt_driver(silent, true), false), None, "session STT");
    assert_eq!(refusal(&mut rt::rt_driver(silent, false), true), None, "AMD's STT");
    // With client-side detection, the transcription does not count.
    assert_eq!(
        refusal(&mut rt::rt_driver(CLIENT_SIDE, false), false),
        Some(AmdAttachRefused::RealtimeNoStt)
    );
    // The gated refusals name the way out.
    let gated = rt::rt_driver(server, true).amd_attach_refusal(true, true);
    assert_eq!(gated, Some(AmdAttachRefused::RealtimeServerTurnDetection));
    assert!(gated.unwrap().to_string().ends_with("; set gate_replies=False to only detect"));
}

// Catches: a server-detected realtime session that does not report its turn detection, or a
// manual commit without session STT that reaches no AMD run (spec §17.3).
#[test]
fn an_ungated_realtime_run_hears_the_turn_detection_and_manual_commits() {
    let server = Model { vad_disabled: false, ..CLIENT_SIDE };
    let mut driver = rt::rt_driver(server, false);
    let effects = rt::host(&mut driver, 0, attach(RT_RUN, true));
    let reported = |effects: &[VoiceEffect]| -> Vec<AmdObservation> {
        (effects.iter())
            .filter_map(|effect| match effect {
                VoiceEffect::Amd { run, observation } if *run == RT_RUN => {
                    Some(observation.clone())
                }
                _ => None,
            })
            .collect()
    };
    assert!(reported(&effects).contains(&AmdObservation::TurnDetection { server: true }));
    rt::answer(&mut driver, 0, AmdAnswer::Activated { run: RT_RUN, opening: None });

    let commit = SpeechCommand::CommitUserTurn {
        transcript_timeout: Duration::ZERO,
        stt_flush_duration: Duration::ZERO,
        skip_reply: false,
        call: None,
    };
    let mut effects = rt::host(&mut driver, 10, Command::Speech(commit));
    effects.extend(rt::run_until(&mut driver, 10, 600, 10));
    let manual = reported(&effects)
        .into_iter()
        .filter(|o| matches!(o, AmdObservation::ManualCommit { .. }))
        .count();
    assert_eq!(manual, 1, "the run hears the commit: {effects:?}");
    assert!(rt::committed(&effects).is_empty(), "no end of turn reaches the run");
}
