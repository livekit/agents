use lk_agents_voice::amd::{AmdObservation, AmdRunId, TurnEnd};
use lk_agents_voice::audio_recognition::TurnId;
use lk_agents_voice::agent_session::machine::activity::hooks::TurnLimitSkip;
use lk_agents_voice::amd::GatedRule;
use lk_agents_voice::trace::{GateStep, SpeechStep, Step, TurnStep};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule, Subject},
    input::Input,
    record::Recording,
};

// Spec §17.2, invariant 16: ungated AMD (`gate_replies=False`) never holds, cancels or changes
// a reply of the session. While an ungated run is attached the session holds no authorization,
// takes no turn under a gate, applies none of a gated run's session rules (no refused `say()`,
// `generate_reply()` or handoff, no skipped `on_user_turn_exceeded`, no waived `min_words`, no
// dropped tool reply, no swap without regeneration, no replies forbidden at its `Detach`), and
// reports no turn end, reply or silence hold to the run; a turn committed for a reply reaches
// its model as it does without AMD.

pub struct UngatedRunOnlyObserves;

impl Rule for UngatedRunOnlyObserves {
    const CONTRACT: Contract = Contract {
        id: "ungated_run_only_observes",
        guarantee: "While an ungated AMD run is attached, the session holds nothing, gates no \
                    turn, applies no gated run's session rule, reports no turn end, reply or \
                    silence hold to the run, and answers a turn with nothing in its way as it \
                    does without AMD.",
        examples: &[observed_and_answered],
        counterexamples: &[
            held,
            turn_gated,
            say_refused,
            turn_limit_skipped,
            turn_end_reported,
            never_answered,
        ],
        probe: Some(an_ungated_turn),
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        let amd = r.amd_view();
        let attachments = amd.attachments();
        for attachment in attachments.iter().filter(|a| !a.gates) {
            let run = attachment.run;
            let within = |at| at > attachment.attached && at < attachment.until();
            let gated: Vec<_> = (r.journal().iter())
                .filter(|(at, _)| within(*at))
                .filter(|(_, step)| {
                    matches!(
                        step,
                        Step::Speech(
                            SpeechStep::AuthorizationHeld(_) | SpeechStep::HeadHeld { .. }
                        ) | Step::Gate(
                            GateStep::Committed { .. }
                                | GateStep::Decided { .. }
                                | GateStep::Parked { .. }
                                | GateStep::Superseded { .. }
                                | GateStep::Settled { .. }
                                | GateStep::RuleApplied { .. }
                        ) | Step::Turn(TurnStep::TurnLimitSkipped(TurnLimitSkip::AmdAttached))
                    )
                })
                .map(|(at, step)| (at.at_ms, step.clone()))
                .collect();
            check.expect_with(Subject::Session, gated.is_empty(), || {
                format!("the session gated replies or applied a gated rule under ungated run {run}: {gated:?}")
            });
            let reported: Vec<_> = (amd.observed(run).into_iter())
                .filter(|(_, o)| {
                    matches!(
                        o,
                        AmdObservation::TurnEnded { .. }
                            | AmdObservation::ReplyCreated { .. }
                            | AmdObservation::SilenceHold { .. }
                    )
                })
                .map(|(at, o)| (at.at_ms, o.clone()))
                .collect();
            check.expect_with(Subject::Session, reported.is_empty(), || {
                format!("ungated run {run} heard the gate's turn observations: {reported:?}")
            });
            let next = (attachments.iter())
                .find(|a| a.attached > attachment.attached)
                .map_or(attachment.until(), |a| a.attached.min(attachment.until()));
            super::gate_cleans_up::answers_later_turns(r, run, attachment.attached, next, check);
        }
    }
}

fn attached() -> Authored {
    Authored::new().sent(Input::AmdAttach { gate_replies: false })
}

fn observed_and_answered() -> Recording {
    attached().user_turn(None, 1, "hello").request(10, 1, "hello", &[], &[]).later(3_000).done()
}

fn held() -> Recording {
    attached()
        .journal(Step::Speech(SpeechStep::AuthorizationHeld(lk_agents_voice::amd::Hold::Entry)))
        .done()
}

fn turn_gated() -> Recording {
    attached()
        .journal(Step::Gate(GateStep::Committed { run: AmdRunId(1), turn: TurnId(1) }))
        .done()
}

fn say_refused() -> Recording {
    attached().journal(Step::Gate(GateStep::RuleApplied { rule: GatedRule::SayRefused })).done()
}

fn turn_limit_skipped() -> Recording {
    attached()
        .journal(Step::Turn(TurnStep::TurnLimitSkipped(TurnLimitSkip::AmdAttached)))
        .done()
}

fn turn_end_reported() -> Recording {
    let ended = AmdObservation::TurnEnded { turn: TurnId(1), how: TurnEnd::Replied };
    attached().amd(1, ended).done()
}

fn never_answered() -> Recording {
    attached().user_turn(None, 1, "hello").later(3_000).done()
}

/// An ungated run listens, and the person's turn is answered with no decision.
fn an_ungated_turn() -> crate::drive::Case {
    use crate::fakes::amd::probe::*;
    let mut inputs = vec![
        Input::AmdAttach { gate_replies: false },
        Input::AmdActivate { opening: None },
    ];
    inputs.extend(says(0, "hello"));
    inputs.extend(answered(3));
    inputs.push(advance(3_000));
    call(inputs)
}
