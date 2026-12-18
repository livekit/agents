//! An ungated AMD run (`gate_replies=False`, spec §17) on a pipeline session: the session
//! installs an observer instead of the gate. It reports the observations a gated run gets where
//! they exist without a gate, holds nothing, and keeps every rule it has without AMD, except the
//! audio discard before `Activated` (spec §17.2). On the harness of the parent module. Python:
//! the "Ungated AMD" region of `tests/test_amd.py` on `main`.

use super::*;
use crate::agent_session::RequestId;
use crate::agent_session::commands::ActivityCommand;
use crate::agent_session::host_events::HookCall;
use crate::agent_session::machine::activity::scheduling::SpeechKind;
use crate::agent_session::{Answer, GenerateReplyRequest, SayText, SpeechCommand};
use crate::trace::SpeechStep;

impl Gate {
    /// Attach `run` without the reply gate.
    fn attach_ungated(&mut self, run: AmdRunId) -> usize {
        self.send(Command::Amd(AmdCommand::Attach {
            run,
            dtmf_tool: dtmf_tool(),
            amd_stt: false,
            gate_replies: false,
            call: None,
        }))
    }

    /// An ungated run, attached and listening, with no opening.
    fn observing() -> Self {
        Gate::observing_with(|_| {})
    }

    fn observing_with(setup: impl FnOnce(&mut VoiceDriver)) -> Self {
        let mut g = Gate::with(setup);
        g.attach_ungated(RUN);
        g.activate(None);
        g
    }

    fn say(&mut self, text: &str) -> usize {
        self.send(Command::Speech(SpeechCommand::Say {
            text: SayText::Text(text.into()),
            allow_interruptions: None,
            add_to_chat_ctx: true,
            call: None,
        }))
    }

    fn generate_reply(&mut self, instructions: &str) -> usize {
        self.send(Command::Speech(SpeechCommand::GenerateReply(GenerateReplyRequest {
            user_input: None,
            instructions: Some(instructions.into()),
            allow_interruptions: None,
            tool_choice: None,
            chat_ctx: None,
            toolset: None,
            tool_names: None,
            on_enter: false,
            call: None,
        })))
    }

    /// The session held authorization at some point: a gate's hold, which an observer never has.
    fn held_authorization(&self) -> bool {
        self.out.iter().any(|e| {
            matches!(e, VoiceEffect::Journal(step)
                if matches!(&**step, Step::Speech(SpeechStep::AuthorizationHeld(_))))
        })
    }

    fn turns_committed(&self) -> Vec<(TurnId, String)> {
        self.observed(RUN)
            .into_iter()
            .filter_map(|o| match o {
                AmdObservation::TurnCommitted { turn, transcript, .. } => {
                    Some((*turn, transcript.clone()))
                }
                _ => None,
            })
            .collect()
    }
}

/// The observer reports each committed turn with its transcript, and the session replies to it
/// as it does without AMD, before any prediction (spec §17.2: "A reply plays before the turn has
/// a prediction"). Python: `test_ungated_amd_takes_the_end_of_turn_of_the_session`.
#[test]
fn an_ungated_turn_is_reported_and_answered_without_a_decision() {
    let mut g = Gate::observing();
    g.commit(1, "hello, who is this?");
    assert_eq!(g.turns_committed(), [(TurnId(1), "hello, who is this?".to_owned())]);
    let gated = g.observed(RUN).into_iter().any(|o| {
        matches!(o, AmdObservation::TurnEnded { .. } | AmdObservation::ReplyCreated { .. })
    });
    assert!(!gated, "the turn is the session's own, not a gated turn");
    let reply = g.only_reply_to("hello, who is this?");
    assert!(g.authorized(reply), "the reply plays with no decision");
    assert!(!g.held_authorization(), "an ungated run never holds authorization");
    assert!(
        !g.gate_steps().iter().any(|s| matches!(s, GateStep::Parked { .. })),
        "no turn parks for a decision"
    );
}

/// With a hosted `on_user_turn_completed`, the turn replies when its hook returns: it never
/// parks for a decision.
#[test]
fn an_ungated_turn_replies_when_its_hook_returns() {
    let mut g = Gate::with(|d| d.activity.hook_bound = Some(Duration::from_secs(10)));
    g.attach_ungated(RUN);
    g.activate(None);
    g.commit(1, "hello?");
    assert!(g.reply_to("hello?").is_none(), "the hook still runs");
    g.hook_done(g.last_hook(), HookOutcome::Returned);
    let reply = g.only_reply_to("hello?");
    assert!(g.authorized(reply));
    assert!(!g.held_authorization());
}

/// The session drops any `ReplyDecided` for an ungated run: a denial cancels nothing, an allow
/// makes no second reply, and a decision that arrives while the hook runs does not decide the
/// reply. Python: `test_ungated_amd_denies_no_reply_after_a_wait_prediction`.
#[test]
fn reply_decisions_for_an_ungated_run_are_dropped() {
    let mut g = Gate::observing();
    g.commit(1, "one moment please");
    let reply = g.only_reply_to("one moment please");
    let from = g.decide(1, deny());
    assert!(!g.cancelled(reply), "a denial does not cancel the reply");
    g.decide(1, allow());
    assert!(g.generations_since(from).is_empty(), "an allow makes no reply of its own");
    assert!(g.authorized(reply));

    let mut g = Gate::with(|d| d.activity.hook_bound = Some(Duration::from_secs(10)));
    g.attach_ungated(RUN);
    g.activate(None);
    g.commit(1, "please hold");
    g.decide(1, deny());
    g.hook_done(g.last_hook(), HookOutcome::Returned);
    let reply = g.only_reply_to("please hold");
    assert!(g.authorized(reply), "a denial in the hook decides nothing");
}

/// The run's attach discards participant audio until `Activated`, as a gated run's does, but
/// holds no speech meanwhile (spec §17.2: "While the lifecycle is PENDING, AgentSession still
/// discards participant audio").
#[test]
fn an_ungated_run_discards_audio_until_activated_and_holds_nothing() {
    use crate::data_plane::AudioInputRouterCommand::SetInputEnabled;
    let routed = |g: &Gate, from: usize| -> Vec<bool> {
        g.out[from..]
            .iter()
            .filter_map(|e| match e {
                VoiceEffect::UpdateAudioInputRouting(SetInputEnabled(enabled)) => Some(*enabled),
                _ => None,
            })
            .collect()
    };
    let mut g = Gate::new();
    let from = g.attach_ungated(RUN);
    assert_eq!(routed(&g, from), [false], "participant audio is discarded at attach");
    g.say("Hello, this is Ada calling.");
    let said = g.created(SpeechKind::Say);
    assert_eq!(said.len(), 1, "say() works before activation");
    assert!(g.authorized(said[0]), "and plays: nothing is held");
    let from = g.activate(None);
    assert_eq!(routed(&g, from), [true], "Activated ends the discard");
}

// ---- The session's own rules stay (spec §17.2) ----

/// `say()` and `generate_reply()` work while an ungated run is attached. Python:
/// `test_ungated_amd_leaves_replies_and_handoffs_to_the_session[say|generate_reply]`.
#[test]
fn say_and_generate_reply_work_while_an_ungated_run_is_attached() {
    let mut g = Gate::observing();
    g.say("Hello there.");
    g.generate_reply("Say hi.");
    let said = g.created(SpeechKind::Say);
    let generated = g.created(SpeechKind::GenerateReply);
    assert_eq!((said.len(), generated.len()), (1, 1), "neither is refused");
    assert!(g.authorized(said[0]));
}

/// An ungated run forces no interruptions: a reply keeps the session's setting, and the session's
/// effective options are its own. Python: `test_ungated_amd_keeps_the_interruption_settings`.
#[test]
fn an_ungated_run_keeps_the_interruption_settings() {
    let mut g = Gate::observing_with(|d| {
        d.session.config.edit(|o, _| o.turn.interruption.enabled = Some(false));
    });
    assert!(!g.d.session.config.effective().turn.interruption.enabled());
    g.commit(1, "hello");
    let reply = g.only_reply_to("hello");
    let interruptible = g.out.iter().rev().find_map(|e| match e {
        VoiceEffect::Speech(id, SpeechUpdate::View(view)) if *id == reply => {
            Some(view.allow_interruptions)
        }
        _ => None,
    });
    assert_eq!(interruptible, Some(false), "the session's setting, not AMD's");
}

/// A handoff lands while an ungated run is attached (a gated run refuses it as
/// `HandoffRefused::AmdAttached`). Python:
/// `test_ungated_amd_leaves_replies_and_handoffs_to_the_session[handoff]`.
#[test]
fn a_handoff_lands_while_an_ungated_run_is_attached() {
    let mut g = Gate::observing();
    let update = crate::agent_session::tests::agent_update("billing", Some(RequestId(41)));
    g.send(Command::Activity(ActivityCommand::Update(Box::new(update))));
    g.advance_to(1_000);
    let answered = g.out.iter().find_map(|e| match e {
        VoiceEffect::Answer(RequestId(41), Answer::Handoff(result)) => Some(*result),
        _ => None,
    });
    assert_eq!(answered, Some(Ok(())), "the handoff is not refused");
    assert_eq!(g.d.activity.agent, "billing");
}

/// The user turn limit runs its callback while an ungated run is attached; a gated run skips it.
/// Python: `test_ungated_amd_keeps_the_user_turn_limit`.
#[test]
fn an_ungated_run_keeps_the_user_turn_limit() {
    let mut g = Gate::observing_with(|d| d.activity.hook_bound = Some(Duration::from_secs(10)));
    let event = lk_agents_abi::voice::events::UserTurnExceededEvent {
        transcript: "Hi, you've reached Sam.".into(),
        accumulated_transcript: "Hi, you've reached Sam.".into(),
        accumulated_word_count: 50,
        duration: Duration::from_secs(30),
        created_at: 0.0,
    };
    g.d.on_user_turn_exceeded(&event);
    g.step(None);
    g.advance_to(1_000);
    let called = g.out.iter().any(|e| {
        matches!(e, VoiceEffect::Host(VoiceHostEvent::Hook(HookCall::OnUserTurnExceeded { .. })))
    });
    assert!(called, "on_user_turn_exceeded is called");
}

/// A tool update that asks for a reply gets it while an ungated run is attached; a gated run
/// drops it (spec §17.2: "deferred tool replies work as they do without AMD").
#[test]
fn a_tool_update_under_an_ungated_run_gets_its_deferred_reply() {
    let mut g = Gate::observing();
    g.tool_progress("the order shipped");
    g.advance_to(1_000);
    assert!(!g.tool_renders().is_empty(), "the deferred reply is rendered");
}

/// The session's `min_words` filter stays on: a short turn over interruptible agent speech is
/// dropped, does not reach the run and does not interrupt the agent. A gated run commits it
/// (spec §17.3: "a turn that it drops does not reach AMD").
#[test]
fn a_turn_min_words_drops_does_not_reach_an_ungated_run() {
    let mut g = Gate::observing_with(|d| {
        // `min_words` applies only with session STT (`agent_activity.py`: `self.stt is not None`).
        d.activity.audio_recognition.set_legs(true, true);
        let _ =
            d.activity.audio_recognition.set_turn_detection_mode(Ts::ZERO, TurnDetectionMode::Vad);
        d.session.config.edit(|o, _| o.turn.interruption.min_words = Some(3));
    });
    g.say("Hello, this is Alex calling about your appointment on Tuesday.");
    let said = g.created(SpeechKind::Say)[0];
    g.first_frame(said);
    assert!(g.authorized(said));
    g.commit(1, "hi");
    assert!(g.turns_committed().is_empty(), "the dropped turn is not reported");
    assert!(!g.cancelled(said), "and does not interrupt the agent");
}

/// A manual commit with no session STT ends in no end of turn; the session reports the commit
/// itself, as `ManualCommit`, which carries no words (`agent_activity.py`'s
/// `on_user_turn_committed("", None)`). Python:
/// `test_ungated_amd_takes_a_turn_that_the_application_commits`.
#[test]
fn a_manual_commit_without_stt_is_reported_once() {
    let mut g = Gate::observing();
    assert!(!g.d.activity.audio_recognition.stt_enabled());
    g.send(Command::Speech(SpeechCommand::CommitUserTurn {
        transcript_timeout: Duration::ZERO,
        stt_flush_duration: Duration::ZERO,
        skip_reply: false,
        call: None,
    }));
    g.advance_to(1_000);
    let manual = (g.observed(RUN).into_iter())
        .filter(|o| matches!(o, AmdObservation::ManualCommit { .. }))
        .count();
    assert_eq!(manual, 1, "the run gets the commit once");
    assert!(g.turns_committed().is_empty(), "and no end of turn");
}

// ---- Detach ----

/// `Detach` removes the observer and cancels no speech, whatever its `cancel` and `pending`: an
/// unplayed opening and a reply in progress still play (spec §17.2: "Completion cancels no
/// speech", §10.6: an unplayed opening still plays). Python:
/// `test_ungated_amd_leaves_replies_and_handoffs_to_the_session`. A turn before the opening plays
/// would cancel it by the session's own rule (participant speech interrupts the agent), so the
/// opening and the reply are detached in separate calls.
#[test]
fn detach_of_an_ungated_run_cancels_nothing() {
    let mut g = Gate::new();
    g.d.session.outputs.audio = None;
    g.attach_ungated(RUN);
    g.activate(Some(Opening::Text("Hello, this is Ada calling.".into())));
    let opening = g.one_opening();
    let from = g.detach(deny(), DetachCancel::ForbidReplies);
    assert!(!g.cancelled(opening), "the opening is AMD's own speech: it still plays");
    assert!(
        g.observed_since(from).iter().any(|o| matches!(o, AmdObservation::Detached { run: RUN })),
        "the run hears Detached"
    );

    let mut g = Gate::observing();
    g.commit(1, "the mailbox is full");
    let reply = g.only_reply_to("the mailbox is full");
    g.detach(deny(), DetachCancel::ForbidReplies);
    assert!(!g.cancelled(reply), "a reply at a machine result continues");
    g.advance_to(100);
    let from = g.commit(2, "are you there");
    assert!(g.observed_since(from).is_empty(), "nothing is reported after Detached");
    g.only_reply_to("are you there");
}

/// A gated run can attach after an ungated one detached, and an ungated run is refused while
/// another run is attached, as any second run is.
#[test]
fn one_run_at_a_time_whatever_its_mode() {
    let mut g = Gate::observing();
    let second = AmdRunId(2);
    let answered = |g: &Gate, call: u64| {
        g.out.iter().find_map(|e| match e {
            VoiceEffect::Answer(RequestId(c), Answer::AmdAttach(result)) if *c == call => {
                Some(*result)
            }
            _ => None,
        })
    };
    g.send(Command::Amd(AmdCommand::Attach {
        run: second,
        dtmf_tool: dtmf_tool(),
        amd_stt: false,
        gate_replies: true,
        call: Some(RequestId(51)),
    }));
    assert_eq!(answered(&g, 51), Some(Err(crate::amd::AmdAttachRefused::AlreadyAttached)));
    g.detach(deny(), DetachCancel::Keep);
    g.send(Command::Amd(AmdCommand::Attach {
        run: second,
        dtmf_tool: dtmf_tool(),
        amd_stt: false,
        gate_replies: true,
        call: Some(RequestId(52)),
    }));
    assert_eq!(answered(&g, 52), Some(Ok(())));
    g.answer(AmdAnswer::Activated { run: second, opening: None });
    g.advance_to(100);
    g.commit(1, "hello");
    assert!(g.reply_to("hello").is_none(), "the gated run holds its turn");
}

/// A turn the run heard is held for the arriving agent after its hook, and a newer turn in the
/// handoff's window joins it: the run hears each word once, the newer turn's when the merged
/// turn reaches the arriving agent.
#[test]
fn a_turn_merged_in_a_handoff_window_is_heard_once() {
    let mut g = Gate::observing_with(|d| d.activity.hook_bound = Some(Duration::from_secs(10)));
    g.commit(1, "hello");
    let turn_hook = g.last_hook();
    let update = crate::agent_session::tests::agent_update("billing", Some(RequestId(41)));
    g.send(Command::Activity(ActivityCommand::Update(Box::new(update))));
    g.hook_done(turn_hook, HookOutcome::Returned);
    assert!(g.d.activity.handoff.held_user_turn.is_some(), "held for the arriving agent");
    g.commit(2, "who is this?");
    // The agents' `on_exit` and `on_enter` return; the merged turn reaches the arriving agent.
    let mut answered = vec![turn_hook];
    while g.d.activity.agent != "billing" || g.d.activity.in_window() {
        let Some(hook) = g.hooks().into_iter().find(|h| !answered.contains(h)) else { break };
        answered.push(hook);
        g.hook_done(hook, HookOutcome::Returned);
        g.advance_to(1_000);
    }
    assert_eq!(g.d.activity.agent, "billing");
    assert_eq!(
        g.turns_committed(),
        [(TurnId(1), "hello".to_owned()), (TurnId(2), "who is this?".to_owned())]
    );
}
