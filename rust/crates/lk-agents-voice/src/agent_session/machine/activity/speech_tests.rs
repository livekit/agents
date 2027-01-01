use super::*;
use crate::agent::TurnEdit;
use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::{HookOutcome, Now};
use crate::audio_recognition::{EndOfTurnMetrics, TurnDetectionMode, TurnId};
use std::time::{Duration, UNIX_EPOCH};

fn at(secs: u64) -> Now {
    Now { at: Ts::from_nanos(secs * 1_000_000_000), wall: UNIX_EPOCH + Duration::from_secs(secs) }
}

/// A turn of `transcript` that the recogniser dates from a sound at `onset` seconds.
fn turn(onset: u64, transcript: &str) -> EndOfTurnInfo {
    EndOfTurnInfo {
        turn_id: TurnId(1),
        manual: false,
        owner: TurnDetectionMode::Vad,
        stt_enabled: true,
        skip_reply: false,
        new_transcript: transcript.into(),
        transcript_confidence: 1.0,
        metrics: EndOfTurnMetrics { started_speaking_at: Some(at(onset).at), ..Default::default() },
        backchannel_over_agent: false,
        late: false,
        snapshot: Default::default(),
        promoted: None,
        stamped_at: None,
    }
}

/// The person made a sound with no words at 1 s, heard the agent's line at 2 s, then said a
/// sentence, committed at 9 s: the recogniser dates the turn from its first sound.
fn sentence_after_agent_line() -> (VoiceDriver, Vec<VoiceEffect>) {
    let mut driver = crate::agent_session::tests::driver();
    driver.handle(None, at(2));
    let line = ChatMessage::text("line", Role::Assistant, "One moment.", at(2).wall);
    driver.commit_item(line.into(), Source::Say { speech: SpeechId(1) }, Visibility::Both);
    driver.handle(None, at(9));
    driver.on_end_of_turn(at(9).at, turn(1, "Back next Thursday."));
    let effects = driver.settle_step();
    (driver, effects)
}

/// The messages of the request the reply in `effects` starts with.
fn requested(effects: Vec<VoiceEffect>) -> Vec<String> {
    let request = effects
        .into_iter()
        .find_map(|effect| match effect {
            VoiceEffect::StartSpeech { context, .. } => Some(context.request),
            _ => None,
        })
        .expect("the turn is answered");
    texts(request.chat_ctx.items.iter())
}

fn texts<'a>(items: impl Iterator<Item = &'a ChatItem>) -> Vec<String> {
    items.filter_map(|item| item.as_message()?.raw_text_content()).collect()
}

/// A sentence said after a sound with no words is answered, and kept, after what the agent said
/// in between.
#[test]
fn a_spoken_turn_follows_what_the_agent_said_before_it() {
    let (driver, effects) = sentence_after_agent_line();
    assert_eq!(requested(effects).last().unwrap(), "Back next Thursday.");
    assert_eq!(texts(driver.session.chat_ctx.items()), ["One moment.", "Back next Thursday."]);
}

/// The item is stamped at the commit; the turn's first sound stays in its metrics.
#[test]
fn a_spoken_turn_keeps_its_onset_in_its_metrics() {
    let (driver, _) = sentence_after_agent_line();
    let user = driver.session.chat_ctx.user_turn_message(TurnId(1)).expect("the turn's item");
    assert_eq!(user.metrics.started_speaking_at, Some(1.0));
    assert_eq!(user.created_at, at(9).wall);
}

/// A provider can continue the same request only if the committed input keeps its ID.
#[test]
fn only_an_adopted_preemptive_reply_keeps_the_user_message_id() {
    for (transcript, adopted) in [("Book Friday.", true), ("Book Saturday.", false)] {
        let mut driver = crate::agent_session::tests::driver();
        driver.handle(None, at(2));
        driver.on_preemptive_generation(at(2).at, "Book Friday".into(), None);
        let planned_id = driver
            .settle_step()
            .into_iter()
            .find_map(|effect| match effect {
                VoiceEffect::StartSpeech { context, .. } => {
                    context.request.chat_ctx.items.into_iter().find_map(|item| match item {
                        ChatItem::Message(m) if m.role == Role::User => Some(m.id),
                        _ => None,
                    })
                }
                _ => None,
            })
            .expect("a preemptive request");
        driver.handle(None, at(3));
        driver.on_end_of_turn(at(3).at, turn(1, transcript));
        driver.settle_step();
        let user = driver.session.chat_ctx.user_turn_message(TurnId(1)).expect("committed turn");
        assert_eq!(user.id == planned_id, adopted, "{transcript}");
        assert_eq!(user.raw_text_content().as_deref(), Some(transcript));
        assert_eq!(user.created_at, at(3).wall);
        assert_eq!(user.metrics.started_speaking_at, Some(1.0));
    }
}

/// What `on_user_turn_completed` adds follows the user's words: they are stamped as the hook is
/// called, at 5 s, not when it returns.
#[test]
fn what_the_turn_hook_adds_follows_the_users_words() {
    let mut driver = crate::agent_session::tests::driver();
    driver.activity.hook_bound = Some(Duration::from_secs(60));
    driver.handle(None, at(5));
    driver.on_end_of_turn(at(5).at, turn(4, "What is my favorite fruit?"));
    let hook = driver.activity.pending_turn.as_ref().map(|turn| turn.hook).expect("a hook");
    driver.handle(None, at(9));
    let note = ChatMessage::text("note", Role::Assistant, "Favorite fruit: mango.", at(8).wall);
    let edits = vec![TurnEdit::ReplaceItems(vec![note.into()])];
    driver.on_hook_done(at(9).at, hook, HookOutcome::Turn(edits));
    let effects = driver.settle_step();
    assert_eq!(requested(effects), ["What is my favorite fruit?", "Favorite fruit: mango."]);
}

/// A preemptive reply discarded before it played was never told to the person: it leaves no
/// note on the results its request held.
#[test]
fn a_discarded_preemptive_reply_leaves_no_note() {
    let mut driver = crate::agent_session::tests::driver();
    let output = lk_agents_abi::FunctionCallOutput::new("out", "call", "FAILED", false, UNIX_EPOCH);
    driver.commit_item(output.clone().into(), Source::HostCtx, Visibility::Both);
    driver.activity.tools.unheard.add(&output);
    let user = ChatMessage::text("user", Role::User, "Reschedule.", UNIX_EPOCH);
    let spec = SpeechSpec {
        new_message: Some(user),
        ..SpeechSpec::new(SpeechKind::Preemptive, ReplySource::Llm, true)
    };
    let speech = driver.start_speech(Ts::ZERO, spec);
    driver.cancel_preemptive_generation(Ts::ZERO, PreemptiveDiscard::WordDelta);
    let outcome = Box::new(crate::generation::TurnOutcome {
        forwarded_text: String::new(),
        assistant_message: None,
        cut_at: None,
    });
    driver.on_generation(Ts::ZERO, GenEvent::Done { speech, outcome, interrupted: true });
    assert_eq!(driver.activity.tools.unheard.note(), None);
}

#[test]
fn handoff_rechecks_a_tool_steer_without_repeating_the_turn_hook() {
    use crate::agent_session::machine::activity::handoff::HandoffEvent;
    use crate::agent_session::{HookCall, VoiceHostEvent};
    use lk_agents_abi::{ToolChoice, voice::session_effects::GuardrailAction};

    for verdict_before_swap in [true, false] {
        let mut driver = crate::agent_session::tests::driver();
        driver.activity.hook_bound = Some(Duration::from_secs(60));
        driver.activity.checks_user_turn = true;
        driver.handle(None, at(2));
        driver.on_end_of_turn(at(2).at, turn(1, "Find my booking."));
        let hook = driver.activity.pending_turn.as_ref().unwrap().hook;
        let update = Box::new(crate::agent_session::tests::agent_update("intake", None));
        driver.handoff_step(HandoffEvent::Asked { update, run: None });
        let exit = driver.activity.exiting_hook().unwrap();
        let note = ChatMessage::text("note", Role::Assistant, "Context from the hook.", at(1).wall);
        let verdict = HookOutcome::Turn(vec![
            TurnEdit::UpdateUserMessage("Edited booking request.".into()),
            TurnEdit::ReplaceItems(vec![note.into()]),
            TurnEdit::Guardrail(Box::new(GuardrailAction {
                tool_choice: Some(ToolChoice::Named("lookup".into())),
                ..Default::default()
            })),
        ]);
        let mut verdict = Some(verdict);
        if verdict_before_swap {
            driver.on_hook_done(at(2).at, hook, verdict.take().unwrap());
        }
        driver.on_hook_done(at(2).at, exit, HookOutcome::Returned);
        let mut effects = driver.settle_step();
        assert_eq!(driver.activity.agent_name(), "intake");

        if let Some(verdict) = verdict {
            driver.on_hook_done(at(3).at, hook, verdict);
            effects.extend(driver.settle_step());
        }
        let recheck = effects
            .into_iter()
            .find_map(|effect| match effect {
                VoiceEffect::Host(VoiceHostEvent::Hook(HookCall::OnUserTurnCompleted {
                    id,
                    agent,
                    turn: None,
                    new_transcript,
                    chat_ctx,
                    ..
                })) => {
                    assert_eq!(agent, "intake");
                    assert_eq!(new_transcript, "Edited booking request.");
                    assert_eq!(texts(chat_ctx.iter()), ["Context from the hook."]);
                    Some(id)
                }
                _ => None,
            })
            .expect("recheck on the incoming agent");
        driver.on_hook_done(
            at(3).at,
            recheck,
            HookOutcome::Turn(vec![TurnEdit::Guardrail(Box::new(GuardrailAction {
                block: true,
                ..Default::default()
            }))]),
        );
        assert!(
            !driver
                .settle_step()
                .iter()
                .any(|effect| matches!(effect, VoiceEffect::StartSpeech { .. }))
        );
        let user = driver.session.chat_ctx.user_turn_message(TurnId(1)).unwrap();
        assert_eq!(user.raw_text_content().as_deref(), Some("Edited booking request."));
    }
}

#[test]
fn words_before_a_tool_call_do_not_count_as_asking() {
    use crate::experts::{ExpertTool, Floor, Presentation};
    let mut driver = crate::agent_session::tests::driver();
    let tools = [ExpertTool::remote("travel", "travel", Some(0))];
    let floor = Floor { tools: &tools, free: true, task: false };
    let speech = driver
        .start_speech(Ts::ZERO, SpeechSpec::new(SpeechKind::TurnReply, ReplySource::Llm, true));
    let experts = &mut driver.session.experts;
    experts.open("booking", tools[0].clone());
    experts.recorded("booking");
    experts.ask("booking", "date", "Which date?".into(), false, None);
    let questions = experts.for_turn(floor, |_| true);
    experts.presenting(speech, questions);
    experts.person_turn();
    driver.activity.speech_scheduler.speech_mut(speech).unwrap().authorize_generation();
    let preamble = ChatMessage::text("preamble", Role::Assistant, "Let me check.", UNIX_EPOCH);
    driver.step_spoken(Ts::ZERO, speech, 1, false, true, true, Some(Box::new(preamble)));
    assert_eq!(driver.session.experts.next(floor), None);
    driver.step_spoken(Ts::ZERO, speech, 2, true, false, false, None);
    assert!(matches!(driver.session.experts.next(floor), Some(Presentation::Questions(_))));
    assert_eq!(driver.session.experts.next(floor), None);
}

#[test]
fn a_cut_confirmation_offers_only_its_actual_words_and_only_for_that_request() {
    use crate::experts::{ExpertTool, Floor, Presentation};
    use lk_agents_abi::session::InputRequestRef;

    let mut driver = crate::agent_session::tests::driver();
    let tools = [ExpertTool::remote("travel", "travel", Some(0))];
    let floor = Floor { tools: &tools, free: true, task: false };
    let question = "The fare is $106. Do you confirm I should book these flights?";
    let reference = InputRequestRef::RemoteTask {
        remote_id: "travel".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            task_id: "booking".into(),
            context_id: "trip".into(),
        },
        request_id: "confirm".into(),
    };
    let speech = driver.start_speech(
        Ts::ZERO,
        SpeechSpec::new(SpeechKind::Say, ReplySource::Text(question.into()), true),
    );
    let experts = &mut driver.session.experts;
    experts.open("call", tools[0].clone());
    experts.recorded("call");
    experts.ask("call", "ask", question.into(), true, Some(reference.clone()));
    let Some(Presentation::Questions(questions)) = experts.next(floor) else {
        panic!("no confirmation");
    };
    experts.presenting(speech, questions);
    assert!(driver.remote_prompt_candidates().is_empty(), "nothing has played");

    // The caller's turn can interrupt the prompt before the playout receipt arrives.
    driver.session.experts.presentation_ended(speech, true);
    driver.activity.speech_scheduler.speech_mut(speech).unwrap().authorize_generation();
    let mut heard = ChatMessage::text(
        "prefix",
        Role::Assistant,
        "The fare is $106. Do you confirm I should book these",
        UNIX_EPOCH,
    );
    heard.interrupted = true;
    driver.step_spoken(Ts::ZERO, speech, 1, true, false, false, Some(Box::new(heard.clone())));
    let candidates = driver.remote_prompt_candidates();
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].presentation, heard);
    assert_eq!(candidates[0].question, question);
    assert_eq!(candidates[0].reference, reference);
    assert!(driver.session.experts.collect(floor).is_empty(), "the prefix is not a receipt");
    assert_eq!(driver.session.experts.next(floor), None, "replayed before the reply");
    driver.session.experts.person_turn();
    assert!(matches!(driver.session.experts.next(floor), Some(Presentation::Questions(_))));
    driver.session.experts.ask("call", "other", "Add insurance?".into(), true, None);
    assert!(driver.remote_prompt_candidates().is_empty(), "a new request inherited the prefix");
}
