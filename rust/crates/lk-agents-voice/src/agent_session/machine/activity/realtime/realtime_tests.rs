use super::*;
use crate::agent_session::Now;
use crate::agent_session::tests::realtime_driver;
use crate::generation::GenEvent;
use lk_agents_abi::ChatItem;
use lk_agents_abi::voice::events::AgentState;

#[test]
fn a_final_keeps_its_placeholder_before_later_text_with_the_same_timestamp() {
    let mut driver = crate::agent_session::tests::driver();
    let onset = std::time::UNIX_EPOCH + Duration::from_secs(1);
    driver.mirror_remote_item(None, ChatMessage::text("input", Role::User, "", onset).into());
    driver.commit_item(
        ChatMessage::text("text", Role::Assistant, "Sent by text.", onset).into(),
        Source::HostCtx,
        Visibility::Both,
    );
    driver.handle(
        None,
        Now {
            at: Ts::ZERO.saturating_add(Duration::from_secs(3)),
            wall: std::time::UNIX_EPOCH + Duration::from_secs(3),
        },
    );
    driver.take_outbox();
    driver.upsert_user_transcript(
        rt::InputTranscription {
            item_id: "input".into(),
            transcript: "What?".into(),
            is_final: true,
            ..Default::default()
        },
        None,
    );
    let history: Vec<_> = driver
        .session
        .chat_ctx
        .history()
        .filter(|item| matches!(item.id(), "input" | "text"))
        .collect();
    assert_eq!(history.iter().map(|item| item.id()).collect::<Vec<_>>(), ["input", "text"]);
    assert_eq!(history[0].created_at(), onset);
    let effects = driver.settle_step();
    let snapshot = effects.iter().position(|effect| matches!(effect,
        crate::agent_session::effects::VoiceEffect::Emit(SessionEvent::HistoryReloaded { items })
            if items.iter().filter(|item| matches!(item.id(), "input" | "text"))
                .map(ChatItem::id).collect::<Vec<_>>() == ["input", "text"]
    )).expect("the host receives the native order, including the promoted placeholder");
    let added = effects.iter().position(|effect| matches!(effect,
        crate::agent_session::effects::VoiceEffect::Emit(SessionEvent::ConversationItemAdded { item, .. }) if item.id() == "input"
    )).unwrap();
    assert!(snapshot < added, "the final-transcript callback reads its accepted native position");
}

#[test]
fn a_revised_heard_message_updates_host_history_without_announcing_a_second_item() {
    use crate::agent_session::effects::VoiceEffect;
    let mut driver = crate::agent_session::tests::driver();
    let source = Source::Remote { item_id: "reply".into() };
    driver.commit_item(
        ChatMessage::text("reply", Role::Assistant, "Hello", std::time::UNIX_EPOCH).into(),
        source.clone(),
        Visibility::Both,
    );
    driver.settle_step();
    driver.take_outbox();
    driver.commit_item(
        ChatMessage::text("reply", Role::Assistant, "Hello there.", std::time::UNIX_EPOCH).into(),
        source,
        Visibility::Both,
    );
    let effects = driver.settle_step();
    assert!(effects.iter().any(|effect| matches!(effect,
        VoiceEffect::Emit(SessionEvent::HistoryReloaded { items }) if items.iter().any(|item|
            item.id() == "reply" && item.as_message().and_then(ChatMessage::raw_text_content).as_deref() == Some("Hello there."))
    )), "the host's history observes the accepted revision");
    assert!(!effects.iter().any(|effect| matches!(effect,
        VoiceEffect::Emit(SessionEvent::ConversationItemAdded { item, .. }) if item.id() == "reply"
    )), "one heard message still has one added-item notification");
}

#[test]
fn a_final_transcript_republishes_a_restored_placeholder_under_the_same_id() {
    use crate::agent_session::effects::VoiceEffect;
    let mut driver = crate::agent_session::tests::driver();
    driver.commit_item(
        ChatMessage::text("input", Role::User, "", std::time::UNIX_EPOCH).into(),
        Source::HostCtx,
        Visibility::Both,
    );
    driver.settle_step();
    driver.take_outbox();
    driver.upsert_user_transcript(
        rt::InputTranscription {
            item_id: "input".into(),
            transcript: "Can you hear me?".into(),
            is_final: true,
            ..Default::default()
        },
        None,
    );
    let effects = driver.settle_step();
    assert!(effects.iter().any(|effect| matches!(effect,
        VoiceEffect::Emit(SessionEvent::ConversationItemAdded { item, .. })
            if item.id() == "input"
                && item.as_message().and_then(ChatMessage::raw_text_content).as_deref()
                    == Some("Can you hear me?"))));
    assert_eq!(driver.session.chat_ctx.history().filter(|item| item.id() == "input").count(), 1);
}

/// When a realtime model never sends the reply its tools asked for, the agent listens again.
/// https://github.com/livekit/agents/pull/5725 https://github.com/livekit/agents/issues/1155
#[test]
#[ignore = "https://github.com/livekit/agents/pull/5725 reproduces: auto_reply_expected survives the follow-up timeout, so the agent stays thinking"]
fn a_missing_auto_tool_reply_returns_the_agent_to_listening() {
    let mut driver = realtime_driver();
    let rt = driver.activity.realtime_activity_mut().expect("a realtime activity");
    rt.state.caps.auto_tool_reply_generation = true;
    rt.session.capabilities.auto_tool_reply_generation = true;
    let request =
        Request::GenerateReply { instructions: None, tool_choice: None, read_back: false };
    let speech = driver
        .realtime_request(Ts::ZERO, request, None, None, VoiceRunParticipation::Outside)
        .expect("a speech for the reply");
    driver.settle_step();
    let created =
        rt::GenerationCreated { response_id: "resp-1".into(), req_id: Some("_rt_0002".into()) };
    driver.on_realtime(Ts::ZERO, RealtimeWake::Event(Event::GenerationCreated(created)));
    driver.settle_step();
    let wake = RealtimeWake::ToolsDone { speech, step: 1, ask: true, tool_choice: None };
    driver.on_realtime(Ts::ZERO, wake);
    // Its tools ran: the agent thinks while the server composes the reply they asked for.
    driver.set_agent_state(Ts::ZERO, AgentState::Thinking);
    driver.settle_step();
    driver.take_outbox();

    // The server never starts the follow-up: its 5 s wait runs out.
    let late = Ts::ZERO.saturating_add(AUTO_TOOL_REPLY_TIMEOUT);
    let effects = driver.handle(None, Now { at: late, wall: std::time::UNIX_EPOCH });
    assert!(
        effects.iter().any(|effect| matches!(effect,
            crate::agent_session::effects::VoiceEffect::CloseRealtimePlayer(id) if *id == speech)),
        "the speech ends on what it spoke"
    );
    let outcome = crate::generation::TurnOutcome {
        forwarded_text: "Let me check.".into(),
        assistant_message: None,
        cut_at: None,
    };
    let done = GenEvent::Done { speech, outcome: Box::new(outcome), interrupted: false };
    driver.on_generation(late, done);
    assert_eq!(
        driver.session.states.agent_state(),
        AgentState::Listening,
        "a timed-out follow-up still holds the agent thinking"
    );
}

/// A reply asked of a session that is swapped out before answering keeps its speech and is asked
/// of the new session, with its instructions, after the new session's frame.
#[test]
fn a_reply_the_old_session_never_answered_is_asked_again_after_a_swap() {
    use crate::agent_session::effects::VoiceEffect;
    let mut driver = realtime_driver();
    let request = Request::GenerateReply {
        instructions: Some("greet the user".into()),
        tool_choice: None,
        read_back: false,
    };
    let speech = driver
        .realtime_request(Ts::ZERO, request, None, None, VoiceRunParticipation::Outside)
        .expect("a speech for the reply");
    let asked = |effects: &[VoiceEffect]| {
        effects.iter().position(|e| {
            matches!(e, VoiceEffect::Realtime { command: RealtimeCommand::GenerateReply(r), .. }
                if r.instructions.as_deref() == Some("greet the user"))
        })
    };
    assert!(asked(&driver.settle_step()).is_some(), "the reply is asked of the first session");

    driver.on_realtime(Ts::ZERO, RealtimeWake::Event(Event::SessionSwapped { regenerate: true }));
    let effects = driver.settle_step();
    let frame = effects.iter().position(|e| {
        matches!(e, VoiceEffect::Realtime { command: RealtimeCommand::UpdateChatCtx(_), .. })
    });
    let replies = effects
        .iter()
        .filter(|e| {
            matches!(e, VoiceEffect::Realtime { command: RealtimeCommand::GenerateReply(_), .. })
        })
        .count();
    assert!(frame.is_some() && asked(&effects) > frame, "asked again after the frame: {effects:?}");
    assert_eq!(replies, 1, "asked once, not regenerated besides: {effects:?}");
    let handle = driver.activity.speech_scheduler.speech(speech).expect("the speech is kept");
    assert!(!handle.interrupted(), "the caller's speech is the one the new session answers");
}

/// A model whose server replies on its own cannot keep `allow_interruptions=False`: the caller is
/// told once per session, not at each reply the server starts.
#[test]
fn the_ignored_allow_interruptions_warning_is_sent_once() {
    use crate::agent_session::effects::VoiceEffect;
    let mut driver = realtime_driver();
    let rt = driver.activity.realtime_activity_mut().expect("a realtime activity");
    rt.session.capabilities.turn_detection = true;
    rt.session.capabilities.auto_turn_reply_generation = true;
    let _ = driver
        .activity
        .audio_recognition
        .set_turn_detection_mode(Ts::ZERO, TurnDetectionMode::RealtimeLlm);
    driver.session.config.edit(|o, _| o.turn.interruption.enabled = Some(false));
    let mut warnings = 0;
    for response in ["resp-1", "resp-2"] {
        let created = rt::GenerationCreated { response_id: response.into(), req_id: None };
        driver.on_realtime(Ts::ZERO, RealtimeWake::Event(Event::GenerationCreated(created)));
        warnings += (driver.settle_step().iter())
            .filter(|effect| {
                matches!(effect, VoiceEffect::Emit(SessionEvent::Diagnostic(d))
                    if d.message.starts_with("allow_interruptions=False is ignored"))
            })
            .count();
    }
    assert_eq!(warnings, 1);
}
