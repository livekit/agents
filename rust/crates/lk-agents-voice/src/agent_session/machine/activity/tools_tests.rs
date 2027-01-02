use crate::agent_session::ToolUpdate;
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::tool_executor::{HostedTool, Running, ToolOutcome, answer, pair_for};
use lk_agents_abi::agent::{AgentCallbacks, Invocation};
use lk_agents_abi::errors::HostError;
use lk_agents_abi::{BoxFuture, ChatItem, ChatMessage, HostRef, Role, Ts};
use lk_agents_core::llm::provider_format::group_tool_calls;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

#[test]
fn a_tool_result_replacing_a_reloaded_output_notifies_history_observers() {
    use crate::agent::{Source, Visibility};
    use crate::agent_session::effects::VoiceEffect;
    use crate::events::SessionEvent;
    use lk_agents_abi::{FunctionCall, FunctionCallOutput};

    let mut driver = crate::agent_session::tests::driver();
    let call = FunctionCall {
        id: "call-item".into(),
        call_id: "call".into(),
        name: "lookup".into(),
        arguments: "{}".into(),
        created_at: std::time::UNIX_EPOCH,
        extra: Default::default(),
        group_id: None,
    };
    driver.commit_item(call.clone().into(), Source::HostCtx, Visibility::Both);
    driver.commit_item(
        FunctionCallOutput::new("output", "call", "old", false, std::time::UNIX_EPOCH).into(),
        Source::HostCtx,
        Visibility::Both,
    );
    driver.settle_step();
    driver.take_outbox();
    let mut revised_call = call;
    revised_call.extra.insert("accepted".into(), serde_json::Value::Bool(true));
    driver.commit_item(
        revised_call.into(),
        Source::ToolCall { speech: SpeechId(1), step: 1 },
        Visibility::Both,
    );
    driver.commit_item(
        FunctionCallOutput::new("output", "call", "current", false, std::time::UNIX_EPOCH).into(),
        Source::ToolOutput { speech: SpeechId(1), step: 1 },
        Visibility::Both,
    );
    let effects = driver.settle_step();
    let revised: Vec<_> = effects
        .iter()
        .filter_map(|effect| match effect {
            VoiceEffect::Emit(SessionEvent::ConversationItemAdded { item, .. }) => {
                Some(item.as_ref())
            }
            _ => None,
        })
        .collect();
    assert_eq!(revised.len(), 2, "both accepted revisions reach history observers");
    assert!(
        matches!(&revised[1], lk_agents_abi::ChatItem::FunctionCallOutput(output) if output.output == "current")
    );
    assert_eq!(driver.session.chat_ctx.history().filter(|item| item.id() == "output").count(), 1);
}

struct UnusedHost;

impl AgentCallbacks for UnusedHost {
    fn render_instructions<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
    ) -> BoxFuture<'a, Result<String, HostError>> {
        unreachable!()
    }
    fn list_tools<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
    ) -> BoxFuture<'a, Result<Vec<lk_agents_abi::agent::FunctionToolInfo>, HostError>> {
        unreachable!()
    }
    fn prepare_tool<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
        _: serde_json::Map<String, serde_json::Value>,
    ) -> BoxFuture<
        'a,
        Result<
            Result<
                lk_agents_abi::agent::PreparedArguments,
                lk_agents_abi::agent::ToolArgumentError,
            >,
            HostError,
        >,
    > {
        unreachable!()
    }
    fn read_back<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
        _: &'a HostRef,
    ) -> BoxFuture<'a, Result<lk_agents_abi::agent::ReadBackAnswer, HostError>> {
        unreachable!()
    }
    fn run_tool<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
        _: &'a HostRef,
    ) -> BoxFuture<'a, Result<lk_agents_abi::agent::ToolCompletion, HostError>> {
        unreachable!()
    }
    fn validate_output<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a Invocation,
        _: lk_agents_abi::agent::OutputCandidate,
    ) -> BoxFuture<'a, Result<lk_agents_abi::agent::ValidatedOutput, HostError>> {
        unreachable!()
    }
    fn cancel(&self, _: &Invocation) {
        unreachable!()
    }
}

pub(in crate::agent_session::machine::activity) fn running(
    invocation_id: &str,
    operation: u64,
) -> Running {
    let speech = SpeechId(7);
    let call = lk_agents_abi::FunctionCall {
        id: "new-call-item".into(),
        call_id: "reused".into(),
        name: "lookup".into(),
        arguments: "{}".into(),
        created_at: std::time::UNIX_EPOCH,
        extra: Default::default(),
        group_id: None,
    };
    let invocation = Invocation {
        operation,
        invocation_id: invocation_id.into(),
        agent_name: "agent".into(),
        execution_id: None,
        frame_id: None,
        history: Vec::new(),
        function_call: Some(call.clone()),
        approval: None,
        speech: None,
        host_context: None,
    };
    Running {
        output_id: call.output_id(),
        call,
        run_call: None,
        identity: None,
        executing: true,
        speech,
        step: 1,
        updates: 0,
        early: Vec::new(),
        hosted: HostedTool { host: Arc::new(UnusedHost), speech, invocation },
    }
}

/// A detached tool's progress and final updates each get a distinct, provider-safe call id.
/// https://github.com/livekit/agents/issues/5652
#[test]
fn detached_tool_updates_get_distinct_provider_safe_call_ids() {
    let mut driver = crate::agent_session::tests::driver();
    let mut tool = running("run", 1);
    tool.call.id.push_str("/fnc_0");
    tool.output_id = tool.call.output_id();
    tool.updates = 1;
    driver.activity.tools.running.push(tool);
    let done = ToolOutcome::Value {
        text: "done".into(),
        reply_required: false,
        verbatim: false,
        more: None,
    };

    for update in [
        ToolUpdate::Progress { message: "first".into(), raw: "first".into(), reply_required: true },
        ToolUpdate::Progress {
            message: "second".into(),
            raw: "second".into(),
            reply_required: true,
        },
        ToolUpdate::Final { report: done.into() },
    ] {
        driver.on_tool_update(Ts::ZERO, "run".into(), 1, "reused".into(), update);
    }

    let calls: std::collections::BTreeSet<_> = driver
        .session
        .chat_ctx
        .items()
        .filter_map(|item| match item {
            lk_agents_abi::ChatItem::FunctionCall(call) => Some(call.call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 3, "{calls:?}");
    let provider_safe =
        |id: &str| id.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b));
    assert!(calls.iter().all(|id| provider_safe(id)), "{calls:?}");
}

#[test]
fn a_silent_end_while_rendering_keeps_only_the_other_calls_progress() {
    use crate::tool_executor::ToolReply;

    let progress = |text: &str| ToolUpdate::Progress {
        message: text.into(),
        raw: text.into(),
        reply_required: true,
    };
    for outcome in [ToolOutcome::Nothing, ToolOutcome::StopResponse, ToolOutcome::Cancelled] {
        let mut driver = crate::agent_session::tests::driver();
        driver.claim_user_turn(Ts::ZERO);
        for id in ["a", "b"] {
            let mut tool = running(id, 1);
            tool.call.id = id.into();
            tool.output_id = tool.call.output_id();
            tool.updates = 1;
            driver.activity.tools.running.push(tool);
            driver.on_tool_update(Ts::ZERO, id.into(), 1, "reused".into(), progress(id));
        }
        driver.release_user_turn(Ts::ZERO);
        driver.try_deliver_tool_reply();
        let Some(ToolReply::Rendering { render, batch, .. }) = &driver.activity.tools.reply else {
            panic!("expected a shared reply");
        };
        assert_eq!(batch.update_ids(), ["a_update_1", "b_update_1"]);
        let stale = *render;
        driver.on_tool_update(Ts::ZERO, "a".into(), 1, "reused".into(), progress("more"));
        let update = ToolUpdate::Final { report: outcome.into() };
        driver.on_tool_update(Ts::ZERO, "b".into(), 1, "reused".into(), update);
        driver.tool_reply_rendered(Ts::ZERO, stale, Some("Outdated instructions".into()));

        let Some(ToolReply::Rendering { render, batch, .. }) = &driver.activity.tools.reply else {
            panic!("expected fresh instructions for the remaining call");
        };
        assert_ne!(*render, stale);
        assert_eq!(batch.update_ids(), ["a_update_1", "a_update_2"]);
        driver.tool_reply_rendered(Ts::ZERO, *render, None);
        let Some(ToolReply::Speaking { update_ids, .. }) = &driver.activity.tools.reply else {
            panic!("expected a reply for the remaining call");
        };
        assert_eq!(update_ids, &["a_update_1", "a_update_2"]);
    }
}

/// The provider formats group the calls whose ids share the part before `/`, as a call and its
/// later pairs do. A later pair is still sent where it arrived, not beside its first call.
#[test]
fn a_later_pair_is_sent_where_it_arrived() {
    let mut run = running("run", 1);
    run.call.id = "item_1/fnc_0".into();
    let value = |text: &str| ToolOutcome::Value {
        text: text.into(),
        reply_required: true,
        verbatim: false,
        more: None,
    };
    let first = answer(&run.call, value("still running").into(), UNIX_EPOCH);
    let words = ChatMessage::text("newer", Role::User, "Hello?", UNIX_EPOCH);
    let last =
        pair_for(&run, "item_1/fnc_0_final", value("done").into(), UNIX_EPOCH, || "item_2".into());
    let items: [ChatItem; 5] = [
        first.call.into(),
        first.output.into(),
        words.into(),
        last.call.into(),
        last.output.into(),
    ];
    let groups = group_tool_calls(&items).unwrap().groups;
    let outputs = |i: usize| groups[i].tool_outputs.iter().map(|o| &*o.output).collect::<Vec<_>>();
    assert_eq!(groups.len(), 3, "{groups:?}");
    assert_eq!((outputs(0), outputs(2)), (vec!["still running"], vec!["done"]));
}

#[test]
fn queued_progress_and_final_reports_cannot_target_a_reused_call_id() {
    let mut driver = crate::agent_session::tests::driver();
    driver.activity.tools.running.push(running("new-run", 2));
    let progress = || ToolUpdate::Progress {
        message: "working".into(),
        raw: "working".into(),
        reply_required: true,
    };
    driver.on_tool_update(Ts::ZERO, "old-run".into(), 2, "reused".into(), progress());
    driver.on_tool_update(
        Ts::ZERO,
        "new-run".into(),
        1,
        "reused".into(),
        ToolUpdate::Final { report: ToolOutcome::Nothing.into() },
    );
    assert!(driver.activity.tools.running[0].early.is_empty(), "stale receipt mutated replacement");
    driver.on_tool_update(Ts::ZERO, "new-run".into(), 2, "reused".into(), progress());
    assert_eq!(
        driver.activity.tools.running[0].early.len(),
        1,
        "the current callback still reports progress"
    );
}

#[test]
fn simultaneous_same_call_ids_use_the_exact_update_and_terminal_owner() {
    let mut driver = crate::agent_session::tests::driver();
    driver.activity.tools.running.push(running("old-run", 1));
    driver.activity.tools.running.push(running("new-run", 2));
    driver.on_tool_update(
        Ts::ZERO,
        "new-run".into(),
        2,
        "reused".into(),
        ToolUpdate::Progress { message: "new".into(), raw: "new".into(), reply_required: true },
    );
    assert!(driver.activity.tools.running[0].early.is_empty());
    assert_eq!(driver.activity.tools.running[1].early.len(), 1);
    driver.activity.tools.running[1].updates = 1;
    driver.on_tool_update(
        Ts::ZERO,
        "new-run".into(),
        2,
        "reused".into(),
        ToolUpdate::Final { report: ToolOutcome::Nothing.into() },
    );
    assert_eq!(driver.activity.tools.running.len(), 1);
    assert_eq!(driver.activity.tools.running[0].hosted.invocation.invocation_id, "old-run");
    driver.activity.tools.running.push(running("replacement", 3));
    driver.on_tool_update(
        Ts::ZERO,
        "new-run".into(),
        2,
        "reused".into(),
        ToolUpdate::Final { report: ToolOutcome::Nothing.into() },
    );
    assert_eq!(
        driver.activity.tools.running.len(),
        2,
        "a stale final must not remove either live owner"
    );
}

#[test]
fn an_experts_question_keeps_the_exact_body_live_for_answer_progress_and_outcome() {
    use crate::experts::{ExpertTool, Floor, Presentation};
    let mut driver = crate::agent_session::tests::driver();
    let mut body = running("expert-run", 4);
    body.updates = 1;
    driver.activity.tools.running.push(body);
    let tools = [ExpertTool::remote("https://expert.invalid/agent", "lookup", Some(0))];
    driver.session.experts.open("new-call-item_out", tools[0].clone());
    driver.session.experts.recorded("new-call-item_out");
    driver.on_tool_update(
        Ts::ZERO,
        "expert-run".into(),
        4,
        "reused".into(),
        ToolUpdate::Final {
            report: ToolOutcome::InputRequired { question: "Which city?".into(), verbatim: false }
                .into(),
        },
    );
    assert_eq!(
        driver.activity.tools.running.len(),
        1,
        "an expert's input requirement is not body completion"
    );
    let floor = || Floor { tools: &tools, free: true, task: false };
    assert!(
        matches!(driver.session.experts.next(floor()), Some(Presentation::Questions(asked)) if asked[0].question == "Which city?")
    );
    let [request] =
        driver.session.experts.collect(floor()).try_into().expect("question owns its reply");
    driver.session.experts.answer(&request).expect("answer keeps original request identity");
    driver.on_tool_update(
        Ts::ZERO,
        "expert-run".into(),
        4,
        "reused".into(),
        ToolUpdate::Progress {
            message: "continued".into(),
            raw: "continued".into(),
            reply_required: true,
        },
    );
    assert!(
        matches!(driver.session.experts.next(floor()), Some(Presentation::Progress(updates)) if updates[0].text == "continued")
    );
    driver.on_tool_update(
        Ts::ZERO,
        "expert-run".into(),
        4,
        "reused".into(),
        ToolUpdate::Final { report: ToolOutcome::Nothing.into() },
    );
    assert!(driver.activity.tools.running.is_empty());
    assert_eq!(driver.session.experts.next(floor()), None, "a silent end is not told");
}

#[test]
fn a_live_tool_can_take_the_floor_after_its_speech_releases_playout() {
    use crate::agent_session::machine::activity::scheduling::{SpeechKind, VoiceRunParticipation};
    let mut driver = crate::agent_session::tests::driver();
    let tool = running("lookup", 1);
    let (speech, state) = driver.new_speech(Some(tool.speech), true);
    assert!(driver.schedule_speech(
        Ts::ZERO,
        speech,
        state,
        SpeechKind::GenerateReply,
        true,
        false,
        VoiceRunParticipation::Outside,
        None,
    ));
    driver.advance_scheduling(Ts::ZERO);
    driver.activity.tools.running.push(tool);
    assert!(!driver.is_idle(), "playout still owns the floor");
    driver.activity.speech_scheduler.spoken(speech, Ts::ZERO);
    assert!(driver.is_idle(), "foreground must not wait for its own tool");
    driver.activity.tools.running[0].updates = 1;
    assert!(!driver.is_idle(), "a detached tool cannot excuse a winding-down speech");
}

#[test]
fn foreground_holds_follow_the_captured_tool_owner_even_with_reused_call_ids() {
    use crate::agent_session::{SpeechCommand, VoiceCommandOrigin};
    let mut driver = crate::agent_session::tests::driver();
    let mut old = running("old-run", 1);
    old.speech = SpeechId(6);
    driver.activity.tools.running.push(old);
    driver.activity.tools.running.push(running("new-run", 2));
    let origin = |invocation_id: &str, operation| VoiceCommandOrigin::Tool {
        invocation_id: invocation_id.into(),
        operation,
        call_id: "reused".into(),
    };
    assert_eq!(driver.tool_speech(&origin("old-run", 1)), Some(SpeechId(6)));
    assert_eq!(driver.tool_speech(&origin("new-run", 2)), Some(SpeechId(7)));
    driver.activity.tools.running.remove(0);
    for (caller, expected) in [
        (origin("old-run", 1), None),
        (origin("new-run", 1), None),
        (origin("new-run", 2), Some(SpeechId(7))),
    ] {
        driver.command_origin = caller;
        driver.on_speech(Ts::ZERO, SpeechCommand::WaitForIdleAndHold { call: None });
        let asks = driver.session.idle.take_waiters();
        assert_eq!(asks.len(), 1);
        assert_eq!(asks[0].speech, expected, "stale tool must not own replacement foreground hold");
    }
    for caller in [
        VoiceCommandOrigin::Host,
        VoiceCommandOrigin::Hook { hook: "on_enter".into() },
        VoiceCommandOrigin::Amd,
        VoiceCommandOrigin::Ivr,
    ] {
        assert_eq!(driver.tool_speech(&caller), None);
    }
}

#[test]
fn forced_reply_cleanup_removes_exact_blocking_owners_and_preserves_other_lifetimes() {
    use crate::agent_session::{Now, effects::VoiceEffect};
    use crate::events::{SessionEvent, ToolEndStatus, ToolLifecycle};
    use crate::tool_executor::CallId;

    let mut driver = crate::agent_session::tests::driver();
    let speech = SpeechId(7);
    let mut first = running("reply", 11);
    first.run_call = Some(CallId(1));
    first.call.id = "first-item".into();
    let mut sibling = running("reply", 12);
    sibling.run_call = Some(CallId(2));
    sibling.call.id = "second-item".into();
    let mut detached = running("reply", 13);
    detached.run_call = Some(CallId(3));
    detached.updates = 1;
    let mut other = running("another-reply", 14);
    other.speech = SpeechId(8);
    other.hosted.speech = SpeechId(8);
    other.run_call = Some(CallId(1));
    driver.activity.tools.running.extend([first, sibling, detached, other]);

    driver.end_live_tools(Ts::ZERO, speech);
    let mut effects = driver.take_outbox();
    effects.extend(driver.handle(None, Now { at: Ts::ZERO, wall: std::time::UNIX_EPOCH }));
    let remaining: Vec<_> = driver
        .activity
        .tools
        .running
        .iter()
        .map(|running| running.hosted.invocation.operation)
        .collect();
    assert_eq!(remaining, [13, 14], "detached and unrelated speech work retain their owners");
    let cancelled: Vec<_> = effects
        .iter()
        .filter_map(|effect| match effect {
            VoiceEffect::CancelTool { hosted, .. } => Some(hosted.invocation.operation),
            _ => None,
        })
        .collect();
    assert_eq!(cancelled, [11, 12], "reused model IDs must not select another execution");
    eprintln!("{effects:#?}");
    let ended: Vec<_> = effects
        .iter()
        .enumerate()
        .filter_map(|(index, effect)| match effect {
            VoiceEffect::Emit(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Ended {
                status,
                ..
            })) => {
                assert_eq!(*status, ToolEndStatus::Cancelled);
                Some(index)
            }
            _ => None,
        })
        .collect();
    assert_eq!(ended.len(), 2, "each blocking owner publishes its end once");
    let first_item = effects
        .iter()
        .position(|effect| {
            matches!(effect,
                VoiceEffect::Emit(SessionEvent::ConversationItemAdded { item, .. })
                    if item.id() == "first-item" || item.id() == "second-item"
            )
        })
        .expect("force cleanup commits the ended calls' pairs");
    assert!(ended.iter().all(|index| *index < first_item), "ends precede committed pairs");

    driver.end_live_tools(Ts::ZERO, speech);
    assert!(driver.take_outbox().is_empty(), "repeated force cleanup must not end an owner twice");
}

/// A detached body returning after the close's hard edge, while the close waits on a
/// conversation save: refused as a late command, its call was never told it ended, and the
/// body's host kept returning into a session that never went quiet.
#[test]
fn a_detached_result_past_the_close_edge_is_told_ended() {
    use crate::agent_session::VoiceCommandOrigin;
    use crate::agent_session::closing::ClosePhase;
    use crate::agent_session::effects::VoiceEffect;
    use crate::agent_session::time::Now;
    use crate::agent_session::{Close, Command, Sent, SpeechCommand, VoiceEvent};
    use crate::events::{SessionEvent, ToolEndStatus, ToolLifecycle};
    use crate::trace::Step;

    let mut driver = crate::agent_session::tests::driver();
    driver.journalled = true;
    driver.begin_closing(Ts::ZERO, Close::default());
    driver.settle_step();
    driver.take_outbox();
    // Held at the edge (a conversation save outstanding) with the detached body still running.
    driver.session.closing.as_mut().expect("closing").phase = ClosePhase::Edge;
    assert!(driver.session.closing_past_edge());
    let mut tool = running("run", 1);
    tool.updates = 1;
    driver.activity.tools.running.push(tool);

    let done = ToolOutcome::Value {
        text: "shipped".into(),
        reply_required: false,
        verbatim: false,
        more: None,
    };
    let final_update = Command::Speech(SpeechCommand::ToolUpdate {
        invocation_id: "run".into(),
        operation: 1,
        call_id: "reused".into(),
        update: ToolUpdate::Final { report: done.into() },
    });
    let effects = driver.handle(
        Some(VoiceEvent::Host(Sent { origin: VoiceCommandOrigin::Host, command: final_update })),
        Now { at: Ts::ZERO, wall: std::time::UNIX_EPOCH },
    );
    let ended: Vec<_> = effects
        .iter()
        .filter_map(|effect| match effect {
            VoiceEffect::Journal(step) => match step.as_ref() {
                Step::Emitted(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Ended {
                    call_id,
                    status,
                    message,
                    ..
                })) => Some((call_id.clone(), *status, message.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(ended, [("reused".to_owned(), ToolEndStatus::Done, Some("shipped".to_owned()))]);
    assert!(driver.activity.tools.running.is_empty(), "the told call no longer runs");
}

/// Neither form of waiting for idle is answered before the reply to a finished tool starts.
#[test]
fn idle_is_not_reached_before_a_result_is_told() {
    use crate::agent_session::SpeechCommand;
    use crate::agent_session::effects::VoiceEffect;
    let now = crate::agent_session::Now { at: Ts::ZERO, wall: std::time::UNIX_EPOCH };
    for wait in [
        SpeechCommand::WaitForIdle { hold: None, call: None },
        SpeechCommand::WaitForIdleAndHold { call: None },
    ] {
        let mut driver = crate::agent_session::tests::driver();
        let mut tool = running("local", 1);
        tool.updates = 1;
        driver.activity.tools.running.push(tool);
        driver.on_speech(Ts::ZERO, wait);
        let done = ToolOutcome::Value {
            text: "Rain at noon.".into(),
            reply_required: true,
            verbatim: false,
            more: None,
        };
        let update = ToolUpdate::Final { report: done.into() };
        driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
        let render = driver.handle(None, now).into_iter().find_map(|effect| match effect {
            VoiceEffect::RenderToolHandlingTemplate {
                rendering: crate::tool_executor::Rendering::ToolReply { render },
                ..
            } => Some(render),
            _ => None,
        });
        assert!(driver.session.idle.has_waiters(), "answered while the instructions render");
        driver.tool_reply_rendered(Ts::ZERO, render.expect("the result is told"), None);
        let effects = driver.handle(None, now);
        assert!(effects.iter().any(|e| matches!(e, VoiceEffect::StartSpeech { .. })));
        assert!(driver.session.idle.has_waiters(), "answered before the reply was said");
    }
}
