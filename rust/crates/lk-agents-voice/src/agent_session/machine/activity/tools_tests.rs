use crate::agent_session::ToolUpdate;
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::tool_executor::{HostedTool, Running, ToolOutcome};
use lk_agents_abi::agent::{AgentCallbacks, Invocation};
use lk_agents_abi::errors::HostError;
use lk_agents_abi::{BoxFuture, HostRef, Ts};
use std::sync::Arc;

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

/// A tool that updated and then returns nothing leaves its end on the record, so the record stops
/// saying that it still runs, and asks for no reply.
#[test]
fn a_silent_return_after_an_update_is_recorded() {
    for silent in [ToolOutcome::Nothing, ToolOutcome::StopResponse] {
        let mut driver = crate::agent_session::tests::driver();
        let mut tool = running("run", 1);
        tool.updates = 1;
        driver.activity.tools.running.push(tool);
        let end = ToolUpdate::Final { report: silent.into() };
        driver.on_tool_update(Ts::ZERO, "run".into(), 1, "reused".into(), end);

        let output = driver.session.chat_ctx.items().find_map(|item| match item {
            lk_agents_abi::ChatItem::FunctionCallOutput(output) => Some(output.clone()),
            _ => None,
        });
        let output = output.expect("the tool's end is on the record");
        assert_eq!(output.output, "");
        assert!(!output.reply_required);
        assert!(driver.activity.tools.pending.is_empty());
    }
}

/// The deferred reply a detached tool's `update` asks for, as it starts.
fn deferred_reply(update: ToolUpdate) -> Box<crate::generation::ReplyContext> {
    use crate::agent_session::effects::VoiceEffect;
    let mut driver = crate::agent_session::tests::driver();
    let mut tool = running("run", 1);
    tool.updates = 1;
    driver.activity.tools.running.push(tool);
    driver.on_tool_update(Ts::ZERO, "run".into(), 1, "reused".into(), update);
    let render = (driver.take_outbox().into_iter())
        .find_map(|effect| match effect {
            VoiceEffect::RenderToolHandlingTemplate {
                rendering: crate::tool_executor::Rendering::ToolReply { render },
                ..
            } => Some(render),
            _ => None,
        })
        .expect("the deferred reply's instructions are rendered");
    driver.tool_reply_rendered(Ts::ZERO, render, Some("Tell the person.".into()));
    (driver.settle_step().into_iter())
        .find_map(|effect| match effect {
            VoiceEffect::StartSpeech { context, .. } => Some(context),
            _ => None,
        })
        .expect("the deferred reply starts")
}

#[test]
fn a_final_results_deferred_reply_may_call_tools() {
    let result = ToolOutcome::Value {
        text: "Booked.".into(),
        reply_required: true,
        verbatim: false,
        more: None,
    };
    let reply = deferred_reply(ToolUpdate::Final { report: result.into() });
    assert_eq!(reply.tool_choice, None);
}

#[test]
fn a_deferred_reply_covering_only_updates_forbids_tools() {
    let progress = ToolUpdate::Progress {
        message: "Still checking.".into(),
        raw: "Still checking.".into(),
        reply_required: true,
    };
    let reply = deferred_reply(progress);
    assert_eq!(reply.tool_choice, Some(lk_agents_abi::ToolChoice::Forbidden));
}

/// The endpoint of the remote backend tool `booking` that [`backend_driver`]'s agent offers.
pub(crate) const BACKEND: &str = "https://back.office/agents/booking";

/// A test driver whose agent offers one tool, `booking`, that delegates to [`BACKEND`].
pub(crate) fn backend_driver() -> crate::agent_session::VoiceDriver {
    use crate::tool_executor::{AgentFrame, Toolset};
    use lk_agents_abi::agent::{
        AgentCallbacks, AgentDefinition, FunctionToolInfo, OutputSpec, Retries,
    };
    use lk_agents_abi::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
    struct Frame(AgentDefinition);
    impl AgentFrame for Frame {
        fn definition(&self) -> &AgentDefinition {
            &self.0
        }
        fn host(&self) -> &Arc<dyn AgentCallbacks> {
            unreachable!("the backend tool is never hosted here")
        }
        fn host_context(&self) -> &lk_agents_abi::HostRef {
            unreachable!("the backend tool is never hosted here")
        }
    }
    let spec = lk_agents_abi::ToolSpec {
        name: "booking".into(),
        description: "Booking backend".into(),
        json_schema: serde_json::json!({"type":"object"}),
        flags: Default::default(),
        provider_tool: None,
    };
    let frame = Frame(AgentDefinition {
        name: "agent".into(),
        instructions: String::new(),
        dynamic_instructions: false,
        tools: vec![FunctionToolInfo {
            spec,
            raw_schema: true,
            needs_approval: None,
            on_duplicate: DuplicateMode::Allow,
            duplicate_scope: DuplicateScope::Name,
            retries: None,
            remote: Some(BACKEND.into()),
            local_agent: None,
        }],
        output: OutputSpec::Text { validated: false },
        retries: Retries::default(),
    });
    let mut driver = crate::agent_session::tests::driver();
    driver.activity.update_tools(Toolset { agent: Some(Arc::new(frame)), ..Default::default() });
    driver
}

/// The reply presenting the `booking` backend's result `Booked for Friday.`, as it starts.
fn backend_result_reply()
-> (crate::agent_session::VoiceDriver, Box<crate::generation::ReplyContext>) {
    use crate::agent::{Source, Visibility};
    use crate::agent_session::effects::VoiceEffect;
    use crate::experts::ExpertTool;
    use lk_agents_abi::{FunctionCall, FunctionCallOutput};
    let mut driver = backend_driver();
    let call = FunctionCall {
        id: "booking-call".into(),
        call_id: "booking".into(),
        name: "booking".into(),
        arguments: "{}".into(),
        created_at: std::time::UNIX_EPOCH,
        extra: Default::default(),
        group_id: None,
    };
    let running = "The task is still running.";
    let pending =
        FunctionCallOutput::new(call.output_id(), "booking", running, false, call.created_at);
    driver.commit_item(call.into(), Source::HostCtx, Visibility::Both);
    driver.commit_item(pending.into(), Source::HostCtx, Visibility::Both);
    let experts = &mut driver.session.experts;
    experts.open("booking-call_out", ExpertTool::remote(BACKEND, "booking"));
    experts.recorded("booking-call_out");
    let result = ToolOutcome::Value {
        text: "Booked for Friday.".into(),
        reply_required: true,
        verbatim: false,
        more: None,
    };
    experts.outcome("booking-call_out", result);
    driver.try_present_experts(Ts::ZERO);
    let reply = (driver.settle_step().into_iter())
        .find_map(|effect| match effect {
            VoiceEffect::StartSpeech { context, .. } => Some(context),
            _ => None,
        })
        .expect("the result is presented");
    (driver, reply)
}

#[test]
fn a_backends_result_may_call_tools() {
    assert_eq!(backend_result_reply().1.tool_choice, None);
}

#[test]
fn a_backends_result_is_on_the_record_before_its_reply_starts() {
    // a later step of the reply, after a tool call, reads the result there
    let (driver, _) = backend_result_reply();
    let output = driver.session.chat_ctx.items().find_map(|item| match item {
        lk_agents_abi::ChatItem::FunctionCallOutput(o) if o.id == "booking-call_out" => {
            Some(o.output.clone())
        }
        _ => None,
    });
    assert_eq!(output.as_deref(), Some("Booked for Friday."));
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
    let tools = [ExpertTool::remote("https://expert.invalid/agent", "lookup")];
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
    assert!(matches!(
        driver.session.experts.next(floor()),
        Some(Presentation::Outcomes(resolved))
            if matches!(resolved.as_slice(), [r] if r.outcome == ToolOutcome::Nothing)
    ));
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
    for caller in [VoiceCommandOrigin::Host, VoiceCommandOrigin::Hook { hook: "on_enter".into() }] {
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
