use super::*;
use crate::agent::{Source, Visibility};
use crate::agent_session::Now;
use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::machine::activity::scheduling::{PauseCause, SpeechKind};
use crate::agent_session::machine::activity::tools::tests::running;
use crate::agent_session::machine::driver::VoiceEvent;
use crate::generation::ReplySource;
use crate::generation::{GenEvent, TurnOutcome};
use crate::tool_executor::{AgentFrame, Rendering, Toolset};
use lk_agents_abi::agent::{
    AgentCallbacks, AgentDefinition, FunctionToolInfo, OutputSpec, Retries,
};
use lk_agents_abi::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
use lk_agents_abi::{FunctionCallOutput, HostRef, ToolSpec};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

const NOW: Now = Now { at: Ts::ZERO, wall: UNIX_EPOCH };

struct Frame(AgentDefinition);

impl AgentFrame for Frame {
    fn definition(&self) -> &AgentDefinition {
        &self.0
    }
    fn host(&self) -> &Arc<dyn AgentCallbacks> {
        unreachable!("no host callback runs")
    }
    fn host_context(&self) -> &HostRef {
        unreachable!("no host callback runs")
    }
}

/// An agent whose only tool is the remote `lookup`.
fn lookup_agent() -> Arc<Toolset> {
    let spec = ToolSpec {
        name: "lookup".into(),
        description: "Lookup expert".into(),
        json_schema: json!({"type": "object"}),
        flags: Default::default(),
        provider_tool: None,
    };
    let tool = FunctionToolInfo {
        spec: spec.clone(),
        raw_schema: true,
        needs_approval: None,
        on_duplicate: DuplicateMode::Allow,
        duplicate_scope: DuplicateScope::Name,
        retries: None,
        remote: Some("https://expert.test".into()),
        remote_scope: Some(0),
        local_agent: None,
    };
    let definition = AgentDefinition {
        name: "agent".into(),
        instructions: String::new(),
        dynamic_instructions: false,
        tools: vec![tool],
        output: OutputSpec::Text { validated: false },
        retries: Retries::default(),
    };
    Arc::new(Toolset { specs: vec![spec], host: None, agent: Some(Arc::new(Frame(definition))) })
}

/// One more delegation runs; its call has no output on the record yet.
fn delegate(driver: &mut VoiceDriver, id: &str) {
    let mut body = running(id, 1);
    (body.call.id, body.call.call_id) = (id.into(), id.into());
    (body.output_id, body.updates) = (body.call.output_id(), 1);
    let tool = ExpertTool::remote("https://expert.test", "lookup", Some(0));
    driver.session.experts.open(&body.output_id, tool);
    driver.commit_item(body.call.clone().into(), Source::HostCtx, Visibility::Both);
    driver.activity.tools.running.push(body);
}

fn record_running(driver: &mut VoiceDriver, id: &str) {
    let output =
        FunctionCallOutput::new(format!("{id}_out"), id, "still running", false, UNIX_EPOCH);
    driver.commit_item(output.into(), Source::HostCtx, Visibility::Both);
}

/// A session with one recorded, still running delegation per id.
fn delegating(ids: &[&str]) -> VoiceDriver {
    let mut driver = crate::agent_session::tests::driver();
    delegate_running(&mut driver, ids);
    driver
}

/// One recorded, still running delegation per id on `driver`.
pub(in crate::agent_session::machine::activity) fn delegate_running(
    driver: &mut VoiceDriver,
    ids: &[&str],
) {
    driver.activity.toolset = lookup_agent();
    for id in ids {
        delegate(driver, id);
        record_running(driver, id);
    }
    driver.settle_step();
}

fn say(driver: &mut VoiceDriver, id: &str, text: &str) {
    let message = ChatMessage::text(id, lk_agents_abi::Role::Assistant, text, UNIX_EPOCH);
    driver.commit_item(message.into(), Source::HostCtx, Visibility::Both);
}

fn finish(driver: &mut VoiceDriver, id: &str, outcome: ToolOutcome) {
    let update = ToolUpdate::Final { report: outcome.into() };
    driver.on_tool_update(Ts::ZERO, id.into(), 1, id.into(), update);
}

fn value(text: &str, verbatim: bool) -> ToolOutcome {
    ToolOutcome::Value { text: text.into(), reply_required: true, verbatim, more: None }
}

fn end_reply(driver: &mut VoiceDriver, speech: SpeechId) {
    let outcome = Box::new(TurnOutcome {
        forwarded_text: String::new(),
        assistant_message: None,
        cut_at: None,
    });
    driver.on_generation(Ts::ZERO, GenEvent::Done { speech, outcome, interrupted: false });
}

/// What each reply started until the session rests was asked: its request, or its fixed text.
fn replies(driver: &mut VoiceDriver) -> Vec<String> {
    let mut replies = Vec::new();
    loop {
        let mut rendered = None;
        for effect in driver.handle(None, NOW) {
            match effect {
                VoiceEffect::RenderToolHandlingTemplate {
                    rendering: Rendering::ToolReply { render },
                    ..
                } => rendered = Some(render),
                VoiceEffect::StartSpeech { context, .. } => replies.push(match context.source {
                    ReplySource::Text(text) => text,
                    _ => format!("{:?}", context.request.chat_ctx.items),
                }),
                _ => {}
            }
        }
        let Some(render) = rendered else { return replies };
        driver.tool_reply_rendered(Ts::ZERO, render, None);
    }
}

/// Two results ready together are told in one reply, with the wording of any pending result.
#[test]
fn results_ready_together_are_told_in_one_reply() {
    let mut driver = delegating(&["a", "b"]);
    driver.claim_user_turn(Ts::ZERO);
    finish(&mut driver, "a", value("Table at seven.", false));
    finish(&mut driver, "b", value("Taxi at six.", false));
    driver.release_user_turn(Ts::ZERO);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    for part in ["Table at seven.", "Taxi at six.", "New results arrived from background tool"] {
        assert!(request.contains(part), "{part}: {request}");
    }
}

/// The reply may be empty only when something was said after the result was recorded.
#[test]
fn a_result_is_maybe_covered_once_the_agent_spoke_after_it() {
    for (spoke, wording) in
        [(false, "Summarize the results naturally"), (true, "You may have already mentioned them")]
    {
        let mut driver = delegating(&["a"]);
        say(&mut driver, "before", "I'm checking.");
        driver.claim_user_turn(Ts::ZERO);
        finish(&mut driver, "a", value("Table at seven.", false));
        if spoke {
            say(&mut driver, "after", "You have a table at seven.");
        }
        driver.release_user_turn(Ts::ZERO);
        let requests = replies(&mut driver);
        assert!(matches!(requests.as_slice(), [r] if r.contains(wording)), "{requests:?}");
    }
}

/// A result that comes before its call's first output is told once that output is recorded.
#[test]
fn a_result_before_its_calls_first_output_is_told_after_it() {
    let mut driver = delegating(&[]);
    delegate(&mut driver, "a");
    finish(&mut driver, "a", value("Table at seven.", false));
    assert_eq!(replies(&mut driver), [""; 0]);
    record_running(&mut driver, "a");
    let requests = replies(&mut driver);
    assert!(matches!(requests.as_slice(), [r] if r.contains("Table at seven.")), "{requests:?}");
}

/// A local tool's result and a backend's, ready together, are told in one reply.
#[test]
fn a_local_result_and_a_backends_are_told_in_one_reply() {
    let mut driver = delegating(&["a"]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    driver.claim_user_turn(Ts::ZERO);
    finish(&mut driver, "a", value("Table at seven.", false));
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    driver.release_user_turn(Ts::ZERO);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    for part in ["Table at seven.", "Rain at noon.", "call_ids: ['a', '"] {
        assert!(request.contains(part), "{part}: {request}");
    }
}

/// A result is told after its own task's exact text.
#[test]
fn a_result_is_told_after_its_tasks_exact_text() {
    let mut driver = delegating(&["a"]);
    driver.claim_user_turn(Ts::ZERO);
    let exact = ToolUpdate::Exact { text: "Reference 42.".into(), call: None };
    driver.on_tool_update(Ts::ZERO, "a".into(), 1, "a".into(), exact);
    finish(&mut driver, "a", value("Table at seven.", false));
    driver.release_user_turn(Ts::ZERO);
    assert_eq!(replies(&mut driver), ["Reference 42."]);
    let said = driver.activity.speech_scheduler.current_speech().expect("the text is being said");
    end_reply(&mut driver, said);
    let requests = replies(&mut driver);
    assert!(matches!(requests.as_slice(), [r] if r.contains("Table at seven.")), "{requests:?}");
}

/// A canceled task gets no reply.
#[test]
fn a_canceled_task_is_not_told() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", ToolOutcome::Cancelled);
    assert_eq!(replies(&mut driver), [""; 0]);
}

/// A result waits while the active agent does not have its tool.
#[test]
fn a_result_waits_for_an_agent_with_its_tool() {
    let mut driver = delegating(&["a"]);
    let toolset = std::mem::take(&mut driver.activity.toolset);
    finish(&mut driver, "a", value("Table at seven.", false));
    assert_eq!(replies(&mut driver), [""; 0]);
    driver.activity.toolset = toolset;
    assert_eq!(replies(&mut driver).len(), 1);
}

/// A verbatim result is said as written, with no other reply.
#[test]
fn a_verbatim_result_is_said_as_written() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", value("Your code is 42.", true));
    assert_eq!(replies(&mut driver), ["Your code is 42."]);
}

/// A local result that comes after a hand-off is in the new agent's reply.
#[test]
fn a_local_result_after_a_handoff_is_in_the_new_agents_reply() {
    let mut driver = delegating(&[]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.note_speech_agent(local.speech, SpeechKind::GenerateReply);
    driver.activity.tools.running.push(local);
    let update = crate::agent_session::tests::agent_update("billing", None);
    driver.update_agent(Ts::ZERO, update);
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    let requests = replies(&mut driver);
    assert!(matches!(requests.as_slice(), [r] if r.contains("Rain at noon.")), "{requests:?}");
}

/// A result is held once, on its call, by the record, the agent's context and the history.
#[test]
fn a_result_is_held_once() {
    for mut driver in
        [crate::agent_session::tests::driver(), crate::agent_session::tests::realtime_driver()]
    {
        driver.activity.toolset = lookup_agent();
        delegate(&mut driver, "a");
        record_running(&mut driver, "a");
        finish(&mut driver, "a", value("Table at seven.", false));
        replies(&mut driver);
        let record = &driver.session.chat_ctx;
        for items in [
            format!("{:?}", record.items().collect::<Vec<_>>()),
            format!("{:?}", record.agent_chat_ctx().items),
            format!("{:?}", record.history().collect::<Vec<_>>()),
        ] {
            assert_eq!(items.matches("Table at seven.").count(), 1, "{items}");
        }
    }
}

#[test]
fn a_corrected_turn_checks_and_replies_with_current_delegated_outputs() {
    use crate::agent::TurnEdit;
    use crate::agent_session::{HookCall, HookOutcome, VoiceHostEvent};
    use crate::audio_recognition::{EndOfTurnInfo, TurnDetectionMode, TurnId};

    let mut driver = delegating(&["a", "b"]);
    driver.activity.hook_bound = Some(std::time::Duration::from_secs(1));
    driver.activity.checks_user_turn = true;
    driver.claim_user_turn(Ts::ZERO);
    let turn = EndOfTurnInfo {
        turn_id: TurnId(1),
        owner: TurnDetectionMode::Vad,
        stt_enabled: true,
        skip_reply: false,
        new_transcript: "Thursday".into(),
        transcript_confidence: 1.0,
        metrics: Default::default(),
        backchannel_over_agent: false,
        late: false,
        snapshot: Default::default(),
        promoted: None,
        stamped_at: None,
    };
    let items = driver.session.chat_ctx.agent_chat_ctx().items;
    driver.issue_turn_hook(Ts::ZERO, turn, crate::telemetry::UserTurnSpan::none(), None);
    let pending = driver.activity.pending_turn.as_mut().unwrap();
    let first_hook = pending.hook;
    pending.info.new_transcript = "Friday".into();
    pending.corrected = true;

    finish(&mut driver, "a", value("Table at seven.", false));
    driver.on_hook_done(
        Ts::ZERO,
        first_hook,
        HookOutcome::Turn(vec![TurnEdit::ReplaceItems(items)]),
    );
    let (recheck, snapshot) = driver
        .take_outbox()
        .into_iter()
        .find_map(|effect| match effect {
            VoiceEffect::Host(VoiceHostEvent::Hook(HookCall::OnUserTurnCompleted {
                id,
                turn: None,
                chat_ctx,
                ..
            })) => Some((id, format!("{chat_ctx:?}"))),
            _ => None,
        })
        .expect("the corrected turn is checked again");
    assert!(snapshot.contains("Table at seven."), "{snapshot}");

    finish(&mut driver, "b", value("Taxi at six.", false));
    driver.on_hook_done(Ts::ZERO, recheck, HookOutcome::Turn(Vec::new()));
    let requests = replies(&mut driver);
    assert!(
        requests.iter().any(|r| {
            r.contains("Friday") && r.contains("Table at seven.") && r.contains("Taxi at six.")
        }),
        "{requests:?}"
    );
}

/// A pipeline request holds a backend's result on its call only.
#[test]
fn a_pipeline_request_holds_a_result_once() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", value("Table at seven.", false));
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    assert_eq!(request.matches("Table at seven.").count(), 1, "{request}");
}

/// The question of the remote task that `delegating(&["flight"])` runs.
fn flight_question() -> lk_agents_abi::session::InputRequestRef {
    lk_agents_abi::session::InputRequestRef::RemoteTask {
        remote_id: "https://expert.test".into(),
        task: lk_agents_abi::delegation::remote::RemoteTaskRef {
            context_id: "trip".into(),
            task_id: "flight".into(),
        },
        request_id: "input_1".into(),
    }
}

fn answer_message(text: &str) -> ChatMessage {
    ChatMessage::text("human", lk_agents_abi::Role::User, text, UNIX_EPOCH)
}

#[test]
fn a_question_waits_for_scheduling_to_resume() {
    let mut driver = delegating(&["flight"]);
    driver.pause_scheduling(Ts::ZERO, PauseCause::Handoff);
    driver.session.experts.ask(
        "flight_out",
        "ask",
        "Which day?".into(),
        false,
        Some(flight_question()),
    );
    assert!(replies(&mut driver).is_empty());
    driver.resume_scheduling(Ts::ZERO);
    let replies = replies(&mut driver);
    assert_eq!(replies.len(), 1);
    assert!(replies[0].contains("Which day?"));
}

fn failed_calls(driver: &VoiceDriver) -> Vec<String> {
    let failed = driver.session.chat_ctx.items().filter_map(|item| match item {
        ChatItem::FunctionCallOutput(output) if output.is_error => Some(output.output.clone()),
        _ => None,
    });
    failed.collect()
}

/// A correction can refuse the send of an answer. Its new words are sent once, and the model
/// hears nothing. An answer that did not change, or that may have been sent, is not sent again.
#[test]
fn a_refused_answer_is_sent_again_only_with_corrected_words() {
    let question = flight_question();
    for (heard, sent, again) in
        [("Friday.", false, true), ("Friday", false, false), ("Friday.", true, false)]
    {
        let mut driver = delegating(&["flight"]);
        let asked = Some(question.clone());
        driver.session.experts.ask("flight_out", "ask", "Which day?".into(), false, asked);
        driver.commit_item(answer_message(heard).into(), Source::HostCtx, Visibility::Both);
        if sent {
            driver.session.experts.response_queued(&question);
        }
        driver.handle(None, NOW);
        let failed = VoiceEvent::RemoteResponseFailed {
            request: question.clone(),
            message: Box::new(answer_message("Friday")),
            error: "refused".into(),
        };
        let forwarded = driver.handle(Some(failed), NOW).into_iter().filter_map(|e| match e {
            VoiceEffect::ForwardRemoteResponse { message, .. } => message.raw_text_content(),
            _ => None,
        });
        assert_eq!(forwarded.collect::<Vec<_>>(), if again { vec!["Friday."] } else { vec![] });
        assert_eq!(failed_calls(&driver).len(), usize::from(!again), "{heard}, sent: {sent}");
    }
}

/// An answer the session could not deliver is a failed call of the task's tool, with the
/// caller's words. A task that ended meanwhile reports only its own outcome.
#[test]
fn an_undelivered_answer_is_a_failed_tool_call() {
    let question = flight_question();
    for ended in [false, true] {
        let mut driver = delegating(&["flight"]);
        let asked = Some(question.clone());
        driver.session.experts.ask("flight_out", "ask", "Which day?".into(), false, asked);
        driver.session.experts.response_queued(&question);
        if ended {
            finish(&mut driver, "flight", value("Booked", false));
            replies(&mut driver);
        }
        driver.remote_response_failed(Ts::ZERO, question.clone(), answer_message("Friday"), "");
        assert_eq!(failed_calls(&driver), if ended { vec![] } else { vec![NOT_DELIVERED] });
        let told = replies(&mut driver);
        assert_eq!(told.len(), usize::from(!ended));
        assert!(ended || told[0].contains(r#"\"request\":\"Friday\",\"task_id\":\"flight\""#));
    }
}

/// What the one command that tells pending results asks of a realtime server.
fn asked_of_server(driver: &mut VoiceDriver) -> String {
    let render = driver.handle(None, NOW).into_iter().find_map(|effect| match effect {
        VoiceEffect::RenderToolHandlingTemplate {
            rendering: Rendering::ToolReply { render },
            ..
        } => Some(render),
        _ => None,
    });
    driver.tool_reply_rendered(Ts::ZERO, render.expect("the results are told"), None);
    let sent: Vec<_> = driver
        .handle(None, NOW)
        .into_iter()
        .filter_map(|effect| match effect {
            VoiceEffect::Realtime { command, .. } => Some(command),
            _ => None,
        })
        .collect();
    let [lk_agents_abi::RealtimeCommand::GenerateReply(reply)] = sent.as_slice() else {
        panic!("{sent:?}")
    };
    format!("{:?}", reply.instructions)
}

/// A realtime reply's instructions carry the text of a local tool's result and of a backend's.
#[test]
fn a_realtime_replys_instructions_carry_each_result() {
    let mut driver = crate::agent_session::tests::realtime_driver();
    driver.activity.toolset = lookup_agent();
    delegate(&mut driver, "a");
    record_running(&mut driver, "a");
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    driver.claim_user_turn(Ts::ZERO);
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    finish(&mut driver, "a", value("Table at seven.", false));
    driver.release_user_turn(Ts::ZERO);
    let asked = asked_of_server(&mut driver);
    assert!(asked.contains("Table at seven.") && asked.contains("Rain at noon."), "{asked}");
}

/// A realtime reply carries a local result that comes after a hand-off.
#[test]
fn a_realtime_reply_carries_a_local_result_after_a_handoff() {
    let mut driver = crate::agent_session::tests::realtime_driver();
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.note_speech_agent(local.speech, SpeechKind::GenerateReply);
    driver.activity.tools.running.push(local);
    let update = crate::agent_session::tests::agent_update("billing", None);
    driver.update_agent(Ts::ZERO, update);
    driver.handle(None, NOW);
    assert_eq!(driver.activity.agent, "billing");
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    let asked = asked_of_server(&mut driver);
    assert!(asked.contains("Rain at noon."), "{asked}");
}
