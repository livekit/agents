use super::*;
use crate::agent::{Source, Visibility};
use crate::agent_session::Now;
use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::machine::activity::tools::tests::running;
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
    let tool = ExpertTool::remote("https://expert.test", "lookup");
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
    driver.activity.toolset = lookup_agent();
    for id in ids {
        delegate(&mut driver, id);
        record_running(&mut driver, id);
    }
    driver.settle_step();
    driver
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

/// A pipeline request holds a backend's result on its call only.
#[test]
fn a_pipeline_request_holds_a_result_once() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", value("Table at seven.", false));
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    assert_eq!(request.matches("Table at seven.").count(), 1, "{request}");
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

/// The step of `speech` ended, having played `heard`.
fn spoken(speech: SpeechId, heard: &str, interrupted: bool, cut_short: bool) -> GenEvent {
    let item = (!heard.is_empty()).then(|| {
        let role = lk_agents_abi::Role::Assistant;
        let mut item = ChatMessage::text(format!("said_{speech}"), role, heard, UNIX_EPOCH);
        item.interrupted = interrupted || cut_short;
        Box::new(item)
    });
    GenEvent::StepSpoken {
        speech,
        step: 1,
        interrupted,
        has_tool_output: false,
        tools_running: false,
        item,
        cut_at: None,
        heard: heard.into(),
        cut_short,
    }
}

/// How a reply's words are cut before their end.
#[derive(Debug, Clone, Copy)]
enum Cut {
    Person,
    Tts,
    TtsBeforeAWord,
    AudioOutput,
}

/// The deferred reply telling a local result and a backend's, cut as `cut` says.
fn cut_deferred_reply(cut: Cut) -> VoiceDriver {
    let mut driver = delegating(&["a"]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    driver.claim_user_turn(Ts::ZERO);
    finish(&mut driver, "a", value("Table at seven.", false));
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    driver.release_user_turn(Ts::ZERO);
    replies(&mut driver);
    let speech = driver.activity.speech_scheduler.current_speech().expect("the results are told");
    let interrupted = match cut {
        Cut::Person => {
            driver.force_interrupt_speech(Ts::ZERO, speech, InterruptCause::Host);
            true
        }
        // a lost voice ends the words early, not the speech
        Cut::Tts | Cut::TtsBeforeAWord => false,
        Cut::AudioOutput => {
            let kind = lk_agents_abi::errors::ErrorKind::Server;
            let error = lk_agents_abi::errors::ApiError::new(kind, "output closed");
            let error = Box::new(lk_agents_abi::errors::ProviderError::Local(error));
            driver.on_generation(Ts::ZERO, GenEvent::OutputFailed { speech, error });
            true
        }
    };
    let heard = if matches!(cut, Cut::TtsBeforeAWord) { "" } else { "Your table" };
    driver.on_generation(Ts::ZERO, spoken(speech, heard, interrupted, !interrupted));
    end_reply(&mut driver, speech);
    driver.handle(None, NOW);
    driver
}

/// The last message of the request that answers the person's next words.
fn next_request_ends_with(driver: &mut VoiceDriver) -> String {
    let id = driver.session.ids.mint("item");
    let user = ChatMessage::text(id, lk_agents_abi::Role::User, "Sorry?", UNIX_EPOCH);
    let spec = SpeechSpec {
        new_message: Some(user),
        ..SpeechSpec::new(SpeechKind::GenerateReply, ReplySource::Llm, true)
    };
    driver.start_speech(Ts::ZERO, spec);
    let request = driver.handle(None, NOW).into_iter().find_map(|effect| match effect {
        VoiceEffect::StartSpeech { context, .. } => Some(context.request),
        _ => None,
    });
    let last = request.and_then(|r| r.chat_ctx.items.last().cloned());
    last.and_then(|item| item.as_message()?.raw_text_content()).unwrap_or_default()
}

/// A deferred reply cut by the person, a failed TTS or a failed audio output leaves its results
/// for the next request, which ends with a note on them that the record never holds.
#[test]
fn the_next_request_hears_of_a_cut_off_deferred_reply_and_the_record_does_not() {
    for (cut, heard) in [
        (Cut::Person, "They heard up to: \"Your table\""),
        (Cut::Tts, "They heard up to: \"Your table\""),
        (Cut::TtsBeforeAWord, "They heard none of that reply."),
        (Cut::AudioOutput, "They heard up to: \"Your table\""),
    ] {
        let mut driver = cut_deferred_reply(cut);
        let note = next_request_ends_with(&mut driver);
        for part in ["\"Table at seven.\"", "\"Rain at noon.\"", heard] {
            assert!(note.contains(part), "{cut:?}: {part} in {note}");
        }
        let recorded =
            driver.session.chat_ctx.items().filter_map(|i| i.as_message()?.raw_text_content());
        assert!(recorded.into_iter().all(|text| !text.contains("may not have told")), "{cut:?}");
    }
}

/// The request a plan waits for, once the person's words are routed.
fn planned(driver: &mut VoiceDriver, plan: crate::agent_session::RequestId) -> Option<String> {
    let mut request = None;
    loop {
        let effects = driver.handle(None, NOW);
        if effects.is_empty() {
            return request;
        }
        for effect in effects {
            match effect {
                VoiceEffect::CaptureInputOffers { speech, request, .. } => {
                    driver.input_offers(speech, request, Vec::new());
                }
                VoiceEffect::RouteInput { speech, request_id, .. } => {
                    let admission = Some(Ok(Default::default()));
                    driver.input_routed(speech, request_id, admission, Default::default());
                }
                VoiceEffect::Answer(id, crate::agent_session::Answer::ReplyPlan(Some(reply)))
                    if id == plan =>
                {
                    request = Some(format!("{:?}", reply.request.chat_ctx.items));
                }
                _ => {}
            }
        }
    }
}

/// A message that cuts a reply is planned as its answer starts, and again once the cut reply is
/// recorded: it is one turn, so the results are dropped on the person's fourth.
#[test]
fn a_message_planned_again_counts_one_turn() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", value("Table at seven.", false));
    replies(&mut driver);
    let told = driver.activity.speech_scheduler.current_speech();
    let mut cut = told.expect("the result is told");
    let mut noted = Vec::new();
    for turn in 1..=4 {
        driver.force_interrupt_speech(Ts::ZERO, cut, InterruptCause::Host);
        let at = UNIX_EPOCH + std::time::Duration::from_secs(turn);
        let user =
            ChatMessage::text(format!("user_{turn}"), lk_agents_abi::Role::User, "Sorry?", at);
        let new = SpeechSpec::new(SpeechKind::GenerateReply, ReplySource::Llm, true);
        let new = SpeechSpec { new_message: Some(user.clone()), ..new };
        let speech = driver.start_speech(Ts::ZERO, new);
        let spec = crate::generation::PlanSpec { new_message: Some(user), ..Default::default() };
        let plan =
            crate::generation::ReplyPlan { speech, after: Some(cut), spec, tool_choice: None };
        let call = crate::agent_session::RequestId(900 + turn);
        driver.on_generation(Ts::ZERO, GenEvent::Plan { call, plan: Box::new(plan) });
        assert_eq!(planned(&mut driver, call), None, "the cut reply is not recorded yet");
        driver.on_generation(Ts::ZERO, spoken(cut, "Your table", true, false));
        end_reply(&mut driver, cut);
        let request = planned(&mut driver, call).expect("the reply is planned again");
        noted.push(request.contains("may not have told"));
        cut = speech;
    }
    assert_eq!(noted, [true, true, true, false]);
}

/// After a hand-off, a reply whose request lacks the old agent's result does not tell it, also
/// when it tells a newer one.
#[test]
fn a_reply_does_not_tell_a_result_its_request_lacks() {
    let mut driver = delegating(&[]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.note_speech_agent(local.speech, SpeechKind::GenerateReply);
    driver.activity.tools.running.push(local);
    let update = crate::agent_session::tests::agent_update("billing", None);
    driver.update_agent(Ts::ZERO, update);
    driver.handle(None, NOW);
    driver.claim_user_turn(Ts::ZERO);
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    let step = tool_step(&mut driver, value("Balance is ten.", false));
    end_reply(&mut driver, step);
    next_request_ends_with(&mut driver);
    let reply = driver.activity.speech_scheduler.current_speech().expect("the balance is told");
    driver.on_generation(Ts::ZERO, spoken(reply, "Your balance is ten.", false, false));
    end_reply(&mut driver, reply);
    driver.release_user_turn(Ts::ZERO);
    let requests = replies(&mut driver);
    assert!(matches!(requests.as_slice(), [r] if r.contains("Rain at noon.")), "{requests:?}");
    let told = driver.activity.speech_scheduler.current_speech().expect("the rain is told");
    driver.force_interrupt_speech(Ts::ZERO, told, InterruptCause::Host);
    driver.on_generation(Ts::ZERO, spoken(told, "By the way", true, false));
    end_reply(&mut driver, told);
    let note = next_request_ends_with(&mut driver);
    assert!(note.contains("1. \"Rain at noon.\"") && !note.contains("Balance"), "{note}");
}

/// Results the person has not heard go with the call to its next agent.
#[test]
fn a_handoff_keeps_the_unheard_results() {
    let mut driver = cut_deferred_reply(Cut::Person);
    let update = crate::agent_session::tests::agent_update("billing", None);
    driver.update_agent(Ts::ZERO, update);
    let note = next_request_ends_with(&mut driver);
    assert!(note.contains("\"Table at seven.\""), "{note}");
}

/// A new reply's first step ended with one tool's result.
fn tool_step(driver: &mut VoiceDriver, outcome: ToolOutcome) -> SpeechId {
    let call = running("inline", 1).call;
    let execution = answer(&call, outcome.into(), UNIX_EPOCH);
    let items = vec![execution.call.clone().into(), execution.output.clone().into()];
    let spec = SpeechSpec::new(SpeechKind::GenerateReply, ReplySource::Llm, true);
    let speech = driver.start_speech(Ts::ZERO, spec);
    let step = lk_agents_core::agent_run::StepId(1);
    let settled = super::super::reply_run::Settled { step, items, terminal_call: None };
    let end = crate::tool_executor::StepEnd {
        executions: vec![execution],
        interrupted_before_tools: false,
        interrupted: false,
        forwarded_text_empty: true,
        max_tool_steps: 5,
        user_metrics: None,
    };
    let ended = super::super::reply_run::Ended { step: 1, end: Box::new(end) };
    driver.handle_reply_tool_results(speech, (settled, ended));
    speech
}

/// A verbatim result is said as written, so no reply tells it: a backend's, a background tool's
/// or one its own reply waited for.
#[test]
fn a_verbatim_result_is_not_listed() {
    let mut driver = delegating(&["a"]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    finish(&mut driver, "a", value("Your code is 42.", true));
    let update = ToolUpdate::Final { report: value("Gate 12.", true).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    tool_step(&mut driver, value("Seat 4.", true));
    assert!(driver.activity.tools.unheard.is_empty(), "{:?}", driver.activity.tools.unheard);
}

/// A realtime server is sent no note, so a realtime session lists no result.
#[test]
fn a_realtime_session_lists_no_result() {
    let mut driver = crate::agent_session::tests::realtime_driver();
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    assert!(driver.activity.tools.unheard.is_empty(), "{:?}", driver.activity.tools.unheard);
}

/// A backend's question asked after a cut-off reply gets no note, and when it plays to its end
/// the results stay for the next request.
#[test]
fn a_question_neither_hears_of_nor_tells_unheard_results() {
    let mut driver = cut_deferred_reply(Cut::Person);
    delegate(&mut driver, "b");
    record_running(&mut driver, "b");
    let asks = ToolOutcome::InputRequired { question: "Which day?".into(), verbatim: false };
    finish(&mut driver, "b", asks);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one question: {requests:?}") };
    assert!(!request.contains("may not have told"), "{request}");
    let speech = driver.activity.speech_scheduler.current_speech().expect("the question plays");
    driver.on_generation(Ts::ZERO, spoken(speech, "Which day?", false, false));
    end_reply(&mut driver, speech);
    assert!(next_request_ends_with(&mut driver).contains("\"Table at seven.\""));
}
