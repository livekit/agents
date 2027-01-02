use super::*;
use crate::agent::{Source, Visibility};
use crate::agent_session::Now;
use crate::agent_session::effects::VoiceEffect;
use crate::agent_session::machine::activity::reply_run::ReplyRun;
use crate::agent_session::machine::activity::scheduling::{PauseCause, SpeechKind};
use crate::agent_session::machine::activity::tools::tests::running;
use crate::agent_session::machine::driver::VoiceEvent;
use crate::generation::ReplySource;
use crate::generation::{GenEvent, PlanSpec, TurnOutcome};
use crate::tool_executor::{AgentFrame, Rendering, Toolset};
use lk_agents_abi::agent::{
    AgentCallbacks, AgentDefinition, FunctionToolInfo, OutputSpec, Retries,
};
use lk_agents_abi::llm::provider_format::tools::{DuplicateMode, DuplicateScope};
use lk_agents_abi::{FunctionCallOutput, HostRef, ToolSpec};
use lk_agents_core::agent_run::{AgentRun, Opening, RunInput};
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

/// A reply of `lookup_agent` that has made no call yet.
pub(crate) fn lookup_reply(plan: PlanSpec) -> ReplyRun {
    let agent = lookup_agent().agent.clone().unwrap();
    let input = RunInput {
        invocation_id: "a".into(),
        id_seed: 0,
        opening: Opening::Coordinated { approval_answers: Default::default() },
        history: Vec::new(),
        delegated: false,
        mode: lk_agents_core::tool_outcome::Mode::Voice,
        llm: None,
        wall: lk_agents_abi::WallAnchor { wall: 0.0, at: Ts::ZERO },
        cleanup_timeout: lk_agents_abi::HOST_TEARDOWN_TIMEOUT,
    };
    let run = AgentRun::new(agent.definition().clone(), input).unwrap();
    ReplyRun::new(run, Some(agent), plan, false, None)
}

/// One more delegation runs; its call has no output on the record yet.
fn delegate(driver: &mut VoiceDriver, id: &str) {
    let mut body = running(id, 1);
    (body.call.id, body.call.call_id) = (id.into(), id.into());
    (body.output_id, body.updates) = (body.call.output_id(), 1);
    let tool = ExpertTool::remote("https://expert.test", "lookup", Some(0));
    driver.session.experts.open(&body.output_id, tool);
    driver.activity.tools.awaited.insert(body.output_id.clone(), body.speech);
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
        // the model can miss a result above later replies, so the instructions repeat it
        assert_eq!(requests[0].matches("Table at seven.").count(), 1 + usize::from(spoke));
        // but not the request, which the model can take for what was done
        assert!(!requests[0].contains(r#"\"arguments\""#), "{requests:?}");
    }
}

/// Of two results told together, the instructions repeat only the one that the agent spoke after.
#[test]
fn a_newer_result_does_not_hide_that_the_agent_spoke_after_an_older_one() {
    for (spoke, repeated) in [(false, [1, 1]), (true, [2, 1])] {
        let mut driver = delegating(&["a"]);
        let mut local = running("local", 1);
        local.updates = 1;
        driver.activity.tools.running.push(local);
        driver.claim_user_turn(Ts::ZERO);
        finish(&mut driver, "a", value("Table at seven.", false));
        if spoke {
            say(&mut driver, "between", "One moment.");
        }
        let update = ToolUpdate::Final { report: value("Rain at noon.", false).into() };
        driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
        driver.release_user_turn(Ts::ZERO);
        let requests = replies(&mut driver);
        let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
        let times = ["Table at seven.", "Rain at noon."].map(|r| request.matches(r).count());
        assert_eq!(times, repeated, "spoke: {spoke}: {request}");
        // Only outputs absent from the instructions need a fallback without tool history.
        assert_eq!(request.matches("lk.reply_output_id").count(), if spoke { 1 } else { 2 });
        assert!(!driver.session.chat_ctx.items().any(|item| {
            matches!(item, ChatItem::FunctionCall(call) if call.extra.contains_key("lk.reply_output_id"))
        }));
    }
}

/// The items as an application edits them: no output names the time.
fn hidden(mut items: Vec<ChatItem>) -> Vec<ChatItem> {
    for item in &mut items {
        if let ChatItem::FunctionCallOutput(output) = item {
            output.output = "Table at [hidden].".into();
        }
    }
    items
}

/// The instructions repeat a result as the application edited it, never as it arrived.
#[test]
fn a_maybe_covered_result_is_repeated_as_the_application_edited_it() {
    let mut driver = delegating(&["a"]);
    driver.claim_user_turn(Ts::ZERO);
    finish(&mut driver, "a", value("Table at seven.", false));
    say(&mut driver, "after", "One moment.");
    let items = hidden(driver.session.chat_ctx.agent_chat_ctx().items);
    let agent = driver.activity.agent.clone();
    driver.replace_history(items, &agent);
    driver.release_user_turn(Ts::ZERO);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    assert!(request.matches("Table at [hidden].").count() == 2 && !request.contains("seven"));
}

/// Progress is never repeated: it can be out of date, beside the final result that followed it.
#[test]
fn progress_is_not_repeated_beside_the_final_result() {
    let mut driver = delegating(&[]);
    let mut local = running("local", 1);
    local.updates = 1;
    driver.activity.tools.running.push(local);
    driver.claim_user_turn(Ts::ZERO);
    let (message, raw) = ("Still checking.".to_owned(), "Still checking.".to_owned());
    let update = ToolUpdate::Progress { message, raw, reply_required: true };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    let (role, now) = (lk_agents_abi::Role::Assistant, driver.step.wall());
    let between = ChatMessage::text("between", role, "One moment.", now);
    driver.commit_item(between.into(), Source::HostCtx, Visibility::Both);
    let update = ToolUpdate::Final { report: value("Request denied.", false).into() };
    driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
    driver.release_user_turn(Ts::ZERO);
    driver.try_deliver_tool_reply();
    let Some(crate::tool_executor::ToolReply::Rendering { batch, .. }) =
        &driver.activity.tools.reply
    else {
        panic!("expected a deferred reply");
    };
    // The host tracks both updates, while the template names only the final call.
    assert_eq!(batch.update_ids(), ["new-call-item_update_1", "new-call-item_final"]);
    assert_eq!(batch.call_ids().len(), 1);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
    let times = ["Still checking.", "Request denied."].map(|r| request.matches(r).count());
    assert_eq!(times, [1, 1], "{request}");
    assert_eq!(request.matches("lk.reply_output_id").count(), 1);
}

/// A result that a new agent's context lacks is at the end of its request: once, and as the
/// application edited it.
#[test]
fn a_result_after_a_handoff_is_in_the_request_once_and_as_edited() {
    for edited in [false, true] {
        let mut driver = delegating(&[]);
        let mut local = running("local", 1);
        local.updates = 1;
        driver.activity.note_speech_agent(local.speech, SpeechKind::GenerateReply);
        driver.activity.tools.running.push(local);
        driver.claim_user_turn(Ts::ZERO);
        let update = ToolUpdate::Final { report: value("Table at seven.", false).into() };
        let billing = crate::agent_session::tests::agent_update("billing", None);
        if edited {
            driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
            let agent = driver.activity.agent.clone();
            let items = hidden(driver.session.chat_ctx.agent_chat_ctx().items);
            driver.replace_history(items, &agent);
            driver.update_agent(Ts::ZERO, billing);
            say(&mut driver, "hello", "Billing here.");
        } else {
            driver.update_agent(Ts::ZERO, billing);
            say(&mut driver, "hello", "Billing here.");
            driver.on_tool_update(Ts::ZERO, "local".into(), 1, "reused".into(), update);
        }
        driver.release_user_turn(Ts::ZERO);
        let requests = replies(&mut driver);
        let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
        let text = if edited { "Table at [hidden]." } else { "Table at seven." };
        let times = ["Table at", text].map(|text| request.matches(text).count());
        assert_eq!(times, [1, 1], "edited: {edited}: {request}");
        assert!(request.contains("lk.reply_output_id"), "{request}");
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
    driver.issue_turn_hook(Ts::ZERO, turn, crate::telemetry::UserTurnSpan::none());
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

/// The rule to send the person's message is for the tasks that can take it. A question says so when
/// its own task can not, or the model calls that tool too.
#[test]
fn a_question_says_that_its_task_takes_no_message_while_other_work_can() {
    let mut definition = lookup_agent().agent.clone().unwrap().definition().clone();
    let mut hotel = definition.tools[0].clone();
    hotel.spec.name = "hotel".into();
    (hotel.remote, hotel.remote_scope, hotel.local_agent) = (None, None, Some("hotel".into()));
    definition.tools.push(hotel);
    let specs: Vec<_> = definition.tools.iter().map(|tool| tool.spec.clone()).collect();
    let speech = SpeechId(7);
    let limits = |sent: &[&str]| {
        let mut driver = delegating(&["flight", "car"]);
        let agent: Option<Arc<dyn AgentFrame>> = Some(Arc::new(Frame(definition.clone())));
        driver.activity.toolset = Arc::new(Toolset { specs: specs.clone(), host: None, agent });
        driver.session.experts.open("room_out", ExpertTool::local("hotel", "hotel"));
        record_running(&mut driver, "room");
        for (id, asked) in [("flight_out", Some(flight_question())), ("room_out", None)] {
            driver.session.experts.ask(id, "ask", "Which day?".into(), false, asked);
        }
        let questions = ["flight_out", "room_out"].map(|id| Question {
            output_id: id.into(),
            request_id: "ask".into(),
            question: "Which day?".into(),
            verbatim: false,
        });
        driver.session.experts.presenting(speech, questions.to_vec());
        let human = Some(answer_message("Friday, and a small car"));
        let mut reply = lookup_reply(PlanSpec { new_message: human, ..Default::default() });
        reply.sent_to = Some(sent.iter().map(|id| (*id).to_owned()).collect());
        driver.activity.tools.replies.insert(speech, reply);
        let spec = PlanSpec { tools: specs.clone(), ..Default::default() };
        let context = driver.session.chat_ctx.agent_chat_ctx();
        let (facts, rule) = driver.task_status(speech, &spec, None, &context);
        let facts = facts.unwrap();
        let shown = facts.split(QUESTIONS).nth(1).unwrap();
        let shown: Vec<serde_json::Value> = serde_json::from_str(shown).unwrap();
        assert!(facts.starts_with(&format!("{DATA} {IDS_ARE_NOT_SPOKEN}\n")), "{facts}");
        let takes = |q: &serde_json::Value| q.get("takes_messages").cloned();
        (takes(&shown[0]), takes(&shown[1]), rule.unwrap())
    };
    let no = Some(json!(false));
    let send = send_rule(&BTreeSet::from(["lookup"]));
    assert_eq!(limits(&[]), (None, no.clone(), format!("{send} {OR_ASK}")));
    assert_eq!(limits(&["flight_out"]), (no.clone(), no, format!("{SEND_OTHER} {ASK}")));
    assert_eq!(limits(&["flight_out", "car_out"]), (None, None, ASK.to_owned()));
}

/// Another tool can have handled the message, so the rule speaks only of the delegated ones.
#[test]
fn the_rule_to_send_a_message_names_the_delegated_tools() {
    let rule = send_rule(&BTreeSet::from(["flights", "hotels"]));
    assert!(rule.starts_with(
        "The person's last message has not been sent to flights or hotels. If it gives a new \
         detail, answer, correction or request for flights or hotels, call it in this reply"
    ));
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
    assert!(asked.contains(r#"\"arguments\""#), "the server may not hold the calls: {asked}");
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

/// The note in the request that answers the person's next words.
fn note_in_next_request(driver: &mut VoiceDriver) -> String {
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
    let items = request.expect("the person is answered").chat_ctx.items;
    let mut texts = items.iter().filter_map(|item| item.as_message()?.raw_text_content());
    texts.find(|text| text.contains("may not have told")).unwrap_or_default()
}

/// A deferred reply cut by the person, a failed TTS or a failed audio output leaves its results
/// for the next request, which has a note on them that the record never holds.
#[test]
fn the_next_request_hears_of_a_cut_off_deferred_reply_and_the_record_does_not() {
    for (cut, heard) in [
        (Cut::Person, "They heard up to: \"Your table\""),
        (Cut::Tts, "They heard up to: \"Your table\""),
        (Cut::TtsBeforeAWord, "They heard none of that reply."),
        (Cut::AudioOutput, "They heard up to: \"Your table\""),
    ] {
        let mut driver = cut_deferred_reply(cut);
        let note = note_in_next_request(&mut driver);
        for part in ["\"Table at seven.\"", "\"Rain at noon.\"", heard] {
            assert!(note.contains(part), "{cut:?}: {part} in {note}");
        }
        let recorded =
            driver.session.chat_ctx.items().filter_map(|i| i.as_message()?.raw_text_content());
        assert!(recorded.into_iter().all(|text| !text.contains("may not have told")), "{cut:?}");
    }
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
    note_in_next_request(&mut driver);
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
    let note = note_in_next_request(&mut driver);
    assert!(note.contains("1. \"Rain at noon.\"") && !note.contains("Balance"), "{note}");
}

/// Results the person has not heard go with the call to its next agent.
#[test]
fn a_handoff_keeps_the_unheard_results() {
    let mut driver = cut_deferred_reply(Cut::Person);
    let update = crate::agent_session::tests::agent_update("billing", None);
    driver.update_agent(Ts::ZERO, update);
    let note = note_in_next_request(&mut driver);
    assert!(note.contains("\"Table at seven.\""), "{note}");
}

/// When the application replaces the history, the note leaves out a result it removed and quotes
/// one it edited as it is now.
#[test]
fn a_replaced_history_decides_what_the_note_quotes() {
    for handoff in [false, true] {
        let mut driver = cut_deferred_reply(Cut::Person);
        let mut items = driver.session.chat_ctx.agent_chat_ctx().items;
        items.retain_mut(|item| {
            let ChatItem::FunctionCallOutput(output) = item else { return true };
            if output.output == "Table at seven." {
                output.output = "Table at [hidden].".into();
            }
            output.output != "Rain at noon."
        });
        if handoff {
            let update = crate::agent_session::tests::agent_update("billing", None);
            let update = crate::agent_session::AgentUpdate { chat_ctx: Some(items), ..update };
            driver.update_agent(Ts::ZERO, update);
        } else {
            driver.on_frame(Ts::ZERO, crate::agent_session::ActivityCommand::UpdateChatCtx(items));
        }
        let note = note_in_next_request(&mut driver);
        assert!(note.contains("1. \"Table at [hidden].\"\nThey heard"), "{handoff}: {note}");
    }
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
        reply: Default::default(),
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

/// A change's receipt is no result; the task's result, written over it, is.
#[test]
fn a_changed_tasks_result_is_listed_and_its_receipt_is_not() {
    let mut driver = delegating(&["a"]);
    start_change(&mut driver, "a", "new-call-item"); // the call `tool_step` ends
    tool_step(&mut driver, value(facts::FORWARDED, false));
    assert!(driver.activity.tools.unheard.is_empty(), "{:?}", driver.activity.tools.unheard);
    finish(&mut driver, "a", value("Table at seven.", false));
    assert!(!driver.activity.tools.unheard.is_empty(), "{}", output(&driver, "new-call-item"));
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

/// The reply that asks a backend's question after a cut-off reply gets the note, and tells the
/// results when it plays to its end.
#[test]
fn a_backends_question_hears_of_and_tells_unheard_results() {
    let mut driver = cut_deferred_reply(Cut::Person);
    delegate(&mut driver, "b");
    record_running(&mut driver, "b");
    let asks = ToolOutcome::InputRequired { question: "Which day?".into(), verbatim: false };
    finish(&mut driver, "b", asks);
    let requests = replies(&mut driver);
    let [request] = requests.as_slice() else { panic!("one question: {requests:?}") };
    assert!(request.contains("may not have told"), "{request}");
    let speech = driver.activity.speech_scheduler.current_speech().expect("the question plays");
    driver.on_generation(Ts::ZERO, spoken(speech, "Table at seven. Which day?", false, false));
    end_reply(&mut driver, speech);
    assert_eq!(note_in_next_request(&mut driver), "");
}

/// Progress and a local tool's question are asked for alone: their reply gets no note, and when
/// it plays to its end the results stay for the next request.
#[test]
fn a_reply_that_only_presents_neither_hears_of_nor_tells_unheard_results() {
    for progress in [true, false] {
        let mut driver = cut_deferred_reply(Cut::Person);
        if progress {
            delegate(&mut driver, "b");
            record_running(&mut driver, "b");
            let (message, raw) = ("Checking.".into(), "Checking.".into());
            let update = ToolUpdate::Progress { message, raw, reply_required: true };
            driver.on_tool_update(Ts::ZERO, "b".into(), 1, "b".into(), update);
        } else {
            let question = lk_agents_abi::agent::run::RunQuestion {
                question: "Which day?".into(),
                verbatim: false,
            };
            let ask = crate::tool_executor::Delivery::Ask { question, call_id: "local".into() };
            driver.deliver_outcome(Ts::ZERO, SpeechId(7), ask);
        }
        let requests = replies(&mut driver);
        let [request] = requests.as_slice() else { panic!("one reply: {requests:?}") };
        assert!(!request.contains("may not have told"), "{request}");
        let speech = driver.activity.speech_scheduler.current_speech().expect("it plays");
        driver.on_generation(Ts::ZERO, spoken(speech, "One moment.", false, false));
        end_reply(&mut driver, speech);
        assert!(note_in_next_request(&mut driver).contains("\"Table at seven.\""));
    }
}

/// A deferred reply about a local tool's progress alone leaves the results for the next request;
/// one that also has a result tells them.
#[test]
fn a_deferred_reply_about_progress_alone_does_not_tell_unheard_results() {
    for with_result in [false, true] {
        let mut driver = cut_deferred_reply(Cut::Person);
        let mut local = running("gate", 1);
        (local.call.id, local.updates) = ("gate".into(), 1);
        driver.activity.tools.running.push(local);
        driver.claim_user_turn(Ts::ZERO);
        let (message, raw) = ("Checking.".into(), "Checking.".into());
        let update = ToolUpdate::Progress { message, raw, reply_required: true };
        driver.on_tool_update(Ts::ZERO, "gate".into(), 1, "reused".into(), update);
        if with_result {
            delegate(&mut driver, "b");
            record_running(&mut driver, "b");
            finish(&mut driver, "b", value("Taxi at six.", false));
        }
        driver.release_user_turn(Ts::ZERO);
        assert_eq!(replies(&mut driver).len(), 1);
        let speech = driver.activity.speech_scheduler.current_speech().expect("it plays");
        driver.on_generation(Ts::ZERO, spoken(speech, "One moment.", false, false));
        end_reply(&mut driver, speech);
        let note = note_in_next_request(&mut driver);
        assert_eq!(note.contains("\"Table at seven.\""), !with_result, "{note}");
    }
}

/// The task of `first` takes the message of a new call `id`, which then ends as forwarded.
fn change(driver: &mut VoiceDriver, first: &str, id: &str) {
    start_change(driver, first, id);
    end_change(driver, id);
}

fn start_change(driver: &mut VoiceDriver, first: &str, id: &str) {
    let mut body = running(id, 1);
    (body.call.id, body.call.call_id) = (id.into(), id.into());
    body.output_id = body.call.output_id();
    driver.commit_item(body.call.clone().into(), Source::HostCtx, Visibility::Both);
    driver.activity.tools.running.push(body);
    driver.call_forwarded(id, first);
}

fn end_change(driver: &mut VoiceDriver, id: &str) {
    driver.activity.tools.running.retain(|running| running.call.id != id);
    let forwarded = value(facts::FORWARDED, false);
    let output = answer(
        VoiceDriver::call_of(&driver.session.chat_ctx, &format!("{id}_out")).unwrap(),
        forwarded.into(),
        UNIX_EPOCH,
    );
    driver.commit_item(output.output.into(), Source::HostCtx, Visibility::Both);
}

fn output(driver: &VoiceDriver, id: &str) -> String {
    match &driver.session.chat_ctx.entry(&format!("{id}_out")).expect("a recorded output").item {
        ChatItem::FunctionCallOutput(output) => output.output.clone(),
        item => panic!("{item:?}"),
    }
}

const ENDED: &str = "has ended; its outcome, if any, is a later item.";

/// After changes, the outcome is on the newest one's call, and the reply names that call.
#[test]
fn a_continued_tasks_outcome_is_on_the_newest_call() {
    let failed = ToolOutcome::ToolError("No tables on Saturday.".into());
    for outcome in [value("Table at seven.", false), failed] {
        let mut driver = delegating(&["a"]);
        change(&mut driver, "a", "b");
        change(&mut driver, "a", "c");
        assert_eq!(output(&driver, "a"), "still running");
        finish(&mut driver, "a", outcome.clone());
        assert!(output(&driver, "a").contains(ENDED), "{}", output(&driver, "a"));
        assert_eq!(output(&driver, "b"), facts::FORWARDED);
        let told = answer(
            VoiceDriver::call_of(&driver.session.chat_ctx, "c_out").unwrap(),
            outcome.into(),
            UNIX_EPOCH,
        );
        assert_eq!(output(&driver, "c"), told.output.output);
        let requests = replies(&mut driver);
        assert!(
            matches!(requests.as_slice(), [r] if r.contains("call_ids: ['c']")),
            "{requests:?}"
        );
    }
}

/// A realtime question of a continued task stays on the first call, and the outcome still moves on.
#[test]
fn a_continued_tasks_question_is_on_the_first_call() {
    let mut driver = crate::agent_session::tests::realtime_driver();
    driver.activity.toolset = lookup_agent();
    delegate(&mut driver, "a");
    record_running(&mut driver, "a");
    change(&mut driver, "a", "b");
    let question =
        ToolOutcome::InputRequired { question: "Window or aisle?".into(), verbatim: false };
    finish(&mut driver, "a", question);
    assert!(output(&driver, "a").contains("Window or aisle?"));
    assert_eq!(output(&driver, "b"), facts::FORWARDED);
    finish(&mut driver, "a", value("Table at seven.", false));
    assert!(output(&driver, "a").contains(ENDED));
    assert_eq!(output(&driver, "b"), "Table at seven.");
}

/// An outcome waits for the output of the change it is written on.
#[test]
fn an_outcome_before_the_changes_own_output_is_written_after_it() {
    let mut driver = delegating(&["a"]);
    start_change(&mut driver, "a", "b");
    finish(&mut driver, "a", value("Table at seven.", false));
    assert_eq!(output(&driver, "a"), "still running");
    end_change(&mut driver, "b");
    assert!(output(&driver, "a").contains(ENDED));
    assert_eq!(output(&driver, "b"), "Table at seven.");
}

/// An outcome waits for the first call's output too, so that call never keeps the running fact.
#[test]
fn an_outcome_before_the_first_calls_own_output_is_written_after_it() {
    let mut driver = delegating(&[]);
    delegate(&mut driver, "a");
    change(&mut driver, "a", "b");
    finish(&mut driver, "a", value("Table at seven.", false));
    record_running(&mut driver, "a");
    assert!(output(&driver, "a").contains(ENDED), "{}", output(&driver, "a"));
    assert_eq!(output(&driver, "b"), "Table at seven.");
}

/// An outcome is never lost with a step that is not recorded: the call that has an output takes it.
#[test]
fn an_outcome_whose_awaited_output_never_comes_is_on_the_other_call() {
    for (lost, kept) in [("b", "a"), ("a", "b")] {
        for ends_first in [true, false] {
            let mut driver = delegating(&[]);
            delegate(&mut driver, "a");
            start_change(&mut driver, "a", "b");
            if kept == "a" {
                record_running(&mut driver, "a");
            } else {
                end_change(&mut driver, "b");
            }
            let speech = driver.activity.tools.awaited[&format!("{lost}_out")];
            if ends_first {
                finish(&mut driver, "a", value("Table at seven.", false));
                assert_ne!(output(&driver, kept), "Table at seven.");
            }
            driver.release_speech(Ts::ZERO, speech);
            if !ends_first {
                finish(&mut driver, "a", value("Table at seven.", false));
            }
            assert_eq!(output(&driver, kept), "Table at seven.");
            assert_eq!(replies(&mut driver).len(), 1);
        }
    }
}

/// A verbatim result is not said before the change it is written on has an output, also when
/// the change's body has ended and its step is not recorded yet.
#[test]
fn a_verbatim_result_waits_for_the_changes_own_output() {
    let mut driver = delegating(&["a"]);
    start_change(&mut driver, "a", "b");
    driver.activity.tools.running.retain(|running| running.call.id != "b");
    finish(&mut driver, "a", value("Your code is 42.", true));
    assert_eq!(replies(&mut driver), [""; 0]);
    end_change(&mut driver, "b");
    assert!(output(&driver, "b").contains("Your code is 42."));
    assert_eq!(replies(&mut driver), ["Your code is 42."]);
}

/// After a hand-off, the new agent is told the outcome on the change's call.
#[test]
fn a_continued_tasks_outcome_after_a_handoff_is_in_the_new_agents_reply() {
    let mut driver = delegating(&["a"]);
    change(&mut driver, "a", "b");
    driver.update_agent(Ts::ZERO, crate::agent_session::tests::agent_update("billing", None));
    driver.handle(None, NOW);
    driver.activity.toolset = lookup_agent();
    finish(&mut driver, "a", value("Table at seven.", false));
    assert_eq!(output(&driver, "b"), "Table at seven.");
    let requests = replies(&mut driver);
    assert!(
        matches!(requests.as_slice(), [r] if r.contains("Table at seven.") && r.contains("call_ids: ['b']")),
        "{requests:?}"
    );
}

/// An outcome that comes before the notice of a change stays on the call before it.
#[test]
fn an_outcome_before_the_notice_of_a_change_stays_on_the_call_before() {
    let mut driver = delegating(&["a"]);
    finish(&mut driver, "a", value("Table at seven.", false));
    change(&mut driver, "a", "b");
    assert_eq!(output(&driver, "a"), "Table at seven.");
    assert_eq!(output(&driver, "b"), facts::FORWARDED);
}

/// A change is known as taken only after its call ended: the outcome is still written on it.
#[test]
fn a_change_confirmed_after_its_call_ended_takes_the_outcome() {
    let mut driver = delegating(&["a"]);
    let mut call = running("b", 1).call;
    (call.id, call.call_id) = ("b".into(), "b".into());
    driver.commit_item(call.into(), Source::HostCtx, Visibility::Both);
    end_change(&mut driver, "b");
    driver.call_forwarded("b", "a");
    finish(&mut driver, "a", value("Table at seven.", false));
    assert!(output(&driver, "a").contains(ENDED));
    assert_eq!(output(&driver, "b"), "Table at seven.");
}

/// The peer can take both calls of one step before the first one detaches.
#[test]
fn a_change_from_the_first_calls_own_step_takes_the_outcome() {
    let mut driver = delegating(&[]);
    delegate(&mut driver, "a");
    driver.session.experts = Default::default();
    driver.activity.tools.awaited.clear();
    driver.activity.tools.running[0].updates = 0;
    driver
        .activity
        .tools
        .replies
        .insert(driver.activity.tools.running[0].speech, lookup_reply(PlanSpec::default()));
    start_change(&mut driver, "a", "b");
    driver.activity.tools.running[0].updates = 1;
    record_running(&mut driver, "a");
    end_change(&mut driver, "b");
    finish(&mut driver, "a", value("Table at seven.", false));
    assert_eq!(output(&driver, "b"), "Table at seven.");
}
