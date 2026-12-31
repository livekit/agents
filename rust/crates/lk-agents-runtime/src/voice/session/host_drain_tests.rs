#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "tests drive tokio's sync primitives directly"
)]
use super::super::HostAgents;
use super::super::tests::{agent_update, no_room, running, settle};
use crate::voice::VoiceRuntimeEvent;
use lk_agents_abi::errors::HostError;
use lk_agents_abi::telemetry::record::SpanContext;
use lk_agents_abi::voice::events::HookName;
use lk_agents_abi::voice::session_effects::{FillerReply, SessionHooks};
use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_voice::agent_session::{Command, HookCall, HookId, HookOutcome};
use parking_lot::Mutex;
use std::sync::Arc;

struct NoRegistry;

impl lk_agents_abi::RefRegistry for NoRegistry {
    fn release(&self, _id: u64) {}
}

fn host_ref(id: u64) -> lk_agents_abi::HostRef {
    let registry: Arc<dyn lk_agents_abi::RefRegistry> = Arc::new(NoRegistry);
    lk_agents_abi::HostRef::new(id, &registry)
}

/// Hooks that answer as configured, and record what failed.
#[derive(Default)]
struct ScriptedHooks {
    raise: bool,
    user_text: Option<String>,
    stop: bool,
    failed: Mutex<Vec<HookName>>,
    toolsets: ScopeRegistry,
    /// The span each hook ran under.
    under: Mutex<Vec<Option<SpanContext>>>,
}

#[derive(Default)]
struct ScopeRegistry {
    port: std::sync::OnceLock<Arc<dyn lk_agents_abi::llm::toolsets::ScopesPort>>,
    closed: Arc<Mutex<usize>>,
}
struct FakeScopes(Arc<Mutex<usize>>);
impl lk_agents_abi::llm::toolsets::ScopesPort for FakeScopes {
    fn acquire(
        &self,
        _: u64,
        _: Vec<Arc<dyn lk_agents_abi::llm::toolsets::ToolsetHooks>>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<u64, HostError>> {
        Box::pin(async { Ok(1) })
    }
    fn discard(&self, _: u64) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async { Ok(()) })
    }
    fn release(&self, _: Option<u64>) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async {
            *self.0.lock() += 1;
            Ok(())
        })
    }
}

impl ScriptedHooks {
    fn result<T>(&self, value: T) -> Result<T, HostError> {
        if self.raise {
            Err(HostError { class: "ValueError".into(), ..HostError::new("the hook raised") })
        } else {
            Ok(value)
        }
    }
}

impl SessionHooks for ScriptedHooks {
    fn on_enter<'a>(
        &'a self,
        cx: &lk_agents_abi::telemetry::Cx,
        _: &'a lk_agents_abi::HostRef,
    ) -> lk_agents_abi::BoxFuture<'a, Result<(), HostError>> {
        self.under.lock().push(cx.span());
        Box::pin(async move { self.result(()) })
    }
    fn on_exit<'a>(
        &'a self,
        cx: &lk_agents_abi::telemetry::Cx,
        _: &'a lk_agents_abi::HostRef,
    ) -> lk_agents_abi::BoxFuture<'a, Result<(), HostError>> {
        self.under.lock().push(cx.span());
        Box::pin(async move { self.result(()) })
    }
    fn toolset_scopes(&self) -> &Arc<dyn lk_agents_abi::llm::toolsets::ScopesPort> {
        self.toolsets.port.get_or_init(|| Arc::new(FakeScopes(self.toolsets.closed.clone())))
    }
    fn toolset_resources(
        &self,
        _: &lk_agents_abi::HostRef,
    ) -> Result<Vec<Arc<dyn lk_agents_abi::llm::toolsets::ToolsetHooks>>, HostError> {
        self.result(Vec::new())
    }
    fn tool_infos(
        &self,
        _: &lk_agents_abi::HostRef,
    ) -> Result<Vec<lk_agents_abi::agent::FunctionToolInfo>, HostError> {
        self.result(Vec::new())
    }
    fn closing(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
    ) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async move { self.result(()) })
    }
    fn on_user_turn_completed<'a>(
        &'a self,
        cx: &lk_agents_abi::telemetry::Cx,
        _: &'a lk_agents_abi::HostRef,
        _: Vec<lk_agents_abi::ChatItem>,
        _: &'a str,
        _: Option<u64>,
        _: Option<f64>,
    ) -> lk_agents_abi::BoxFuture<
        'a,
        Result<lk_agents_abi::voice::session_effects::CompletedUserTurn, HostError>,
    > {
        self.under.lock().push(cx.span());
        Box::pin(async move {
            self.result(lk_agents_abi::voice::session_effects::CompletedUserTurn {
                user_text: self.user_text.clone(),
                items: Some(Vec::new()),
                stop_response: self.stop,
                guardrail: None,
            })
        })
    }
    fn on_user_turn_exceeded<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a lk_agents_abi::HostRef,
        _: &'a lk_agents_abi::voice::events::UserTurnExceededEvent,
    ) -> lk_agents_abi::BoxFuture<'a, Result<(), HostError>> {
        Box::pin(async move { self.result(()) })
    }
    fn function_tools_executed(
        &self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: Vec<lk_agents_abi::FunctionCall>,
        outputs: Vec<lk_agents_abi::FunctionCallOutput>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<Vec<bool>, HostError>> {
        Box::pin(async move { self.result(vec![false; outputs.len()]) })
    }
    fn filler_source<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: &'a lk_agents_abi::HostRef,
        step: u32,
    ) -> lk_agents_abi::BoxFuture<'a, Result<FillerReply, HostError>> {
        Box::pin(async move {
            self.result(match step {
                0 => FillerReply::Text("one moment".into()),
                1 => FillerReply::Spoke,
                _ => FillerReply::Declined,
            })
        })
    }
    fn hook_failed(&self, hook: HookName, _: Option<lk_agents_abi::errors::CapturedError>) {
        self.failed.lock().push(hook);
    }
}

/// What `answer_hook` sends back for `call`.
async fn answered(hooks: &Arc<ScriptedHooks>, call: HookCall) -> HookOutcome {
    use lk_agents_voice::agent_session::{Sent, VoiceEvent};
    let (mut runtime, handle, _) = crate::voice::tests::session("hook-answers").await;
    let agents = HostAgents::default();
    agents.install("agent", 0, Some(host_ref(1)));
    let spawner =
        Arc::new(lk_agents_net::task::TokioSpawner::new(tokio::runtime::Handle::current()));
    let hooks: Arc<dyn SessionHooks> = hooks.clone();
    let tasks = Arc::new(lk_agents_net::task::TaskSet::default());
    let session = lk_agents_abi::telemetry::Cx::NONE;
    super::answer_hook(hooks, call, agents, handle.api.clone(), spawner, tasks, session).await;
    while let Ok(event) = runtime.queue.try_recv() {
        if let VoiceRuntimeEvent::Input(VoiceEvent::Host(Sent {
            command: Command::HookDone { outcome, .. },
            ..
        })) = event
        {
            return outcome;
        }
    }
    panic!("the hook was not answered")
}

// Catches: a hook's answer translated wrongly for the driver: a `StopResponse` lost, an unchanged
// transcript sent as an edit, an `on_exit` that leaves the agent's toolsets open, a filler's
// reply misread, or a raising hook not reported as failed.
#[tokio::test]
async fn hook_answers_reach_the_driver_as_the_host_gave_them() {
    use lk_agents_voice::agent::TurnEdit;
    let hooks = Arc::new(ScriptedHooks {
        stop: true,
        user_text: Some("edited".into()),
        ..Default::default()
    });
    let (id, agent) = (HookId(1), "agent".to_owned());
    let span = |n| Some(SpanContext { trace_id: 7, span_id: n, sampled: true });
    assert!(matches!(
        answered(&hooks, HookCall::OnEnter { id, agent: agent.clone(), scope: 0, span: span(1) })
            .await,
        HookOutcome::Returned
    ));
    assert!(matches!(
        answered(&hooks, HookCall::OnEnter { id, agent: "unknown".into(), scope: 0, span: None })
            .await,
        HookOutcome::Failed
    ));
    assert!(matches!(
        answered(&hooks, HookCall::OnExit { id, agent: agent.clone(), scope: 0, span: span(2) })
            .await,
        HookOutcome::Returned
    ));
    assert!(matches!(
        answered(&hooks, HookCall::OnExit { id, agent: "unknown".into(), scope: 0, span: None })
            .await,
        HookOutcome::Failed
    ));
    settle().await;
    assert_eq!(*hooks.toolsets.closed.lock(), 1, "on_exit left the agent's toolsets open");

    let turn = |text: &str| HookCall::OnUserTurnCompleted {
        id,
        scope: 0,
        agent: "agent".into(),
        chat_ctx: Vec::new(),
        turn: Some(lk_agents_voice::audio_recognition::TurnId(1)),
        new_transcript: text.into(),
        transcript_confidence: 0.9,
        span: span(3),
    };
    let HookOutcome::Turn(edits) = answered(&hooks, turn("original")).await else {
        panic!("not a turn")
    };
    assert!(matches!(
        edits[..],
        [TurnEdit::StopResponse, TurnEdit::UpdateUserMessage(_), TurnEdit::ReplaceItems(_)]
    ));
    let HookOutcome::Turn(edits) = answered(&hooks, turn("edited")).await else {
        panic!("not a turn")
    };
    assert!(
        !edits.iter().any(|e| matches!(e, TurnEdit::UpdateUserMessage(_))),
        "an unchanged text sent as an edit"
    );
    // Catches: a hook run outside its span, so the application's spans inside it lose their
    // parent.
    assert_eq!(*hooks.under.lock(), [span(1), span(2), span(3), span(3)], "hooks ran under spans");

    let event = lk_agents_abi::voice::events::ToolsExecutedEvent {
        function_calls: Vec::new(),
        function_call_outputs: vec![lk_agents_abi::FunctionCallOutput::new(
            "item_1",
            "call_1",
            "done",
            false,
            std::time::UNIX_EPOCH,
        )],
        handoff_required: false,
    };
    let executed =
        HookCall::FunctionToolsExecuted { id, speech: SpeechId(1), event: Box::new(event) };
    assert!(matches!(
        answered(&hooks, executed).await,
        HookOutcome::FunctionToolsExecuted { reply_required } if reply_required == [false]
    ));

    let filler = |step, source| HookCall::FillerSource {
        id,
        filler: lk_agents_voice::filler_scheduler::FillerId(1),
        step,
        source,
    };
    assert!(matches!(
        answered(&hooks, filler(0, Some(host_ref(2)))).await,
        HookOutcome::Filler(FillerReply::Text(_))
    ));
    assert!(matches!(
        answered(&hooks, filler(1, Some(host_ref(2)))).await,
        HookOutcome::Filler(FillerReply::Spoke)
    ));
    assert!(matches!(
        answered(&hooks, filler(2, Some(host_ref(2)))).await,
        HookOutcome::Filler(FillerReply::Declined)
    ));
    assert!(matches!(
        answered(&hooks, filler(0, None)).await,
        HookOutcome::Filler(FillerReply::Declined)
    ));
    assert!(hooks.failed.lock().is_empty());

    let raising = Arc::new(ScriptedHooks { raise: true, ..Default::default() });
    // The exception reaches the core, which records it on the hook's span.
    assert!(matches!(answered(&raising, turn("x")).await, HookOutcome::Raised(_)));
    assert_eq!(*raising.failed.lock(), [HookName::OnUserTurnCompleted]);
}

struct HeldCloseToolset {
    lifetime: Arc<dyn lk_agents_abi::llm::toolsets::Lifetime>,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    closed: std::sync::atomic::AtomicBool,
}

impl lk_agents_abi::llm::toolsets::ToolsetHooks for HeldCloseToolset {
    fn lifetime(&self) -> &Arc<dyn lk_agents_abi::llm::toolsets::Lifetime> {
        &self.lifetime
    }
    fn setup(
        &self,
        _: &lk_agents_abi::telemetry::Cx,
        _: Arc<dyn lk_agents_abi::invoke::Cancellation>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async { Ok(()) })
    }
    fn close(
        &self,
        _: &lk_agents_abi::telemetry::Cx,
    ) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async move {
            self.entered.notify_one();
            self.release.notified().await;
            self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        })
    }
    fn children(
        &self,
    ) -> Result<Option<Arc<dyn lk_agents_abi::llm::toolsets::LeaseGroup>>, HostError> {
        Ok(None)
    }
}

struct ObservedShutdownScopes {
    inner: crate::toolsets::scopes::Scopes,
    shutdown: tokio::sync::Notify,
}

impl lk_agents_abi::llm::toolsets::ScopesPort for ObservedShutdownScopes {
    fn acquire(
        &self,
        scope: u64,
        tools: Vec<Arc<dyn lk_agents_abi::llm::toolsets::ToolsetHooks>>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<u64, HostError>> {
        lk_agents_abi::llm::toolsets::ScopesPort::acquire(&self.inner, scope, tools)
    }
    fn discard(&self, activation: u64) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        lk_agents_abi::llm::toolsets::ScopesPort::discard(&self.inner, activation)
    }
    fn release(&self, scope: Option<u64>) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async move {
            if scope.is_none() {
                self.shutdown.notify_one();
            }
            lk_agents_abi::llm::toolsets::ScopesPort::release(&self.inner, scope).await
        })
    }
}

// Catches: on_exit starts an authored close, but aclose returns before it settles because the
// activation is already absent from the registry's active scopes.
#[tokio::test(start_paused = true)]
async fn session_close_joins_the_toolset_close_started_by_on_exit() {
    use lk_agents_abi::llm::toolsets::{ScopesPort as _, ToolsetLifetime as _, ToolsetScopes as _};
    use lk_agents_abi::voice::session::VoiceSession as _;
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let toolset = Arc::new(HeldCloseToolset {
        lifetime: Arc::new(crate::toolsets::lifetime::Lifetime::new(&env)),
        entered: Default::default(),
        release: Default::default(),
        closed: Default::default(),
    });
    let scopes = Arc::new(ObservedShutdownScopes {
        inner: crate::toolsets::scopes::Scopes::new(&env),
        shutdown: Default::default(),
    });
    scopes.acquire(0, vec![toolset.clone()]).await.unwrap();
    let hooks = Arc::new(ScriptedHooks::default());
    assert!(hooks.toolsets.port.set(scopes.clone()).is_ok());
    let args = lk_agents_abi::voice::session::VoiceSessionArgs {
        agent: "agent".into(),
        agent_host: Some(host_ref(1)),
        hooks: Some(hooks),
        ..Default::default()
    };
    let api = super::super::VoiceSession::new(&env, Arc::new(no_room()), args, None).unwrap();
    api.start().unwrap().await.unwrap();
    let mut closing = api.aclose("user_initiated".into(), false).unwrap();
    tokio::select! {
        biased;
        () = toolset.entered.notified() => {}
        () = &mut closing => panic!("session close returned while the toolset close was held"),
    }
    tokio::select! {
        biased;
        () = scopes.shutdown.notified() => {}
        () = &mut closing => panic!("session shutdown did not join the on_exit toolset close"),
    }
    assert!(!toolset.closed.load(std::sync::atomic::Ordering::SeqCst));
    toolset.release.notify_one();
    closing.await;
    assert!(toolset.closed.load(std::sync::atomic::Ordering::SeqCst));
}

struct Instructions;
impl lk_agents_abi::agent::HostInstructions for Instructions {
    fn render<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: Arc<dyn lk_agents_abi::voice::speech_handle::Speech>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<String, HostError>> {
        Box::pin(async { Ok(String::new()) })
    }
}

#[tokio::test(start_paused = true)]
async fn a_handoff_refused_after_preparation_retires_its_registered_callbacks() {
    use lk_agents_abi::voice::session::VoiceSession as _;
    use lk_agents_voice::agent_session::{ActivityCommand, Answer, VoiceCommandOrigin};
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let args = lk_agents_abi::voice::session::VoiceSessionArgs {
        agent: "agent".into(),
        hooks: Some(Arc::new(ScriptedHooks::default())),
        ..Default::default()
    };
    let api = super::super::VoiceSession::new(&env, Arc::new(no_room()), args, None).unwrap();
    let api = running(api).await;
    let (call, _) = api.call(Answer::handoff).unwrap();
    // A native close can finish between the call's admission and its frame's registration.
    api.aclose("user_initiated".into(), false).unwrap().await;
    let instructions = Arc::new(Instructions);
    let retained = Arc::downgrade(&instructions);
    let id = api.resources.register_instructions(instructions);
    let mut update = agent_update("next", lk_agents_voice::generation::Instructions::plain(""));
    update.dynamic_instructions = Some(id);
    update.toolset.host = Some(host_ref(1));
    assert!(
        api.send_frame(
            VoiceCommandOrigin::Host,
            update,
            call,
            |frame| ActivityCommand::Update(Box::new(frame)).into(),
            |_| Answer::Handoff(Err(lk_agents_voice::agent_session::HandoffRefused::SetupFailed)),
        )
        .is_err()
    );
    assert!(retained.upgrade().is_none(), "the refused callback stayed in the registry");
}

#[derive(Default)]
struct WaitingScopes(tokio::sync::Notify);
impl lk_agents_abi::llm::toolsets::ScopesPort for WaitingScopes {
    fn acquire(
        &self,
        _: u64,
        _: Vec<Arc<dyn lk_agents_abi::llm::toolsets::ToolsetHooks>>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<u64, HostError>> {
        Box::pin(async {
            self.0.notify_one();
            std::future::pending().await
        })
    }
    fn discard(&self, _: u64) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async { Ok(()) })
    }
    fn release(&self, _: Option<u64>) -> lk_agents_abi::BoxFuture<'_, Result<(), HostError>> {
        Box::pin(async { Ok(()) })
    }
}

struct DropCheckedInstructions {
    handoffs: Arc<tokio::sync::Mutex<()>>,
    dropped: Arc<std::sync::atomic::AtomicBool>,
}
impl Drop for DropCheckedInstructions {
    fn drop(&mut self) {
        assert!(self.handoffs.try_lock().is_ok(), "callback retired under the handoff turn");
        self.dropped.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}
impl lk_agents_abi::agent::HostInstructions for DropCheckedInstructions {
    fn render<'a>(
        &'a self,
        _cx: &lk_agents_abi::telemetry::Cx,
        _: Arc<dyn lk_agents_abi::voice::speech_handle::Speech>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<String, HostError>> {
        Box::pin(async { Ok(String::new()) })
    }
}

async fn session_with_hooks(hooks: Arc<ScriptedHooks>) -> super::super::VoiceSession {
    use lk_agents_abi::voice::session::VoiceSession as _;
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let args = lk_agents_abi::voice::session::VoiceSessionArgs {
        agent: "agent".into(),
        hooks: Some(hooks),
        ..Default::default()
    };
    let api = super::super::VoiceSession::new(&env, Arc::new(no_room()), args, None).unwrap();
    running(api).await
}

#[tokio::test(start_paused = true)]
async fn cancelling_preparation_retires_callbacks_after_releasing_the_handoff_turn() {
    use lk_agents_abi::voice::session::VoiceSession as _;
    use lk_agents_voice::agent_session::{ActivityCommand, Answer, VoiceCommandOrigin};
    let hooks = Arc::new(ScriptedHooks::default());
    let waiting = Arc::new(WaitingScopes::default());
    assert!(hooks.toolsets.port.set(waiting.clone()).is_ok());
    let api = session_with_hooks(hooks).await;
    let (call, _) = api.call(Answer::handoff).unwrap();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let instructions = Arc::new(DropCheckedInstructions {
        handoffs: api.host.handoffs.clone(),
        dropped: dropped.clone(),
    });
    let retained = Arc::downgrade(&instructions);
    let mut update = agent_update("next", lk_agents_voice::generation::Instructions::plain(""));
    update.dynamic_instructions = Some(api.resources.register_instructions(instructions));
    update.toolset.host = Some(host_ref(1));
    api.send_frame(
        VoiceCommandOrigin::Host,
        update,
        call,
        |frame| ActivityCommand::Update(Box::new(frame)).into(),
        |_| Answer::Handoff(Err(lk_agents_voice::agent_session::HandoffRefused::SetupFailed)),
    )
    .unwrap();
    waiting.0.notified().await;
    let clock = api.time().clock();
    api.tasks.cancel_and_wait(clock.as_ref()).await;
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
    assert!(retained.upgrade().is_none(), "cancelled setup retained an unsubmitted callback");
    api.aclose("user_initiated".into(), false).unwrap().await;
}

#[tokio::test(start_paused = true)]
async fn closed_setup_task_admission_retires_an_unpolled_handoff_without_panicking() {
    use lk_agents_abi::voice::session::VoiceSession as _;
    use lk_agents_voice::agent_session::{ActivityCommand, Answer, VoiceCommandOrigin};
    let api = session_with_hooks(Arc::new(ScriptedHooks::default())).await;
    let (call, _) = api.call(Answer::handoff).unwrap();
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let instructions = Arc::new(DropCheckedInstructions {
        handoffs: api.host.handoffs.clone(),
        dropped: dropped.clone(),
    });
    let retained = Arc::downgrade(&instructions);
    let mut update = agent_update("next", lk_agents_voice::generation::Instructions::plain(""));
    update.dynamic_instructions = Some(api.resources.register_instructions(instructions));
    update.toolset.host = Some(host_ref(1));
    api.tasks.close();
    assert!(
        api.send_frame(
            VoiceCommandOrigin::Host,
            update,
            call,
            |frame| ActivityCommand::Update(Box::new(frame)).into(),
            |_| Answer::Handoff(Err(lk_agents_voice::agent_session::HandoffRefused::SetupFailed)),
        )
        .is_err()
    );
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
    assert!(retained.upgrade().is_none());
    settle().await;
    api.aclose("user_initiated".into(), false).unwrap().await;
}

/// A job run that passes on what its primary session tells it of the linked participant.
struct Links(tokio::sync::mpsc::UnboundedSender<bool>);

impl lk_agents_abi::worker::ipc_host::JobExecution for Links {
    fn session_closed(&self, _reason: String) {}
    fn add_framework_shutdown(
        &self,
        _name: String,
        _shutdown: lk_agents_abi::worker::ipc_host::FrameworkShutdown,
    ) {
    }
    fn participant_linked(&self, sip: bool) {
        let _ = self.0.send(sip);
    }
}

// What the session's host drain tells its job for each room event. A job's primary session holds
// the job's run; a later session of the job holds none
// (`the_first_session_claimed_is_the_jobs_primary_and_every_one_closes_with_the_job`).
// Catches: a link of the primary session that its job never hears, and a caller's hang-up that
// tells the job its phone call is not one.
#[test]
fn a_primary_sessions_links_reach_its_job_and_an_unlink_does_not() {
    use lk_agents_abi::voice::room_io::{ParticipantLinked, ParticipantUnlinked};
    use lk_agents_abi::voice::room_owner::{RoomIoEvent, SipCallDirection};
    let (links, mut linked) = tokio::sync::mpsc::unbounded_channel();
    let run = Links(links);
    let link = |sip| {
        let participant = ParticipantLinked { identity: "caller".into() };
        super::VoiceHostEvent::Room(RoomIoEvent::ParticipantLinked { participant, sip })
    };
    let reason = lk_agents_abi::voice::rtc::DisconnectReason::ClientInitiated;
    let unlinked = ParticipantUnlinked { identity: "caller".into(), reason };
    let unlink = super::VoiceHostEvent::Room(RoomIoEvent::ParticipantUnlinked(unlinked));

    for event in [
        link(Some(SipCallDirection::Inbound)),
        unlink,
        link(Some(SipCallDirection::Outbound)),
        link(None),
    ] {
        super::report_link(Some(&run), &event);
        super::report_link(None, &event);
    }
    let heard: Vec<bool> = std::iter::from_fn(|| linked.try_recv().ok()).collect();
    assert_eq!(heard, [true, true, false]);
}
