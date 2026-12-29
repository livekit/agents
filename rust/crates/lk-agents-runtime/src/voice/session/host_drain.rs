use super::*;
use crate::telemetry;
use lk_agents_abi::voice::events::HookName;
use lk_agents_voice::agent_session::HookKind;

/// The host's side of the event stream: each event serialised to the host, each hook call answered.
pub(super) struct HostDrain {
    pub(super) events: Option<Arc<dyn SessionEvents>>,
    pub(super) hooks: Option<Arc<dyn SessionHooks>>,
    pub(super) remote: Option<Arc<dyn SessionHosting>>,
    pub(super) job_run: Option<Arc<dyn lk_agents_abi::worker::ipc_host::JobExecution>>,
    /// The session's view, whose usage a remote client is told of as it moves.
    pub(super) view: lk_agents_net::signal::Cell<Arc<lk_agents_voice::agent_session::SessionView>>,
    pub(super) anchor: lk_agents_abi::WallAnchor,
    pub(super) agents: HostAgents,
    pub(super) spawner: Arc<dyn Spawner>,
    pub(super) tasks: Arc<TaskSet>,
    /// The session's context under its `agent_session`: what a hook runs under without a span
    /// of its own.
    pub(super) session: telemetry::Cx,
    /// What the host has been delivered, starting from the session's first history.
    pub(super) delivered: super::delivered::Delivered,
    pub(super) history: Vec<lk_agents_abi::ChatItem>,
}

impl HostDrain {
    pub(super) async fn run(self, mut runner: SessionRunner) {
        let mut answering = lk_agents_net::task::ScopedTasks::new(Arc::clone(&self.tasks));
        let mut forwarded = 0;
        if let Some(events) = &self.events {
            self.delivered.open(events.as_ref(), &self.history);
        }
        while let Some(ev) = runner.next_host_event().await {
            match ev {
                VoiceHostEvent::Hook(call) => {
                    self.answer(call, runner.api().clone(), &mut answering).await
                }
                ev => {
                    report_link(self.job_run.as_deref(), &ev);
                    let speeches = Arc::clone(&runner.speeches);
                    let Some(wire) = ev.wire(self.anchor, &|id| speeches.object(id)) else {
                        continue;
                    };
                    self.forward_usage(&mut forwarded);
                    // What waits on the speech's end runs once the next event is asked for.
                    self.deliver(wire);
                }
            }
        }
        drop(answering);
        // However the stream ended (a close, a dropped or panicked runtime): no event follows.
        if let Some(events) = &self.events {
            events.ended();
        }
        // Dropping the runner tells `aclose()` the host has seen everything.
        drop(runner);
        // However the session closed, its remote session host closes with it.
        if let Some(remote) = self.remote {
            remote.aclose().await;
        }
    }

    /// Hands `call` to the host. The host call is made by the first poll here, in event order;
    /// the rest of the answer runs on its own task.
    async fn answer(
        &self,
        call: HookCall,
        api: Tx,
        answering: &mut lk_agents_net::task::ScopedTasks,
    ) {
        if let (Some(remote), HookCall::FunctionToolsExecuted { event, .. }) = (&self.remote, &call)
        {
            remote.forward_tools_executed(event);
        }
        let Some(hooks) = &self.hooks else { return };
        let answer = answer_hook(
            Arc::clone(hooks),
            call,
            self.agents.clone(),
            api,
            Arc::clone(&self.spawner),
            Arc::clone(&self.tasks),
            self.session.clone(),
        );
        let mut answer = Box::pin(answer);
        let first =
            std::future::poll_fn(|cx| std::task::Poll::Ready(answer.as_mut().poll(cx))).await;
        if first.is_pending() {
            answering.push(self.tasks.scoped(self.spawner.as_ref(), "hook answer", answer));
        }
    }

    /// The core accounts before the host sees an event; only a remote client is told the usage
    /// moved (`session_usage_updated`).
    fn forward_usage(&self, forwarded: &mut u64) {
        let Some(remote) = &self.remote else { return };
        let view = self.view.get();
        if view.usage_revision != *forwarded {
            *forwarded = view.usage_revision;
            remote.forward_usage(&view.usage);
        }
    }

    fn deliver(&self, mut wire: HostWire) {
        let state = match &self.events {
            Some(events) => self.delivered.apply(events.as_ref(), &mut wire),
            None => self.delivered.latest(),
        };
        let closed = match &wire {
            HostWire::Close(close) => Some(close.reason.to_string()),
            _ => None,
        };
        match (&self.remote, &self.events, &wire) {
            (Some(remote), Some(events), HostWire::Error(error)) => {
                // The host's record of the error, else the error's own text.
                let message = events.error_message(error).unwrap_or_else(|e| {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR) = e.to_string().as_str(); "error record unreadable");
                    error.error.to_string()
                });
                remote.forward_error(message);
            }
            (Some(remote), ..) => remote.forward(&wire),
            (None, ..) => {}
        }
        if let Some(events) = &self.events {
            events.event(wire, state);
        }
        if let (Some(run), Some(reason)) = (&self.job_run, closed) {
            run.session_closed(reason);
        }
    }
}

fn hook_name(kind: HookKind) -> HookName {
    match kind {
        HookKind::OnEnter => HookName::OnEnter,
        HookKind::OnExit => HookName::OnExit,
        HookKind::OnUserTurnCompleted => HookName::OnUserTurnCompleted,
        HookKind::OnUserTurnExceeded => HookName::OnUserTurnExceeded,
        HookKind::FillerSource => HookName::FillerSource,
        HookKind::FunctionToolsExecuted => HookName::FunctionToolsExecuted,
    }
}

/// Runs the hook `call` asks for through `hooks` and answers it. Calls the host before any other
/// await, so a caller polling it once has handed the call to the host loop in event order.
pub(super) async fn answer_hook(
    hooks: Arc<dyn SessionHooks>,
    call: HookCall,
    agents: HostAgents,
    api: Tx,
    spawner: Arc<dyn Spawner>,
    tasks: Arc<TaskSet>,
    session: telemetry::Cx,
) {
    use lk_agents_voice::agent_session::{HookId, HookOutcome};
    let id = call.id();
    let kind = call.kind();
    // A hook runs with its span current: the application's spans inside it nest under it.
    let under = |span: Option<telemetry::SpanContext>| match span {
        Some(span) => session.clone().continuing(Some(span)),
        None => session.clone(),
    };
    let outcome: Result<HookOutcome, HostError> = match call {
        HookCall::OnEnter { agent, scope, span, .. } => match agents.get(&agent, scope) {
            Some(agent) => {
                hooks.on_enter(&under(span), &agent).await.map(|()| HookOutcome::Returned)
            }
            None => Ok(HookOutcome::Failed),
        },
        HookCall::OnExit { agent, scope, span, .. } => match agents.get(&agent, scope) {
            Some(agent) => {
                let outcome =
                    hooks.on_exit(&under(span), &agent).await.map(|()| HookOutcome::Returned);
                close_toolsets_later(hooks.as_ref(), scope, spawner.as_ref(), &tasks);
                outcome
            }
            None => Ok(HookOutcome::Failed),
        },
        HookCall::OnUserTurnCompleted {
            agent,
            scope,
            chat_ctx,
            new_transcript,
            turn,
            transcript_confidence,
            span,
            ..
        } => match agents.get(&agent, scope) {
            Some(agent) => hooks
                .on_user_turn_completed(
                    &under(span),
                    &agent,
                    chat_ctx,
                    &new_transcript,
                    turn.map(|t| t.0),
                    turn.map(|_| transcript_confidence),
                )
                .await
                .map(|turn| {
                    HookOutcome::Turn(turn_edits(
                        turn.user_text,
                        turn.items,
                        turn.stop_response,
                        turn.guardrail,
                        &new_transcript,
                    ))
                }),
            None => Ok(HookOutcome::Failed),
        },
        HookCall::OnUserTurnExceeded { agent, scope, event, .. } => match agents.get(&agent, scope)
        {
            Some(agent) => hooks
                .on_user_turn_exceeded(&session, &agent, &event)
                .await
                .map(|()| HookOutcome::Returned),
            None => Ok(HookOutcome::Failed),
        },
        HookCall::FunctionToolsExecuted { event, .. } => hooks
            .function_tools_executed(&session, event.function_calls, event.function_call_outputs)
            .await
            .map(|reply_required| HookOutcome::FunctionToolsExecuted { reply_required }),
        HookCall::FillerSource { source: None, .. } => {
            Ok(HookOutcome::Filler(FillerReply::Declined))
        }
        HookCall::FillerSource { source: Some(source), step, .. } => {
            hooks.filler_source(&session, &source, step).await.map(HookOutcome::Filler)
        }
    };
    // A raised hook carries its exception, which its span records.
    let outcome = outcome.unwrap_or_else(|e| {
        hooks.hook_failed(hook_name(kind), e.host_ref.clone());
        HookOutcome::Raised(Box::new(e))
    });
    let _ =
        api.send_from(VoiceCommandOrigin::Host, Command::HookDone { id: HookId(id.0), outcome });
}

/// An exited agent's toolsets close after the answer, and outlive the hook's cancellation.
/// The scope registry retains their close until it settles, so session shutdown joins it.
fn close_toolsets_later(
    hooks: &dyn SessionHooks,
    scope: u64,
    spawner: &dyn Spawner,
    tasks: &Arc<TaskSet>,
) {
    let scopes = hooks.toolset_scopes().clone();
    let close = async move {
        if let Err(error) = scopes.release(Some(scope)).await {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the agent toolsets could not close");
        }
    };
    tasks.spawn(spawner, "agent toolsets close", close);
}

/// What `on_user_turn_completed` changed about the turn.
fn turn_edits(
    user_text: Option<String>,
    items: Option<Vec<lk_agents_abi::ChatItem>>,
    stop: bool,
    guardrail: Option<lk_agents_abi::voice::session_effects::GuardrailAction>,
    new_transcript: &str,
) -> Vec<lk_agents_voice::agent::TurnEdit> {
    use lk_agents_voice::agent::TurnEdit;
    let mut edits = Vec::new();
    if stop {
        edits.push(TurnEdit::StopResponse);
    }
    if let Some(action) = guardrail {
        edits.push(TurnEdit::Guardrail(Box::new(action)));
    }
    if let Some(user_text) = user_text.filter(|t| t != new_transcript) {
        edits.push(TurnEdit::UpdateUserMessage(user_text));
    }
    if let Some(items) = items {
        edits.push(TurnEdit::ReplaceItems(items));
    }
    edits
}

/// Tells the job of a primary session whether the participant it links is a SIP one. An unlink
/// tells it nothing: a caller who hung up was still on a phone call. A session that is not its
/// job's primary holds no run.
pub(super) fn report_link(
    job_run: Option<&dyn lk_agents_abi::worker::ipc_host::JobExecution>,
    event: &VoiceHostEvent,
) {
    use lk_agents_abi::voice::room_owner::RoomIoEvent;
    if let (Some(run), VoiceHostEvent::Room(RoomIoEvent::ParticipantLinked { sip, .. })) =
        (job_run, event)
    {
        run.participant_linked(sip.is_some());
    }
}

#[cfg(test)]
#[path = "host_drain_tests.rs"]
mod tests;
