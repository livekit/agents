use crate::agent::Source;
use crate::agent_session::{AmdSpan, VoiceDriver};
use crate::events::ErrorEvent;
use crate::telemetry;
use lk_agents_abi::Ts;
use lk_agents_abi::voice::events::{AgentState, UserState};
use lk_agents_abi::voice::room_io::ParticipantInfo;
use lk_agents_abi::voice::rtc::{ConnectionState, DisconnectReason};
use lk_agents_core::markup::ChatMessageExt;

/// The session's trace: span ids from `telemetry.ids`, else seeded from the session id (tests,
/// the DST); `gen_ai.conversation.id` the call's, else the session's own id.
pub(crate) fn trace(
    session: &str,
    supplied: &mut telemetry::SessionTelemetry,
    now: super::Now,
) -> telemetry::Trace {
    let ids = supplied.ids.take().unwrap_or_else(|| telemetry::seeded_ids(telemetry::fnv(session)));
    let conversation = supplied.conversation.take().or_else(|| Some(session.to_owned()));
    telemetry::Trace::new(ids, now.at, now.wall, supplied.job.take(), conversation)
        .with_thread(supplied.thread.take())
        .with_channel(supplied.channel.take())
}

fn session_decl(agent: &str, job_ids: telemetry::JobIds) -> telemetry::AgentSession {
    telemetry::AgentSession {
        agent_label: agent.to_owned(),
        operation: telemetry::GenAiOperation::InvokeWorkflow,
        workflow: <telemetry::AgentSession as telemetry::SpanDecl>::NAME.to_owned(),
        dispatch_id: job_ids.dispatch_id,
        worker_id: job_ids.worker_id,
        agent_id: job_ids.agent_id,
    }
}

/// A start that failed before its session was built: `agent_session` and `session_start`, as
/// `start()` reserved them, end with the failure. The records, for the exporter.
pub fn failed_start(
    supplied: telemetry::SessionTelemetry,
    agent: &str,
    now: super::Now,
    error: &impl telemetry::SpanError,
) -> Vec<telemetry::Record> {
    let telemetry::SessionTelemetry {
        parent,
        job,
        conversation,
        thread,
        channel,
        job_ids,
        ids,
        opening,
    } = supplied;
    let ids = ids.unwrap_or_else(|| telemetry::seeded_ids(telemetry::fnv(agent)));
    let mut trace = telemetry::Trace::new(ids, now.at, now.wall, job, conversation)
        .with_thread(thread)
        .with_channel(channel);
    let root = trace.open_root(parent, opening.map(|o| o.session), session_decl(agent, job_ids));
    let start = match opening {
        Some(o) => trace.open_in_reserved(&root, o.start, telemetry::SessionStart),
        None => trace.open_in(&root, telemetry::SessionStart),
    };
    trace.end(start, error);
    trace.end(root, error);
    trace.drain()
}

impl VoiceDriver {
    /// `start()`, as the session is built: `agent_session` and `session_start` open, as `start()`
    /// reserved them.
    pub(super) fn open_session_spans(
        &mut self,
        telemetry: telemetry::SessionTelemetry,
        agent: &str,
    ) {
        let telemetry::SessionTelemetry { parent, job_ids, opening, .. } = telemetry;
        let decl = session_decl(agent, job_ids);
        let trace = &mut self.telemetry;
        let (root, start) = match opening {
            Some(o) => {
                self.activity.arriving = o.activity.map(|activity| telemetry::Arriving {
                    agent: agent.to_owned(),
                    update: None,
                    activity,
                });
                let root = trace.open_root(parent, Some(o.session), decl);
                let start = trace.open_in_reserved(&root, o.start, telemetry::SessionStart);
                (root, start)
            }
            None => {
                let root = trace.open_root(parent, None, decl);
                let start = trace.open_in(&root, telemetry::SessionStart);
                (root, start)
            }
        };
        self.session.starting = Some(telemetry::Holding { span: start, done: false });
        self.session.span = Some(root);
    }

    /// `session_start`'s context while it is open: the room connection and the waits the runtime
    /// runs for it nest under it.
    pub fn session_start_span(&self) -> Option<telemetry::SpanContext> {
        self.telemetry.context(&self.session.starting.as_ref()?.span)
    }

    /// The opening cycle is done: `session_start` ends, unless the first `on_enter` still runs.
    pub(crate) fn session_opened(&mut self) {
        if let Some(start) = &mut self.session.starting {
            start.done = true;
        }
        self.settle_holdings();
    }

    /// `session_close`, from the request to the close.
    pub(crate) fn session_close_span(
        &mut self,
        reason: lk_agents_abi::voice::events::CloseReason,
        drain: bool,
        error: Option<&ErrorEvent>,
    ) -> Option<telemetry::ManualSpan<telemetry::SessionClose>> {
        use lk_agents_abi::voice::events::CloseReason as R;
        let root = self.session.span.as_ref()?;
        let reason = match reason {
            R::Error => telemetry::CloseReason::Error,
            R::JobShutdown => telemetry::CloseReason::JobShutdown,
            R::ParticipantDisconnected => telemetry::CloseReason::ParticipantDisconnected,
            R::UserInitiated => telemetry::CloseReason::UserInitiated,
            R::TaskCompleted => telemetry::CloseReason::TaskCompleted,
        };
        let decl = telemetry::SessionClose {
            reason,
            drain,
            error: error.map(|e| telemetry::SpanError::exception_type(&e.error).into_owned()),
        };
        Some(self.telemetry.open_in(root, decl))
    }

    /// An event-loop stall: counted on the session and marked as its event.
    pub(crate) fn event_loop_blocked(&mut self, duration: std::time::Duration) {
        let seconds = duration.as_secs_f64();
        self.session.blocking.stalled(seconds);
        let Some(root) = &self.session.span else { return };
        self.telemetry.event(
            root,
            telemetry::EventLoopBlockedEvent { duration: telemetry::Seconds(seconds) },
        );
    }

    /// The AMD detector attached (`amd` opens, as the detector reserved it) or released its
    /// verdict (it ends).
    pub(crate) fn amd_span(&mut self, ev: &AmdSpan) {
        let Some(root) = &self.session.span else { return };
        let p = match ev {
            AmdSpan::Attached(reserved) => {
                if self.session.amd.is_none() {
                    let span = self.telemetry.open_in_reserved(root, *reserved, telemetry::Amd);
                    self.session.amd = Some(telemetry::AmdDetection { span });
                }
                return;
            }
            AmdSpan::Verdict(p) => p,
        };
        let Some(amd) = self.session.amd.take() else { return };
        let verdict = telemetry::AmdVerdict {
            category: p.category.into(),
            reason: p.reason.as_str().to_owned(),
            speech_duration: telemetry::Seconds(p.speech_duration.as_secs_f64()),
            delay: telemetry::Seconds(p.delay.as_secs_f64()),
            transcript: telemetry::Content(p.transcript.clone()),
        };
        self.telemetry.end(amd.span, Some(verdict));
    }

    /// The room's connection state changed: the session's event.
    pub(crate) fn connection_span_event(&mut self, state: ConnectionState) {
        let Some(root) = &self.session.span else { return };
        self.telemetry.event(root, telemetry::ConnectionStateChanged { state: state.into() });
    }

    /// The linked participant joined or left (`reason`): the session's event, with the room's
    /// description of it when it gave one before the link (else its identity only).
    pub(crate) fn participant_span_event(
        &mut self,
        identity: &str,
        known: Option<ParticipantInfo>,
        left: Option<DisconnectReason>,
    ) {
        let Some(root) = &self.session.span else { return };
        let participant = known.as_ref().map_or_else(
            || telemetry::ParticipantAttrs {
                id: None,
                identity: telemetry::Content(identity.to_owned()),
                kind: None,
            },
            telemetry::participant_attrs,
        );
        match left {
            None => {
                if let Some(info) = known {
                    self.session.sip.extend(info.sip);
                }
                self.telemetry.event(root, telemetry::ParticipantLinked { participant });
            }
            Some(reason) => {
                let reason = telemetry::disconnect_reason(reason);
                self.telemetry
                    .event(root, telemetry::ParticipantDisconnected { participant, reason });
            }
        }
    }

    /// The agent state changed: the session's event; leaving `speaking` ends `agent_speaking`.
    pub(crate) fn agent_state_span_event(&mut self, old: AgentState, new: AgentState) {
        if let Some(root) = &self.session.span {
            let event = telemetry::AgentStateChanged { old: old.into(), new: new.into() };
            self.telemetry.event(root, event);
        }
        if old == AgentState::Speaking {
            self.agent_stopped_speaking();
        }
    }

    /// The user state changed at `at`: the session's event.
    pub(crate) fn user_state_span_event(&mut self, old: UserState, new: UserState, at: Ts) {
        let Some(root) = &self.session.span else { return };
        let at = at.min(self.telemetry.now());
        let event = telemetry::UserStateChanged { at, old: old.into(), new: new.into() };
        self.telemetry.event(root, event);
    }

    /// A chat item goes to the host: the turn it was produced in, for the session report. A
    /// reply's words join its turn's response; typed input is a user turn of its own.
    pub(crate) fn item_turn(&mut self, item: &lk_agents_abi::ChatItem, source: &Source) {
        let text = match item {
            lk_agents_abi::ChatItem::Message(m) => Some(m.text_content().unwrap_or_default()),
            _ => None,
        };
        let turns = &self.session.item_turns;
        let turn = match (source, text) {
            (Source::Reply { speech, .. } | Source::Say { speech }, Some(text)) => {
                if let Some(turn) = self.agent_turn(*speech) {
                    turn.response(&text);
                }
                self.session.item_turns.of_speech(*speech)
            }
            (Source::UserInput { .. } | Source::UserTyped, Some(text)) => {
                let participant = self.session.room.linked_participant();
                telemetry::UserTurnSpan::typed(&mut self.telemetry, participant, &text)
            }
            (Source::UserTurn { turn }, _) => turns.of_user_turn(*turn),
            (source, _) => source.speech().and_then(|s| turns.of_speech(s)),
        };
        if let Some(turn) = turn {
            self.session.item_turns.item(item.id(), turn);
        }
    }

    /// The close: every entity still owning a span ends it, children first (the activity's user
    /// turns, agent turns and callbacks, the AMD detection, the keyterm pass, `session_start`,
    /// `session_close`), then the session. The sweep after it finds nothing.
    pub(crate) fn close_spans(&mut self) {
        let Some(root) = self.session.span.take() else { return };
        self.close_activity();
        if let Some(amd) = self.session.amd.take() {
            self.telemetry.end(amd.span, None);
        }
        self.keyterm_span_ended(None);
        if let Some(start) = self.session.starting.take() {
            self.telemetry.end(start.span, ());
        }
        if let Some(close) = self.session.closing_span.take() {
            let usage = self.session.usage.snapshot();
            self.telemetry.end(close, telemetry::session::close_usage(&usage.models));
        }
        let sip = self.telemetry.session_sip(&root, std::mem::take(&mut self.session.sip));
        self.telemetry.end(root, self.session.blocking.session_end(sip));
        let swept = self.telemetry.close_root();
        if swept > 0 {
            log::warn!(
                target: lk_agents_abi::LOG_TARGET,
                swept = swept;
                "spans of the session were still open after their owners ended them"
            );
        }
    }

    /// The runtime drops the session without its close (a cut-off loop): every span still open
    /// ends as at a close and joins the outbox.
    pub fn abandon_spans(&mut self) {
        if self.session.span.is_none() {
            return;
        }
        log::warn!(target: lk_agents_abi::LOG_TARGET, "the voice session ended without its close");
        self.close_spans();
        self.flush_spans();
    }

    /// Spans the session's close sweep ended because their owner never did: a bug.
    pub fn spans_swept(&self) -> u32 {
        self.telemetry.swept()
    }
}

/// Only the close (or the runtime's abandon, which exports what it ends) ends a session's spans:
/// ending them here would lose them with the trace.
impl Drop for VoiceDriver {
    fn drop(&mut self) {
        if self.session.span.is_none() || std::thread::panicking() {
            return;
        }
        // Without a runtime the records have no exporter; release native span ownership.
        self.close_spans();
    }
}
