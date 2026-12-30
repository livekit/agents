use crate::agent::{Source, Visibility};
use crate::agent_session::effects::Timer;
use crate::agent_session::machine::activity::false_interruption::InterruptRefusal;
use crate::agent_session::machine::activity::scheduling::{
    SpeechId, SpeechKind, VoiceRunParticipation,
};
use crate::agent_session::machine::activity::speech::SpeechSpec;
use crate::agent_session::{Close, ClosePhase, Closing, SpeechCall, VoiceDriver};
use crate::audio_recognition::{ServerSpeech, TurnDetectionMode};
use crate::events::{DiagnosticEvent, SessionEvent};
use crate::generation::ReplySource;
use crate::generation::fatal;
use crate::trace::{CoreStep, InterruptCause, InterruptStep, RealtimeStep, SpeechStep};
use lk_agents_abi::errors::{ApiError, ProviderError};
use lk_agents_abi::llm::realtime::{Event, RealtimeCapabilities, RealtimeCommand, RealtimeError};
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::{ChatMessage, Role, ToolChoice, Ts, llm::realtime as rt};
use lk_agents_core::usage::ModelKind;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

pub(crate) use realtime_state::HeardInput;
pub use realtime_state::response_id_of;
use realtime_state::{Pending, Phase, Reuse, Route, Swap};
pub use realtime_state::{RealtimeSessionState, Request, RequestKey, Settled};

mod guardrail;
pub(super) use guardrail::GuardedInput;
mod model_swap;
pub(crate) mod realtime_state;
mod turn_detection;
pub use model_swap::{OpenedSession, model_swap_allowed};
pub use turn_detection::{
    SessionSide, realtime_turn_detection_mode, server_turn_detection_enabled,
    turn_detection_disabled,
};

/// How many closed generations' late deltas are recognised.
const CLOSED_REMEMBERED: usize = 32;

/// How long any request may wait for its `GenerationCreated` before it fails.
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Warned when a live `update_options(turn_handling={"turn_detection": ..})` would flip a
/// realtime model's server-side turn detection, which is fixed at the open.
pub const REALTIME_TURN_DETECTION_STAYS_ENABLED: &str = "changing turn_detection at runtime does not update a realtime model's server-side turn detection (resolved at session start); it stays enabled for this session.";

pub const REALTIME_TURN_DETECTION_STAYS_DISABLED: &str = "changing turn_detection at runtime does not update a realtime model's server-side turn detection (resolved at session start); it stays disabled for this session.";

/// How long a self-replying model's tools wait for the server's reply.
pub const AUTO_TOOL_REPLY_TIMEOUT: Duration = Duration::from_secs(5);

pub const AUTO_TOOL_REPLY_TIMED_OUT: &str = "timed out waiting for realtime auto tool reply";

const REALTIME_SESSION_ENDED: &str = "the realtime session ended";

/// One wake on the realtime leg's queue. `Ended` exists because `select!` cannot observe a closed
/// channel. `ToolsDone` rides the socket's queue so it is ordered with the events.
pub enum RealtimeWake {
    Event(Event),
    PlayerEnded(SpeechId),
    Ended,
    /// The close's `aclose` returned.
    Closed,
    ToolsDone {
        speech: SpeechId,
        step: u32,
        ask: bool,
        tool_choice: Option<lk_agents_abi::ToolChoice>,
    },
    /// A cut reply's messages, truncated to what the caller heard of each.
    Heard {
        speech: SpeechId,
        cuts: Vec<rt::Truncate>,
    },
}

/// What a realtime `generate_reply` is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RealtimeReplyRole {
    /// A reply that extends the explicit voice run.
    VoiceRun,
    /// The DTMF read-back: in the voice run, its answer confirmed by the user.
    ReadBack,
    /// Internal presentation (experts, tool instructions) outside the voice run.
    Internal,
}

impl VoiceDriver {
    /// With no TTS, a text `say()` is the realtime model's to speak.
    pub(crate) fn realtime_says(&self) -> bool {
        self.session.tts.is_none()
            && self.activity.realtime_activity().is_some_and(|rt| rt.state.says())
    }

    pub(crate) fn on_realtime(&mut self, now: Ts, wake: RealtimeWake) {
        self.on_realtime_wake(now, wake);
        // Whatever the wake ended may free the server for the next queued request.
        self.realtime_send_queued(now);
    }

    fn on_realtime_wake(&mut self, now: Ts, wake: RealtimeWake) {
        match wake {
            RealtimeWake::Event(ev) => self.on_realtime_event(now, ev),
            RealtimeWake::PlayerEnded(speech) => {
                self.close_realtime_player(speech);
            }
            RealtimeWake::Ended => {
                let Some(rt) = self.activity.realtime_activity_mut() else { return };
                rt.state.end();
                self.settle_all(Settled::Ended, false);
                if let Some(rt) = self.activity.realtime_activity_mut() {
                    rt.players.clear();
                }
                self.record_effect(
                    crate::agent_session::effects::VoiceEffect::CloseRealtimePlayers,
                );
            }
            RealtimeWake::Closed => {
                if let Some(Closing { phase: ClosePhase::ClosingActivity { closed, .. }, .. }) =
                    &mut self.session.closing
                {
                    *closed = true;
                }
            }
            RealtimeWake::Heard { speech, cuts } => {
                // Past the close's edge the socket is going away with what it holds.
                if self.session.closing_past_edge() {
                    return;
                }
                // Cancel first, or the server keeps adding to what was truncated.
                let Some(rt) = self.activity.realtime_activity_mut() else { return };
                let commands = rt.state.cancel_where(|s| s == Some(speech));
                let truncates = rt.state.caps.message_truncation && !rt.state.ended();
                for cmd in commands {
                    self.rt_send(cmd);
                }
                if truncates {
                    for cut in cuts {
                        self.rt_send(RealtimeCommand::Truncate(cut));
                    }
                }
            }
            RealtimeWake::ToolsDone { speech, step, ask, tool_choice } => {
                // Minted whether asked or not, so the id sequence does not depend on the answer.
                let req_id = self.session.ids.mint("rt");
                self.realtime_tools_done(now, speech, step, ask, tool_choice, req_id);
            }
        }
    }

    fn on_realtime_event(&mut self, now: Ts, ev: Event) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        if !matches!(ev, Event::TranscriptAttribution(_))
            && response_id_of(&ev).is_some_and(|id| rt.state.attributed(id))
        {
            let result = rt.state.transcript_event(ev);
            self.commit_attributed_transcript(now, result);
            return;
        }
        match ev {
            Event::TranscriptAttribution(attribution) => {
                let created_at = self
                    .session
                    .chat_ctx
                    .entry(&attribution.source_response_id)
                    .map_or_else(|| self.step.wall(), |entry| entry.item.created_at());
                let result = rt.state.attribute_transcript(attribution, created_at);
                self.commit_attributed_transcript(now, result.map(|()| None));
            }
            Event::InputSpeechStarted(_) => {
                // A server-side barge-in is never a pause; a speech that forbids it keeps playing.
                let eff = self.activity.audio_recognition.on_server(now, ServerSpeech::Started);
                self.apply_recognition_effects(eff);
                if self.interrupt_all(now, false, InterruptCause::ByAudioActivity).is_err() {
                    self.record_trace(InterruptStep::ByAudioActivityRefused(
                        InterruptRefusal::NotAllowed,
                    ));
                }
            }
            Event::InputSpeechStopped(_) => {
                let eff = self.activity.audio_recognition.on_server(now, ServerSpeech::Stopped);
                self.apply_recognition_effects(eff);
                self.start_false_interruption_timer(now)
            }
            // The onset is wall seconds and may precede the session: used as given.
            Event::InputTranscription(t) => {
                let started_at = t.turn_started_at.filter(|at| at.is_finite());
                self.on_input_transcription(now, t, started_at);
            }
            Event::GenerationCreated(rt::GenerationCreated { response_id, req_id }) => {
                self.on_generation_created(now, response_id, req_id)
            }
            Event::GenerateReplyFailed(rt::GenerateReplyFailed { req_id, error }) => {
                self.fail_request(&req_id, error)
            }
            ev @ (Event::MessageStarted(_)
            | Event::MessageDone(_)
            | Event::TextDelta(_)
            | Event::AudioDelta(_)
            | Event::MessageModalities(_)
            | Event::FunctionCall(_)) => self.deliver(ev),
            Event::GenerationDone(done) => self.on_generation_done(done),
            Event::RemoteItemAdded(rt::RemoteItemAdded { previous_item_id, item }) => {
                self.mirror_remote_item(previous_item_id, *item)
            }
            Event::HostError(_) | Event::ServerGeneration(_) => {}
            Event::Metrics(rt::RealtimeMetrics { metrics }) => {
                self.publish_event(crate::events::SessionEvent::MetricsCollected {
                    metrics,
                    speech: None,
                    counted: false,
                });
            }
            // The session replays its own state on reconnect; replaying again here duplicates
            // items, which the server refuses.
            Event::SessionReconnected(_) => {}
            Event::SessionSwapped { regenerate } => self.on_session_swapped(now, regenerate),
            Event::Error(err) => self.on_realtime_error(now, err),
        }
    }

    fn commit_attributed_transcript(
        &mut self,
        now: Ts,
        result: Result<Option<ChatMessage>, ApiError>,
    ) {
        match result {
            Ok(Some(message)) => {
                let source = Source::Remote { item_id: message.id.clone() };
                self.commit_item(message.into(), source, Visibility::Both);
            }
            Ok(None) => {}
            Err(error) => self.on_realtime_error(
                now,
                rt::RealtimeModelError {
                    timestamp: now,
                    label: "RealtimeSession".into(),
                    message: error.message.clone(),
                    recoverable: false,
                    req_id: None,
                    code: Some("realtime_transcript_attribution_refused".into()),
                    provider_error: Some(error),
                },
            ),
        }
    }

    /// Commits the input buffer when the server did not segment, and asks for the reply.
    pub(crate) fn realtime_user_turn(&mut self, now: Ts) -> Option<SpeechId> {
        self.realtime_checked_turn(now, None)
    }

    pub(crate) fn realtime_checked_turn(
        &mut self,
        now: Ts,
        steer: Option<&lk_agents_abi::voice::session_effects::GuardrailAction>,
    ) -> Option<SpeechId> {
        let rt = self.activity.realtime_activity()?;
        let server_segments = rt.session.capabilities.turn_detection && !rt.turn_detection_disabled;
        let request = Request::UserTurn {
            commit_audio: !server_segments,
            instructions: steer.and_then(|action| action.instructions.clone()),
            tool_choice: steer.and_then(|action| action.tool_choice.clone()),
        };
        self.realtime_request(now, request, None, None, VoiceRunParticipation::Outside)
    }

    /// The speech announced for it, if the request has one and it was not refused.
    pub(crate) fn realtime_request(
        &mut self,
        now: Ts,
        request: Request,
        call: Option<SpeechCall>,
        allow_interruptions: Option<bool>,
        voice_run: VoiceRunParticipation,
    ) -> Option<SpeechId> {
        let req_id = self.session.ids.mint("rt");
        self.send_request(now, req_id, request, call, allow_interruptions, voice_run)
    }

    fn send_request(
        &mut self,
        now: Ts,
        req_id: String,
        request: Request,
        call: Option<SpeechCall>,
        allow_interruptions: Option<bool>,
        voice_run: VoiceRunParticipation,
    ) -> Option<SpeechId> {
        let t = &self.activity.realtime_activity()?.state;
        if t.ended() {
            self.settle_request(request, call, Settled::Ended);
            return None;
        }
        let closing = t.closing;
        let per_response_tool_choice = t.caps.per_response_tool_choice;
        if matches!(request, Request::UserTurn { commit_audio: true, .. }) {
            self.rt_send(RealtimeCommand::CommitAudio(rt::CommitAudio {}));
        }
        let cmd = match &request {
            Request::Say { text, add_to_chat_ctx } => RealtimeCommand::Say(rt::Say {
                req_id: req_id.clone(),
                text: text.clone(),
                add_to_chat_ctx: *add_to_chat_ctx,
            }),
            Request::GenerateReply { instructions, tool_choice, .. }
            | Request::UserTurn { instructions, tool_choice, .. } => {
                RealtimeCommand::GenerateReply(rt::GenerateReply {
                    req_id: req_id.clone(),
                    instructions: instructions.clone(),
                    // Honoured where the model takes one per response, dropped otherwise.
                    tool_choice: tool_choice.clone().filter(|_| per_response_tool_choice),
                })
            }
            Request::ToolFollowUp { tool_choice, .. } => {
                RealtimeCommand::GenerateReply(rt::GenerateReply {
                    req_id: req_id.clone(),
                    instructions: None,
                    tool_choice: tool_choice.clone().filter(|_| per_response_tool_choice),
                })
            }
        };
        if closing {
            // A turn's own actuation still goes out; a caller's request is refused, since its
            // handle would never finish.
            if matches!(request, Request::UserTurn { .. }) {
                self.rt_send(cmd);
            }
            self.settle_request(request, call, Settled::Interrupted(InterruptCause::Closing));
            return None;
        }
        // A reply is announced now and asks the server once its speech is authorized; a tool
        // follow-up continues a speech that plays.
        let (allow, mut call) = (allow_interruptions, call);
        let speech = match &request {
            Request::ToolFollowUp { .. } => None,
            Request::Say { add_to_chat_ctx, .. } => {
                let add = *add_to_chat_ctx;
                Some(self.start_realtime_speech(
                    now,
                    Some(call.take()),
                    false,
                    allow,
                    add,
                    voice_run,
                ))
            }
            Request::GenerateReply { read_back, .. } => {
                let asked = Some(call.take());
                let speech = self.start_realtime_speech(now, asked, false, allow, true, voice_run);
                if *read_back {
                    let ev = crate::workflows::machine::dtmf::DtmfTaskEvent::ReadBack(Some(speech));
                    self.dtmf_step(ev);
                }
                Some(speech)
            }
            Request::UserTurn { .. } => {
                let outside = VoiceRunParticipation::Outside;
                Some(self.start_realtime_speech(now, None, true, allow, true, outside))
            }
        };
        match speech {
            // Refused by the scheduler: it never plays, so nothing is asked.
            Some(speech) if !self.activity.speech_scheduler.contains(speech) => {
                self.close_realtime_player(speech);
                None
            }
            Some(speech) => {
                let t = &mut self.activity.realtime_activity_mut()?.state;
                t.register(req_id, request, None, allow, Some(speech), Phase::Unsent(cmd));
                Some(speech)
            }
            None => {
                let t = &mut self.activity.realtime_activity_mut()?.state;
                let key =
                    t.register(req_id.clone(), request, call, allow, None, Phase::Unsent(cmd));
                self.send_request_now(now, &req_id, key);
                None
            }
        }
    }

    /// The speech announced for a request is authorized: the request goes to the server now.
    pub(crate) fn realtime_authorized(&mut self, now: Ts, speech: SpeechId) {
        let Some((req_id, _, key)) =
            self.activity.realtime_activity().and_then(|rt| rt.state.unsent(speech))
        else {
            return;
        };
        self.send_request_now(now, &req_id, key);
    }

    /// Sent with its timer, or queued while the server is busy: one request at a time.
    fn send_request_now(&mut self, now: Ts, req_id: &str, key: RequestKey) {
        if let Some(cmd) =
            self.activity.realtime_activity_mut().and_then(|rt| rt.state.send_or_queue(req_id))
        {
            self.rt_send(cmd);
            self.set_deadline(Timer::RealtimeRequest(key), now.saturating_add(REQUEST_TIMEOUT));
        }
    }

    pub(crate) fn realtime_send_queued(&mut self, now: Ts) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        if rt.state.ended() || rt.state.closing {
            return;
        }
        if let Some((cmd, key)) = rt.state.next_queued() {
            self.rt_send(cmd);
            self.set_deadline(Timer::RealtimeRequest(key), now.saturating_add(REQUEST_TIMEOUT));
        }
    }

    /// A request announced with its speech ends that speech: a failure plays into it as its
    /// error; an interruption already cut it.
    fn settle(&mut self, pending: Pending, how: Settled) {
        let Some(speech) = pending.speech else {
            return self.settle_request(pending.request, pending.call, how);
        };
        let error = match how {
            Settled::Interrupted(_) => None,
            Settled::Failed(error) | Settled::TimedOut(error) => Some(error),
            Settled::Ended => Some(RealtimeError::new(REALTIME_SESSION_ENDED)),
        };
        if let Some(error) = error {
            let failed = rt::GenerateReplyFailed { req_id: String::new(), error };
            self.play_realtime(speech, Event::GenerateReplyFailed(failed));
        }
        self.close_realtime_player(speech);
    }

    fn settle_request(&mut self, request: Request, call: Option<SpeechCall>, how: Settled) {
        let kind = match request {
            Request::Say { .. } => SpeechKind::Say,
            Request::ToolFollowUp { speech, .. } => {
                self.close_realtime_player(speech);
                return;
            }
            Request::GenerateReply { read_back, .. } => {
                if read_back {
                    self.dtmf_step(crate::workflows::machine::dtmf::DtmfTaskEvent::ReadBack(None));
                }
                SpeechKind::GenerateReply
            }
            Request::UserTurn { .. } => SpeechKind::GenerateReply,
        };
        self.answer_waiter(call, kind, how);
    }

    /// Every pending request settles once; `cancel` also cancels those on the wire. An
    /// interruption keeps the request of a speech it did not cut.
    fn settle_all(&mut self, how: Settled, cancel: bool) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let pending = std::mem::take(&mut rt.state.pending);
        for (req_id, pending) in pending {
            let playing_on = pending.speech.is_some_and(|s| {
                self.activity.speech_scheduler.speech(s).is_some_and(|h| !h.interrupted())
            });
            if playing_on && matches!(how, Settled::Interrupted(_)) {
                if let Some(rt) = self.activity.realtime_activity_mut() {
                    rt.state.pending.insert(req_id, pending);
                }
                continue;
            }
            self.clear_deadline(Timer::RealtimeRequest(pending.key));
            let asked = matches!(pending.phase, Phase::Sent(_));
            if cancel
                && asked
                && self.activity.realtime_activity().is_some_and(|rt| !rt.state.ended())
            {
                // The server is busy with it until it answers, within a bound of its own.
                let at = self.step.now.saturating_add(REQUEST_TIMEOUT);
                self.set_deadline(Timer::RealtimeRequest(pending.key), at);
                if let Some(rt) = self.activity.realtime_activity_mut() {
                    rt.state.cancelled_requests.insert(req_id.clone(), pending.key);
                }
                self.rt_send(RealtimeCommand::CancelReply(rt::CancelReply { req_id }));
            }
            self.settle(pending, how.clone());
        }
    }

    /// The request timed out: the server is told not to answer, the caller learns the timeout.
    pub(crate) fn realtime_request_timed_out(&mut self, key: RequestKey) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        // The server never generated the reply its tools asked for: the speech ends on what it
        // spoke (5 s wait).
        if let Some(speech) = rt.state.auto_follow_up_timed_out(key) {
            self.diagnose(DiagnosticEvent::warning(AUTO_TOOL_REPLY_TIMED_OUT));
            self.close_realtime_player(speech);
            return;
        }
        let t = &mut rt.state;
        // A cancelled request the server never answered: it no longer holds the next one back.
        let cancelled =
            t.cancelled_requests.iter().find(|(_, k)| **k == key).map(|(id, _)| id.clone());
        if let Some(id) = cancelled {
            t.cancelled_requests.remove(&id);
            let now = self.step.now;
            return self.realtime_send_queued(now);
        }
        // Answered in the same instant the timer fired: nothing owed.
        let Some((req_id, pending)) = t.take_by_key(key) else { return };
        if !t.ended() && !t.closing {
            // Not counted busy: the server may never create it; a late answer is interrupted.
            self.rt_send(RealtimeCommand::CancelReply(rt::CancelReply { req_id }));
        }
        let error = RealtimeError::new(format!(
            "generate_reply timed out: no generation was created within {REQUEST_TIMEOUT:?}"
        ));
        self.settle(pending, Settled::TimedOut(error));
    }

    fn fail_request(&mut self, req_id: &str, error: RealtimeError) {
        // The request crossed a reply the server had started: it waits for that reply.
        if error.code.as_deref() == Some("conversation_already_has_active_response")
            && let Some(key) =
                self.activity.realtime_activity_mut().and_then(|rt| rt.state.requeue(req_id))
        {
            self.clear_deadline(Timer::RealtimeRequest(key));
            return;
        }
        // A cancelled request that will not generate is forgotten.
        if let Some(key) = self
            .activity
            .realtime_activity_mut()
            .and_then(|rt| rt.state.cancelled_requests.remove(req_id))
        {
            self.clear_deadline(Timer::RealtimeRequest(key));
        }
        // Unknown: already claimed by a `GenerationCreated`, or cancelled by the driver.
        if let Some(pending) = self.take_pending(req_id) {
            self.settle(pending, Settled::Failed(error));
        }
    }

    /// A request's answer, or a server-initiated turn.
    fn on_generation_created(&mut self, now: Ts, response_id: String, req_id: Option<String>) {
        let pending = req_id.as_deref().map(|id| self.take_pending(id));
        // Every response the server created is a request, the discarded ones included.
        if let Some(rt) = self.activity.realtime() {
            let (provider, model) = (rt.provider.provider.clone(), rt.provider.model.clone());
            let speech = pending.as_ref().and_then(|p| p.as_ref()).and_then(|p| p.speech);
            let request = self.start_request(speech, ModelKind::Llm, &provider, &model);
            self.session.realtime_requests.insert(response_id.clone(), request);
        }
        // The speech announced for it is over: nothing plays the answer.
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let players = &rt.players;
        let orphaned =
            matches!(&pending, Some(Some(Pending { speech: Some(s), .. })) if !players.contains(s));
        // Settled before the server answered (interrupted, closed, timed out), or closing.
        if matches!(pending, Some(None)) || orphaned || rt.state.closing {
            let t = &mut rt.state;
            // Nothing plays it; left generating, it would hold the server, which refuses the next
            // reply asked meanwhile.
            if let Some(id) = req_id.as_deref() {
                t.cancelled_requests.remove(id);
            }
            t.discarded = Some(response_id.clone());
            if !t.ended() {
                let response_id = Some(response_id.clone());
                self.rt_send(RealtimeCommand::Interrupt(rt::Interrupt { response_id }));
            }
            let message = "realtime server answered a request the driver had already settled; the generation is discarded";
            return self
                .diagnose(DiagnosticEvent::warning(message).with("response_id", response_id));
        }
        let mut read_back = false;
        // `turn`: the reply to a user turn the client committed, announced as user-initiated.
        let (asked, allow_interruptions, add_to_chat_ctx, reuse, turn) = match pending.flatten() {
            // Announced at the request: the answer plays into it.
            Some(Pending { speech: Some(speech), allow_interruptions, .. }) => {
                (None, allow_interruptions, true, Some(Reuse { speech, step: 0 }), false)
            }
            Some(Pending { request, call, allow_interruptions, .. }) => match request {
                Request::Say { add_to_chat_ctx, .. } => {
                    (Some(call), allow_interruptions, add_to_chat_ctx, None, false)
                }
                Request::GenerateReply { read_back: asked_back, .. } => {
                    read_back = asked_back;
                    (Some(call), allow_interruptions, true, None, false)
                }
                Request::UserTurn { .. } => (None, allow_interruptions, true, None, true),
                Request::ToolFollowUp { speech, step, .. } => {
                    (None, allow_interruptions, true, Some(Reuse { speech, step }), false)
                }
            },
            // Server-initiated: the follow-up of a model that answers its own tools, or a new turn.
            None => {
                let follow_up = rt.state.auto_follow_up.take();
                if let Some((_, key)) = follow_up {
                    self.clear_deadline(Timer::RealtimeRequest(key));
                }
                (None, None, true, follow_up.map(|(reuse, _)| reuse), false)
            }
        };
        if let Some(rt) = self.activity.realtime_activity_mut() {
            rt.state.open_generation(response_id.clone(), reuse.map(|r| r.speech));
        }
        // The server is answering, so a parked speech was interrupted for real: the pause ends by
        // interrupting, never by resuming under the answer.
        if self.activity.paused_speech.paused_handle().is_some() {
            self.cancel_speech_pause(now);
        }
        // A tool follow-up continues its speech; if that player is gone, a fresh speech.
        let speech = match reuse.filter(|r| {
            self.activity.realtime_activity().is_some_and(|rt| rt.players.contains(&r.speech))
        }) {
            Some(r) => r.speech,
            None => self.start_realtime_speech(
                now,
                asked,
                turn,
                allow_interruptions,
                add_to_chat_ctx,
                VoiceRunParticipation::Outside,
            ),
        };
        if let Some(rt) = self.activity.realtime_activity_mut() {
            rt.state.set_open_speech(&response_id, speech);
        }
        if read_back {
            let ev = crate::workflows::machine::dtmf::DtmfTaskEvent::ReadBack(Some(speech));
            self.dtmf_step(ev);
        }
    }

    /// `asked`: the host command's call. `turn`: it answers a user turn the client committed.
    fn start_realtime_speech(
        &mut self,
        now: Ts,
        asked: Option<Option<SpeechCall>>,
        turn: bool,
        allow_interruptions: Option<bool>,
        add_to_chat_ctx: bool,
        voice_run: VoiceRunParticipation,
    ) -> SpeechId {
        let human = asked.is_none();
        // `allow_interruptions=false` holds only when the client owns replies; a self-replying
        // server interrupts on onset, so the caller is told once.
        let server_replies = self.activity.realtime().is_some_and(|s| {
            let caps = s.capabilities;
            caps.turn_detection && caps.auto_turn_reply_generation
        }) && self.activity.audio_recognition.turn_detection_mode()
            == TurnDetectionMode::RealtimeLlm;
        let enabled = self.session.config.effective.turn.interruption.enabled();
        let mut allow = allow_interruptions.unwrap_or(enabled);
        if !allow && server_replies {
            allow = true;
            self.diagnose(
                DiagnosticEvent::warning(
                    "allow_interruptions=False is ignored on a realtime model whose server replies on its own",
                ),
            );
        }
        let source = ReplySource::Realtime;
        let spec = SpeechSpec {
            voice_run,
            add_to_chat_ctx,
            host_asked: asked.is_some() || turn,
            host_speech: asked.as_ref().and_then(Option::as_ref).map(|c| c.speech),
            ..SpeechSpec::new(SpeechKind::Realtime, source, allow)
        };
        let speech = self.start_speech(now, spec);
        if human {
            self.expect_realtime_input(speech);
        }
        if let Some(rt) = self.activity.realtime_activity_mut() {
            rt.players.insert(speech);
            // A host request answers no speech; the server's own turn and a committed user turn
            // answer what the user said.
            match asked {
                Some(_) => rt.heard.answered(now),
                None => rt.heard.reply(speech),
            }
        }
        if let Some(call) = asked {
            self.answer_speech(call);
        }
        speech
    }

    /// Route a generation's event to its speech. With a `response_id` the routing is exact and a
    /// foreign delta is dropped (warned once); without one the open slot is the only routing.
    fn deliver(&mut self, ev: Event) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let speech = match rt.state.route(response_id_of(&ev)) {
            Route::Dropped => return,
            Route::Foreign { id, open } => {
                let message = "realtime server streamed a generation that is not the open one; its deltas are dropped";
                let d = DiagnosticEvent::warning(message).with("response_id", id);
                return self.diagnose(d.with("open", open));
            }
            Route::To(speech) => speech,
        };
        // A gone player was interrupted; nothing is journalled per frame.
        self.play_realtime(speech, ev);
    }

    fn on_generation_done(&mut self, done: rt::GenerationDone) {
        // Refused, discarded, or another generation's end while this one is open: nothing to end.
        let Some(speech) = self
            .activity
            .realtime_activity_mut()
            .and_then(|rt| rt.state.generation_done(&done.response_id))
        else {
            return;
        };
        if let Some(speech) = speech {
            self.realtime_input_ended(speech);
            let status = format!("{:?}", done.status);
            self.play_realtime(speech, Event::GenerationDone(done));
            // The generation ended on the server; the speech finishes by its own playout.
            self.record_trace(RealtimeStep::GenerationStatus { speech, status });
        }
    }

    /// The session closes on the first unrecoverable realtime error.
    fn on_realtime_error(&mut self, now: Ts, err: rt::RealtimeModelError) {
        let error = RealtimeError::with_code(err.message.clone(), err.code.clone());
        let recoverable = err.recoverable;
        let api = err.provider_error.unwrap_or_else(|| {
            let kind = if recoverable {
                lk_agents_abi::errors::ErrorKind::Server
            } else {
                lk_agents_abi::errors::ErrorKind::InvalidRequest
            };
            ApiError::new(kind, err.message)
        });
        // the model's own verdict: an unrecoverable error is never retried
        let reported = ProviderError::Local(if recoverable { api } else { api.into_final() });
        let source = crate::events::ErrorSource::Realtime;
        if recoverable {
            let pending = err
                .req_id
                .as_deref()
                .and_then(|id| self.activity.realtime_activity_mut()?.state.pending.remove(id));
            self.report_error(now, source, true, reported, None);
            if let Some(pending) = pending {
                self.clear_deadline(Timer::RealtimeRequest(pending.key));
                self.settle(pending, Settled::Failed(error));
            }
            return;
        }
        // The state moves first, so the close this error may start finds everything settled.
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let t = &mut rt.state;
        let interrupts = t.cancel_where(|_| true);
        let pending = std::mem::take(&mut t.pending);
        let close = t.begin_closing();
        self.report_error(now, source, false, reported, None);
        for cmd in interrupts {
            self.rt_send(cmd);
        }
        for (_, pending) in pending {
            self.clear_deadline(Timer::RealtimeRequest(pending.key));
            self.settle(pending, Settled::Failed(error.clone()));
        }
        if close {
            self.close_on_realtime_failure(now);
        }
    }

    /// A new session holds nothing: what plays is cut so what was heard is committed, the new
    /// session gets the frame once those speeches are released, and a reply in progress is asked
    /// for again. A request the old session never answered keeps its speech and is asked of the
    /// new session as it was.
    fn on_session_swapped(&mut self, now: Ts, regenerate: bool) {
        let Some(rt) = self.activity.realtime_activity() else { return };
        if rt.state.closing || rt.state.ended() {
            return;
        }
        let unanswered: BTreeSet<SpeechId> =
            rt.state.pending.values().filter_map(|p| p.speech).collect();
        let current = self.activity.speech_scheduler.current_speech();
        let state = self.session.states.agent_state();
        // The agent speaks or thinks for a reply the swap cuts, not for one it keeps.
        let busy = matches!(state, AgentState::Speaking | AgentState::Thinking)
            && current.is_none_or(|c| !unanswered.contains(&c));
        // The new server's VAD heard no onset: a turn the old one opened ends here, or nothing
        // would ever end it.
        if self.activity.audio_recognition.turn_detection_mode() == TurnDetectionMode::RealtimeLlm
            && self.activity.audio_recognition.user_speaking()
        {
            let eff = self.activity.audio_recognition.on_server(now, ServerSpeech::Stopped);
            self.apply_recognition_effects(eff);
        }
        let cut = match self.interrupt_all_but(now, true, InterruptCause::ModelSwapped, &unanswered)
        {
            Ok(cut) => cut,
            Err(error) => {
                log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):? = error; "forced model-swap interruption was refused");
                return;
            }
        };
        let waiting =
            cut.into_iter().filter(|s| self.activity.speech_scheduler.contains(*s)).collect();
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let t = &mut rt.state;
        // What the old session was asked will never be answered: asked again after the frame.
        t.cancelled_requests.clear();
        for key in t.requeue_all() {
            self.clear_deadline(Timer::RealtimeRequest(key));
        }
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        rt.state.swap = Some(Swap { waiting, regenerate: regenerate && busy });
        self.realtime_replay(now, None);
    }

    /// The swap's frame goes to the new session once the last speech it cut (`released`) is
    /// released.
    pub(crate) fn realtime_replay(&mut self, now: Ts, released: Option<SpeechId>) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let t = &mut rt.state;
        let Some(swap) = t.swap.as_mut() else { return };
        if let Some(speech) = released {
            swap.waiting.remove(&speech);
        }
        if !swap.waiting.is_empty() {
            return;
        }
        let regenerate = t.swap.take().is_some_and(|s| s.regenerate);
        if t.closing || t.ended() {
            return;
        }
        self.push_activity(Some(self.session.chat_ctx.for_realtime()));
        if regenerate {
            let request =
                Request::GenerateReply { instructions: None, tool_choice: None, read_back: false };
            self.realtime_request(now, request, None, None, VoiceRunParticipation::Outside);
        }
        self.realtime_send_queued(now);
    }

    fn close_on_realtime_failure(&mut self, now: Ts) {
        let error = ApiError::new(
            lk_agents_abi::errors::ErrorKind::Server,
            "the realtime session ended with an unrecoverable error",
        )
        .into_final();
        let close = Close {
            reason: lk_agents_abi::voice::events::CloseReason::Error,
            drain: false,
            error: Some(crate::events::ErrorEvent::provider(
                crate::events::ErrorSource::Realtime,
                false,
                ProviderError::Local(error),
                None,
            )),
        };
        self.begin_closing(now, close);
    }

    fn realtime_tools_done(
        &mut self,
        now: Ts,
        speech: SpeechId,
        step: u32,
        ask: bool,
        tool_choice: Option<lk_agents_abi::ToolChoice>,
        req_id: String,
    ) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let t = &mut rt.state;
        let auto = t.caps.auto_tool_reply_generation;
        if !ask || t.ended() || t.closing {
            self.close_realtime_player(speech);
        } else if auto {
            // The server replies on its own; it is given 5 s to start.
            let key = t.follow_up_with(speech, step);
            self.set_deadline(
                Timer::RealtimeRequest(key),
                now.saturating_add(AUTO_TOOL_REPLY_TIMEOUT),
            );
        } else {
            // A draining activity's follow-up starts no new round.
            let draining = self.activity.speech_scheduler.is_paused()
                || self.activity.speech_agent(speech).is_some_and(|f| *f != self.activity.agent);
            let tool_choice =
                if draining { Some(lk_agents_abi::ToolChoice::Forbidden) } else { tool_choice };
            let request = Request::ToolFollowUp { speech, step, tool_choice };
            let outside = VoiceRunParticipation::Outside;
            self.send_request(now, req_id, request, None, None, outside);
        }
    }

    pub(crate) fn fail_waiter(
        &mut self,
        call: Option<SpeechCall>,
        kind: SpeechKind,
        message: &str,
    ) {
        self.answer_waiter(call, kind, Settled::Failed(RealtimeError::new(message)));
    }

    /// A handle never in the speech queue, minted only when a caller awaits it.
    pub(crate) fn answer_waiter(
        &mut self,
        call: Option<SpeechCall>,
        kind: SpeechKind,
        how: Settled,
    ) {
        if call.is_none() {
            return;
        }
        let allow_interruptions = self.session.config.effective.turn.interruption.enabled();
        let (id, mut state) = self.new_speech(call.as_ref().map(|c| c.speech), allow_interruptions);
        match how {
            Settled::Failed(err) | Settled::TimedOut(err) => {
                state.mark_done(Some(fatal(err.message)))
            }
            Settled::Ended => state.mark_done(Some(fatal(REALTIME_SESSION_ENDED.to_owned()))),
            Settled::Interrupted(cause) => {
                self.record_trace(InterruptStep::Interrupted { speech: id, cause, force: true });
                state.force_interrupt();
                state.mark_done(None);
            }
        }
        self.publish_event(SessionEvent::SpeechCreated { speech: id, kind, user_initiated: true });
        let outcome = state.outcome();
        self.publish_event(SessionEvent::SpeechDone { speech: id, outcome });
        for update in crate::agent_session::unqueued_speech(id, state) {
            self.record_effect(update);
        }
        self.activity.speech_scheduler.retire_later(id);
        self.answer_speech(call);
    }

    /// The server's turn detection was fixed at the open. After a re-resolution the mode is
    /// refined through the open's table and written back; a change that takes (local to local)
    /// or is refused (the server keeps the turn) is said once, never flipped silently.
    pub(crate) fn reconcile_realtime_turn_detection(
        &mut self,
        caps: &lk_agents_abi::llm::realtime::RealtimeCapabilities,
    ) -> Option<crate::audio_recognition::TurnDetectionMode> {
        let resolved = self.session.config.effective.turn.owner();
        let requested = self
            .activity
            .note_resolved_mode(resolved, self.session.config.effective.turn.detection());
        let side = SessionSide {
            stt: self.activity.audio_recognition.stt_enabled(),
            vad: self.input.sinks.contains_key(&crate::audio::AudioChannel::Vad),
            detection: self.session.config.effective.turn.detection(),
            streaming_detector: self.session.config.legs.detector
                == Some(crate::agent_session::options::DetectorKind::Streaming),
            interruption_given: self.session.config.effective.turn.interruption.mode.is_some(),
            turn_detection_mode: resolved,
        };
        let disabled = self.activity.realtime_activity()?.turn_detection_disabled;
        let mode = realtime_turn_detection_mode(caps, side, disabled);
        self.session.config.refine_turn_detection(mode);
        let previous = self.activity.audio_recognition.turn_detection_mode();
        let honoured = mode != previous;
        // The server's detection is not re-synced: an explicit change that would flip it is
        // warned once; reverting to automatic is not.
        let enabled_at_open = !disabled;
        let explicit = side.detection.is_some();
        if requested
            && explicit
            && caps.can_disable_turn_detection
            && server_turn_detection_enabled(caps, side) != enabled_at_open
        {
            let message = if enabled_at_open {
                REALTIME_TURN_DETECTION_STAYS_ENABLED
            } else {
                REALTIME_TURN_DETECTION_STAYS_DISABLED
            };
            let d = DiagnosticEvent::warning(message).with("requested", format!("{resolved:?}"));
            self.diagnose(d.with("owner", format!("{mode:?}")));
        }
        honoured.then_some(mode)
    }

    /// `generate_reply()` on a realtime session. `user_input` is pushed as an item first.
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the operation’s existing explicit arguments"
    )]
    pub(crate) fn realtime_reply(
        &mut self,
        now: Ts,
        user_input: Option<String>,
        instructions: Option<String>,
        allow_interruptions: Option<bool>,
        tool_choice: Option<lk_agents_abi::ToolChoice>,
        call: Option<SpeechCall>,
        role: RealtimeReplyRole,
    ) -> Option<SpeechId> {
        self.activity.realtime()?;
        let read_back = role == RealtimeReplyRole::ReadBack;
        let voice_run = match role {
            RealtimeReplyRole::VoiceRun | RealtimeReplyRole::ReadBack => {
                VoiceRunParticipation::Joins
            }
            RealtimeReplyRole::Internal => VoiceRunParticipation::Outside,
        };
        let mut human = None;
        if let Some(text) = user_input {
            let wall = self.step.wall();
            let item = ChatMessage::text(self.session.ids.mint("item"), Role::User, &text, wall);
            human = Some(item.clone());
            let push = rt::PushItem { item: Box::new(item.clone().into()), reply_required: true };
            self.rt_send(RealtimeCommand::PushItem(push));
            let item = lk_agents_abi::ChatItem::from(item);
            if role == RealtimeReplyRole::VoiceRun {
                // The run's input: its `new_messages()` start with it.
                self.session.runs.record(&item);
            }
            self.commit_item(item, Source::UserTyped, Visibility::Both);
        }
        let request = Request::GenerateReply { instructions, tool_choice, read_back };
        let speech = self.realtime_request(now, request, call, allow_interruptions, voice_run);
        if let (Some(speech), Some(message)) = (speech, human) {
            self.route_realtime_input_for(speech, message);
        }
        speech
    }

    /// A realtime session's context and tools live in its session config, not per response:
    /// `generate_reply(chat_ctx=, tools=)` is refused by name.
    pub(crate) fn refuse_realtime_reply_overrides(&mut self, call: Option<SpeechCall>) {
        self.record_trace(CoreStep::PortFailure(
            "generate_reply(chat_ctx=) / generate_reply(tools=) on a realtime model: the session \
             owns both",
        ));
        self.fail_waiter(
            call,
            SpeechKind::GenerateReply,
            "generate_reply(chat_ctx=, tools=) is not supported on a realtime model",
        );
    }

    /// A text `say()` the model speaks itself, as the host's request in its voice run.
    pub(crate) fn realtime_say(
        &mut self,
        now: Ts,
        text: String,
        allow_interruptions: Option<bool>,
        add_to_chat_ctx: bool,
        call: Option<SpeechCall>,
    ) {
        let request = Request::Say { text, add_to_chat_ctx };
        let voice_run = VoiceRunParticipation::Joins;
        self.realtime_request(now, request, call, allow_interruptions, voice_run);
    }

    /// The model's wire carries a string: a streamed `say` is refused by name.
    pub(crate) fn refuse_realtime_say_stream(&mut self, call: Option<SpeechCall>) {
        self.record_trace(SpeechStep::SayRefused {
            why: crate::trace::SayRefusal::ShapeOnRealtime,
        });
        self.fail_waiter(
            call,
            SpeechKind::Say,
            "say(stream) is not supported on a realtime model without a TTS",
        );
    }

    fn on_input_transcription(
        &mut self,
        now: Ts,
        t: lk_agents_abi::llm::realtime::InputTranscription,
        started_at: Option<f64>,
    ) {
        if t.is_final && !t.transcript.is_empty() {
            log::debug!(target: lk_agents_abi::LOG_TARGET,
                (crate::telemetry::log_keys::USER_TRANSCRIPT) = t.transcript.as_str();
                "received user transcript");
        }
        let speech = ServerSpeech::Transcription {
            has_onset: started_at.is_some(),
            text: t.transcript.clone(),
            is_final: t.is_final,
            item_id: t.item_id.clone(),
        };
        let eff = self.activity.audio_recognition.on_server(now, speech);
        self.apply_recognition_effects(eff);
        if t.is_final {
            self.upsert_user_transcript(t, started_at);
        }
    }

    /// A final server transcript, upserted by `item_id` (a repeated final replaces in place).
    /// Placed at the turn's onset when reported, else at its existing remote placeholder.
    pub(crate) fn upsert_user_transcript(
        &mut self,
        t: lk_agents_abi::llm::realtime::InputTranscription,
        started_at: Option<f64>,
    ) {
        let started = started_at.and_then(|at| {
            let since_epoch = Duration::try_from_secs_f64(at).ok()?;
            Some((at, std::time::UNIX_EPOCH + since_epoch))
        });
        let created_at = started.map_or_else(
            || {
                self.session
                    .chat_ctx
                    .entry(&t.item_id)
                    .map_or_else(|| self.step.wall(), |entry| entry.item.created_at())
            },
            |(_, wall)| wall,
        );
        let mut item = ChatMessage::text(t.item_id.clone(), Role::User, &t.transcript, created_at);
        item.metrics.started_speaking_at = started.map(|(at, _)| at);
        let replaces_history =
            self.session.chat_ctx.entry(&t.item_id).is_some_and(|entry| entry.visibility.history());
        let id = t.item_id.clone();
        let source = Source::Remote { item_id: t.item_id };
        self.commit_item(item.clone().into(), source, Visibility::Both);
        self.route_realtime_input(item);
        if replaces_history {
            // A restored placeholder already belongs to history. Tell observers its accepted
            // final revision under that identity, as with an ordinary transcript correction.
            let entry =
                self.session.chat_ctx.entry(&id).expect("the transcript was committed").clone();
            self.publish_event(SessionEvent::ConversationItemAdded {
                item: Box::new(entry.item),
                agent: entry.agent,
                source: entry.source,
                visibility: entry.visibility,
                presents: Vec::new(),
            });
        }
    }

    /// An item the server added to its mirror, recorded once (duplicate ids ignored).
    pub(crate) fn mirror_remote_item(
        &mut self,
        previous_item_id: Option<String>,
        item: lk_agents_abi::ChatItem,
    ) {
        let id = item.id().to_owned();
        if self.session.chat_ctx.contains(&id) {
            return;
        }
        if let Some(anchor) = &previous_item_id
            && !self.session.chat_ctx.contains(anchor)
        {
            let message = "realtime server anchored an item to one this session does not hold; placed by its stamp";
            self.diagnose(DiagnosticEvent::warning(message).with("item_id", id.clone()));
        }
        // A placeholder in the model's context: the transcript that fills it reaches history.
        self.commit_item(item, Source::Remote { item_id: id }, Visibility::Model);
    }

    /// The open generation cancelled and truncated to what was heard.
    pub(crate) fn realtime_interrupt(&mut self, cause: InterruptCause) {
        let Some(rt) = self.activity.realtime_activity() else { return };
        let ended = rt.state.ended();
        if self.session.closing_past_edge() {
            return self.realtime_on_close();
        }
        if ended {
            return self.settle_all(Settled::Ended, false);
        }
        // The cancel is session-wide, so a speech that plays on keeps its response.
        let playing_on: BTreeSet<SpeechId> = {
            let tasks = &self.activity.speech_scheduler;
            let open = rt.state.open_speeches();
            open.into_iter()
                .filter(|s| tasks.speech(*s).is_some_and(|h| !h.interrupted()))
                .collect()
        };
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        let interrupts =
            rt.state.cancel_where(|speech| speech.is_none_or(|s| !playing_on.contains(&s)));
        for cmd in interrupts {
            self.rt_send(cmd);
        }
        self.settle_all(Settled::Interrupted(cause), true);
    }

    /// The session-level `interrupt()`: the socket is told even with no generation to cancel.
    pub(crate) fn realtime_interrupt_session(&mut self, generating: bool) {
        if self.activity.realtime_activity().is_some_and(|rt| !rt.state.ended()) && !generating {
            self.rt_send(RealtimeCommand::Interrupt(rt::Interrupt { response_id: None }));
        }
    }

    /// The session closes: every pending request settles `Closing`; every open generation is
    /// cancelled.
    pub(crate) fn realtime_on_close(&mut self) {
        let Some(rt) = self.activity.realtime_activity_mut() else { return };
        rt.state.closing = true;
        let interrupts = rt.state.cancel_where(|_| true);
        for cmd in interrupts {
            self.rt_send(cmd);
        }
        self.settle_all(Settled::Interrupted(InterruptCause::Closing), true);
    }
}

impl VoiceDriver {
    fn diagnose(&mut self, d: DiagnosticEvent) {
        self.publish_event(SessionEvent::Diagnostic(d));
    }
}

impl VoiceDriver {
    fn play_realtime(&mut self, speech: SpeechId, event: Event) {
        if self.activity.realtime_activity().is_some_and(|rt| rt.players.contains(&speech)) {
            self.record_effect(crate::agent_session::effects::VoiceEffect::RealtimePlayer {
                speech,
                event: Box::new(event),
            });
        }
    }

    /// The user's last speech no realtime reply has answered.
    pub(crate) fn unanswered_user_speech(&self) -> Option<Ts> {
        let a = &self.activity;
        a.realtime_activity()?.heard.last_speech(&a.audio_recognition)
    }

    fn close_realtime_player(&mut self, speech: SpeechId) {
        if self.activity.realtime_activity_mut().is_some_and(|rt| rt.players.remove(&speech)) {
            self.record_effect(crate::agent_session::effects::VoiceEffect::CloseRealtimePlayer(
                speech,
            ));
        }
    }

    pub(crate) fn rt_send(&mut self, cmd: lk_agents_abi::RealtimeCommand) {
        let Some(session) = self.activity.realtime().map(|s| s.id) else { return };
        self.record_effect(crate::agent_session::effects::VoiceEffect::Realtime {
            session,
            command: cmd,
        });
    }

    fn take_pending(&mut self, req_id: &str) -> Option<Pending> {
        let pending = self.activity.realtime_activity_mut()?.state.pending.remove(req_id)?;
        self.clear_deadline(Timer::RealtimeRequest(pending.key));
        Some(pending)
    }
}

#[cfg(test)]
#[path = "realtime_tests.rs"]
mod tests;
