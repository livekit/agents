use crate::agent_session::effects::{Timer, VoiceEffect};
use crate::agent_session::machine::activity::ConfigDiff;
use crate::agent_session::machine::activity::false_interruption::{
    AudioInterruptTrigger, InterruptOutcome, InterruptRefusal,
};
use crate::agent_session::machine::activity::scheduling::{
    PreemptiveDiscard, PreemptiveRefusal, SpeechId, SpeechKind, Status,
};
use crate::agent_session::machine::activity::speech::SpeechSpec;
use crate::agent_session::options::ConfigLayer;
use crate::agent_session::{Answer, CommitSuperseded, RequestId, TurnCommand, VoiceDriver};
use crate::audio::{AudioChannel, Tagged};
use crate::audio_recognition::{
    CommitInputs, CommitSpeech, EndOfTurnInfo, PendingCommit, Phase, TurnEdits, TurnId,
    UserTurnCommitVerdict, Utterance, decide_commit,
};
use crate::generation::{InputCheck, ReplySource};
use crate::telemetry;
use crate::trace::{
    CloseAct, CloseStep, CoreStep, InputStep, InterruptCause, InterruptStep, TurnStep,
};

/// A decided turn waiting for the turn before it.
pub(crate) struct DecidedTurn {
    pub(crate) info: EndOfTurnInfo,
    pub(crate) span: telemetry::UserTurnSpan,
    /// The decision an AMD `Detach` settled for the turn, applied when it is answered.
    pub(crate) settled: Option<crate::amd::ReplyDecision>,
}

/// A decided turn parked on the end-of-turn hook until the host answers or the bound passes.
pub(crate) struct PendingTurn {
    pub(crate) info: EndOfTurnInfo,
    pub(crate) span: telemetry::UserTurnSpan,
    /// A late final replaced the words sent to the turn hook.
    pub(crate) corrected: bool,
    /// A handoff landed after this check started.
    pub(crate) recheck_guardrail: bool,
    /// Application edits retained for a guardrail-only recheck.
    pub(crate) edits: Vec<crate::agent::TurnEdit>,
    /// `on_user_turn_completed_delay` is measured from here.
    pub(crate) issued_at: Ts,
    /// Outputs that changed while the host edited its snapshot, before the first change.
    pub(crate) previous_outputs: std::collections::BTreeMap<String, String>,
    /// The decision an AMD `Detach` settled for the turn while its hook ran.
    pub(crate) settled: Option<crate::amd::ReplyDecision>,
    /// Set when the turn is parked on a host call.
    pub(crate) hook: crate::agent_session::HookId,
}

/// What a committed turn took of an interim, by identity: its utterance's final replaces exactly
/// these words, in the turn's words and the room segment that showed them.
pub(crate) struct PromotedWords {
    utterance: Utterance,
    turn: TurnId,
    segment: String,
    span: std::ops::Range<usize>,
    words: String,
    // The hook runs once. Keep its request edits and the identities of its direct calls,
    // but the corrected words must earn a fresh guardrail verdict.
    chat_ctx: Option<ChatContext>,
    instructions: Option<String>,
    direct_call_ids: Vec<String>,
}

impl PromotedWords {
    /// `text` in place of the words at their span, when `said` still has them there.
    fn replace(&self, said: &mut String, text: &str) -> bool {
        if said.get(self.span.clone()) != Some(self.words.as_str()) {
            return false;
        }
        said.replace_range(self.span.clone(), text);
        true
    }
}

impl PendingTurn {
    pub(crate) fn finished(mut self, now: Ts) -> EndOfTurnInfo {
        let elapsed = now.saturating_duration_since(self.issued_at);
        let previous = self.info.metrics.on_user_turn_completed_delay.unwrap_or_default();
        self.info.metrics.on_user_turn_completed_delay = Some(previous.saturating_add(elapsed));
        self.info
    }
}
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::{
    ChatContext, ChatItem, ChatMessage, Role, SpeechEvent, SpeechEventType, Ts, VadEvent,
    VadEventType,
};
use std::time::Duration;

use crate::agent_session::machine::activity::io::VadMetricsFold;

impl super::AgentActivity {
    /// Decide from one activity snapshot and fold that exact verdict into recognition.
    fn admit_user_turn(
        &mut self,
        now: Ts,
        info: &EndOfTurnInfo,
        closing: Option<crate::agent_session::ClosePhase>,
        interruption: &crate::turn::InterruptionOptions,
    ) -> (
        crate::audio_recognition::UserTurnCommitDecision,
        Vec<crate::audio_recognition::effects::AudioRecognitionEffect>,
    ) {
        let guard = self.current_speech().map(|(_, handle)| CommitSpeech {
            allow_interruptions: handle.allow_interruptions(),
            interrupted: handle.interrupted(),
        });
        // Under the AMD gate, what counts is whether the server's detection runs: a realtime
        // model without session STT drops a backchannel over agent speech (spec §5.3). Python's
        // `_rt_turn_detection_enabled` is that "enabled" value everywhere; ungated, this port
        // still reads the model's capability, an existing divergence. The value also decides
        // `cancel_false_interruption`, so under the gate a model whose server detection the
        // session switched off cancels a pending false interruption at commit, as in Python.
        let rt_turn_detection = self.realtime_activity().is_some_and(|rt| match self.gate {
            Some(_) => rt.server_segments(),
            None => rt.session.capabilities.turn_detection,
        });
        let decision = decide_commit(&CommitInputs {
            // Scheduling stays paused through the close's hard edge.
            scheduling_paused: self.speech_scheduler.is_paused()
                || closing.is_some_and(crate::agent_session::ClosePhase::past_edge),
            closing: closing.is_some(),
            stt_enabled: self.audio_recognition.stt_enabled(),
            manual_turn_detection: self.audio_recognition.turn_detection_mode()
                == crate::audio_recognition::TurnDetectionMode::Manual,
            current_speech: guard,
            // AMD classifies every turn, so short turns commit while it runs.
            min_interruption_words: match self.gate {
                Some(_) => 0,
                None => interruption.min_words() as usize,
            },
            new_transcript: &info.new_transcript,
            realtime_llm: self.realtime().is_some(),
            rt_turn_detection,
            interruption_detection: interruption.detection_enabled(),
            backchannel_over_agent: info.backchannel_over_agent,
            skip_reply: info.skip_reply,
            late: info.late,
        });
        let effects = self.audio_recognition.on_commit_verdict(now, info, &decision);
        (decision, effects)
    }
}

impl VoiceDriver {
    /// `input_started_at` is stamped on the first recogniser event after a frame was seen;
    /// `wall_anchor` pairs wall and monotonic clocks so server onsets map without reading a clock.
    pub(crate) fn anchor_stt_stream(&mut self, now: Ts) {
        let turn = &mut self.activity.audio_recognition;
        if turn.wall_anchor.is_none() {
            let wall = self.step.wall_secs();
            turn.wall_anchor = Some(crate::audio_recognition::WallAnchor { wall, at: now });
        }
        // When audio started flowing, not this event's instant.
        if turn.input_started_at.is_none() {
            turn.input_started_at = self.input.first_input_at;
        }
    }

    /// The session STT's identity as it is now: a `FallbackAdapter` names the instance serving.
    pub(crate) fn stt_identity(&self) -> Option<lk_agents_abi::ProviderId> {
        let stt = self.session.stt.as_ref()?;
        Some(self.input.stt_provider.clone().unwrap_or_else(|| stt.provider.clone()))
    }

    /// A recognition stream opened: one request, measured by its usage reports.
    pub(crate) fn stt_stream_opened(&mut self, stream: lk_agents_abi::resources::ResourceId) {
        let Some(id) = self.stt_identity() else { return };
        let request = self.session.start_request(
            lk_agents_core::usage::ModelKind::Stt,
            &id.provider,
            &id.model,
        );
        self.session.stt_requests.insert(stream, request);
    }

    /// The stream ended: its request is measured when it reported usage. Its late reports add to
    /// it until the next stream ends.
    pub(crate) fn stt_stream_ended(&mut self, stream: lk_agents_abi::resources::ResourceId) {
        let Some(request) = self.session.stt_requests.remove(&stream) else { return };
        self.session.usage.finish_stream(request);
        if let Some((_, previous)) = self.session.ended_stt.replace((stream, request)) {
            self.session.usage.forget(previous);
        }
    }

    pub(crate) fn on_stt(&mut self, now: Ts, ev: Tagged<SpeechEvent>) {
        let Tagged { stream, item: ev } = ev;
        self.anchor_stt_stream(now);
        // One `STTMetrics` per usage report.
        if ev.kind == SpeechEventType::RecognitionUsage {
            let usage = ev.recognition_usage.unwrap_or_default();
            let id = self.stt_identity().unwrap_or_default();
            let record = lk_agents_abi::metrics::base::SttMetrics {
                label: id.label.clone(),
                request_id: ev.request_id.clone(),
                timestamp: self.step.wall_secs(),
                duration: None,
                audio_duration: usage.audio_duration,
                streamed: true,
                acquire_time: usage.connection.map(|c| c.acquire_time),
                connection_reused: usage.connection.is_some_and(|c| c.reused),
                tokens: usage.tokens,
                metadata: Some(id.metadata()),
            };
            let metrics = Box::new(lk_agents_abi::metrics::base::AgentMetrics::Stt(record));
            // The stream's request takes the report here, also after the stream ended. A report
            // never creates a request: past the late window its delta is dropped and the request
            // stays unmeasured.
            let ended = self.session.ended_stt.filter(|(ended, _)| *ended == stream);
            let request = self.session.stt_requests.get(&stream).copied().or(ended.map(|e| e.1));
            if let Some(request) = request {
                self.session.usage.report_delta(request, &metrics);
            }
            self.publish_event(crate::events::SessionEvent::MetricsCollected {
                metrics,
                speech: None,
                counted: true,
            });
            return;
        }
        // A swapped-out recogniser's items reach nothing; until the new stream lands the old one
        // is the installed one. A released user turn's stream is heard until it closes.
        if self.input.live_stt != Some(stream)
            && self.session.user_turns.ending_stream() != Some(stream)
        {
            self.record_trace(InputStep::LegItemDiscarded {
                leg: lk_agents_abi::voice::events::Leg::Stt,
                stream,
            });
            return;
        }
        if self.hear_promoted(now, stream, &ev) {
            return;
        }
        let eff = self.activity.audio_recognition.on_stt_event(now, stream, &ev);
        self.apply_recognition_effects(eff);
        // A waiting commit follows this final.
        if ev.kind == SpeechEventType::FinalTranscript
            && self.activity.audio_recognition.commit_pending()
        {
            self.perform_pending_commit(now);
        }

        // A final is the interruption failsafe if VAD failed; with no VAD a non-empty interim is
        // the onset.
        let words =
            ev.best_alternative().map_or(0, |a| lk_agents_core::tokenize::spoken_words(&a.text));
        let has_vad = self.input.sinks.contains_key(&AudioChannel::Vad);
        let text = ev.best_alternative().map_or("", |a| a.text.as_str());
        match ev.kind {
            // An empty final neither interrupts nor ends the pause, so a filler the STT heard as
            // nothing stays a false interruption.
            SpeechEventType::FinalTranscript if text.is_empty() => {}
            SpeechEventType::FinalTranscript => {
                self.activity.live_speech_at_final =
                    self.activity.speech_scheduler.current_speech_uninterrupted();
                self.interrupt_by_audio_activity(now, AudioInterruptTrigger::SttFinal { words });
                // A final ends the pause: the paused speech is interrupted, not resumed.
                self.cancel_speech_pause(now);
            }
            SpeechEventType::InterimTranscript if !has_vad => {
                self.interrupt_by_audio_activity(now, AudioInterruptTrigger::SttInterim { words });
            }
            // When the STT owns the turn, its end of speech arms the resume of a paused speech.
            SpeechEventType::EndOfSpeech
                if self.activity.audio_recognition.turn_detection_mode()
                    == crate::audio_recognition::TurnDetectionMode::Stt =>
            {
                self.start_false_interruption_timer(now);
            }
            SpeechEventType::InterimTranscript
            | SpeechEventType::StartOfSpeech
            | SpeechEventType::PreflightTranscript
            | SpeechEventType::RecognitionUsage
            | SpeechEventType::EndOfSpeechPending
            | SpeechEventType::EndOfSpeech => {}
        }
    }

    /// A transcript of the utterance whose interim the last turn committed with: those words are
    /// that turn's, so it is not heard as the next one's, and its final corrects them. An empty
    /// final takes back nothing a turn already took. Whether it was taken.
    fn hear_promoted(
        &mut self,
        now: Ts,
        stream: lk_agents_abi::resources::ResourceId,
        ev: &SpeechEvent,
    ) -> bool {
        let transcript = matches!(
            ev.kind,
            SpeechEventType::InterimTranscript
                | SpeechEventType::PreflightTranscript
                | SpeechEventType::FinalTranscript
        );
        let Some(promoted) = &self.activity.promoted else { return false };
        if !transcript || promoted.utterance.stream != stream {
            return false;
        }
        // A newer utterance: the promoted one's final can no longer come.
        if ev.utterance != Some(promoted.utterance.n) {
            self.activity.promoted = None;
            return false;
        }
        if ev.kind == SpeechEventType::FinalTranscript
            && let Some(promoted) = self.activity.promoted.take()
        {
            let text = ev.best_alternative().map_or("", |a| a.text.trim());
            if !text.is_empty() && text != promoted.words.trim() {
                self.correct_user_words(now, promoted, text);
            }
        }
        true
    }

    /// The final of words a turn committed as an interim: they read `text` where they are, never
    /// as a new turn. A turn still deciding carries it; a committed one's message is rewritten,
    /// and its reply, while none of it was heard, is made again from the corrected record. A
    /// reply partly heard stays: the next turn reads the corrected record.
    pub(super) fn correct_user_words(&mut self, now: Ts, promoted: PromotedWords, text: &str) {
        let turn = promoted.turn;
        let a = &mut self.activity;
        // A realtime reply has no check of its own: a parked turn keeps the interim's verdict.
        let rechecks = a.checks_user_turn && a.realtime().is_none();
        let mut item_id = None;
        if let Some(pending) = a.pending_turn.as_mut().filter(|t| t.info.turn_id == turn) {
            pending.corrected = promoted.replace(&mut pending.info.new_transcript, text);
        } else if let Some(waiting) = a.waiting_turns.iter_mut().find(|t| t.info.turn_id == turn) {
            promoted.replace(&mut waiting.info.new_transcript, text);
        } else if let Some(parked) =
            a.gate.as_mut().and_then(|gate| gate.parked_mut()).filter(|t| t.info.turn_id == turn)
        {
            if promoted.replace(&mut parked.info.new_transcript, text) && rechecks {
                // The verdict covered the interim: the reply's own check judges the final.
                parked.edits.guardrail = None;
                parked.edits.input_check = Some(InputCheck::default());
            }
        } else if let Some(mut message) = self.session.chat_ctx.user_turn_message(turn).cloned() {
            let corrected = message.content.iter_mut().any(|part| match part {
                lk_agents_abi::ChatContent::Text(said) => promoted.replace(said, text),
                _ => false,
            });
            if corrected {
                item_id = Some(message.id.clone());
                // The thread holds the words it replaced until a save carries them: a reload
                // keeps these.
                self.session.chat_ctx.edited(&message.id);
                self.replace_items([lk_agents_abi::ChatItem::Message(message)]);
            }
        }
        self.publish_event(crate::events::SessionEvent::UserInputCorrected {
            segment: promoted.segment.clone(),
            item_id: item_id.clone(),
            text: text.to_owned(),
        });
        // A realtime model answers what it heard, not the recogniser's words.
        if item_id.is_some()
            && self.activity.last_turn == Some(turn)
            && self.activity.realtime().is_none()
        {
            self.reply_again_unheard(now, promoted);
        }
    }

    /// The newest reply, while none of it was heard, is cancelled and made again from the record.
    /// A reply an AMD decision made is remade with the same request; while its run is attached,
    /// only the latest turn's reply is, while its hold is silence or open.
    fn reply_again_unheard(&mut self, now: Ts, promoted: PromotedWords) {
        let turn = promoted.turn;
        let Some(gated) = self.gate_remake(turn) else { return };
        let scheduling = &self.activity.speech_scheduler;
        let reply = scheduling.speeches().rev().find_map(|(id, handle)| {
            // A preemptive generation not yet adopted guesses a newer turn.
            let reply =
                matches!(scheduling.kind(id)?, SpeechKind::TurnReply | SpeechKind::Preemptive)
                    && scheduling.status(id)? != Status::Preemptive
                    && gated.as_ref().is_none_or(|(gated, _)| *gated == id);
            (reply && !handle.interrupted() && !handle.done()).then_some(id)
        });
        let Some(reply) = reply.filter(|id| !self.activity.spoke.contains(id)) else { return };
        let Some(user) = self.session.chat_ctx.user_turn_message(turn).cloned() else { return };
        self.force_interrupt_speech(now, reply, InterruptCause::Superseded);
        let interruptible = self.session.config.effective.turn.interruption.enabled();
        let spec = SpeechSpec {
            // Replanning must recognize the corrected words before invoking the frontend;
            // the previous verdict authorized only the earlier version of this same item.
            new_message: Some(user),
            chat_ctx: promoted.chat_ctx,
            instructions_override: promoted.instructions,
            input_check: Some(InputCheck {
                previous: (!promoted.direct_call_ids.is_empty()).then_some(reply),
                direct_call_ids: promoted.direct_call_ids,
                ..Default::default()
            }),
            turn: Some(turn),
            ..SpeechSpec::new(SpeechKind::TurnReply, ReplySource::Llm, interruptible)
        };
        let Some((_, payload)) = gated else {
            self.start_speech(now, spec);
            return;
        };
        let speech = self.start_speech(now, payload.onto(spec));
        if self.activity.speech_scheduler.contains(speech) {
            self.gate_remade(turn, speech);
        }
    }

    /// `StartOfSpeech` pauses playout at once; only `InferenceDone` may stop the agent, gated on
    /// `interruption.min_duration`, so a cough doesn't cut the agent off.
    pub(crate) fn on_vad(&mut self, now: Ts, ev: VadEvent) {
        self.anchor_stt_stream(now);
        self.fold_vad_metrics(&ev);
        let eff = self.activity.audio_recognition.on_vad_event(now, &ev);
        self.apply_recognition_effects(eff);

        match ev.kind {
            VadEventType::StartOfSpeech => {
                self.on_start_of_speech();
            }
            VadEventType::InferenceDone => {
                // A negative or NaN measurement clamps to zero, which `decide_interrupt` refuses.
                let secs = |x: f64| Duration::try_from_secs_f64(x).unwrap_or(Duration::ZERO);
                self.interrupt_by_audio_activity(
                    now,
                    AudioInterruptTrigger::VadThreshold {
                        duration: secs(ev.speech_duration),
                        raw_silence: secs(ev.raw_accumulated_silence),
                    },
                );
            }
            VadEventType::EndOfSpeech => self.start_false_interruption_timer(now),
        }
    }

    /// One `VADMetrics` per `1 / update_interval` inferences, with the time since speech last
    /// started or ended.
    fn fold_vad_metrics(&mut self, ev: &VadEvent) {
        let Some(vad) = &self.session.vad else { return };
        let now = self.step.wall_secs();
        let fold = &mut self.input.vad_metrics;
        let activity_at = *fold.activity_at.get_or_insert(now);
        match ev.kind {
            VadEventType::StartOfSpeech | VadEventType::EndOfSpeech => fold.activity_at = Some(now),
            VadEventType::InferenceDone => {
                fold.count += 1;
                fold.inference_total += ev.inference_duration;
                if f64::from(fold.count) < 1.0 / vad.capabilities.update_interval {
                    return;
                }
                let record = lk_agents_abi::metrics::base::VadMetrics {
                    label: vad.provider.label.clone(),
                    timestamp: now,
                    idle_time: now - activity_at,
                    inference_duration_total: fold.inference_total,
                    inference_count: fold.count,
                    metadata: Some(vad.provider.metadata()),
                };
                *fold = VadMetricsFold { activity_at: Some(activity_at), ..Default::default() };
                self.publish_event(crate::events::SessionEvent::MetricsCollected {
                    metrics: Box::new(lk_agents_abi::metrics::base::AgentMetrics::Vad(record)),
                    speech: None,
                    counted: false,
                });
            }
        }
    }

    pub(crate) fn guardrail_transcript(&mut self, transcript: &crate::events::UserTranscriptEvent) {
        if self.activity.checks_user_turn
            && let Some(alt) = transcript.ev.best_alternative()
        {
            let server_turns = self.activity.realtime_activity().is_some_and(|rt| {
                rt.session.capabilities.turn_detection && !rt.turn_detection_disabled
            });
            self.record_effect(VoiceEffect::GuardrailTranscript {
                text: alt.text.clone(),
                server_turns,
            });
        }
    }

    fn end_guardrail_turn(&mut self, turn: Option<TurnId>) {
        if self.activity.checks_user_turn {
            self.record_effect(VoiceEffect::EndGuardrailTurn(turn));
        }
    }

    pub(crate) fn on_turn(&mut self, now: Ts, cmd: TurnCommand) {
        match cmd {
            TurnCommand::Commit { skip_reply } => {
                self.record_trace(TurnStep::CommitRequested { skip_reply });
                // A realtime turn the AMD gate decides goes through end of turn like any other.
                let gated = self.activity.gates_commit(skip_reply);
                // With local words, commit through recognition. It consumes the
                // transcript and gives the turn hook its edit before the check.
                if self.activity.realtime().is_some()
                    && !gated
                    && (!self.activity.checks_user_turn
                        || skip_reply
                        || self.activity.audio_recognition.current_transcript().is_empty())
                {
                    self.end_guardrail_turn(None);
                    if skip_reply && self.activity.audio_recognition.stt_enabled() {
                        // The server already owns the audio. Consume the local words too,
                        // without creating a second user item or running a turn hook.
                        let effects = self.activity.audio_recognition.reset_user_turn(now);
                        self.apply_recognition_effects(effects);
                    }
                    if !skip_reply {
                        if self.activity.checks_user_turn {
                            self.guard_realtime_input(
                                now,
                                String::new(),
                                super::realtime::GuardedInput::Audio,
                            );
                        } else {
                            self.realtime_user_turn(now);
                        }
                    }
                    return;
                }
                // The commit decides the turn in this cycle, so no preemptive generation may start
                // for it (it would be a parked speech with no owner).
                self.record_trace(TurnStep::PreemptiveRefused(
                    crate::agent_session::machine::activity::scheduling::PreemptiveRefusal::ManualTurn,
                ));
                let delay = self.activity.audio_recognition.min_delay().as_secs_f64();
                let manual = telemetry::Endpointing { source: telemetry::EouSource::Manual, delay };
                if let Some(turn) = &mut self.activity.user_turn {
                    turn.retriggered(&mut self.telemetry, manual);
                }
                let eff = self.activity.audio_recognition.commit_user_turn(now, None, skip_reply);
                self.apply_recognition_effects(eff);
                // A preemptive generation the commit did not adopt has no turn left to wait for.
                self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            }
            TurnCommand::SetGuardrail(enabled) => self.activity.checks_user_turn = enabled,
            TurnCommand::Clear => {
                self.end_guardrail_turn(None);
                // A turn parked for a handoff goes with the preemptive generation.
                self.activity.handoff.held_user_turn = None;
                self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
                if let Some(mut turn) = self.activity.user_turn.take() {
                    turn.end(&mut self.telemetry, telemetry::UserTurnOutcome::Cleared);
                }
                let eff = self.activity.audio_recognition.clear_user_turn(now);
                self.apply_recognition_effects(eff);
                // The server holds its own input buffer; what it held is answered.
                if let Some(rt) = self.activity.realtime_activity_mut() {
                    rt.heard.answered(now);
                    self.rt_send(lk_agents_abi::RealtimeCommand::ClearAudio(
                        lk_agents_abi::llm::realtime::ClearAudio {},
                    ));
                }
            }
            TurnCommand::StartUser { id } => self.start_user_turn(now, id),
            TurnCommand::EndUser { id, reply, call } => self.end_user_turn(now, id, reply, call),
            TurnCommand::CancelUser { id } => self.cancel_user_turn(now, id),
            TurnCommand::Configure(patch) => {
                let diff = self.session.config.configure(&patch);
                self.apply_config(now, ConfigLayer::Session, diff);
            }
            TurnCommand::Override(layer) => {
                let diff = self.session.config.push_override(*layer);
                self.apply_config(now, ConfigLayer::Override, diff);
            }
            TurnCommand::ReleaseOverride(id) => {
                let diff = self.session.config.release_override(id);
                self.apply_config(now, ConfigLayer::Override, diff);
            }
        }
    }

    /// A changed endpointing replaces the model; a changed turn detection mode reaches the turn
    /// machine.
    pub(crate) fn apply_config(&mut self, now: Ts, layer: ConfigLayer, diff: ConfigDiff) {
        let ConfigDiff { endpointing, turn_detection_mode: mode, aec_warmup, push_to_talk } = diff;
        // Refine the mode first: the journalled config carries the machine's mode.
        let mode = match self.activity.realtime().map(|s| s.capabilities) {
            Some(caps) => self.reconcile_realtime_turn_detection(&caps),
            None => mode,
        };
        self.record_trace(CoreStep::ConfigApplied {
            layer,
            effective: Box::new(self.session.config.effective),
        });
        if let Some(e) = endpointing {
            self.activity.audio_recognition.set_endpointing(&e);
        }
        self.activity.audio_recognition.set_options(&self.session.config.effective);
        // Explicit turns hold the turn machine; the mode applies once they end.
        if let Some(mode) = mode
            && !self.explicit_turns()
        {
            let eff = self.activity.audio_recognition.set_turn_detection_mode(now, mode);
            self.apply_recognition_effects(eff);
        }
        if let Some(on) = push_to_talk {
            self.set_push_to_talk(now, on);
        }
        if let Some(duration) = aec_warmup
            && self.session.aec.set(duration)
        {
            self.clear_deadline(Timer::AecWarmup);
        }
    }

    pub(crate) fn on_end_of_turn(&mut self, now: Ts, info: EndOfTurnInfo) {
        // The interim this turn committed with, published just before as the last final.
        self.activity.promoted = info.promoted.as_ref().and_then(|p| {
            Some(PromotedWords {
                utterance: p.utterance,
                turn: info.turn_id,
                segment: self.activity.last_final_segment.clone()?,
                span: p.span.clone(),
                words: info.new_transcript.get(p.span.clone())?.to_owned(),
                chat_ctx: None,
                instructions: None,
                direct_call_ids: Vec::new(),
            })
        });
        // The commit resets recognition's anchors: a realtime reply measures from this speech.
        let last = self.unanswered_user_speech();
        if let Some(rt) = self.activity.realtime_activity_mut() {
            rt.heard.turn_committed(last);
        }
        // Inside the transition window the turn is kept for the arriving agent.
        if self.activity.in_window() {
            self.end_guardrail_turn(None);
            self.hold_user_turn(now, info, None, false);
            return;
        }
        let (decision, recognition) = self.activity.admit_user_turn(
            now,
            &info,
            self.session.close_phase(),
            &self.session.config.effective.turn.interruption,
        );

        // Capture before the hook can park behind an earlier turn. A skipped or
        // rejected turn has no hook to consume the eager work.
        let will_check =
            decision.verdict.replies() && !info.skip_reply && self.activity.hook_bound.is_some();
        self.end_guardrail_turn(will_check.then_some(info.turn_id));
        self.record_trace(TurnStep::EndOfTurn {
            transcript: info.new_transcript.clone(),
            verdict: decision.verdict,
            committed: decision.committed,
        });
        let span = self.decide_user_turn(&info, decision.verdict);
        // Told to the host before the verdict, unconditionally.
        self.publish_event(crate::events::SessionEvent::UserTurnCompleted(
            crate::events::UserTurnCompletedEvent {
                turn: info.turn_id,
                new_transcript: info.new_transcript.clone(),
                transcript_confidence: info.transcript_confidence,
            },
        ));

        self.apply_recognition_effects(recognition);

        if decision.cancel_false_interruption {
            self.cancel_speech_pause(now);
        }
        if !decision.verdict.replies() {
            if matches!(decision.verdict, UserTurnCommitVerdict::Dropped { .. }) {
                self.publish_event(crate::events::SessionEvent::Diagnostic(
                    crate::events::DiagnosticEvent::warning(
                        crate::events::diagnostics::SCHEDULING_PAUSED,
                    )
                    .with(telemetry::log_keys::USER_INPUT, info.new_transcript.clone()),
                ));
            }
            // While closing, the dropped turn's words still reach the record, with no reply.
            if let UserTurnCommitVerdict::Dropped { append_user_message: true } = decision.verdict {
                let user = self.user_turn_item(&info, None);
                self.commit_item(
                    ChatItem::Message(user),
                    crate::agent::Source::UserTurn { turn: info.turn_id },
                    crate::agent::Visibility::Both,
                );
            }
            // A turn decided without a reply: a preemptive generation made for it has no owner.
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            self.user_turn_dropped(info.turn_id);
            return;
        }
        // Held under the AMD gate from this transition, before any hook runs.
        self.gate_commit(now, &info);
        // User code is never cancelled: a newer turn waits for the older one's hook.
        let span = span.unwrap_or_else(telemetry::UserTurnSpan::none);
        self.activity.waiting_turns.push_back(DecidedTurn { info, span, settled: None });
        self.next_turn(now);
    }

    /// The heard turn is decided: its speech and its wait end. A turn the decision does not
    /// commit ends now; a committed one is returned, to end when it is answered. A decision with
    /// no evidence before it opens its turn at the speech's start.
    fn decide_user_turn(
        &mut self,
        info: &EndOfTurnInfo,
        verdict: UserTurnCommitVerdict,
    ) -> Option<telemetry::UserTurnSpan> {
        // The same turn decided again while it waits: its span is the first decision's.
        let a = &self.activity;
        if a.waiting_turns.iter().any(|t| t.info.turn_id == info.turn_id)
            || a.pending_turn.as_ref().is_some_and(|t| t.info.turn_id == info.turn_id)
            || a.gate.as_ref().and_then(|gate| gate.parked_turn()) == Some(info.turn_id)
        {
            return None;
        }
        let mut span = match self.activity.user_turn.take() {
            Some(span) => span,
            None => {
                let started_at = info.metrics.started_speaking_at.unwrap_or(self.telemetry.now());
                let participant = self.session.room.linked_participant();
                let stt = self.span_stt();
                let trace = &mut self.telemetry;
                let origin = telemetry::UserTurnOrigin::Transcript;
                telemetry::UserTurnSpan::open(trace, started_at, origin, participant, &stt)
            }
        };
        let trace = &mut self.telemetry;
        let outcome = span.decide(trace, info, verdict);
        if outcome != telemetry::UserTurnOutcome::Committed {
            span.end(trace, outcome);
            return None;
        }
        if let Some(context) = span.context(trace) {
            self.session.item_turns.user_turn(info.turn_id, context);
        }
        Some(span)
    }

    /// The waiting turns, in order, until one parks on its hook.
    pub(crate) fn next_turn(&mut self, now: Ts) {
        while self.activity.pending_turn.is_none() {
            let Some(turn) = self.activity.waiting_turns.pop_front() else { return };
            self.begin_turn(now, turn);
        }
    }

    fn begin_turn(&mut self, now: Ts, turn: DecidedTurn) {
        let DecidedTurn { info, mut span, settled } = turn;
        // A turn that asks for a reply while the current speech cannot be interrupted is dropped,
        // before the hook and with no user item.
        if !info.skip_reply
            && self.activity.current_speech().is_some_and(|(_, h)| !h.allow_interruptions())
        {
            self.publish_event(crate::events::SessionEvent::Diagnostic(
                crate::events::DiagnosticEvent::warning(
                    crate::events::diagnostics::UNINTERRUPTIBLE_SPEECH,
                )
                .with(telemetry::log_keys::USER_INPUT, info.new_transcript.clone()),
            ));
            if self.activity.checks_user_turn {
                self.record_effect(VoiceEffect::DiscardGuardrailTurn(info.turn_id));
            }
            self.activity.last_turn = Some(info.turn_id);
            span.end(&mut self.telemetry, telemetry::UserTurnOutcome::Dropped);
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            self.user_turn_dropped(info.turn_id);
            self.gate_turn_ended(info.turn_id, crate::amd::TurnEnd::Dropped);
            return;
        }
        // A turn that asks for no reply commits its item without `on_user_turn_completed`.
        if self.activity.hook_bound.is_some() && !info.skip_reply {
            self.issue_turn_hook(now, info, span, settled);
        } else {
            span.end(&mut self.telemetry, telemetry::UserTurnOutcome::Committed);
            self.finish_turn(now, info, Vec::new(), false, settled);
        }
    }

    /// A turn a newer one arrived behind while its hook ran is outdated: its words are committed
    /// with the hook's edits (none under `StopResponse`), and it is not answered. A turn the AMD
    /// gate decided, or whose decision `Detach` settled, keeps its words by the gate's rule.
    fn supersede_turn(
        &mut self,
        info: EndOfTurnInfo,
        edits: Vec<crate::agent::TurnEdit>,
        settled: bool,
    ) {
        let gated = settled || self.gating_run(info.turn_id).is_some();
        self.activity.last_turn = Some(info.turn_id);
        self.gate_turn_ended(info.turn_id, crate::amd::TurnEnd::Superseded);
        let mut text = None;
        for edit in edits {
            match edit {
                crate::agent::TurnEdit::StopResponse => {
                    return self.user_turn_dropped(info.turn_id);
                }
                crate::agent::TurnEdit::UpdateUserMessage(t) => text = Some(t),
                crate::agent::TurnEdit::UpdateInstructions(_)
                | crate::agent::TurnEdit::Guardrail(_)
                | crate::agent::TurnEdit::ReplaceItems(_) => {}
            }
        }
        if gated {
            return self.commit_gated_turn_item(&info, text.as_deref());
        }
        let user = self.user_turn_item(&info, text.as_deref());
        self.commit_item(
            ChatItem::Message(user),
            crate::agent::Source::UserTurn { turn: info.turn_id },
            crate::agent::Visibility::Both,
        );
    }

    /// `StopResponse` ends it with no item and no reply; `skip_reply` commits the item and asks for
    /// nothing. `settled` is the decision an AMD `Detach` settled for the turn.
    pub(crate) fn finish_turn(
        &mut self,
        now: Ts,
        info: EndOfTurnInfo,
        edits: Vec<crate::agent::TurnEdit>,
        recheck_guardrail: bool,
        settled: Option<crate::amd::ReplyDecision>,
    ) {
        use crate::agent::TurnEdit;

        // Kept for the arriving agent. No AMD run is attached inside a handoff's window.
        if self.activity.in_window() {
            self.hold_user_turn(now, info, Some(edits), recheck_guardrail);
            return;
        }
        if !self.activity.waiting_turns.is_empty() {
            self.supersede_turn(info, edits, settled.is_some());
            return;
        }
        if recheck_guardrail
            && !info.skip_reply
            && !edits.contains(&TurnEdit::StopResponse)
            && edits.iter().any(|edit| {
                matches!(edit, TurnEdit::Guardrail(action)
                    if action.tool_choice.is_some() || !action.tool_calls.is_empty())
            })
        {
            self.recheck_turn_guardrail(now, info, edits, settled);
            return;
        }
        let mut applied = TurnEdits::default();
        for edit in edits {
            match edit {
                TurnEdit::Guardrail(action) => applied.guardrail = Some(action),
                TurnEdit::UpdateInstructions(text) => applied.instructions = Some(text),
                TurnEdit::ReplaceItems(items) => {
                    applied.chat_ctx = Some(ChatContext::new(items));
                }
                TurnEdit::UpdateUserMessage(text) => applied.user_text = Some(text),
                TurnEdit::StopResponse => {
                    self.activity.last_turn = Some(info.turn_id);
                    self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
                    self.user_turn_dropped(info.turn_id);
                    self.gate_turn_ended(info.turn_id, crate::amd::TurnEnd::Stopped);
                    return;
                }
            }
        }
        if info.skip_reply {
            self.gate_turn_ended(info.turn_id, crate::amd::TurnEnd::SkipReply);
            self.activity.last_turn = Some(info.turn_id);
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            let user = self.user_turn_item(&info, applied.user_text.as_deref());
            self.commit_item(
                ChatItem::Message(user),
                crate::agent::Source::UserTurn { turn: info.turn_id },
                crate::agent::Visibility::Both,
            );
            return;
        }
        if let Some(promoted) = self.activity.promoted.as_mut().filter(|p| p.turn == info.turn_id) {
            promoted.chat_ctx = applied.chat_ctx.clone();
            promoted.instructions = applied.instructions.clone();
            if let Some(action) = &applied.guardrail {
                promoted.direct_call_ids =
                    action.tool_calls.iter().map(|c| c.call_id.clone()).collect();
            }
        }
        // A gated turn replies on its decision, or parks for it.
        let Some((info, applied)) = self.gate_reply(now, info, applied, settled) else { return };
        // Before the reply exists: supersede an unheard late reply, then interrupt the current
        // speech if it allows it. A realtime session interrupts in `generate_reply`.
        if self.activity.realtime().is_none() {
            if info.late {
                self.supersede_unheard_reply(now);
            }
            self.interrupt_for_user_turn(now);
        }
        self.reply_to_turn(now, &info, applied, None);
    }

    /// Emitted once the reply speech exists so it carries its id; never for a turn with no reply.
    /// `metadata` names the detector (model, or mode with `model_name="unknown"`).
    pub(crate) fn emit_eou_metrics(&mut self, info: &EndOfTurnInfo, speech: Option<SpeechId>) {
        let detection = self.session.config.effective.turn.detection();
        let metadata = match (self.activity.audio_recognition.eot_provider(), detection) {
            (Some(eot), _) => Some(eot.metadata()),
            (None, Some(mode)) => Some(mode_metadata(mode.as_str())),
            (None, None) => None,
        };
        let secs = |d: Option<std::time::Duration>| d.map(|d| d.as_secs_f64());
        let record = lk_agents_abi::metrics::base::EouMetrics {
            timestamp: self.step.wall_secs(),
            end_of_utterance_delay: secs(info.metrics.end_of_turn_delay),
            transcription_delay: secs(info.metrics.transcription_delay),
            on_user_turn_completed_delay: secs(info.metrics.on_user_turn_completed_delay),
            speech_id: speech.map(|s| s.to_string()),
            metadata,
        };
        self.publish_event(crate::events::SessionEvent::MetricsCollected {
            metrics: Box::new(lk_agents_abi::metrics::base::AgentMetrics::Eou(record)),
            speech,
            counted: false,
        });
    }

    /// Stamped when the turn is committed, ahead of `on_user_turn_completed`; its onset stays in
    /// the metrics.
    pub(crate) fn user_turn_item(
        &mut self,
        info: &EndOfTurnInfo,
        text: Option<&str>,
    ) -> ChatMessage {
        let text = text.unwrap_or(&info.new_transcript);
        let id = self.user_input_item_id(info.turn_id);
        let created_at = info.stamped_at.unwrap_or_else(|| self.step.wall());
        let mut user = ChatMessage::text(id, Role::User, text, created_at);
        user.transcript_confidence = Some(info.transcript_confidence);
        // The reply's `e2e_latency` is measured from here.
        let m = &info.metrics;
        let secs = |d: Option<std::time::Duration>| d.map(|d| d.as_secs_f64());
        user.metrics = lk_agents_abi::MetricsReport {
            started_speaking_at: m.started_speaking_at.map(|at| self.step.wall_secs_at(at)),
            stopped_speaking_at: m.stopped_speaking_at.map(|at| self.step.wall_secs_at(at)),
            transcription_delay: secs(m.transcription_delay),
            end_of_turn_delay: secs(m.end_of_turn_delay),
            on_user_turn_completed_delay: secs(m.on_user_turn_completed_delay),
            stt_metadata: self.stt_identity().map(|id| id.metrics_metadata()),
            ..Default::default()
        };
        user
    }

    /// A new user turn can interrupt an unheard correction even before it takes the floor.
    pub(crate) fn interrupt_for_user_turn(&mut self, now: Ts) {
        let scheduler = &self.activity.speech_scheduler;
        let waiting: Vec<_> = scheduler
            .waiting_for_tools()
            .filter_map(|(id, _)| scheduler.speech(id)?.interruptible().then_some(id))
            .collect();
        for id in waiting {
            let _ = self.interrupt_speech(now, id, InterruptCause::UserTurn);
        }
        // A head the AMD gate holds counts as current.
        let s = &self.activity.speech_scheduler;
        let held = s.held_speech().and_then(|id| Some((id, s.speech(id)?)));
        let current = self.activity.current_speech().or(held);
        let Some((current, _)) = current.filter(|(_, h)| h.interruptible()) else {
            return;
        };
        match self.interrupt_speech(now, current, InterruptCause::UserTurn) {
            Ok(InterruptOutcome::Now | InterruptOutcome::Already) => {}
            // A hold taken since the guard was read: the handle's to keep, said by name.
            Err(_) => self
                .record_trace(InterruptStep::ByAudioActivityRefused(InterruptRefusal::NotAllowed)),
        }
    }

    /// A late final re-committed a turn whose reply is still unheard: that reply is superseded so
    /// one utterance never gets two replies. A reply already heard stays.
    pub(crate) fn supersede_unheard_reply(&mut self, now: Ts) {
        let paused = self.activity.paused_speech.paused_handle();
        let speaking = self.session.states.agent_state() == AgentState::Speaking;
        // The newest reply first: it is the one the turn being re-committed created.
        let unheard = self.activity.speech_scheduler.speeches().rev().find_map(|(id, handle)| {
            if handle.interrupted() || handle.done() {
                return None;
            }
            let scheduling = &self.activity.speech_scheduler;
            let reply = match scheduling.kind(id)? {
                SpeechKind::TurnReply | SpeechKind::Preemptive => true,
                SpeechKind::Say | SpeechKind::GenerateReply | SpeechKind::Realtime => false,
            };
            let unheard = match scheduling.status(id)? {
                Status::Queued | Status::WaitingForTools(_) => true,
                Status::Current => !speaking && paused != Some(id),
                Status::Preemptive | Status::Working | Status::Discarded => false,
            };
            (reply && unheard).then_some(id)
        });
        let Some(speech) = unheard else { return };
        self.force_interrupt_speech(now, speech, InterruptCause::Superseded);
    }

    pub(crate) fn commit_user_turn(
        &mut self,
        now: Ts,
        transcript_timeout: Duration,
        stt_flush_duration: Duration,
        mut skip_reply: bool,
        call: Option<RequestId>,
    ) {
        // A realtime session commits its server buffer itself, and only when the server does not
        // segment audio (a client commit of a server-segmented buffer is refused). A turn the AMD
        // gate decides commits it at end of turn instead, even with no session STT.
        let gated = self.activity.gates_commit(skip_reply);
        if let Some(rt) = self.activity.realtime_activity().filter(|_| !gated) {
            let server_segments = rt.server_segments();
            if skip_reply {
                if let Some(rt) = self.activity.realtime_activity_mut() {
                    rt.heard.answered(now);
                }
                if !server_segments {
                    self.rt_send(lk_agents_abi::RealtimeCommand::CommitAudio(
                        lk_agents_abi::llm::realtime::CommitAudio {},
                    ));
                }
            } else if self.activity.checks_user_turn {
                if self.activity.audio_recognition.stt_enabled() && self.session.closing.is_none() {
                    return self.begin_commit(
                        now,
                        transcript_timeout,
                        stt_flush_duration,
                        false,
                        false,
                        call,
                    );
                }
                self.guard_realtime_input(now, String::new(), super::realtime::GuardedInput::Audio);
            } else {
                self.realtime_user_turn(now);
            }
            skip_reply = true;
        }
        // Reads the configured recogniser, so a dead stream still waits the timeout.
        if !self.activity.audio_recognition.stt_enabled() || self.session.closing.is_some() {
            if gated && self.activity.realtime().is_some() && self.session.closing.is_none() {
                self.on_turn(now, TurnCommand::Commit { skip_reply });
            }
            self.record_trace(TurnStep::CommitAnswered { transcript: String::new() });
            self.answer(call, Answer::Commit(Ok(String::new())));
            return;
        }
        self.begin_commit(now, transcript_timeout, stt_flush_duration, skip_reply, false, call);
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the operation’s existing explicit arguments"
    )]
    pub(crate) fn begin_commit(
        &mut self,
        now: Ts,
        transcript_timeout: Duration,
        stt_flush_duration: Duration,
        skip_reply: bool,
        close: bool,
        call: Option<RequestId>,
    ) {
        // A newer commit cancels the waiting one.
        if let Some(previous) = self.activity.audio_recognition.take_pending_commit() {
            self.record_trace(TurnStep::CommitSuperseded);
            self.answer(previous.call, Answer::Commit(Err(CommitSuperseded)));
        }
        // A final within the last 0.5 s is fresh: commit at once, no flush, no wait.
        let fresh = self.activity.audio_recognition.final_is_fresh(now);
        self.activity.audio_recognition.set_pending_commit(PendingCommit {
            skip_reply,
            call,
            close,
        });
        if fresh || transcript_timeout.is_zero() {
            self.perform_pending_commit(now);
            return;
        }
        self.set_deadline(Timer::Commit, now.saturating_add(transcript_timeout));
        // Every awaited commit flushes: it is what makes the last final arrive.
        self.flush_stt_with_silence(stt_flush_duration.as_secs_f64());
    }

    pub(crate) fn perform_pending_commit(&mut self, now: Ts) {
        let Some(pending) = self.activity.audio_recognition.take_pending_commit() else {
            return;
        };
        self.clear_deadline_if_set(Timer::Commit);
        let transcript = self.activity.audio_recognition.current_transcript();
        // The final that ended the wait may have decided the turn already; don't commit twice.
        if !matches!(self.activity.audio_recognition.phase(), Phase::Committed { .. }) {
            self.on_turn(now, TurnCommand::Commit { skip_reply: pending.skip_reply });
        }
        if pending.close {
            self.record_trace(CloseStep::Performed(CloseAct::TranscriptWaitEnded {
                transcript: transcript.clone(),
            }));
        } else {
            self.record_trace(TurnStep::CommitAnswered { transcript: transcript.clone() });
        }
        self.answer(pending.call, Answer::Commit(Ok(transcript)));
    }

    /// Ask the model now, speak later. The policy is read off the resolved configuration, so
    /// agent overrides apply.
    pub(crate) fn on_preemptive_generation(
        &mut self,
        now: Ts,
        transcript: String,
        started_speaking_at: Option<Ts>,
    ) {
        let policy = self.session.config.effective.turn.preemptive;
        let live_at_final = std::mem::take(&mut self.activity.live_speech_at_final);
        let s = &self.activity.speech_scheduler;
        // A head the AMD gate holds counts as current.
        let held = s.held_speech().and_then(|id| s.speech(id)).is_some_and(|h| !h.interrupted());
        let speaking = s.current_speech_uninterrupted() || live_at_final || held;
        let refusal = if !policy.enabled() {
            Some(PreemptiveRefusal::Disabled)
        } else if self.activity.realtime().is_some() {
            Some(PreemptiveRefusal::Realtime)
        // The leaving agent starts none, including during its `on_exit` before the pause.
        } else if self.activity.in_window()
            || self.session.experts.needs_input_routing()
            || self.needs_local_input_routing()
            || s.is_paused()
            || self.session.closing_past_edge()
        {
            Some(PreemptiveRefusal::SchedulingPaused)
        // An agent still talking has no turn to be early for; an interrupted one does.
        } else if speaking {
            Some(PreemptiveRefusal::AgentSpeaking)
        // Strictly past `max_speech_duration`; a limit of zero refuses any timed onset.
        } else if started_speaking_at
            .is_some_and(|at| now.saturating_duration_since(at) > policy.max_speech_duration())
        {
            Some(PreemptiveRefusal::TooLong)
        } else if s.preemptive_generation_count() >= policy.max_retries() {
            Some(PreemptiveRefusal::RetriesExhausted)
        } else {
            None
        };
        if let Some(refusal) = refusal {
            return self.record_trace(TurnStep::PreemptiveRefused(refusal));
        }
        self.activity.speech_scheduler.preflight = Some(transcript.clone());
        // The preemptive generation belongs to the turn after the last commit; `generate_reply`
        // checks it.
        self.activity.key_preemptive_generation(self.session.chat_ctx.version());
        self.start_preemptive_generation(now, transcript);
    }

    /// Create the preemptive generation: planned against the preflight words, not queued and not
    /// committed.
    fn start_preemptive_generation(&mut self, now: Ts, transcript: String) {
        let wall = self.step.wall();
        let user = ChatMessage::text(self.session.ids.mint("item"), Role::User, &transcript, wall);
        self.start_speech(
            now,
            SpeechSpec {
                new_message: Some(user),
                ..SpeechSpec::new(
                    SpeechKind::Preemptive,
                    ReplySource::Llm,
                    self.session.config.effective.turn.interruption.enabled(),
                )
            },
        );
    }
}

impl super::AgentActivity {
    /// A prediction arrived for `req`, or will not. Only the request the phase holds applies: a
    /// stale answer would shorten the next pause's delay. A failure is an input, not a forged timer.
    pub(crate) fn on_eot(
        &mut self,
        now: Ts,
        req: lk_agents_abi::turn::detector::ReqId,
        p: Result<lk_agents_abi::EotPrediction, lk_agents_abi::errors::ProviderError>,
        thresholds: Option<lk_agents_abi::tokenize::language::ThresholdOptions>,
    ) -> (Vec<InputStep>, Vec<crate::audio_recognition::effects::AudioRecognitionEffect>) {
        self.audio_recognition.set_thresholds(thresholds);
        let mut observations =
            vec![InputStep::LegVerdict { leg: lk_agents_abi::voice::events::Leg::Eot, req: req.0 }];
        // Recoverable: the next pause asks again. The machine serves `min_delay`.
        let result = p.map_err(|_| {
            observations.push(InputStep::LegFailed {
                leg: lk_agents_abi::voice::events::Leg::Eot,
                recoverable: true,
            });
        });
        let eff = self.audio_recognition.on_prediction(now, req, result);
        (observations, eff)
    }
}

fn mode_metadata(mode: &str) -> lk_agents_abi::metrics::base::Metadata {
    lk_agents_abi::metrics::base::Metadata {
        model_name: Some("unknown".to_owned()),
        model_provider: Some(mode.to_owned()),
    }
}
