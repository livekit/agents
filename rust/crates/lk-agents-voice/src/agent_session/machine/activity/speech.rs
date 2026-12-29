use crate::agent::{Source, Visibility};
use crate::agent_session::effects::{GateCause, GateOp, SpeechHistory, Timer};
use crate::agent_session::machine::activity::realtime::RealtimeReplyRole;
use crate::agent_session::machine::activity::scheduling::{
    PreemptiveDiscard, SpeechId, SpeechKind, VoiceRunParticipation,
};
use crate::agent_session::{
    Answer, ClosePhase, GenerateReplyRequest, IdleWaiter, SayText, SpeechCall, SpeechCommand,
    VoiceCommandOrigin, VoiceDriver,
};
use crate::audio_recognition::{EndOfTurnInfo, TurnEdits};
use crate::events::SessionEvent;
use crate::generation::TurnOutcome as GenTurnOutcome;
use crate::generation::{GenEvent, InputCheck, Providers, Replan, ReplyContext, ReplySource};
use crate::tool_executor::{ToolCompletion, Toolset};
use crate::trace::{GenerationStep, InterruptStep, PlayoutStep, SpeechStep, ToolStep};
use lk_agents_abi::ChatItem;
use lk_agents_abi::voice::events::AgentState;
use lk_agents_abi::{ChatContext, ChatMessage, Modality, Role, Ts};
use std::sync::Arc;

struct EndOfSpeech {
    interrupted: bool,
    has_tool_output: bool,
    tools_running: bool,
    speaking: bool,
    interruption_enabled: bool,
}

/// A text `say()` with no TTS while audio output is attached and enabled, refused before a handle
/// exists.
pub(crate) const SAY_WITHOUT_TTS_REFUSED: &str = "trying to generate speech from text without a TTS model or a RealtimeSession that supports say(); add a TTS model to AgentSession to enable say()";

/// `say()` while an AMD run is attached: AMD would hold the speech and play it after detection.
pub(crate) const SAY_UNDER_AMD_REFUSED: &str = "say() is not supported while AMD is running";
/// `generate_reply()` while an AMD run is attached.
pub(crate) const GENERATE_REPLY_UNDER_AMD_REFUSED: &str =
    "generate_reply() is not supported while AMD is running";

pub(crate) struct SpeechSpec {
    pub(crate) input_check: Option<InputCheck>,
    pub(crate) guardrail: Option<Box<lk_agents_abi::voice::session_effects::GuardrailAction>>,
    pub(crate) voice_run: VoiceRunParticipation,
    pub(crate) new_message: Option<ChatMessage>,
    pub(crate) turn_instructions: Option<String>,
    /// Whether `turn_instructions` stay for the reply's tool follow-ups, as AMD's stage
    /// instructions do (spec §10.2).
    pub(crate) turn_instructions_scope: crate::generation::TurnInstructionsScope,
    pub(crate) source: ReplySource,
    /// Already resolved against the session default: the loop does not re-resolve options.
    pub(crate) allow_interruptions: bool,
    pub(crate) add_to_chat_ctx: bool,
    /// `None` is not given, which is not `"none"`.
    pub(crate) tool_choice: Option<lk_agents_abi::ToolChoice>,
    pub(crate) chat_ctx: Option<ChatContext>,
    /// `None` is `generate_reply(user_input=)` (`Source::UserInput`).
    pub(crate) turn: Option<crate::audio_recognition::TurnId>,
    /// A hook's `UpdateInstructions`: the prompt for this one request, already rendered.
    pub(crate) instructions_override: Option<String>,
    pub(crate) toolset: Option<Arc<Toolset>>,
    pub(crate) kind: SpeechKind,
    /// Issued from inside the agent's `on_enter`, so `IGNORE_ON_ENTER` tools are withheld. The
    /// host decides it from a context var the core cannot read.
    pub(crate) on_enter: bool,
    /// The host asked by name (`say`/`generate_reply`) although the kind says otherwise: a
    /// realtime generation for a host request is `user_initiated` to the host.
    pub(crate) host_asked: bool,
    /// The decided turn this speech replies to: its `EOUMetrics` go out between the speech's
    /// announcement and the user item.
    pub(crate) end_of_turn: Option<EndOfTurnInfo>,
    /// The id a host's `say()` / `generate_reply()` answered with: the speech is created under it.
    pub(crate) host_speech: Option<SpeechId>,
}

impl SpeechSpec {
    /// Added to the context, planned against the record and the agent's prompt and tools.
    pub(crate) fn new(kind: SpeechKind, source: ReplySource, allow_interruptions: bool) -> Self {
        SpeechSpec {
            input_check: None,
            guardrail: None,
            voice_run: kind.voice_run(),
            new_message: None,
            turn_instructions: None,
            turn_instructions_scope: crate::generation::TurnInstructionsScope::Once,
            source,
            allow_interruptions,
            add_to_chat_ctx: true,
            tool_choice: None,
            chat_ctx: None,
            turn: None,
            instructions_override: None,
            toolset: None,
            kind,
            on_enter: false,
            host_asked: false,
            end_of_turn: None,
            host_speech: None,
        }
    }
}

impl super::AgentActivity {
    fn speech_was_released(&self, speech: SpeechId) -> bool {
        self.speech_history.finished(speech) && !self.speech_scheduler.contains(speech)
    }

    fn reply_predecessor_settled(&self, speech: SpeechId) -> bool {
        self.speech_history.settled(speech)
            || self.speech_scheduler.speech(speech).is_none_or(|handle| handle.done())
    }
}

impl VoiceDriver {
    pub(crate) fn on_speech(&mut self, now: Ts, cmd: SpeechCommand) {
        // The host's speech during the drain is the arriving agent's; the leaving agent's own
        // tools and hooks are refused by the paused scheduler.
        if matches!(cmd, SpeechCommand::Say { .. } | SpeechCommand::GenerateReply { .. })
            && self.command_origin == VoiceCommandOrigin::Host
            && self.session.closing.is_none()
            && self.activity.handoff.draining()
        {
            return self.activity.handoff.held_speech.push(cmd);
        }
        // AMD owns replies while it runs; only its opening speaks before a prediction.
        if self.activity.amd_attached() {
            match cmd {
                SpeechCommand::Say { call, .. } => {
                    return self.fail_waiter(call, SpeechKind::Say, SAY_UNDER_AMD_REFUSED);
                }
                SpeechCommand::GenerateReply(request) => {
                    let kind = SpeechKind::GenerateReply;
                    return self.fail_waiter(request.call, kind, GENERATE_REPLY_UNDER_AMD_REFUSED);
                }
                _ => {}
            }
        }
        match cmd {
            SpeechCommand::GenerateReply(request) => self.generate_reply(now, request),
            // The model speaks a `say` only with no TTS. These arms must come before the pipeline
            // arm: a guarded arm after its unguarded twin is dead code.
            SpeechCommand::Say {
                text: SayText::Text(text),
                allow_interruptions,
                add_to_chat_ctx,
                call,
            } if self.realtime_says() => {
                self.realtime_say(now, text, allow_interruptions, add_to_chat_ctx, call);
            }
            SpeechCommand::Say { text: SayText::Stream, call, .. } if self.realtime_says() => {
                self.refuse_realtime_say_stream(call)
            }
            SpeechCommand::CommitUserTurn {
                transcript_timeout,
                stt_flush_duration,
                skip_reply,
                call,
            } => {
                self.commit_user_turn(
                    now,
                    transcript_timeout,
                    stt_flush_duration,
                    skip_reply,
                    call,
                );
            }
            SpeechCommand::WaitForIdle { hold, call } => {
                let speech = self.tool_speech(&self.command_origin);
                self.session.idle.ask(IdleWaiter { hold, speech, grant: None, call, run: None });
            }
            SpeechCommand::WaitForIdleAndHold { call } => self.wait_for_idle_and_hold(call),
            SpeechCommand::ReleaseIdleHold { hold } => {
                if self.session.idle.release(hold) {
                    self.record_trace(SpeechStep::IdleHoldReleased { hold });
                }
            }
            SpeechCommand::EndCall { speech } => self.end_call(speech),
            SpeechCommand::ClaimUserTurn => self.claim_user_turn(now),
            SpeechCommand::ReleaseUserTurn => self.release_user_turn(now),
            SpeechCommand::Say { text, allow_interruptions, add_to_chat_ctx, call } => {
                self.say(now, text, allow_interruptions, add_to_chat_ctx, call)
            }
            SpeechCommand::Interrupt { force, call } => self.host_interrupt_all(now, force, call),
            SpeechCommand::InterruptSpeech { speech, force } => {
                self.host_interrupt_speech(now, speech, force)
            }
            SpeechCommand::HoldInterruptions { speech, hold } => {
                self.hold_interruptions(speech, hold)
            }
            SpeechCommand::SetAllowInterruptions { speech, allow } => {
                self.set_allow_interruptions(speech, allow)
            }
            SpeechCommand::ToolUpdate { invocation_id, operation, call_id, update } => {
                self.on_tool_update(now, invocation_id, operation, call_id, update)
            }
            SpeechCommand::FillerStart(start) => self.on_filler_start(now, start),
            SpeechCommand::FillerStop { id } => {
                self.end_filler(id, crate::trace::FillerEnd::Stopped)
            }
        }
    }

    fn say(
        &mut self,
        now: Ts,
        text: SayText,
        allow_interruptions: Option<bool>,
        add_to_chat_ctx: bool,
        call: Option<SpeechCall>,
    ) {
        // `say(text)` with no TTS and an enabled audio output: refused before a handle
        // exists. `say(audio=)` is exempt; a detached or disabled output speaks as text.
        if !matches!(text, SayText::Audio { .. })
            && self.session.tts.is_none()
            && self.session.outputs.plays_audio()
        {
            self.record_trace(SpeechStep::SayRefused { why: crate::trace::SayRefusal::NoVoice });
            self.fail_waiter(call, SpeechKind::Say, SAY_WITHOUT_TTS_REFUSED);
            return;
        }
        let interruptible = self.session.config.effective.turn.interruption.enabled();
        let source = match text {
            SayText::Text(text) => ReplySource::Text(text),
            SayText::Stream => ReplySource::TextStream,
            SayText::Audio { text } => ReplySource::Audio { text },
        };
        let allow_interruptions = allow_interruptions.unwrap_or(interruptible);
        self.start_speech(
            now,
            SpeechSpec {
                add_to_chat_ctx,
                host_speech: call.as_ref().map(|c| c.speech),
                ..SpeechSpec::new(SpeechKind::Say, source, allow_interruptions)
            },
        );
        self.answer_speech(call);
    }

    /// The host's `generate_reply()`. A realtime session answers on its own socket and refuses a
    /// per-reply context or toolset.
    pub(crate) fn generate_reply(&mut self, now: Ts, request: GenerateReplyRequest) {
        let GenerateReplyRequest {
            user_input,
            instructions,
            allow_interruptions,
            tool_choice,
            chat_ctx,
            toolset,
            tool_names,
            on_enter,
            call,
        } = request;
        if self.activity.realtime().is_some() {
            if chat_ctx.is_some() || toolset.is_some() || tool_names.is_some() {
                return self.refuse_realtime_reply_overrides(call);
            }
            if self.activity.checks_user_turn
                && let Some(text) = user_input
            {
                return self.guard_realtime_input(
                    now,
                    text.clone(),
                    super::realtime::GuardedInput::Typed {
                        text,
                        instructions,
                        allow_interruptions,
                        tool_choice,
                        call,
                    },
                );
            }
            let role = RealtimeReplyRole::VoiceRun;
            self.realtime_reply(
                now,
                user_input,
                instructions,
                allow_interruptions,
                tool_choice,
                call,
                role,
            );
            return;
        }
        let toolset =
            toolset.or_else(|| tool_names.map(|names| self.activity.reply_toolset(&names)));
        self.generate_reply_speech(
            now,
            user_input,
            instructions,
            allow_interruptions,
            tool_choice,
            chat_ctx,
            toolset,
            on_enter,
            call.as_ref().map(|c| c.speech),
        );
        self.answer_speech(call);
    }

    #[allow(clippy::too_many_arguments, reason = "mirrors generate_reply's keyword arguments")]
    pub(crate) fn generate_reply_speech(
        &mut self,
        now: Ts,
        user_input: Option<String>,
        instructions: Option<String>,
        allow_interruptions: Option<bool>,
        tool_choice: Option<lk_agents_abi::ToolChoice>,
        chat_ctx: Option<ChatContext>,
        toolset: Option<Arc<Toolset>>,
        on_enter: bool,
        host_speech: Option<SpeechId>,
    ) -> SpeechId {
        let wall = self.step.wall();
        let new_message = user_input
            .map(|text| ChatMessage::text(self.session.ids.mint("item"), Role::User, &text, wall));
        let interruptible = self.session.config.effective.turn.interruption.enabled();
        self.start_speech(
            now,
            SpeechSpec {
                input_check: new_message.is_some().then(InputCheck::default),
                new_message,
                turn_instructions: instructions,
                on_enter,
                tool_choice,
                chat_ctx,
                toolset,
                host_speech,
                ..SpeechSpec::new(
                    SpeechKind::GenerateReply,
                    ReplySource::Llm,
                    allow_interruptions.unwrap_or(interruptible),
                )
            },
        )
    }

    /// The reply to a decided user turn. A preemptive generation for another turn is discarded;
    /// adopted, the user item enters the conversation as the turn is committed. `gate` is what
    /// AMD's decision for the turn adds to the reply's request. The reply, when one was admitted.
    pub(crate) fn reply_to_turn(
        &mut self,
        now: Ts,
        info: &EndOfTurnInfo,
        edits: TurnEdits,
        gate: Option<super::amd_gate::ReplyPayload>,
    ) -> Option<SpeechId> {
        self.activity.last_turn = Some(info.turn_id);
        if let Some(action) = edits.guardrail.as_deref().filter(|a| a.block) {
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            if gate.is_some() {
                // Its audio was committed at commit: the server's buffer holds newer speech.
                self.commit_gated_turn_item(info, edits.user_text.as_deref());
            } else {
                if self.activity.realtime().is_some() {
                    self.rt_send(lk_agents_abi::RealtimeCommand::ClearAudio(
                        lk_agents_abi::llm::realtime::ClearAudio {},
                    ));
                }
                let user = self.user_turn_item(info, edits.user_text.as_deref());
                self.commit_item(
                    ChatItem::Message(user),
                    Source::UserTurn { turn: info.turn_id },
                    Visibility::Both,
                );
            }
            // The replacement is the turn's reply: under AMD it is held as one, not refused.
            let text = self.guardrail_replacement(action.say.clone())?;
            if self.realtime_says() {
                return self.realtime_say(now, text, None, true, None);
            }
            let interruptible = self.session.config.effective.turn.interruption.enabled();
            let spec = SpeechSpec::new(SpeechKind::Say, ReplySource::Text(text), interruptible);
            let speech = self.start_speech(now, spec);
            return self.activity.speech_scheduler.contains(speech).then_some(speech);
        }
        // A realtime session answers from the audio it heard: the STT's words are neither sent
        // nor kept; the server's own transcript fills the user item. A gated turn keeps them for
        // a model without user transcription.
        if self.activity.realtime().is_some() {
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
            if gate.is_some() {
                self.commit_gated_turn_item(info, edits.user_text.as_deref());
            }
            // Its speech is announced now, so the metrics name it.
            let gated = gate.map(|payload| payload.realtime());
            let speech = self.realtime_checked_turn(now, edits.guardrail.as_deref(), gated);
            self.emit_eou_metrics(info, speech);
            return speech;
        }
        // AMD's stage instructions take the questions' place in the request, so a staged reply
        // selects none: they stay queued for a later reply.
        let staged = gate.as_ref().is_some_and(super::amd_gate::ReplyPayload::has_stage);
        let questions =
            if staged { Vec::new() } else { self.turn_questions(edits.chat_ctx.as_ref()) };
        // A preemptive generation for another turn, against a record since changed, or whose
        // request the hook edited, answers a question this turn is not asking. Nor does one when
        // AMD's decision adds instructions or DTMF to the request.
        let edited = edits.guardrail.is_some()
            || edits.input_check.is_some()
            || edits.instructions.is_some()
            || edits.chat_ctx.is_some()
            || edits.user_text.is_some()
            || gate.as_ref().is_some_and(super::amd_gate::ReplyPayload::changes_request);
        if let Some(preemptive) = self.activity.preemptive.take()
            && (preemptive.turn != info.turn_id
                || edited
                || !questions.is_empty()
                || preemptive.record_version != self.session.chat_ctx.version())
            && self.activity.speech_scheduler.preemptive_generation().is_some()
        {
            self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
        }
        let adopted = self.adopt_preemptive_generation(now, &info.new_transcript);
        let TurnEdits { instructions, chat_ctx, user_text, guardrail, input_check } = edits;
        let user = self.user_turn_item(info, user_text.as_deref());
        if let Some(preemptive) = adopted {
            // It fixed its interruptibility when it started. An AMD run forces that on while
            // attached, so it takes the value a new reply would have now.
            let interruptible = self.session.config.effective.turn.interruption.enabled();
            let s = &self.activity.speech_scheduler;
            if s.speech(preemptive).is_some_and(|h| h.allow_interruptions() != interruptible) {
                self.set_allow_interruptions(preemptive, interruptible);
            }
            if let Some(state) = self.activity.speech_scheduler.speech_mut(preemptive) {
                state.set_user_metrics(user.metrics.clone());
            }
            self.commit_item(
                ChatItem::Message(user),
                Source::UserTurn { turn: info.turn_id },
                Visibility::Both,
            );
            self.set_agent_state(self.step.now, AgentState::Thinking);
            self.emit_eou_metrics(info, Some(preemptive));
            return Some(preemptive);
        }
        let spec = SpeechSpec {
            turn_instructions: Self::ask_instructions(
                &self.session.chat_ctx,
                &self.session.experts,
                &questions,
                false,
            ),
            new_message: Some(user),
            chat_ctx,
            guardrail,
            input_check,
            turn: Some(info.turn_id),
            instructions_override: instructions,
            end_of_turn: Some(info.clone()),
            ..SpeechSpec::new(
                SpeechKind::TurnReply,
                ReplySource::Llm,
                self.session.config.effective.turn.interruption.enabled(),
            )
        };
        let spec = match gate {
            Some(payload) => payload.onto(spec),
            None => spec,
        };
        let speech = self.start_speech(now, spec);
        self.session.experts.presenting(speech, questions);
        self.activity.speech_scheduler.contains(speech).then_some(speech)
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
        self.publish_event(SessionEvent::MetricsCollected {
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

    /// The single admission point for every speech.
    pub(crate) fn start_speech(&mut self, now: Ts, spec: SpeechSpec) -> SpeechId {
        let wall = self.step.wall();
        let user_metrics = spec.new_message.as_ref().map(|m| m.metrics.clone());
        let is_reply = matches!(spec.source, ReplySource::Llm);
        let kind = spec.kind;

        // `chat_ctx=` and `ReplaceItems` replace what this request is planned against; the record
        // is not written.
        let record =
            spec.chat_ctx.clone().unwrap_or_else(|| self.session.chat_ctx.agent_chat_ctx());
        let instructions = spec
            .instructions_override
            .clone()
            .unwrap_or_else(|| self.activity.instructions.render(Some(Modality::Audio)));
        // Read once, so the request's specs and host objects cannot disagree.
        let advertised = self.activity.advertised_toolset(&self.session.tools);
        let turn_toolset = spec.toolset.clone().unwrap_or_else(|| Arc::clone(&advertised));
        let expressive = match &spec.source {
            ReplySource::Realtime => None,
            _ => self.session.expressive_layers(),
        };
        let mut plan = crate::generation::PlanSpec {
            input_check: spec.input_check,
            record: spec.chat_ctx.clone(),
            new_message: spec.new_message.clone(),
            instructions: spec.instructions_override.clone(),
            turn_instructions: spec.turn_instructions.clone(),
            turn_instructions_scope: spec.turn_instructions_scope,
            // Snapshotted for this request: handoffs replace the list, replies overlap.
            tools: turn_toolset.specs.clone(),
            on_enter: spec.on_enter,
            running_tool_calls: self.activity.tools.running_tool_calls(),
            expressive,
        };

        // A reply created while a speech is being cut waits for that speech's item. One created
        // while a speech plays is requested now: the playing speech's item may be seconds away.
        let pending_tools = plan
            .input_check
            .as_ref()
            .and_then(|check| check.previous)
            .filter(|id| !self.activity.reply_predecessor_settled(*id));
        let after = pending_tools.or_else(|| {
            self.activity
                .current_speech()
                .filter(|(_, s)| !s.done() && s.interrupted())
                .map(|(id, _)| id)
        });

        let (id, state) = self.new_speech(spec.host_speech, spec.allow_interruptions);

        self.activity.note_speech_agent(id, kind);

        let realtime = matches!(spec.source, ReplySource::Realtime);
        let opened = if is_reply || realtime {
            let budgets = self.activity.retries();
            let invocation_id = id.to_string();
            let kind = (realtime, self.activity.voice_tasks.running());
            self.open_reply_run(id, invocation_id, &turn_toolset, budgets, &plan, kind)
        } else {
            None
        };
        let message_id = match opened {
            Some((message_id, tools)) => {
                plan.tools = tools;
                message_id
            }
            None => self.session.ids.mint("item"),
        };
        let request = match &spec.source {
            ReplySource::Llm
            | ReplySource::Text(_)
            | ReplySource::TextStream
            | ReplySource::Audio { .. } => plan.plan(&record, &instructions, wall),
            // No plan: the server decides what to say. The step needs the record and tools; there
            // is no TTS leg, but the words still go on the text stream.
            ReplySource::Realtime => crate::generation::Request {
                chat_ctx: record,
                tools: plan.tools.clone(),
                instructions_hash: crate::generation::stable_hash(&instructions),
                expressive: None,
            },
        };

        let needs_plan = after.is_some()
            || self.session.storage.enabled
            || (kind.scheduled() && plan.new_message.is_some());
        let replan = (is_reply && needs_plan).then_some(Replan { after, spec: plan });

        let completion = if self.activity.voice_tasks.running() {
            ToolCompletion::EndsTask
        } else {
            ToolCompletion::CallOutput
        };
        let ctx = ReplyContext {
            guardrail: spec.guardrail,
            preemptive_tts: self.session.config.effective.turn.preemptive.enabled()
                && self.session.config.effective.turn.preemptive.preemptive_tts(),
            request,
            replan,
            source: spec.source,
            tool_choice: spec.tool_choice,
            toolset: spec.toolset,
            providers: Providers {
                dynamic_instructions: self.activity.dynamic_instructions,
                toolset: advertised,
                output_nodes: self.activity.output_nodes.clone(),
            },
            user_metrics,
            message_id,
            speech: self.session.config.effective.speech,
            completion,
            step: 1,
        };

        // Past the close's hard edge no generation is started.
        let past_edge = self.session.closing_past_edge();
        let admitted = self.schedule_speech(
            now,
            id,
            state,
            kind,
            spec.add_to_chat_ctx,
            spec.host_asked,
            spec.voice_run,
            pending_tools,
        );
        if admitted
            && kind.scheduled()
            && let Some(state) = self.activity.speech_scheduler.speech_mut(id)
        {
            state.mark_scheduled();
        }
        if admitted && !past_edge {
            self.storage_started(id);
            let reply = crate::telemetry::Reply {
                agent: self.activity.agent_name().to_owned(),
                user: ctx.user_metrics.clone(),
                realtime,
                instructions: spec.turn_instructions.clone().filter(|_| is_reply),
                user_input: spec.new_message.as_ref().and_then(|m| m.raw_text_content()),
                llm: (self.session.llm.as_ref().map(|l| &l.provider))
                    .or_else(|| self.activity.realtime().map(|r| &r.provider))
                    .cloned(),
            };
            let span = self.agent_turn_started(id, reply);
            if kind.scheduled()
                && let Some(turn) = self.activity.speech_scheduler.agent_turn(id)
            {
                turn.scheduled(now);
            }
            let history = if self.session.storage.enabled {
                SpeechHistory::VoicePartition {
                    history: self.checkpoint_history(),
                    root_agent: self.session.root_agent.clone(),
                }
            } else {
                SpeechHistory::InMemory
            };
            self.record_effect(crate::agent_session::effects::VoiceEffect::StartSpeech {
                speech: id,
                context: Box::new(ctx),
                llm: self.session.llm.as_ref().map(|l| l.id),
                tts: self.session.tts.as_ref().map(|t| t.id),
                history,
                span,
            });
        }
        if !admitted && self.activity.speech_scheduler.contains(id) {
            self.release_speech(now, id);
        }
        if let Some(info) = &spec.end_of_turn {
            self.emit_eou_metrics(info, Some(id));
        }
        // The user item is added after the announcement, never for a refused speech. A
        // preemptive generation commits it only on adoption.
        match (spec.new_message, admitted && kind.scheduled()) {
            (Some(user), true) => {
                let source = match spec.turn {
                    Some(turn) => Source::UserTurn { turn },
                    None => Source::UserInput { speech: id },
                };
                self.commit_item(ChatItem::Message(user), source, Visibility::Both);
            }
            // A refused reply adds no user item: a released user turn waiting for it ends.
            (Some(_), false) => {
                if let Some(turn) = spec.turn {
                    self.user_turn_dropped(turn);
                }
            }
            (None, _) => {}
        }
        // `thinking` only for an admitted reply: `say()` goes straight to `speaking`.
        if admitted && is_reply && kind.scheduled() && !past_edge {
            self.set_agent_state(self.step.now, AgentState::Thinking);
        }
        id
    }

    pub(crate) fn on_generation(&mut self, now: Ts, ev: GenEvent) {
        match ev {
            GenEvent::OutputBinding(event) => self.on_output_binding(now, event),
            GenEvent::Plan { call, plan } => self.activity.reply_plans.push_back((call, *plan)),
            // A text-only turn's first frame; with audio output the edge is `PlaybackStarted`'s.
            GenEvent::FirstFrame { speech } => self.agent_started_speaking(now, speech),
            GenEvent::DeliveredProgress { speech, item } => self.storage_progress(speech, *item),

            GenEvent::Done { speech, outcome, interrupted } => {
                if self.session.storage.enabled {
                    self.storage_settle(now, speech, *outcome, interrupted);
                } else {
                    self.activity.tools_in_flight.remove(&speech);
                    self.finish_reply(now, speech, *outcome, interrupted);
                }
            }

            // One step's words are done, before its tools run; the reply's run reads them once
            // they are on the record.
            GenEvent::StepSpoken {
                speech,
                step,
                interrupted,
                has_tool_output,
                tools_running,
                item,
                cut_at,
            } => {
                self.storage_step_spoken(speech);
                if let Some(position) = cut_at
                    && let Some(turn) = self.agent_turn(speech)
                {
                    turn.played(position);
                }
                if tools_running {
                    self.activity.tools_in_flight.insert(speech);
                } else {
                    self.activity.tools_in_flight.remove(&speech);
                }
                let text = item.as_ref().and_then(|m| m.raw_text_content());
                self.step_spoken(
                    now,
                    speech,
                    step,
                    interrupted,
                    has_tool_output,
                    tools_running,
                    item,
                );
                self.reply_spoken(speech, text);
                // Cut by the person before its words were done: release its speech while its
                // application tools continue. Their result still belongs to this reply.
                if !self.session.closing_past_edge() {
                    self.release_to_running_tools(now, speech);
                }
            }
            GenEvent::GuardrailReplacement { speech, text } => {
                if self.session.closing.is_none()
                    && self
                        .activity
                        .speech_scheduler
                        .speech(speech)
                        .is_some_and(|s| !s.interrupted())
                {
                    self.say(now, SayText::Text(text), None, true, None);
                }
            }
            GenEvent::Trace(step) => self.record_trace(step),
            GenEvent::OutputFailed { speech, error } => self.output_failed(now, speech, *error),
            GenEvent::ProviderFailed { speech, leg, recoverable, error } => {
                let source = match leg {
                    crate::trace::ProviderKind::Llm => crate::events::ErrorSource::Llm,
                    crate::trace::ProviderKind::Tts => crate::events::ErrorSource::Tts,
                };
                self.report_error(now, source, recoverable, *error, Some(speech));
            }
            GenEvent::KeytermAnswer { req, arguments, failed, metrics } => {
                self.on_keyterm_answer(now, req, arguments, failed, metrics);
            }

            GenEvent::Emit(ev) => self.publish_event(*ev),

            GenEvent::ToolsFinished { speech, step, end, answer } => {
                self.on_tools_finished(now, (speech, step), *end, answer);
            }

            // The reply's tools are done and it has a next step: behind whatever was queued.
            GenEvent::ToolStep { speech, step } => {
                if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
                    let advanced = state.advance_step();
                    debug_assert_eq!(advanced, step, "the reply and the core disagree on its step");
                }
                self.record_trace(ToolStep::StepStarted { speech, step });
                if let Some(turn) = self.activity.agent_turn(speech) {
                    turn.step(&mut self.telemetry, step);
                }
                self.requeue_speech(now, speech);
            }

            GenEvent::Failed { speech, error } => {
                if self.session.storage.enabled {
                    self.storage_abandon(now, speech, error);
                } else {
                    self.generation_failed(now, speech, error);
                }
            }

            GenEvent::PlayedTo { speech, position } => {
                if let Some(turn) = self.agent_turn(speech) {
                    turn.played(position);
                }
            }
            GenEvent::PlaybackStarted { speech } => {
                // The launch hold is over for this speech: its first frame is out.
                self.activity.launching.remove(&speech);
                self.record_trace(PlayoutStep::PlaybackStarted { speech });
                // The edge is the sink's report, not the words half's (which waits for its segment).
                self.agent_started_speaking(now, speech);
            }
            GenEvent::LaunchReleased { speech } => {
                // Released because the user stopped, or cancelled because the speech became
                // uninterruptible while parked.
                let cause = match self
                    .activity
                    .speech_scheduler
                    .speech(speech)
                    .map(|s| s.allow_interruptions())
                {
                    Some(true) | None => GateCause::Launch,
                    Some(false) => GateCause::Cancelled,
                };
                self.record_trace(InterruptStep::PlayoutGate { speech, op: GateOp::Resume, cause })
            }
            GenEvent::RequestStarted { speech, kind, provider, model } => {
                // The LLM's identity as its request found it labels the session's spans from here.
                if kind == lk_agents_core::usage::ModelKind::Llm {
                    if let Some(llm) = self.session.llm.as_mut() {
                        (llm.provider.provider, llm.provider.model) =
                            (provider.clone(), model.clone());
                    }
                    if let Some(turn) = self.activity.speech_scheduler.agent_turn(speech) {
                        turn.llm_requested(&provider, &model);
                    }
                }
                let request = self.start_request(Some(speech), kind, &provider, &model);
                self.session.requests.entry((speech, kind)).or_default().push_back(request);
            }
            GenEvent::LlmRequestFinished { speech, step, error } => {
                let failed = error.is_some();
                self.record_trace(GenerationStep::LlmRequestFinished { speech, step, error });
                // A failed preemptive generation answers nothing; the commit starts a fresh reply.
                if failed && self.activity.speech_scheduler.preemptive_generation() == Some(speech)
                {
                    self.cancel_preemptive_generation(now, PreemptiveDiscard::TurnAbandoned);
                }
            }
            GenEvent::ToolCallMade { speech, step, made, go } => {
                self.on_tool_made(now, (speech, step), *made, go);
            }
            GenEvent::ToolPrepared { speech, call, identity, go } => {
                self.on_tool_prepared(speech, call, identity, go);
            }
            GenEvent::ReadBackRendered { speech, call, answer, go } => {
                self.on_read_back(speech, call, answer, go);
            }
            GenEvent::ToolCallEnded { speech, call, call_id, end, message, outcome } => {
                self.on_tool_ended(now, (speech, call), call_id, end, message, outcome);
            }
            GenEvent::OutputValidated { speech, validation, verdict, value } => {
                self.on_output_validated(speech, validation, verdict, value);
            }
            GenEvent::ToolHandlingTemplateRendered { rendering, text } => {
                self.on_template_rendered(now, rendering, text);
            }
        }
    }

    /// Answers each waiting [`ReplyPlan`](crate::generation::ReplyPlan) whose record is ready, or
    /// with `None` once its speech is gone or the close passed its edge. `true` when one was.
    pub(crate) fn settle_reply_plans(&mut self) -> bool {
        let mut ready = self.settle_canceled_input_plans();
        let mut waiting = std::collections::VecDeque::new();
        while let Some((call, plan)) = self.activity.reply_plans.pop_front() {
            let cancelled = self.session.closing_past_edge()
                || self
                    .activity
                    .speech_scheduler
                    .speech(plan.speech)
                    .is_none_or(|s| s.interrupted() || s.done());
            let committed =
                plan.after.is_none_or(|after| self.activity.reply_predecessor_settled(after));
            if !cancelled && (!committed || self.input_capture_pending(plan.speech)) {
                waiting.push_back((call, plan));
                continue;
            }
            ready = true;
            if cancelled {
                self.answer(Some(call), Answer::ReplyPlan(None));
                continue;
            }
            self.activity.speech_scheduler.resume_after_tools(plan.speech);
            if let Some(message) = plan.spec.new_message.as_ref().filter(|message| {
                message.role == Role::User
                    && message.raw_text_content().is_some_and(|text| !text.trim().is_empty())
            }) {
                self.begin_input_route(plan.speech, message.clone());
                self.input_plans.insert(plan.speech, (call, plan));
                continue;
            }
            self.answer(Some(call), Answer::ReplyPlan(Some(self.plan_reply(plan))));
        }
        self.activity.reply_plans = waiting;
        ready
    }

    /// `speaking` and the start of agent speech (which enables interruption) at the same instant,
    /// once per step.
    fn agent_started_speaking(&mut self, now: Ts, speech: SpeechId) {
        if !self.activity.spoke.insert(speech) {
            return;
        }
        let wall = self.step.wall_secs_at(now);
        // A realtime reply to the user's audio answers it from its first frame.
        let last = self.unanswered_user_speech();
        let stopped = (self.activity.realtime_activity_mut())
            .and_then(|rt| rt.heard.first_frame(speech, now, last));
        if let Some(stopped) = stopped {
            let stopped = self.step.wall_secs_at(stopped);
            if let Some(turn) = self.agent_turn(speech) {
                turn.answers_user_stop(stopped);
            }
        }
        self.agent_turn_speaking(speech, wall);
        self.observe_speech(speech, crate::amd::SpeechObservation::PlayoutAdvanced);
        // The labels arm the AEC warmup at the session's first `speaking` edge with audio output.
        self.set_agent_state(now, AgentState::Speaking);
        let eff = self.activity.audio_recognition.on_start_of_agent_speech(now, now);
        self.apply_recognition_effects(eff);
        self.record_trace(SpeechStep::AgentStartedSpeaking { speech });
    }

    /// The output is the session's, not the speech's: the call goes on, and so does the output.
    fn output_failed(
        &mut self,
        now: Ts,
        speech: SpeechId,
        error: lk_agents_abi::errors::ProviderError,
    ) {
        let source = crate::events::ErrorSource::AudioOutput;
        self.report_error(now, source, true, error.clone(), Some(speech));
        self.session.experts.output_failed(speech);
        if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
            state.output_failed(error);
        }
        self.force_interrupt_speech(now, speech, crate::trace::InterruptCause::OutputFailed);
    }

    pub(crate) fn generation_failed(
        &mut self,
        now: Ts,
        speech: SpeechId,
        error: Box<lk_agents_abi::errors::ProviderError>,
    ) {
        self.activity.tools_in_flight.remove(&speech);
        // Released by the close's edge, or at its interruption: that was its end.
        if self.activity.speech_was_released(speech) {
            self.outliving_reply_ended(speech);
            return;
        }
        self.record_trace(SpeechStep::ReplyFailed {
            speech,
            class: crate::trace::FailureClass::of(&error),
        });
        if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
            // Moved, not formatted: the binding releases a `ProviderError::Host`'s entry.
            state.mark_done(Some(*error));
        }
        self.release_speech(now, speech);
    }

    /// Releases the current speech and moves the state (`thinking` while tools run, else
    /// `listening`). `add_to_chat_ctx=False` keeps the item out of the conversation only.
    #[allow(
        clippy::too_many_arguments,
        reason = "one completed step's inputs, delivered together by the executor"
    )]
    pub(crate) fn step_spoken(
        &mut self,
        now: Ts,
        speech: SpeechId,
        step: u32,
        interrupted: bool,
        has_tool_output: bool,
        tools_running: bool,
        mut item: Option<Box<ChatMessage>>,
    ) {
        if let Some(state) = self.activity.speech_scheduler.speech_mut(speech)
            && let Err(error) = state.mark_generation_done()
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, speech = speech.0, error:% = error; "speech step ended without an active generation");
        }
        self.record_trace(SpeechStep::StepSpoken { speech, step, interrupted });
        // The step's edge is spent: the next step's first frame is a new one.
        self.activity.spoke.remove(&speech);
        // Read off the record kept past the release: a `say` cut by the close's edge reports its
        // step after the edge released it, and is still a `say`'s item.
        let kind =
            self.activity.speech_kind(speech).or(self.activity.speech_scheduler.kind(speech));
        // A realtime reply's first spoken message carries the latency its first frame measured.
        if let Some(e2e) =
            self.activity.realtime_activity_mut().and_then(|rt| rt.heard.spoken(speech))
            && let Some(msg) = item.as_mut()
        {
            msg.metrics.e2e_latency = Some(e2e.as_secs_f64());
        }
        let mut item = item.map(|msg| {
            let source = match kind {
                Some(SpeechKind::Say) => Source::Say { speech },
                Some(
                    SpeechKind::TurnReply
                    | SpeechKind::GenerateReply
                    | SpeechKind::Preemptive
                    | SpeechKind::Realtime,
                )
                | None => Source::Reply { speech, step },
            };
            (ChatItem::Message(*msg), source)
        });
        // A realtime generation moves the agent's state before it adds the messages; the pipeline
        // adds its message first.
        let realtime = kind == Some(SpeechKind::Realtime);
        // Words before a tool call do not count as asking.
        let final_step = !has_tool_output && !tools_running;
        if final_step
            && self.activity.speech_scheduler.add_to_chat_ctx(speech)
            && let Some((ChatItem::Message(message), _)) = &item
            && message.role == Role::Assistant
            && message.raw_text_content().is_some_and(|words| !words.trim().is_empty())
        {
            self.session.experts.spoken_prompt(speech, message);
        }
        if !realtime {
            self.commit_spoken(speech, item.take(), !interrupted && final_step);
        }
        self.activity.speech_scheduler.spoken(speech, now);
        // A blocked current speech's step ending is what a pause from inside its tool waits on.
        self.settle_scheduling_pause();
        // The state moves on the speech's interruption, not the step's; a filler ending inside
        // another speech's tool span goes back to `thinking` (listening would arm the away timer).
        let speech_interrupted =
            self.activity.speech_scheduler.speech(speech).is_some_and(|s| s.interrupted());
        let eos = EndOfSpeech {
            interrupted: speech_interrupted,
            has_tool_output,
            tools_running: tools_running || self.tools_running_elsewhere(speech),
            speaking: self.session.states.agent_state() == AgentState::Speaking,
            interruption_enabled: self
                .session
                .config
                .effective
                .turn
                .interruption
                .detection_enabled(),
        };
        self.apply_end_of_speech(now, eos);
        self.commit_spoken(speech, item, !interrupted && final_step);
        if final_step || interrupted {
            self.session
                .experts
                .presentation_ended(speech, interrupted || kind == Some(SpeechKind::TurnReply));
            self.local_input_presentation_ended(speech);
        }
    }

    /// A step's words: into the record, or only told to the handle under `add_to_chat_ctx=False`.
    fn commit_spoken(
        &mut self,
        speech: SpeechId,
        item: Option<(ChatItem, Source)>,
        complete: bool,
    ) {
        let Some((item, source)) = item else { return };
        if self.activity.speech_scheduler.add_to_chat_ctx(speech) {
            let mut presents = Vec::new();
            if complete
                && let Some(message) = item.as_message()
                && !message.interrupted
                && message.role == Role::Assistant
                && message.raw_text_content().is_some_and(|words| !words.trim().is_empty())
            {
                for request in self.session.experts.delivered(speech) {
                    self.presenting_local_input(speech, request.request_id.clone());
                    if let Some(reference) = self.session.experts.reference(&request) {
                        presents.push(reference.clone());
                    }
                }
                presents.extend(self.local_input_presented(speech, &message.id));
                presents.sort();
                presents.dedup();
            }
            self.commit_presenting(item, source, Visibility::Both, presents);
        } else if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
            state.item_added(&item);
            self.observe_reply_item(speech, &item);
        }
    }

    fn apply_end_of_speech(&mut self, now: Ts, eos: EndOfSpeech) {
        let state = if !eos.interrupted && eos.has_tool_output {
            AgentState::Thinking
        } else if eos.speaking {
            if !eos.interrupted && eos.tools_running {
                AgentState::Thinking
            } else {
                AgentState::Listening
            }
        } else {
            return;
        };
        self.set_agent_state(now, state);
        let eff = self.activity.audio_recognition.on_end_of_agent_speech(now, now);
        self.apply_recognition_effects(eff);
        if eos.interruption_enabled {
            self.session.by_audio_activity = true;
        }
    }

    pub(crate) fn finish_reply(
        &mut self,
        now: Ts,
        speech: SpeechId,
        outcome: GenTurnOutcome,
        interrupted: bool,
    ) {
        // Already released by the close's hard edge, or at its interruption while its tools ran:
        // a second terminal would be a second end.
        if self.activity.speech_was_released(speech) {
            self.outliving_reply_ended(speech);
            return;
        }
        self.record_trace(SpeechStep::ReplyFinished {
            speech,
            text: outcome.forwarded_text.clone(),
            interrupted,
        });
        if let Some(state) = self.activity.speech_scheduler.speech(speech) {
            self.record_trace(SpeechStep::ItemsRecorded { speech, ids: state.item_ids().to_vec() });
        }
        // `speaking` belongs to the current speech: releasing another must not drop the agent out
        // of `speaking` while the current one plays.
        let was_current = self.activity.speech_scheduler.current_speech() == Some(speech);
        let eos = EndOfSpeech {
            interrupted,
            has_tool_output: false,
            tools_running: false,
            speaking: was_current && self.session.states.agent_state() == AgentState::Speaking,
            interruption_enabled: self
                .session
                .config
                .effective
                .turn
                .interruption
                .detection_enabled(),
        };
        self.apply_end_of_speech(now, eos);

        self.release_speech(now, speech);
    }

    pub(crate) fn release_speech(&mut self, now: Ts, speech: SpeechId) {
        let scheduler = &self.activity.speech_scheduler;
        let retry = scheduler.kind(speech) == Some(SpeechKind::TurnReply)
            || scheduler.speech(speech).is_some_and(|s| s.interrupted());
        self.session.experts.presentation_ended(speech, retry);
        self.local_input_presentation_ended(speech);
        let s = &mut self.session;
        let (requests, usage, mut run) = (&mut s.requests, &mut s.usage, s.runs.usage());
        requests.retain(|(of, _), unmeasured| {
            if *of == speech {
                for request in unmeasured.drain(..) {
                    usage.finish(request, false);
                    if let Some(run) = run.as_deref_mut() {
                        run.finish(request, false);
                    }
                }
            }
            *of != speech
        });
        self.activity.spoke.remove(&speech);
        self.activity.launching.remove(&speech);
        if let Some(rt) = self.activity.realtime_activity_mut() {
            rt.heard.spoken(speech);
        }
        // A finished paused speech drops the pause and resumes the sink, current or not: the
        // release at authorization can miss a pause taken in the same instant.
        self.release_paused_speech(speech);
        self.activity.cut_by_person.remove(&speech);
        // A reply outliving its speech keeps its run: its tools' results still land.
        if !self.activity.outliving_tools.contains(&speech) {
            self.release_reply_run(speech);
        }
        // A close answers still-running blocking tools with the closing error before the
        // speech's own `SpeechDone`, and cancels their bodies: nothing would hear their end.
        if self.session.closing.is_some()
            && self.activity.speech_scheduler.contains(speech)
            && self.activity.tools.live(speech).next().is_some()
            && self.session.close_phase() != Some(ClosePhase::Closed)
        {
            self.end_live_tools(now, speech);
            if self.activity.speech_scheduler.contains(speech) {
                self.record_effect(crate::agent_session::effects::VoiceEffect::CancelSpeech(
                    speech,
                ));
            }
        }
        if let Some(state) = self.activity.speech_scheduler.speech_mut(speech) {
            state.mark_done(None);
            let view = state.view();
            let (outcome, error) = (view.outcome(), view.error().cloned());
            self.agent_turn_done(speech, outcome, error.clone());
            self.publish_event(SessionEvent::SpeechDone { speech, outcome });
            let interrupted = outcome == crate::events::SpeechOutcome::Interrupted;
            let failed = outcome == crate::events::SpeechOutcome::Failed;
            self.observe_speech(
                speech,
                crate::amd::SpeechObservation::Done { interrupted, failed },
            );
            self.run_speech_ended(speech, error);
        }
        self.tool_reply_done(speech);
        self.fillers_speech_ended(speech);
        // History keeps its entry: a call and output can land after the speech is done.
        self.activity.speech_history.finish(speech);
        self.storage_speech_released(now, speech);
        self.speech_finished(now, speech);
        self.voice_task_speech_released(now, speech);
        // A gated realtime reply's tools leave the server once its speech is done: a reply with
        // no tool call ends with no player report.
        self.realtime_response_closed(speech);
        // A realtime session swapped meanwhile gets its frame once what it cut is released.
        self.realtime_replay(now, Some(speech));
    }

    fn release_reply_run(&mut self, speech: SpeechId) {
        for (request, answer) in self.activity.reply_released(speech) {
            self.answer(Some(request), answer);
        }
        self.activity.tools.dropped.retain(|(s, _), _| *s != speech);
    }

    /// A reply the person cut whose words are out and whose tools still run is done now, and the
    /// floor is free: the person is not held for a tool. Its reply run stays, so a result that
    /// lands later commits (with no follow-up). Application tools are not subject to generation's
    /// interruption watchdog; session shutdown owns their bounded cleanup. Not
    /// while a VoiceTask awaits the speech. With storage, only persistence waits: the turn keeps
    /// its hold on the partition and commits in turn order.
    pub(crate) fn release_to_running_tools(&mut self, now: Ts, speech: SpeechId) {
        let running = self.activity.tools_in_flight.contains(&speech)
            || self.activity.tools.live(speech).next().is_some();
        let in_tools = self.activity.cut_by_person.contains(&speech)
            && running
            && !self.activity.is_realtime_speech(speech)
            && self.activity.speech_scheduler.contains(speech)
            && !self.activity.voice_tasks.awaits(speech);
        if !in_tools {
            return;
        }
        self.activity.outliving_tools.insert(speech);
        self.record_trace(SpeechStep::ReleasedToTools { speech });
        self.release_speech(now, speech);
    }

    /// The end of a reply released at its interruption: its run and watchdog go too.
    pub(crate) fn outliving_reply_ended(&mut self, speech: SpeechId) {
        if !self.activity.outliving_tools.remove(&speech) {
            return;
        }
        if self.clear_deadline_if_set(Timer::InterruptionTimeout(speech)) {
            self.record_trace(SpeechStep::WatchdogCleared { speech });
        }
        self.activity.tools_in_flight.remove(&speech);
        self.release_reply_run(speech);
    }

    /// The one door for agent-state writes.
    pub(crate) fn set_agent_state(&mut self, now: Ts, next: AgentState) -> Option<AgentState> {
        let audio_output_ready = self
            .activity
            .speech_scheduler
            .current_speech()
            .map(|speech| self.speech_outputs(speech))
            .unwrap_or(&self.session.outputs)
            .plays_audio();
        let (old, deadline) = self.session.update_agent_state(now, next, audio_output_ready);
        if let Some(old) = old {
            self.agent_state_span_event(old, next);
            self.publish_event(SessionEvent::AgentStateChanged { old, new: next });
        }
        if let Some(at) = deadline {
            self.set_deadline(Timer::AecWarmup, at);
        }
        old
    }
}

fn mode_metadata(mode: &str) -> lk_agents_abi::metrics::base::Metadata {
    lk_agents_abi::metrics::base::Metadata {
        model_name: Some("unknown".to_owned()),
        model_provider: Some(mode.to_owned()),
    }
}

#[cfg(test)]
#[path = "speech_tests.rs"]
mod tests;
