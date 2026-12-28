use lk_agents_abi::FunctionCall;
use lk_agents_voice::{
    agent_session::machine::activity::scheduling::{SpeechId, SpeechKind},
    events::{SessionEvent, SpeechOutcome, ToolEndStatus, ToolLifecycle},
    trace::Step,
};

use crate::{
    input::Input,
    record::{
        Answer, Breach, Detail, Handle, Host, Id, Kind, Observed, Phase, Recording, Sink, Tag,
        Task, TaskEnd,
    },
};

// Hand-written recordings for the rules' examples and counterexamples. They use the production
// types a real recording holds, so a rule cannot tell them apart; only `rules/` uses this.

/// Builds a `Recording` fact by fact; the order of the calls is the order of occurrence.
#[derive(Default)]
pub struct Authored {
    recording: Recording,
    seq: u64,
    later_ms: u64,
    /// The instant of the last stamp: what `journal_at_once` stamps again.
    last_ms: u64,
}

impl Authored {
    pub fn new() -> Self {
        Self::default()
    }

    fn next(&mut self) -> Observed {
        self.seq += 1;
        self.last_ms = self.seq + self.later_ms;
        Observed::at(self.seq, self.last_ms)
    }

    pub fn host(mut self, event: Host) -> Self {
        let at = self.next();
        self.recording.record_host(at, event);
        self
    }

    /// The host received this session event.
    pub fn session(self, event: SessionEvent) -> Self {
        self.host(Host::Session(event))
    }

    /// The host was told a speech exists, and the speech opens in the run's own history so a
    /// `Ref<Speech>` resolves to it.
    pub fn speech_created(mut self, speech: u64, kind: SpeechKind) -> Self {
        let at = self.next();
        let user_initiated = matches!(kind, SpeechKind::Say | SpeechKind::GenerateReply);
        self.recording.open(
            at,
            Kind::Speech,
            Id::Speech(SpeechId(speech)),
            Detail::Speech { kind, user_initiated },
        );
        self.session(SessionEvent::SpeechCreated { speech: SpeechId(speech), kind, user_initiated })
    }

    pub fn speech_done(self, speech: u64, outcome: SpeechOutcome) -> Self {
        self.session(SessionEvent::SpeechDone { speech: SpeechId(speech), outcome })
    }

    pub fn tool_started(self, call_id: &str) -> Self {
        self.session(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Started {
            call: FunctionCall {
                id: format!("item_{call_id}"),
                call_id: call_id.into(),
                arguments: "{}".into(),
                name: "lookup".into(),
                created_at: std::time::UNIX_EPOCH,
                extra: Default::default(),
                group_id: None,
            },
        }))
    }

    pub fn tool_ended(self, call_id: &str, status: ToolEndStatus) -> Self {
        self.session(SessionEvent::ToolExecutionUpdated(ToolLifecycle::Ended {
            id: format!("item_{call_id}"),
            call_id: call_id.into(),
            message: None,
            status,
        }))
    }

    /// The legs' retry budgets the session was built with.
    pub fn conn(mut self, conn: crate::drive::ConnSetup, chunked_tts: bool) -> Self {
        self.recording.set_conn(conn, chunked_tts);
        self
    }

    pub fn journal(mut self, step: Step) -> Self {
        let at = self.next();
        self.recording.record_journal(at, step);
        self
    }

    /// As [`Self::journal`], in the same instant as the fact before it.
    pub fn journal_at_once(mut self, step: Step) -> Self {
        self.seq += 1;
        let at = Observed::at(self.seq, self.last_ms);
        self.recording.record_journal(at, step);
        self
    }

    /// A speech handle as the public API would report it. A handle that is already done is
    /// stamped `done_since` here, because a rule that measures how long it has been done needs
    /// one.
    pub fn speech(mut self, speech: u64, mut handle: Handle) -> Self {
        if handle.done && handle.done_since.is_none() {
            handle.done_since = Some(self.next());
        }
        self.recording.record_handle(speech, handle);
        self
    }

    /// Open a resource of this kind, returning the builder. Its index is the next of its kind,
    /// exactly as in a real run, so the `nth` a rule reads is predictable from the call order.
    pub fn opens(mut self, kind: Kind, detail: Detail) -> Self {
        let at = self.next();
        let nth = self.recording.live().opened(kind);
        self.recording.open(at, kind, Id::Slot(nth), detail);
        self
    }

    /// One model request the driver planned for `speech`.
    pub fn chat(self, speech: u64) -> Self {
        self.opens(
            Kind::Chat,
            Detail::Chat {
                ctx_ids: vec![],
                speech: Some(speech),
                tools: vec![],
                input_candidates: None,
                messages: vec![],
            },
        )
    }

    /// One tool body the runner was handed, for `speech`.
    pub fn tool_call(self, call_id: &str, speech: u64) -> Self {
        self.opens(
            Kind::Tool,
            Detail::Tool {
                invocation_id: "authored".into(),
                operation: 0,
                item_id: format!("item_{call_id}"),
                call_id: call_id.into(),
                name: "lookup".into(),
                speech,
            },
        )
    }

    /// One synthesis stream.
    pub fn tts(self) -> Self {
        self.opens(Kind::Tts, Detail::None)
    }

    /// The case attached an output instance.
    pub fn output(self, audio: bool) -> Self {
        self.opens(Kind::Output, Detail::Output { audio })
    }

    /// A physical attachment callback on an output object.
    pub fn output_attachment(mut self, output: u32, attached: bool) -> Self {
        let at = self.next();
        self.recording.record_output_attachment(at, output, attached);
        self
    }

    /// The driver closed this resource.
    pub fn closed(mut self, kind: Kind, nth: u32) -> Self {
        let at = self.next();
        self.recording.close(at, kind, nth);
        self
    }

    pub fn sink(mut self, sink: Sink) -> Self {
        let at = self.next();
        self.recording.record_sink(at, sink);
        self
    }

    /// The avatar worker's runner did this, at `ms` of the session clock.
    pub fn avatar_at(mut self, ms: u64, step: crate::record::AvatarStep) -> Self {
        self.seq += 1;
        self.recording.record_avatar(Observed::at(self.seq, ms), step);
        self
    }

    /// The session opened `agent`'s `node`.
    pub fn node(mut self, agent: &str, node: crate::record::NodeUse) -> Self {
        let at = self.next();
        self.recording.record_node(at, agent.into(), node);
        self
    }

    /// One chunk of audio the n-th synthesis stream produced.
    pub fn produced(mut self, tts: u32, chunk: u16, text: &str) -> Self {
        let at = self.next();
        self.recording.record_produced(at, tts, chunk, text.into(), Vec::new());
        self
    }

    /// One chunk of audio the n-th synthesis stream produced, with the words it stamped.
    pub fn stamped(mut self, tts: u32, chunk: u16, text: &str, stamps: &[(&str, f64)]) -> Self {
        let at = self.next();
        let stamps = stamps.iter().map(|(w, t)| ((*w).to_owned(), *t)).collect();
        self.recording.record_produced(at, tts, chunk, text.into(), stamps);
        self
    }

    /// How the session's transcript path was built.
    pub fn transcript(mut self, transcript: crate::record::TranscriptSetup) -> Self {
        self.recording.set_transcript(transcript);
        self
    }

    /// The n-th synthesis stream's voice produces its first audio `after_ms` from now.
    pub fn first_audio_due(mut self, nth: u32, after_ms: u64) -> Self {
        let at = self.next();
        self.recording.record_first_audio_due(nth, at.at_ms + after_ms);
        self
    }

    /// The product was handed the first audio of the n-th source of `kind`.
    pub fn delivered(mut self, kind: Kind, nth: u32) -> Self {
        let at = self.next();
        self.recording.record_delivered(at, kind, nth);
        self
    }

    /// One frame the driver pushed to the n-th stream of a provider kind, decoded to its sources.
    pub fn forwarded(mut self, kind: Kind, nth: u32, tags: Vec<Tag>) -> Self {
        let at = self.next();
        self.recording.record_forwarded(at, kind, nth, tags);
        self
    }

    /// The case sent this input, and it was taken.
    pub fn sent(self, input: Input) -> Self {
        self.attempted(input, true)
    }

    /// The case sent this input, it was taken, and it opened these resources.
    ///
    /// They share the input's stamp, as a real run records them. A rule pairs a resource with its
    /// caller on that equality, so stamping them apart would test a run that cannot happen.
    pub fn sent_opening(mut self, input: Input, opens: &[(Kind, Detail)]) -> Self {
        let at = self.next();
        self.recording.record_applied(at, input, true);
        for (kind, detail) in opens {
            let nth = self.recording.live().opened(*kind);
            self.recording.open(at, *kind, Id::Slot(nth), detail.clone());
        }
        self
    }

    /// The case sent this input and the receiver refused it.
    pub fn refused(self, input: Input) -> Self {
        self.attempted(input, false)
    }

    fn attempted(mut self, input: Input, accepted: bool) -> Self {
        let at = self.next();
        self.recording.record_applied(at, input, accepted);
        self
    }

    /// Developer code made this API call and is awaiting what it returns.
    pub fn api_call(self, input: Input) -> Self {
        self.sent_opening(input, &[(Kind::Answer, Detail::None)])
    }

    /// The most recent API call returned this.
    pub fn returns(self, value: Answer) -> Self {
        let call = self.recording.live().opened(Kind::Answer).saturating_sub(1);
        self.result(call, value)
    }

    /// The driver answered the n-th call it owed.
    pub fn result(mut self, answer: u32, result: Answer) -> Self {
        let at = self.next();
        self.recording.record_result(at, answer, result);
        self
    }

    /// The runner applied one more input: an `Advance`, because a rule's "one input of grace"
    /// counts only inputs that yield to the executor.
    pub fn then_act(self) -> Self {
        self.sent(Input::Advance { ms: crate::input::Millis(1) })
    }

    /// The test had answered everything the driver was waiting on.
    pub fn everything_answered(mut self) -> Self {
        let at = self.next();
        self.recording.enter_phase(Phase::Settling);
        self.recording.mark_settling(at);
        self
    }

    pub fn driver_finished(mut self) -> Self {
        self.recording.enter_phase(Phase::Closed);
        self.recording.set_driver_finished(true);
        self
    }

    /// The session's resource table still held this one when the run last looked.
    pub fn resource_left(mut self, id: u64, kind: &'static str) -> Self {
        let mut left = self.recording.resources_left().to_vec();
        left.push((lk_agents_abi::resources::ResourceId(id), kind));
        self.recording.set_resources_left(left);
        self
    }

    /// The run stopped the session for working without bound at one instant.
    pub fn livelocked(mut self, detail: &str) -> Self {
        self.recording.set_livelock(detail.to_owned());
        self
    }

    pub fn driver_panicked(mut self, panic: &str) -> Self {
        self.recording.set_driver_panic(panic.to_owned());
        self.driver_finished()
    }

    /// The session spawned a task here, which the run's join found ended this way.
    #[track_caller]
    pub fn task(mut self, end: TaskEnd) -> Self {
        let spawned = self.next();
        let site = std::panic::Location::caller();
        self.recording.record_task(Task { spawned, site, end });
        self
    }

    /// The body of tool call `call_id` refused the host's cancellation.
    pub fn cancel_refused(mut self, call_id: &str) -> Self {
        let at = self.next();
        self.recording.record_cancel_refused(at, call_id.to_owned());
        self
    }

    /// The session's close cancelled its task `name` at the cleanup bound.
    pub fn late_task(mut self, name: &str) -> Self {
        let at = self.next();
        self.recording.record_late_tasks(at, vec![name.to_owned()]);
        self
    }

    /// The framework reported a failed attempt to a fake provider.
    pub fn provider_failed(mut self, kind: Kind, recoverable: bool) -> Self {
        let at = self.next();
        self.recording.record_provider_failed(at, kind, recoverable);
        self
    }

    /// The n-th recognition stream took a report and handed its reader `emitted`.
    pub fn recognised(
        mut self,
        stt: u32,
        report: crate::record::SttReport,
        emitted: Vec<crate::record::Recognised>,
    ) -> Self {
        let at = self.next();
        self.recording.record_recognition(at, stt, report, emitted);
        self
    }

    /// The n-th realtime socket's server refused a frame, or answered from the wrong state.
    pub fn breach(mut self, socket: u32, breach: Breach) -> Self {
        let at = self.next();
        self.recording.record_breach(at, socket, breach);
        self
    }

    /// The session sent realtime socket 0 this command.
    pub fn rt_sent(mut self, sent: crate::record::RtSent) -> Self {
        let at = self.next();
        self.recording.record_rt_sent(at, 0, sent);
        self
    }

    /// The session asked realtime socket 0 for a response, with these per-response instructions.
    pub fn rt_response(self, req_id: &str, instructions: Option<&str>) -> Self {
        self.rt_sent(crate::record::RtSent::Response {
            req_id: req_id.into(),
            instructions: instructions.map(str::to_owned),
        })
    }

    /// The session dispatched request `req_id` for `speech` (its journal's `Requested`), and
    /// realtime socket 0 received it with these per-response instructions.
    pub fn rt_request(self, req_id: &str, speech: u64, instructions: Option<&str>) -> Self {
        use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
        use lk_agents_voice::trace::RealtimeStep;
        let requested =
            RealtimeStep::Requested { req_id: req_id.into(), speech: Some(SpeechId(speech)) };
        self.journal(Step::Realtime(requested)).rt_response(req_id, instructions)
    }

    /// The session reported to run `run` that `speech` replies to `turn` (`ReplyCreated`).
    pub fn reply_created(self, run: u64, turn: u64, speech: u64) -> Self {
        use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
        use lk_agents_voice::audio_recognition::TurnId;
        let created = lk_agents_voice::amd::AmdObservation::ReplyCreated {
            turn: TurnId(turn),
            speech: SpeechId(speech),
        };
        self.amd(run, created)
    }

    /// Run 1 detaches while `turn` is in its customer hook, settling it with `category`, and the
    /// session makes `speech` its reply in the instant the hook returns.
    pub fn settled_in_hook(
        self,
        turn: u64,
        category: crate::input::AmdVerdict,
        speech: u64,
    ) -> Self {
        use lk_agents_voice::agent_session::{HookId, HookKind};
        use lk_agents_voice::amd::{AmdObservation, AmdRunId};
        use lk_agents_voice::audio_recognition::TurnId;
        use lk_agents_voice::trace::{HandoffStep, HookEnd, SpeechStep};
        let (hook, kind) = (HookId(turn), HookKind::OnUserTurnCompleted);
        let turn = Some(TurnId(turn));
        self.journal(Step::Handoff(HandoffStep::HookIssued {
            hook,
            kind,
            agent: None,
            speech: None,
            turn,
        }))
        .sent(Input::AmdDetach { category, forbid: false })
        .amd(1, AmdObservation::Detached { run: AmdRunId(1) })
        .journal(Step::Handoff(HandoffStep::HookFinished {
            hook,
            kind,
            how: HookEnd::Returned { edits: 0 },
        }))
        .journal_at_once(Step::Speech(SpeechStep::ReplyCreated { speech: SpeechId(speech) }))
    }

    /// The person heard `ms` of a realtime generation's audio.
    pub fn heard(mut self, generation: u32, ms: u64) -> Self {
        let at = self.next();
        self.recording.record_heard(at, generation, ms, true);
        self
    }

    /// An SDK object was bound to the room's host loop, or on the core's thread.
    pub fn host_binding(
        mut self,
        object: &'static str,
        thread: crate::fakes::room::Thread,
    ) -> Self {
        let at = self.next();
        self.recording.record_host_binding(at, object, thread);
        self
    }

    /// A room stream handed its reader the failure opening `processor`'s failing span.
    pub fn processor_span(mut self, processor: u64, label: &str) -> Self {
        let at = self.next();
        self.recording.record_processor_span(at, processor, label.to_owned());
        self
    }

    pub fn storage(mut self, step: crate::record::StorageStep) -> Self {
        let at = self.next();
        self.recording.record_storage(at, step);
        self
    }

    /// A realtime socket's server held these messages as its connection closed.
    pub fn held(mut self, socket: u32, items: Vec<(u32, u64)>) -> Self {
        let at = self.next();
        self.recording.record_held(at, socket, items);
        self
    }

    /// As [`Self::breach`], in the same instant as the fact before it.
    pub fn breach_at_once(mut self, socket: u32, breach: Breach) -> Self {
        let at = Observed::at(self.seq + 1, self.seq + self.later_ms);
        self.seq += 1;
        self.recording.record_breach(at, socket, breach);
        self
    }

    /// A fact about the remote peer or a remote tool body.
    pub fn remote(mut self, step: crate::record::RemoteStep) -> Self {
        let at = self.next();
        self.recording.record_remote(at, step);
        self
    }

    /// Virtual time passes with nothing else observed.
    pub fn later(mut self, ms: u64) -> Self {
        self.later_ms += ms;
        self
    }

    /// The AMD run `run` observed this.
    pub fn amd(mut self, run: u64, observation: lk_agents_voice::amd::AmdObservation) -> Self {
        let at = self.next();
        self.recording.record_amd(at, lk_agents_voice::amd::AmdRunId(run), observation);
        self
    }

    /// AMD's executor attached run `run` (`Input::AmdEnter`).
    pub fn amd_entered(mut self, run: u64) -> Self {
        let at = self.next();
        self.recording.record_amd_entered(at, Ok(lk_agents_voice::amd::AmdRunId(run)));
        self
    }

    /// The session took this answer from AMD's executor.
    pub fn amd_answer(mut self, answer: lk_agents_voice::amd::AmdAnswer) -> Self {
        let at = self.next();
        self.recording.record_amd_answer(at, answer);
        self
    }

    /// Run `run` handed the host this event.
    pub fn amd_event(mut self, run: u64, event: lk_agents_voice::amd::events::AmdEvent) -> Self {
        let at = self.next();
        self.recording.record_amd_event(at, lk_agents_voice::amd::AmdRunId(run), event);
        self
    }

    /// Run `run`'s `execute()` returned this.
    pub fn amd_returned(
        mut self,
        run: u64,
        outcome: lk_agents_voice::amd::events::Outcome,
    ) -> Self {
        let at = self.next();
        self.recording.record_amd_outcome(at, lk_agents_voice::amd::AmdRunId(run), outcome);
        self
    }

    /// The executor journalled this step.
    pub fn amd_step(self, step: lk_agents_voice::trace::AmdStep) -> Self {
        self.journal(Step::Amd(step))
    }

    /// AMD's executor asked a fake model: a classification (prompt, `state`, then `words`), a
    /// menu extraction of `words`, or a decision model's choice.
    pub fn amd_asked(
        self,
        kind: crate::record::amd_run::AskKind,
        state: &str,
        words: &str,
    ) -> Self {
        use crate::record::amd::RequestMessage;
        use crate::record::amd_run::{AskKind, Asked};
        let message =
            |role, text: &str| RequestMessage { id: "item".into(), role, text: text.into() };
        let (messages, input) = match kind {
            AskKind::Classify => (
                vec![
                    message(lk_agents_abi::Role::System, "Classify the call participant"),
                    message(lk_agents_abi::Role::System, state),
                    message(lk_agents_abi::Role::User, words),
                ],
                None,
            ),
            AskKind::Menu => (
                vec![
                    message(lk_agents_abi::Role::System, "Extract observed IVR menu"),
                    message(lk_agents_abi::Role::User, words),
                ],
                None,
            ),
            AskKind::Choice => {
                (Vec::new(), Some(format!("Request: {state}\nTranscript:\nuser: {words}")))
            }
        };
        let asked = Asked {
            kind,
            messages,
            tools: if kind == AskKind::Choice { vec![] } else { vec!["record_result".into()] },
            required: kind != AskKind::Choice,
            tagged: false,
            input,
            // A decision model's choice offers every category.
            options: match kind {
                AskKind::Choice => (lk_agents_voice::amd::events::Category::ALL.iter())
                    .map(|c| c.as_str().to_owned())
                    .collect(),
                AskKind::Classify | AskKind::Menu => Vec::new(),
            },
        };
        self.opens(Kind::AmdAsk, Detail::AmdAsk(Box::new(asked)))
    }

    /// The case answered ask `ask` with `says`; `accepted` when the model call still took it.
    pub fn amd_said(mut self, ask: u32, says: crate::input::AmdSays, accepted: bool) -> Self {
        let at = self.next();
        self.recording.record_amd_reply(crate::record::amd_run::Reply { at, ask, says, accepted });
        self
    }

    /// The session committed `turn` for a reply with these words: the end of turn, the host's
    /// `UserTurnCompleted`, its user item (`user_<turn>`) and, under a gate, its `AmdTurn`.
    pub fn user_turn(self, run: Option<u64>, turn: u64, words: &str) -> Self {
        self.user_turn_unsaved(run, turn, words).user_item(turn, words)
    }

    /// The turn's user item, `user_<turn>`, as the session saves it.
    pub fn user_item(self, turn: u64, words: &str) -> Self {
        use lk_agents_voice::audio_recognition::TurnId;
        self.session(SessionEvent::ConversationItemAdded {
            item: Box::new(lk_agents_abi::ChatItem::Message(lk_agents_abi::ChatMessage::text(
                format!("user_{turn}"),
                lk_agents_abi::Role::User,
                words,
                std::time::UNIX_EPOCH,
            ))),
            agent: "agent".into(),
            source: lk_agents_voice::agent::Source::UserTurn { turn: TurnId(turn) },
            visibility: lk_agents_voice::agent::Visibility::Both,
            presents: Vec::new(),
        })
    }

    /// As [`Self::user_turn`], with no user item saved.
    pub fn user_turn_unsaved(mut self, run: Option<u64>, turn: u64, words: &str) -> Self {
        use lk_agents_voice::audio_recognition::{TurnId, UserTurnCommitVerdict};
        use lk_agents_voice::trace::TurnStep;
        self = self.journal(Step::Turn(TurnStep::EndOfTurn {
            transcript: words.into(),
            verdict: UserTurnCommitVerdict::Reply,
            committed: true,
        }));
        self = self.session(SessionEvent::UserTurnCompleted(
            lk_agents_voice::events::UserTurnCompletedEvent {
                turn: TurnId(turn),
                new_transcript: words.into(),
                transcript_confidence: 1.0,
            },
        ));
        if let Some(run) = run {
            self = self.opens(Kind::AmdTurn, Detail::AmdTurn { run, turn });
            self = self.amd(
                run,
                lk_agents_voice::amd::AmdObservation::TurnCommitted {
                    turn: TurnId(turn),
                    transcript: words.into(),
                    eot_delay: None,
                    skip_reply: false,
                    bound: true,
                    speaking: false,
                    agent: "agent".into(),
                    at: lk_agents_abi::Ts::ZERO,
                },
            );
        }
        self
    }

    /// A model request for `speech` answering the user item `user_<turn>` (with `words`), with
    /// `extra` system messages after it and these tools.
    pub fn request(
        self,
        speech: u64,
        turn: u64,
        words: &str,
        extra: &[&str],
        tools: &[&str],
    ) -> Self {
        use crate::record::amd::RequestMessage;
        let mut messages = vec![
            RequestMessage {
                id: "prompt".into(),
                role: lk_agents_abi::Role::System,
                text: "Be brief.".into(),
            },
            RequestMessage {
                id: format!("user_{turn}"),
                role: lk_agents_abi::Role::User,
                text: words.into(),
            },
        ];
        messages.extend(extra.iter().map(|text| RequestMessage {
            id: "turn_instructions".into(),
            role: lk_agents_abi::Role::System,
            text: (*text).into(),
        }));
        self.opens(
            Kind::Chat,
            Detail::Chat {
                ctx_ids: messages.iter().map(|m| m.id.clone()).collect(),
                speech: Some(speech),
                tools: tools.iter().map(|t| (*t).to_string()).collect(),
                input_candidates: None,
                messages,
            },
        )
    }

    /// The speech's audio reached the sink.
    pub fn pushed(self, speech: u64) -> Self {
        use lk_agents_voice::trace::{PlayoutStep, SinkCall};
        self.journal(Step::Playout(PlayoutStep::SinkCalled {
            speech: Some(SpeechId(speech)),
            call: SinkCall::Push { frames: 1 },
        }))
    }

    pub fn done(mut self) -> Recording {
        self.recording.set_now(Observed::at(self.seq + 1, self.seq + 1 + self.later_ms));
        self.recording
    }
}

/// An `amd_prediction` for a hand-written recording.
pub fn amd_prediction(
    turn_id: u64,
    category: lk_agents_voice::amd::events::Category,
    stage: lk_agents_voice::amd::events::Stage,
    reason: lk_agents_voice::amd::events::AmdReason,
) -> lk_agents_voice::amd::events::Prediction {
    lk_agents_voice::amd::events::Prediction {
        turn_id,
        category,
        stage,
        reason,
        transcript: "hello".into(),
        speech_duration: std::time::Duration::from_millis(300),
        delay: std::time::Duration::from_millis(200),
        inference_duration: None,
    }
}

/// An `amd_completed` outcome for a hand-written recording.
pub fn amd_outcome(
    category: lk_agents_voice::amd::events::Stage,
    reason: lk_agents_voice::amd::events::AmdReason,
    voicemail_message_played: bool,
) -> lk_agents_voice::amd::events::Outcome {
    lk_agents_voice::amd::events::Outcome {
        category,
        reason,
        voicemail_message_played,
        last_prediction: None,
    }
}

/// The executor's `Predicted` step for a hand-written recording.
#[allow(clippy::too_many_arguments, reason = "one argument per journalled field")]
pub fn amd_predicted(
    run: u64,
    turn: u64,
    turn_id: u64,
    source_req: Option<u64>,
    raw: Option<lk_agents_voice::amd::events::Category>,
    category: lk_agents_voice::amd::events::Category,
    stage: lk_agents_voice::amd::events::Stage,
    reason: lk_agents_voice::amd::events::AmdReason,
    likely_human: bool,
) -> lk_agents_voice::trace::AmdStep {
    lk_agents_voice::trace::AmdStep::Predicted {
        run: lk_agents_voice::amd::AmdRunId(run),
        turn: lk_agents_voice::audio_recognition::TurnId(turn),
        turn_id,
        source_req: source_req.map(lk_agents_voice::amd::effects::ReqId),
        raw,
        category,
        stage,
        reason,
        likely_human,
    }
}

/// The executor's `TurnBound` step for a hand-written recording.
pub fn amd_bound(run: u64, turn: u64, turn_id: u64) -> lk_agents_voice::trace::AmdStep {
    lk_agents_voice::trace::AmdStep::TurnBound {
        run: lk_agents_voice::amd::AmdRunId(run),
        turn: lk_agents_voice::audio_recognition::TurnId(turn),
        turn_id,
        has_text: true,
        late_wait: false,
    }
}
