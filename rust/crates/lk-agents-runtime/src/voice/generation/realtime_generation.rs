use super::ReplyExecution;
use crate::voice::generation::forward::{TextLeg, capture, first_text_started_speaking};
use crate::voice::generation::pipeline_reply::{Finished, StepOutcome, finish_step_with};
use crate::voice::generation::playout::{
    Next, Segment, end_unvoiced, first_frame, perform_audio_forwarding,
};
use crate::voice::generation::tools::{ToolStep, run_tools};
use crate::voice::session::SessionShared;
use crate::voice::session::Tx;
use crate::voice::speech_handle::SpeechHandle;
use lk_agents_abi::llm::realtime as rt;
use lk_agents_abi::llm::realtime::Event;
use lk_agents_abi::voice::io::TranscriptionOutput;
use lk_agents_voice::agent_session::DriverError;
use lk_agents_voice::agent_session::machine::activity::realtime::RealtimeWake;
use lk_agents_voice::generation::effects::RealtimeGenerationEffect;
use lk_agents_voice::generation::machine::realtime_generation::{
    RealtimeGeneration, RealtimeGenerationControl, RealtimeGenerationObservation, unheard_messages,
};
use lk_agents_voice::generation::{GenEvent, TurnAccumulator, TurnStats};
use lk_agents_voice::tool_executor::StepNext;
use lk_agents_voice::trace::GenerationStep;
use lk_agents_voice::transcription::SegmentText;
use std::sync::Arc;
use tokio::sync::mpsc;

/// A realtime speech's end of the socket's events, which the runtime routes to it by speech
/// (`Effect::RealtimePlayer`). The step that plays a generation owns it; it outlives the step,
/// because a tool follow-up arrives on it.
pub(crate) type RealtimePlayer = mpsc::Receiver<Event>;

pub use lk_agents_voice::generation::machine::realtime_generation::PLAYER_CAPACITY;

use crate::telemetry;
use lk_agents_abi::metrics::base::RealtimeModelMetrics;

/// `_realtime_generation_task`: one step of a realtime reply. Each `MessageDone` is a boundary;
/// the speech ends when its last frame has played.
pub(crate) async fn realtime_generation_task(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    ctx: &ReplyExecution,
    events: &mut RealtimePlayer,
    wake: &Tx,
    speeches: &crate::voice::SpeechTasks,
) -> Result<StepOutcome, DriverError> {
    // Per-step authorization: keeps a server turn from talking over a `say()` or a newer speech.
    let authorized = tokio::select! {
        biased;
        () = handle.wait_for_interrupted() => false,
        () = handle.wait_for_step_authorized(ctx.plan.step) => true,
    };
    if !authorized {
        // Interrupted while parked: nothing was heard, so the server's messages are deleted.
        let unheard = unheard_messages(std::iter::from_fn(|| events.try_recv().ok()));
        if !unheard.is_empty() {
            let _ = wake.send(RealtimeWake::Heard { speech: handle.id(), cuts: unheard });
        }
        return Ok(StepOutcome::Released);
    }

    let span = shared.realtime_spans.start(shared, ctx.span);
    let mut acc = TurnAccumulator::new(shared.time.wall(), ctx.plan.user_metrics.clone());
    let mut tools = ToolStep::new(speeches.clone());
    let mut generation = Generation {
        shared,
        handle,
        ctx,
        acc: &mut acc,
        events,
        state: RealtimeGeneration::default(),
        tools: &mut tools,
        text_out: None,
        // A text-only message is voiced by the TTS when one plays into the audio output.
        tts: ctx.resources.tts.clone(),
        voiced: None,
        backlog: std::collections::VecDeque::new(),
        leg: None,
        segment: None,
        text_failed: None,
    };
    loop {
        let nodes = &ctx.resources.output_nodes;
        let Some(mut binding) =
            super::output::OutputBinding::acquire(shared, handle, nodes).await?
        else {
            generation.state.binding_refused();
            break;
        };
        if !binding.activate().await? {
            generation.state.binding_refused();
            break;
        }
        let audio_out = binding.audio();
        generation.text_out = binding.text();
        generation.state.bind(audio_out.is_some());
        let played =
            perform_audio_forwarding(shared, handle, audio_out.as_deref(), &mut generation).await;
        generation.unvoice().await;
        generation.end_message().await;
        if !generation.state.carried_message()
            && let Some(text) = &generation.text_out
        {
            text.flush();
        }
        let text_result = match generation.text_out.as_deref() {
            Some(text) => super::forward::finish_text(text, handle, played.is_err()).await,
            None => Ok(true),
        };
        let text_result = match generation.text_failed.take() {
            Some(error) => Err(error),
            None => text_result,
        };
        binding.text_drained();
        let part = match played {
            Ok(part) => part,
            Err(failed) => {
                if let Some(part) = failed.heard {
                    generation.state.played(part);
                    generation.report_progress();
                }
                return Err(heard_until(&mut generation, wake, handle, failed.error));
            }
        };
        let delivered = matches!(text_result, Ok(true));
        if generation.state.end_unvoiced(&part, generation.text_out.is_some(), delivered) {
            let output = audio_out.as_deref().expect("the binding has an audio output");
            end_unvoiced(shared, handle.id(), output);
        }
        generation.state.played(part);
        generation.report_progress();
        if let Err(error) = text_result {
            return Err(heard_until(&mut generation, wake, handle, error));
        }
        // Its final report has settled before selection can activate the following segment.
        drop(binding);
        if generation.state.stop_playout(handle.interrupted()) {
            break;
        }
        // A binding is for a message: the server may end the generation instead of sending one.
        {
            let mut interrupted = std::pin::pin!(handle.wait_for_interrupted());
            let mut next = std::pin::pin!(generation.playout_controls());
            std::future::poll_fn(|cx| {
                if interrupted.as_mut().poll(cx).is_ready() {
                    return std::task::Poll::Ready(());
                }
                next.as_mut().poll(cx)
            })
            .await;
        }
        if generation.state.stop_playout(handle.interrupted()) {
            break;
        }
    }
    let interrupted = generation.state.interrupted(handle.interrupted());
    if interrupted {
        // The server's reply is truncated to what the caller heard.
        generation.drain_started();
        let cuts = generation.state.cuts();
        let _ = wake.send(RealtimeWake::Heard { speech: handle.id(), cuts });
    }
    let Generation { state, .. } = generation;
    let lk_agents_voice::generation::machine::realtime_generation::RealtimeTranscript {
        heard,
        segments,
        received,
        response_id,
        message_id,
    } = state.into_transcript();
    if let Some(span) = span {
        shared.realtime_spans.end(span, response_id.as_deref());
    }
    if !received {
        return Ok(StepOutcome::Released);
    }
    // When cut, the committed words are what the synchroniser says was heard.
    if interrupted {
        acc.record(&heard.text);
    } else {
        for text in &segments {
            acc.record(text);
        }
    }
    let has_calls = !tools.is_empty();
    // No model timings on the message: the response's own metrics hold its ttft.
    let stats = TurnStats::default();
    // Speech interruption does not end application tools. They must be able to acquire the
    // idle floor while their interrupted reply waits for their result.
    let tools_running = has_calls;
    let request_ids = response_id.map(|id| vec![id]);
    // The server's id replaces the placeholder.
    let message_id = message_id.unwrap_or_else(|| ctx.plan.message_id.clone());
    let finished = finish_step_with(
        shared,
        handle,
        ctx.plan.step,
        message_id,
        acc,
        interrupted,
        stats,
        has_calls,
        tools_running,
        request_ids,
    );
    let forwarded_text_empty = finished.outcome.forwarded_text.trim().is_empty();
    let next = run_tools(shared, handle, ctx, tools, forwarded_text_empty).await;
    Ok(deliver_realtime(handle, ctx.plan.step, wake, next, has_calls, finished))
}

/// The step failed: the server keeps only what the person heard of it before the failure.
fn heard_until(
    generation: &mut Generation<'_>,
    wake: &Tx,
    handle: &SpeechHandle,
    error: DriverError,
) -> DriverError {
    generation.drain_started();
    let cuts = generation.state.heard_until();
    let _ = wake.send(RealtimeWake::Heard { speech: handle.id(), cuts });
    error
}

/// The run's next step is the server's to generate: asked once the commit pushed what it reads.
fn deliver_realtime(
    handle: &SpeechHandle,
    step: u32,
    wake: &Tx,
    next: Option<StepNext>,
    has_calls: bool,
    finished: Finished,
) -> StepOutcome {
    let speech = handle.id();
    let (ask, tool_choice) = match next {
        Some(StepNext::Reply(next)) => (true, next.planned.tool_choice),
        // The user barged in over the tool call: the answer is committed and not spoken.
        None | Some(StepNext::Done | StepNext::Interrupted) => (false, None),
    };
    if !ask && !has_calls {
        return StepOutcome::Done(finished);
    }
    let step = if ask { step + 1 } else { step };
    if ask {
        let _ = wake.send(GenEvent::ToolStep { speech, step });
    }
    let sent = wake.send(RealtimeWake::ToolsDone { speech, step, ask, tool_choice }).is_ok();
    if ask && sent { StepOutcome::Next(finished) } else { StepOutcome::Done(finished) }
}

/// The open generation's events, as one segment's frames.
struct Generation<'a> {
    shared: &'a Arc<SessionShared>,
    handle: &'a Arc<SpeechHandle>,
    ctx: &'a ReplyExecution,
    acc: &'a mut TurnAccumulator,
    events: &'a mut RealtimePlayer,
    state: RealtimeGeneration,
    /// The calls, dispatched as they arrive.
    tools: &'a mut ToolStep,
    text_out: Option<Arc<dyn TranscriptionOutput>>,
    /// The TTS a text message is spoken with, when an audio output plays it.
    tts: Option<Arc<dyn lk_agents_abi::Tts>>,
    /// The text message the TTS is speaking now.
    voiced: Option<Voiced>,
    /// Events that came while a voiced message's audio was awaited, in order.
    backlog: std::collections::VecDeque<Event>,
    /// The open message's transcript leg, flushed at its `MessageDone`.
    leg: Option<TextLeg<'a>>,
    /// The open message's text, read once for the transcript.
    segment: Option<SegmentText>,
    /// A closed message's transcript the output refused, which fails the segment.
    text_failed: Option<DriverError>,
}

/// A text message spoken by the TTS: its text goes in as it streams, its audio is the message's.
struct Voiced {
    sink: lk_agents_abi::TextSink,
    source: lk_agents_net::owned::Owned<lk_agents_abi::TtsSource>,
    /// The message's text, read for what the voice says.
    said: SegmentText,
    /// The message's text is all in.
    input_done: bool,
    /// Its last frame came.
    ended: bool,
}

impl Generation<'_> {
    fn report_progress(&mut self) {
        if let Some(item) = self.state.take_progress(self.acc, &self.ctx.plan.message_id) {
            self.shared.report(GenEvent::DeliveredProgress {
                speech: self.handle.id(),
                item: Box::new(item),
            });
        }
    }

    fn dispatch_call(&mut self, ready: rt::FunctionCallReady) {
        let mut call = *ready.call;
        call.created_at = self.shared.time.wall();
        self.tools.dispatch(self.shared, self.handle, self.ctx, call);
    }

    /// The open message ended: what its text held settles into the transcript, then the flush.
    async fn end_message(&mut self) {
        let tail = self.segment.take().map(|mut segment| segment.finish());
        if let Some(leg) = self.leg.take() {
            // After a cut the synchronizer has retired this audio. A buffered text
            // fragment would otherwise become the next speech's first word.
            if let Some(tail) = tail
                && !(self.state.has_audio_output() && self.handle.interrupted())
            {
                capture(Some(&leg), &tail.shown).await;
            }
            leg.flush();
            if let Err(error) = leg.result() {
                self.text_failed.get_or_insert(error);
            }
        }
    }

    /// A delta of the open message's text into its transcript.
    async fn capture_text(&mut self, delta: &str) {
        let Some(segment) = self.segment.as_mut() else { return };
        let visible = segment.push(delta);
        capture(self.leg.as_ref(), &visible.shown).await;
    }

    /// Drain already received events into the core before asking what the server may retain.
    fn drain_started(&mut self) {
        for event in self.backlog.drain(..) {
            self.state.unplayed(event);
        }
        while let Ok(event) = self.events.try_recv() {
            self.state.unplayed(event);
        }
    }

    /// The current message turned out to be text: the TTS speaks it, from the words so far.
    async fn voice_message(&mut self, idx: usize, words: String) -> Result<(), DriverError> {
        let tts = self.tts.clone().expect("the core admitted a configured TTS");
        let mut said = SegmentText::new(self.ctx.vocab(self.shared));
        let text = said.push(&words).said;
        let fed = text.clone();
        let segment = idx as u32;
        self.shared.trace(GenerationStep::TtsRequested { speech: self.handle.id(), segment, text });
        let (sink, source) = {
            let id = tts.id();
            self.shared.report(GenEvent::RequestStarted {
                speech: self.handle.id(),
                kind: lk_agents_core::usage::ModelKind::Tts,
                provider: id.provider,
                model: id.model,
            });
            let observer = super::llm::give_up_observer(
                self.shared,
                self.handle,
                lk_agents_voice::trace::ProviderKind::Tts,
            );
            lk_agents_inference::tts::stream(
                tts,
                &self.ctx.turn_cx(self.shared),
                self.shared.conn.tts.unwrap_or_default(),
                self.shared.time.clock(),
                Some(observer),
            )
            .await
            .map_err(DriverError::from)?
            .split()
        };
        // Owned before the first read: a cut reply still closes it.
        let mut source = lk_agents_net::owned::Owned::stream(&self.shared.background(), source);
        super::llm::report_retries(
            self.shared,
            self.handle,
            lk_agents_voice::trace::ProviderKind::Tts,
            &mut source,
        );
        super::tts::push_text(&sink, &fed)?;
        self.voiced = Some(Voiced { sink, source, said, input_done: false, ended: false });
        Ok(())
    }

    /// The voiced message's next frame, its text fed meanwhile; `None` once its audio is over.
    async fn voice(&mut self) -> Option<Result<Next, DriverError>> {
        let v = self.voiced.as_mut()?;
        if v.ended {
            self.unvoice().await;
            return None;
        }
        // Created once and only borrowed by the select, so an event never drops the read.
        let mut pending = Box::pin(v.source.next());
        let got = loop {
            if v.input_done {
                break (&mut pending).await;
            }
            let ev = tokio::select! {
                biased;
                ev = self.events.recv() => ev,
                got = &mut pending => break got,
            };
            match ev {
                Some(Event::TextDelta(d)) => {
                    self.state.synthesized_text(&d.delta);
                    if !self.handle.interrupted()
                        && let Some(segment) = self.segment.as_mut()
                    {
                        let visible = segment.push(&d.delta);
                        capture(self.leg.as_ref(), &visible.shown).await;
                    }
                    let said = v.said.push(&d.delta).said;
                    if let Err(e) = super::tts::push_text(&v.sink, &said) {
                        break Err(e);
                    }
                }
                // Its text is all in; the boundary is the audio's end.
                Some(Event::MessageDone(m)) => {
                    end_voice_input(&v.sink, &mut v.said, &mut v.input_done);
                    self.backlog.push_back(Event::MessageDone(m));
                }
                Some(ev) => self.backlog.push_back(ev),
                None => end_voice_input(&v.sink, &mut v.said, &mut v.input_done),
            }
        };
        drop(pending);
        match got {
            Ok(Some(chunk)) => {
                v.ended = chunk.is_final && v.input_done;
                self.state.add_audio(&chunk.frame);
                Some(Ok(Next::Frame(chunk.frame)))
            }
            Ok(None) => {
                self.unvoice().await;
                None
            }
            // The voice is lost: its request already reported the give-up, to the provider and as
            // the session's error (`give_up_observer`).
            Err(error) => Some(Err(DriverError::from(error))),
        }
    }

    /// The voiced message's synthesis is over: its input ended and its stream closed. An
    /// interrupted reply leaves the close to finish as the session's cleanup.
    async fn unvoice(&mut self) {
        let Some(v) = self.voiced.take() else { return };
        v.sink.end_input();
        super::llm::close_until_interrupted(self.handle, v.source.close()).await;
    }
}

impl Segment for Generation<'_> {
    fn stop_at_boundary(&self) -> bool {
        true
    }

    /// Ends once the generation is over or its next message's first event is held back.
    async fn playout_controls(&mut self) {
        // One control event per poll, so a continuously ready provider cannot starve the playback
        // receipt polled beside this future. Next-media events wait until their binding is admitted.
        let mut deferred_media = false;
        // a message's end settles its transcript, which awaits: done once the poll is over
        let mut ended = false;
        std::future::poll_fn(|cx| {
            if self.state.finished() || deferred_media {
                return std::task::Poll::Ready(());
            }
            let event = match self.backlog.pop_front() {
                Some(event) => event,
                None => match self.events.poll_recv(cx) {
                    std::task::Poll::Ready(Some(event)) => event,
                    std::task::Poll::Ready(None) => {
                        self.state.closed();
                        return std::task::Poll::Ready(());
                    }
                    std::task::Poll::Pending => return std::task::Poll::Pending,
                },
            };
            match self.state.control(event) {
                Some(RealtimeGenerationControl::ToolCall(call)) => self.dispatch_call(call),
                Some(RealtimeGenerationControl::End) => ended = true,
                Some(RealtimeGenerationControl::Defer(event)) => {
                    self.backlog.push_front(event);
                    deferred_media = true;
                }
                None => {}
            }
            if self.state.finished() || deferred_media {
                return std::task::Poll::Ready(());
            }
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        })
        .await;
        if ended {
            self.end_message().await;
        }
    }

    fn started_speaking(&mut self, at: f64) {
        first_frame(self.shared, self.acc, at);
    }

    async fn next(&mut self) -> Result<Next, DriverError> {
        loop {
            if self.voiced.is_some() {
                match self.voice().await {
                    Some(next) => return next,
                    None => continue,
                }
            }
            let ev = match self.backlog.pop_front() {
                Some(ev) => ev,
                None => match self.events.recv().await {
                    Some(ev) => ev,
                    // The channel closed: the session ended, or the loop released this speech.
                    None => {
                        self.end_message().await;
                        self.state.closed();
                        return Ok(Next::End);
                    }
                },
            };
            let observed = RealtimeGenerationObservation {
                interrupted: self.handle.interrupted(),
                synthesizing: self.voiced.is_some(),
                tts_available: self.tts.is_some(),
            };
            match self.state.handle(ev, observed) {
                Some(RealtimeGenerationEffect::OpenText) => {
                    self.end_message().await;
                    let speech = self.handle.id();
                    self.leg = Some(TextLeg::new(self.text_out.clone(), None, self.shared, speech));
                    self.segment = Some(SegmentText::new(self.ctx.vocab(self.shared)));
                }
                Some(RealtimeGenerationEffect::Text(delta)) => {
                    self.capture_text(&delta).await;
                    first_text_started_speaking(
                        self.shared,
                        self.handle,
                        self.acc,
                        lk_agents_voice::generation::machine::forward::TurnAccumulatorOutputEvent::TextDelta {
                            delta: &delta,
                            has_audio_output: self.state.has_audio_output(),
                            interrupted: self.handle.interrupted(),
                        },
                    );
                }
                Some(RealtimeGenerationEffect::Audio(frame)) => return Ok(Next::Frame(frame)),
                Some(RealtimeGenerationEffect::VoiceText { segment, text }) => {
                    self.voice_message(segment, text).await?
                }
                Some(RealtimeGenerationEffect::Boundary) => {
                    self.end_message().await;
                    return Ok(Next::Boundary);
                }
                Some(RealtimeGenerationEffect::End) => {
                    self.end_message().await;
                    return Ok(Next::End);
                }
                Some(RealtimeGenerationEffect::ToolCall(call)) => self.dispatch_call(call),
                Some(RealtimeGenerationEffect::Failed(message)) => {
                    return Err(DriverError::Provider(lk_agents_voice::generation::fatal(message)));
                }
                None => {}
            }
        }
    }

    fn text(&self) -> String {
        self.state.text()
    }
}

/// The session's `realtime_inference` spans: each response's metrics land on its span when they
/// arrive before it ends, else on a `realtime_metrics` child of the ended span.
#[derive(Default)]
pub(crate) struct RealtimeSpans(parking_lot::Mutex<RealtimeSpansState>);

#[derive(Default)]
struct RealtimeSpansState {
    model: Option<lk_agents_abi::ProviderId>,
    /// Metrics that arrived while their response's span was open, by response id.
    early: std::collections::VecDeque<RealtimeModelMetrics>,
    /// Ended responses still waiting for their metrics, by response id.
    ended: std::collections::VecDeque<(String, telemetry::SpanContext)>,
}

/// Bounds the responses remembered for metrics that never come.
const REMEMBERED: usize = 16;

impl RealtimeSpans {
    pub(crate) fn set_model(&self, model: Option<lk_agents_abi::ProviderId>) {
        self.0.lock().model = model;
    }

    /// Opens a response's span under the speech's turn.
    pub(crate) fn start(
        &self,
        shared: &SessionShared,
        turn: Option<telemetry::SpanContext>,
    ) -> Option<RealtimeSpan> {
        let model = self.0.lock().model.clone()?;
        let span = telemetry::start(
            &shared.trace.clone().under::<telemetry::AgentTurn>(turn?),
            telemetry::RealtimeInference {
                operation: telemetry::GenAiOperation::GenerateContent,
                provider: telemetry::provider_name(&model),
                model: model.model,
                stream: true,
                output_type: if shared.audio_output().is_some() {
                    telemetry::OutputType::Speech
                } else {
                    telemetry::OutputType::Text
                },
            },
        );
        Some(RealtimeSpan(span))
    }

    /// Ends a response's span with its metrics when they came, else leaves it to them.
    pub(crate) fn end(&self, span: RealtimeSpan, response_id: Option<&str>) {
        let mut state = self.0.lock();
        let early = response_id.and_then(|id| {
            let at = state.early.iter().position(|m| m.request_id == id)?;
            state.early.remove(at)
        });
        let model = state.model.clone();
        match (early, response_id) {
            (Some(metrics), _) => {
                telemetry::end(span.0, Some(response(&metrics, model.as_ref())));
            }
            (None, Some(id)) => {
                if let Some(context) = span.0.cx().span() {
                    remember(&mut state.ended, (id.to_owned(), context));
                }
                telemetry::end(span.0, None);
            }
            (None, None) => {
                telemetry::end(span.0, None);
            }
        }
    }

    /// A response's metrics: kept for its open span, or recorded as a late `realtime_metrics`.
    pub(crate) fn metrics(&self, session: &telemetry::Cx, m: &RealtimeModelMetrics) {
        let mut state = self.0.lock();
        let model = state.model.clone();
        match state.ended.iter().position(|(id, _)| *id == m.request_id) {
            Some(at) => {
                let (_, ended) = state.ended.remove(at).expect("the position is in range");
                drop(state);
                let late = telemetry::start(
                    &session.clone().under::<telemetry::RealtimeInference>(ended),
                    telemetry::RealtimeMetrics {
                        operation: telemetry::GenAiOperation::GenerateContent,
                        provider: telemetry::provider_name(&model.clone().unwrap_or_default()),
                        model: model.as_ref().map(|p| p.model.clone()).unwrap_or_default(),
                        response: response(m, model.as_ref()),
                    },
                );
                telemetry::end(late, ());
            }
            None => {
                remember(&mut state.early, m.clone());
                drop(state);
            }
        }
        lk_agents_inference::telemetry::realtime_tokens(
            session,
            &m.tokens,
            &model.unwrap_or_default(),
        );
    }
}

fn remember<T>(queue: &mut std::collections::VecDeque<T>, item: T) {
    if queue.len() == REMEMBERED {
        queue.pop_front();
    }
    queue.push_back(item);
}

/// An open `realtime_inference`.
pub(crate) struct RealtimeSpan(telemetry::ScopedSpan<telemetry::RealtimeInference>);

/// A response's metrics as span attributes: its usage splits, timing and the 1.8.10 blob.
fn response(
    m: &RealtimeModelMetrics,
    model: Option<&lk_agents_abi::ProviderId>,
) -> telemetry::RealtimeResponse {
    let t = &m.tokens;
    let n = |v: Option<u64>| v.unwrap_or(0);
    let ttft = m.ttft.filter(|t| *t >= 0.0);
    telemetry::RealtimeResponse {
        metrics: telemetry::Json(m.into()),
        response_model: model.map(|p| p.model.clone()),
        response_id: Some(m.request_id.clone()).filter(|id| !id.is_empty()),
        usage: telemetry::RealtimeUsage {
            input_tokens: t.input_tokens,
            output_tokens: t.output_tokens,
            text_input_tokens: n(t.input_text_tokens),
            audio_input_tokens: n(t.input_audio_tokens),
            image_input_tokens: n(t.input_image_tokens),
            text_output_tokens: n(t.output_text_tokens),
            audio_output_tokens: n(t.output_audio_tokens),
            cache_read_input_tokens: n(t.cache_read_tokens),
            text_cache_read_input_tokens: n(t.cache_read_text_tokens),
            audio_cache_read_input_tokens: n(t.cache_read_audio_tokens),
            image_cache_read_input_tokens: n(t.cache_read_image_tokens),
        },
        time_to_first_chunk: telemetry::Measured(ttft.map(telemetry::Seconds)),
        completion_start_time: ttft.map(|ttft| {
            telemetry::Json(telemetry::UtcInstant { unix_seconds: m.timestamp + ttft })
        }),
    }
}

#[cfg(test)]
#[path = "realtime_generation_tests.rs"]
mod tests;

/// A voiced message's text is all in: what its reading held is said, then the input ends.
fn end_voice_input(sink: &lk_agents_abi::TextSink, said: &mut SegmentText, input_done: &mut bool) {
    let _ = super::tts::push_text(sink, &said.finish().said);
    sink.end_input();
    *input_done = true;
}
