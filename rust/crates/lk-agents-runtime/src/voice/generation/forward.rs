use super::ReplyExecution;
use super::playout::{
    Next, Segment, end_unvoiced, first_frame, perform_audio_forwarding, silent, unheard,
};
use super::tts::{Aligned, SynthesisEvent, SynthesisPlayout, TtsInference};
use crate::telemetry;
use crate::voice::nodes::OutputNodes;
use crate::voice::session::SessionShared;
use crate::voice::speech_handle::SpeechHandle;
use lk_agents_abi::voice::io::TranscriptionOutput;
use lk_agents_abi::{AudioFrame, Tts};
use lk_agents_voice::agent_session::DriverError;
use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_voice::agent_session::machine::output::OutputBindingError;
use lk_agents_voice::generation::SpeechSegmentEvent;
use lk_agents_voice::generation::TurnAccumulator;
use lk_agents_voice::generation::effects::GenerationPreparationEffect;
use lk_agents_voice::generation::effects::{DrainedText, SynthesisLossEffect};
use lk_agents_voice::generation::machine::forward::TextLegState;
use lk_agents_voice::generation::machine::forward::TurnAccumulatorOutputEvent;
use lk_agents_voice::generation::machine::forward::{SegmentPlan, SegmentRoute, VoiceKind};
use lk_agents_voice::generation::machine::preparation::{
    GenerationPreparation, GenerationPreparationEvent, PlaybackAuthorization,
};
use lk_agents_voice::generation::machine::tts::{
    AlignedTranscript, SynthesisLoss, SynthesisLossEvent,
};
use lk_agents_voice::generation::{GenEvent, ReplySource};
use lk_agents_voice::trace::PlayoutStep;
use lk_agents_voice::transcription::Heard;
use lk_agents_voice::transcription::Visible;
use std::sync::Arc;
use tokio::sync::mpsc;

/// A TTS that fails for good moves this to [`Voice::Silent`].
pub(super) enum Voice {
    Tts(Arc<dyn Tts>),
    /// Pre-synthesised (`say(audio=)`); the transcript is the words half's.
    Frames(mpsc::Receiver<AudioFrame>),
    /// No audio: no TTS, no sink, or the voice was lost.
    Silent,
}

/// Synthesis starts when permitted; playback is authorized separately. `None`: never authorized.
pub(super) async fn voice_leg(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    ctx: &ReplyExecution,
    voice: Voice,
    rx: mpsc::UnboundedReceiver<SpeechSegmentEvent>,
) -> Result<Option<Spoken>, DriverError> {
    let mut gate = PlaybackGate { state: Default::default(), step: ctx.plan.step };
    let mut effect = gate.state.handle(GenerationPreparationEvent::Begin {
        has_tts: matches!(voice, Voice::Tts(_)),
        audio_enabled: shared.audio_enabled(),
        has_audio_output: shared.audio_output().is_some(),
        llm_reply: matches!(ctx.plan.source, ReplySource::Llm),
        preemptive_tts: ctx.plan.preemptive_tts,
        authorization_available: handle.step_authorized(gate.step),
    });
    loop {
        effect = match effect {
            GenerationPreparationEffect::WaitForReadiness => {
                let ready = tokio::select! {
                    biased;
                    scheduled = handle.wait_scheduled() => scheduled.is_ok(),
                    () = handle.wait_for_step_authorized(gate.step) => true,
                };
                gate.state.handle(GenerationPreparationEvent::ReadinessResolved {
                    ready,
                    authorization_available: handle.step_authorized(gate.step),
                })
            }
            GenerationPreparationEffect::WaitForPlaybackAuthorization => {
                let authorization = gate.wait_authorization(shared, handle).await;
                gate.state.handle(GenerationPreparationEvent::PlaybackResolved {
                    authorization,
                    authorization_available: handle.step_authorized(gate.step),
                })
            }
            GenerationPreparationEffect::Start => break,
            GenerationPreparationEffect::Interrupted => return Ok(None),
        };
    }
    let mut acc = TurnAccumulator::new(shared.time.wall(), ctx.plan.user_metrics.clone());
    let tts = match &voice {
        Voice::Tts(tts) => Some(tts.as_ref()),
        _ => None,
    };
    let mut node = super::tts::TtsNodeTrace::start(shared, ctx.span, tts);
    let mut pump = Pump {
        shared,
        handle,
        nodes: &ctx.resources.output_nodes,
        voice,
        gate: &mut gate,
        acc: &mut acc,
        message_id: &ctx.plan.message_id,
        rx,
        node: &mut node,
    };
    let interrupted = pump.run().await;
    node.end();
    let interrupted = interrupted?;
    if !gate.wait(shared, handle).await && gate.state.authorized_at().is_none() {
        return Ok(None);
    }
    if let Some(authorized_at) = gate.state.authorized_at() {
        acc.set_reply_started_at(authorized_at);
    }
    Ok(Some(Spoken { acc, interrupted }))
}

pub(super) struct Spoken {
    pub(super) acc: TurnAccumulator,
    pub(super) interrupted: bool,
}

/// VoiceRuntime waits for the generation-preparation owner's scheduling/authorization facts.
/// The same owner is reused by every segment; it does not own per-segment AudioPlayback.
pub(super) struct PlaybackGate {
    state: GenerationPreparation,
    step: u32,
}

impl PlaybackGate {
    async fn wait_authorization(
        &mut self,
        shared: &SessionShared,
        handle: &SpeechHandle,
    ) -> PlaybackAuthorization {
        match self.state.authorization(handle.interrupted()) {
            PlaybackAuthorization::Pending => {
                tokio::select! {
                    biased;
                    () = handle.wait_for_interrupted() => PlaybackAuthorization::Interrupted,
                    () = handle.wait_for_step_authorized(self.step) => {
                        self.state.authorize(shared.time.wall())
                    }
                }
            }
            authorization => authorization,
        }
    }

    pub(super) async fn wait(&mut self, shared: &SessionShared, handle: &SpeechHandle) -> bool {
        self.wait_authorization(shared, handle).await == PlaybackAuthorization::Authorized
    }
}

/// The `_next_segment` loop: each segment's audio finishes playing before the next one starts.
struct Pump<'a> {
    shared: &'a Arc<SessionShared>,
    handle: &'a Arc<SpeechHandle>,
    /// The reply's agent's `transcription_node`, opened over each segment's transcript leg.
    nodes: &'a OutputNodes,
    voice: Voice,
    gate: &'a mut PlaybackGate,
    acc: &'a mut TurnAccumulator,
    message_id: &'a str,
    rx: mpsc::UnboundedReceiver<SpeechSegmentEvent>,
    /// The step's `tts_node`.
    node: &'a mut super::tts::TtsNodeTrace,
}

impl Pump<'_> {
    /// Ends when the words leg drops its sender.
    async fn run(&mut self) -> Result<bool, DriverError> {
        use lk_agents_voice::generation::effects::TurnAccumulatorEffect;
        use lk_agents_voice::generation::machine::forward::TurnAccumulatorEvent;
        let mut idx = 0usize;
        let mut effect = self
            .acc
            .on_segment(TurnAccumulatorEvent::Ready { interrupted: self.handle.interrupted() });
        loop {
            let input = match effect {
                TurnAccumulatorEffect::Read => match self.rx.recv().await {
                    Some(SpeechSegmentEvent::Chunk(words)) => TurnAccumulatorEvent::Chunk {
                        words,
                        caller_frames: matches!(self.voice, Voice::Frames(_)),
                        interrupted: self.handle.interrupted(),
                    },
                    Some(SpeechSegmentEvent::End) => TurnAccumulatorEvent::Boundary,
                    None => TurnAccumulatorEvent::Closed { interrupted: self.handle.interrupted() },
                },
                TurnAccumulatorEffect::Forward(first) => {
                    let heard = self.forward_generation(&mut idx, first).await?;
                    TurnAccumulatorEvent::Played { heard, interrupted: self.handle.interrupted() }
                }
                TurnAccumulatorEffect::End { interrupted } => return Ok(interrupted),
            };
            effect = self.acc.on_segment(input);
            if let Some(item) = self.acc.take_progress(self.message_id) {
                self.shared.report(GenEvent::DeliveredProgress {
                    speech: self.handle.id(),
                    item: Box::new(item),
                });
            }
        }
    }

    /// One segment's `forward_generation`: its synthesis (or frames), audio and transcript.
    async fn forward_generation(
        &mut self,
        idx: &mut usize,
        first: Visible,
    ) -> Result<Heard, DriverError> {
        let shared = self.shared;
        let acquired =
            match super::output::OutputBinding::acquire(shared, self.handle, self.nodes).await {
                // Others already synthesise ahead of their turn: this one binds at its own.
                Err(DriverError::OutputBindingRefused(OutputBindingError::Capacity)) => {
                    if !self.gate.wait(shared, self.handle).await {
                        return Ok(unheard());
                    }
                    super::output::OutputBinding::acquire(shared, self.handle, self.nodes).await?
                }
                acquired => acquired?,
            };
        let Some(mut binding) = acquired else { return Ok(unheard()) };
        let (kind, aligned_provider) = match &self.voice {
            Voice::Tts(tts) => (VoiceKind::Synthesis, tts.capabilities().aligned_transcript),
            Voice::Frames(_) => (VoiceKind::CallerFrames, false),
            Voice::Silent => (VoiceKind::Silent, false),
        };
        // Only synthesis may run ahead of authorization; activation re-targets the binding first.
        if !matches!(SegmentRoute::of(kind, binding.audio().is_some()), SegmentRoute::Synthesis)
            && (!self.gate.wait(shared, self.handle).await || !binding.activate().await?)
        {
            return Ok(unheard());
        }
        let plan = |binding: &super::output::OutputBinding| {
            let (audio, text) = (binding.audio().is_some(), binding.text().is_some());
            SegmentPlan::new(kind, audio, text, aligned_provider)
        };
        let opened = plan(&binding);
        let synthesis = matches!(opened.route, SegmentRoute::Synthesis);
        let audio_out = binding.audio();
        // One transcript leg per segment: its flush is once-only.
        let (tx, rx) = mpsc::unbounded_channel();
        let deferred = opened.transcript.filter(|plan| plan.deferred).map(|_| &tx);
        let leg = opened
            .transcript
            .map(|_| TextLeg::new(binding.text(), deferred, shared, self.handle.id()));
        let text_out = leg.as_ref();
        // On the aligned path the leg carries the synthesiser's stamped words, not the deltas.
        let aligned_path = opened.transcript.is_some_and(|plan| plan.aligned);
        let mut aligned =
            aligned_path.then(|| Aligned { leg: text_out, state: Default::default() });
        let deltas = if aligned_path { None } else { text_out };
        capture(deltas, &first.shown).await;
        // With no audio output the first words start the turn speaking, transcription output or not.
        first_text_started_speaking(
            shared,
            self.handle,
            self.acc,
            TurnAccumulatorOutputEvent::SegmentOpened {
                has_audio_output: audio_out.is_some(),
                interrupted: self.handle.interrupted(),
            },
        );
        let mut playback =
            SynthesisPlayout { tx: tx.clone(), rx, gate: &mut *self.gate, binding: &mut binding };
        let segment = match (opened.route, &mut self.voice, audio_out.as_deref()) {
            (SegmentRoute::Synthesis, Voice::Tts(tts), Some(_)) => {
                let tts = Arc::clone(tts);
                let inference = TtsInference {
                    shared,
                    handle: self.handle,
                    acc: self.acc,
                    tts: &tts,
                    segment: *idx,
                    rx: &mut self.rx,
                    text_out: deltas,
                    aligned: aligned.as_mut(),
                    playback: &mut playback,
                    node: self.node,
                };
                match inference.run(first).await {
                    // Only a heard synthesis moves to the next segment's index.
                    Ok(heard) => {
                        *idx += 1;
                        Ok(heard)
                    }
                    Err(lost) => {
                        let aligned = aligned.as_ref().map(|a| a.state.clone());
                        let turn = (&mut self.voice, &mut *self.acc);
                        recover_lost_voice(lost, aligned, &mut self.rx, text_out, turn).await
                    }
                }
            }
            (SegmentRoute::CallerFrames, Voice::Frames(frames), Some(out)) => {
                let words = drain_segment_text(&mut self.rx, first, text_out).await;
                let mut segment = Frames { shared, acc: self.acc, rx: frames };
                perform_audio_forwarding(shared, self.handle, Some(out), &mut segment)
                    .await
                    .map(|heard| Heard { text: words.text, ..heard })
                    .map_err(|failed| failed.error)
            }
            (SegmentRoute::Text, _, _) => {
                Ok(silent(drain_segment_text(&mut self.rx, first, text_out).await.text, true))
            }
            _ => unreachable!("segment plan matches its bound ports"),
        };
        // Backstop for a segment that broke before its `End`: its words must not stay open.
        if let Some(out) = text_out {
            out.flush();
        }
        let heard = match segment {
            Ok(heard) => heard,
            Err(error) => {
                // The segment's own failure is the one the speech reports.
                if synthesis && let Err(flush) = playback.flush_text(shared, self.handle).await {
                    log::debug!(target: lk_agents_abi::LOG_TARGET, "failed segment's text flush failed too: {flush}");
                }
                return Err(error);
            }
        };
        // A voice lost before activation activates the binding here, opening its transcript chain.
        if synthesis {
            playback.flush_text(shared, self.handle).await?;
        }
        if let Some(leg) = text_out {
            leg.result()?;
        }
        // Both legs end every segment, including one whose words had no audio.
        let leg_state = text_out.map(|leg| *leg.state());
        let ended = plan(playback.binding);
        settle_segment(shared, self.handle, playback.binding, (ended, leg_state), heard).await
    }
}

/// The voice was lost mid-segment: the loss machine releases it, cuts the turn short and drains
/// the segment's words, or fails the reply.
async fn recover_lost_voice(
    lost: Box<super::tts::Lost>,
    aligned: Option<AlignedTranscript>,
    rx: &mut mpsc::UnboundedReceiver<SpeechSegmentEvent>,
    text_out: Option<&TextLeg<'_>>,
    (voice, acc): (&mut Voice, &mut TurnAccumulator),
) -> Result<Heard, DriverError> {
    let mut state = SynthesisLoss::default();
    let mut effects: std::collections::VecDeque<_> =
        state.handle(SynthesisLossEvent::Failed { lost, aligned }).into();
    loop {
        match effects.pop_front().expect("synthesis loss settles after draining") {
            SynthesisLossEffect::Fail(error) => return Err(error),
            SynthesisLossEffect::ReleaseVoice => *voice = Voice::Silent,
            SynthesisLossEffect::CutShort => acc.cut_short(),
            SynthesisLossEffect::Capture(chunks) => capture(text_out, &chunks).await,
            SynthesisLossEffect::Drain { opening, text } => {
                let text = match text {
                    DrainedText::Forward => text_out,
                    DrainedText::Discard => None,
                };
                let drained = drain_segment_text(rx, opening, text).await;
                effects.extend(state.handle(SynthesisLossEvent::Drained(drained)));
            }
            SynthesisLossEffect::Heard(heard) => return Ok(heard),
        }
    }
}

/// The segment's words settle first: a `transcription_node` emits them later, or never when the
/// speech is cut. Then a segment whose words went out with no audio ends its audio leg unvoiced.
async fn settle_segment(
    shared: &Arc<SessionShared>,
    handle: &SpeechHandle,
    binding: &mut super::output::OutputBinding,
    (ended, leg_state): (SegmentPlan, Option<TextLegState>),
    heard: Heard,
) -> Result<Heard, DriverError> {
    let delivered = match binding.text() {
        Some(text) => {
            let result = finish_text(text.as_ref(), handle, false).await;
            binding.text_drained();
            result?
        }
        None => true,
    };
    if ended.end_unvoiced(&heard, leg_state, delivered) {
        let audio = binding.audio().expect("bound audio output");
        end_unvoiced(shared, handle.id(), audio.as_ref());
    }
    Ok(heard)
}

/// The first-frame fan-out still fires; no TTS metrics.
struct Frames<'a> {
    shared: &'a Arc<SessionShared>,
    acc: &'a mut TurnAccumulator,
    rx: &'a mut mpsc::Receiver<AudioFrame>,
}

impl Segment for Frames<'_> {
    fn started_speaking(&mut self, at: f64) {
        first_frame(self.shared, self.acc, at);
    }

    async fn next(&mut self) -> Result<Next, DriverError> {
        Ok(self.rx.recv().await.map_or(Next::End, Next::Frame))
    }

    fn text(&self) -> String {
        String::new()
    }
}

/// `perform_text_forwarding`'s sink for one segment: a once-only flush issued from all three end
/// points. `buffered` queues the words behind the audio synthesised before authorization.
pub(super) struct TextLeg<'a> {
    out: Option<Arc<dyn TranscriptionOutput>>,
    buffered: Option<&'a mpsc::UnboundedSender<SynthesisEvent>>,
    state: parking_lot::Mutex<TextLegState>,
    /// The first chunk the output refused: the segment fails with it once its audio is done.
    failed: parking_lot::Mutex<Option<lk_agents_abi::voice::io::IoError>>,
    shared: &'a Arc<SessionShared>,
    speech: SpeechId,
}

impl<'a> TextLeg<'a> {
    pub(super) fn new(
        out: Option<Arc<dyn TranscriptionOutput>>,
        buffered: Option<&'a mpsc::UnboundedSender<SynthesisEvent>>,
        shared: &'a Arc<SessionShared>,
        speech: SpeechId,
    ) -> Self {
        TextLeg {
            out,
            buffered,
            state: Default::default(),
            failed: Default::default(),
            shared,
            speech,
        }
    }

    /// The segment's transcript went through, or the output's first refusal.
    pub(super) fn result(&self) -> Result<(), DriverError> {
        self.failed
            .lock()
            .take()
            .map_or(Ok(()), |error| Err(DriverError::TranscriptionOutput(error)))
    }

    fn state(&self) -> parking_lot::MutexGuard<'_, TextLegState> {
        self.state.lock()
    }

    /// A refused chunk does not silence the agent: it fails the segment at its end (`result`).
    pub(super) async fn capture(&self, chunk: &lk_agents_abi::TranscriptChunk) {
        let empty = chunk.text.is_empty() && chunk.expression.is_none();
        if self.state().should_forward(empty) {
            self.forward(SynthesisEvent::Text(chunk.clone())).await;
        }
    }

    /// Timings kept, so a synchroniser paces on `start_time`.
    pub(super) async fn capture_timed(&self, word: &lk_agents_abi::TranscriptChunk) {
        if self.state().should_forward(word.text.is_empty()) {
            self.forward(SynthesisEvent::TimedText(word.clone())).await;
        }
    }

    pub(super) async fn forward(&self, event: SynthesisEvent) {
        if matches!(event, SynthesisEvent::Text(_) | SynthesisEvent::TimedText(_)) {
            self.state().record_forwarded();
        }
        if let Some(tx) = self.buffered {
            let _ = tx.send(event);
            return;
        }
        let Some(out) = self.out.as_deref() else { return };
        let (chunk, start_time) = match event {
            // a piece of the transcript, spoken or not, with no timing of its own
            SynthesisEvent::Text(chunk) => (chunk, None),
            SynthesisEvent::TimedText(word) => {
                let start_time = word.start_time;
                (word, start_time)
            }
            SynthesisEvent::FlushText => return out.flush(),
            SynthesisEvent::Audio(..) => return,
        };
        if let Err(error) = out.capture_timed(&telemetry::Cx::NONE, &chunk).await {
            self.failed.lock().get_or_insert(error);
        }
        let (text, spoken) = (chunk.text, chunk.spoken);
        let speech = self.speech;
        self.shared.trace(PlayoutStep::TranscriptForwarded { speech, text, start_time, spoken });
    }

    pub(super) fn flush(&self) {
        if self.state().flush_once() {
            if let Some(tx) = self.buffered {
                let _ = tx.send(SynthesisEvent::FlushText);
            } else if let Some(out) = self.out.as_deref() {
                out.flush();
            }
        }
    }
}

pub(super) async fn capture(
    text_out: Option<&TextLeg<'_>>,
    chunks: &[lk_agents_abi::TranscriptChunk],
) {
    if let Some(out) = text_out {
        for chunk in chunks {
            out.capture(chunk).await;
        }
    }
}

/// The text half of the first-frame fan-out, only with no audio output (with a TTS it would
/// report `speaking` too early). Idempotent.
pub(super) fn first_text_started_speaking(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    acc: &mut TurnAccumulator,
    event: TurnAccumulatorOutputEvent<'_>,
) {
    if acc.on_forwarded(event, || shared.time.wall_secs()) {
        shared.report(GenEvent::FirstFrame { speech: handle.id() });
    }
}

/// `wait`: everything left (stopping at what is buffered made every chunk its own segment).
/// Otherwise only what is buffered: the duplex open must not wait on the model.
pub(super) async fn take_text(
    rx: &mut mpsc::UnboundedReceiver<SpeechSegmentEvent>,
    words: &mut Visible,
    text_out: Option<&TextLeg<'_>>,
    wait: bool,
) -> bool {
    loop {
        let ev = if wait {
            rx.recv().await
        } else {
            match rx.try_recv() {
                Ok(ev) => Some(ev),
                Err(mpsc::error::TryRecvError::Disconnected) => None,
                Err(mpsc::error::TryRecvError::Empty) => return false,
            }
        };
        let Some(SpeechSegmentEvent::Chunk(more)) = ev else {
            // Flushed here, not after the audio: text still open at `playback_finished` is lost.
            if let Some(out) = text_out {
                out.flush();
            }
            return true;
        };
        capture(text_out, &more.shown).await;
        words.extend(more);
    }
}

pub(super) async fn drain_segment_text(
    rx: &mut mpsc::UnboundedReceiver<SpeechSegmentEvent>,
    mut words: Visible,
    text_out: Option<&TextLeg<'_>>,
) -> Visible {
    take_text(rx, &mut words, text_out, true).await;
    words
}

/// A segment owns its text node until output delivery or cancellation cleanup settles.
/// Settles the segment's text chain; `true` when its words went through, `false` when it was
/// cancelled (asked, or by the speech's interruption).
pub(super) async fn finish_text(
    text: &dyn TranscriptionOutput,
    handle: &SpeechHandle,
    cancel: bool,
) -> Result<bool, DriverError> {
    if cancel {
        text.cancel_flush();
        text.wait_for_flush().await.map_err(DriverError::TranscriptionOutput)?;
        return Ok(false);
    }
    let mut completion = text.wait_for_flush();
    let mut interrupted = Box::pin(handle.wait_for_interrupted());
    let outcome = std::future::poll_fn(|cx| {
        if interrupted.as_mut().poll(cx).is_ready() {
            return std::task::Poll::Ready(None);
        }
        completion.as_mut().poll(cx).map(Some)
    })
    .await;
    match outcome {
        Some(result) => result.map(|()| true).map_err(DriverError::TranscriptionOutput),
        None => {
            text.cancel_flush();
            completion.await.map(|()| false).map_err(DriverError::TranscriptionOutput)
        }
    }
}
