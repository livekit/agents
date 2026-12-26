use crate::voice::session::SessionShared;
use crate::voice::speech_handle::SpeechHandle;
use lk_agents_abi::AudioFrame;
use lk_agents_abi::voice::io::{
    AudioOutput, AudioOutputExt, PlaybackEvent, PlaybackFinished, PlaybackObserver, PlaybackSegment,
};
use lk_agents_abi::voice::rtc::frame_duration;
use lk_agents_media::{AudioResampler, OnChange, Quality};
use lk_agents_voice::agent_session::DriverError;
use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_voice::generation::GenEvent;
use lk_agents_voice::generation::TurnAccumulator;
use lk_agents_voice::generation::effects::AudioPlaybackEffect;
use lk_agents_voice::generation::machine::audio_playback::SinkReport;
use lk_agents_voice::generation::machine::audio_playback::{
    AudioPlayback, AudioPlaybackEvent, PlaybackReceipt,
};
use lk_agents_voice::trace::{PlayoutStep, SinkCall};
use lk_agents_voice::transcription::Heard;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

pub(crate) use lk_agents_voice::generation::machine::audio_playback::Next;

/// A source of one segment's frames. `next` is never raced (it may be a host generator that
/// dropping does not cancel); interruption is checked between frames, and the push is raced.
pub(crate) trait Segment {
    /// Realtime messages settle before the next message acquires its output binding.
    fn stop_at_boundary(&self) -> bool {
        false
    }

    fn next(&mut self) -> impl std::future::Future<Output = Result<Next, DriverError>> + Send;

    /// Independent control events may progress while a flushed segment awaits its receipt.
    /// This future may be dropped at any poll and must not race a host generator's `next`.
    fn playout_controls(&mut self) -> impl std::future::Future<Output = ()> + Send {
        std::future::pending()
    }

    fn text(&self) -> String;

    /// The sink reported this segment's first frame leaving for the speaker (not the first push:
    /// a paused sink plays nothing). `at` is the sink's own instant, in wall seconds. Bookkeeping
    /// only; the `speaking` edge is `GenEvent::PlaybackStarted`'s.
    fn started_speaking(&mut self, at: f64);
}

/// Poll only a source's cancellation-safe control path beside the native playback wait.
async fn with_playout_controls<S: Segment, T: Send>(
    source: &mut S,
    work: impl std::future::Future<Output = T> + Send,
) -> T {
    let mut controls = std::pin::pin!(source.playout_controls());
    let mut work = std::pin::pin!(work);
    let mut controls_done = false;
    std::future::poll_fn(|cx| {
        if !controls_done {
            controls_done = controls.as_mut().poll(cx).is_ready();
        }
        work.as_mut().poll(cx)
    })
    .await
}

/// Once per turn; not gated on interruption, since nothing is pushed for a speech cut before its
/// first frame. Bookkeeping only: the `speaking` edge is [`GenEvent::PlaybackStarted`]'s.
pub(crate) fn first_frame(shared: &Arc<SessionShared>, acc: &mut TurnAccumulator, at: f64) {
    acc.on_forwarded(
        lk_agents_voice::generation::machine::forward::TurnAccumulatorOutputEvent::Audio { at },
        || shared.time.wall_secs(),
    );
}

use lk_agents_voice::generation::machine::audio_playback::SegmentEnd as Ended;
pub(crate) use lk_agents_voice::generation::machine::audio_playback::SourceFailed;

/// `perform_audio_forwarding` for one segment. `out: None` drains and drops the frames, reporting
/// nothing. The clean path ends with `flush`, then waits for the sink to report played out.
pub(crate) async fn perform_audio_forwarding<S: Segment>(
    shared: &Arc<SessionShared>,
    handle: &SpeechHandle,
    out: Option<&dyn AudioOutput>,
    segment: &mut S,
) -> Result<Heard, Box<SourceFailed>> {
    let Some(out) = out else { return drain_without_sink(shared, handle, segment).await };
    // Opened before the first push, so nothing the sink says about this segment is missed.
    let (tx, events) = mpsc::unbounded_channel();
    out.tracker().observe(Arc::new(SinkReports(tx)));
    let mut playing = Playing {
        state: AudioPlayback::new(
            handle.id(),
            out.tracker().current_segment(),
            true,
            segment.stop_at_boundary(),
        ),
        shared,
        handle,
        out,
        events,
        chain: OutputChain::new(out.sample_rate()),
    };
    let mut effect = playing.state.begin();
    loop {
        let event = match effect {
            AudioPlaybackEffect::Complete(result) => return result,
            effect => playing.perform(segment, effect).await,
        };
        effect = playing
            .state
            .handle(event, shared.time.now())
            .expect("audio playback has not completed");
    }
}

/// Playback without a sink: the source is read to its end and its frames dropped.
async fn drain_without_sink<S: Segment>(
    shared: &Arc<SessionShared>,
    handle: &SpeechHandle,
    segment: &mut S,
) -> Result<Heard, Box<SourceFailed>> {
    let mut playback = AudioPlayback::new(handle.id(), None, false, segment.stop_at_boundary());
    let mut effect = playback.begin();
    loop {
        let event = match effect {
            AudioPlaybackEffect::CheckInterruption => {
                AudioPlaybackEvent::InterruptionChecked { interrupted: handle.interrupted() }
            }
            AudioPlaybackEffect::ReadSource => {
                let next = tokio::select! {
                    biased;
                    () = handle.wait_for_interrupted() => None,
                    next = segment.next() => Some(next),
                };
                AudioPlaybackEvent::SourceRead { next, interrupted: handle.interrupted() }
            }
            AudioPlaybackEffect::ReadSourceTranscript => {
                AudioPlaybackEvent::SourceTranscriptRead(segment.text())
            }
            AudioPlaybackEffect::Complete(result) => return result,
            _ => unreachable!("playback without a sink only reads its source"),
        };
        effect =
            playback.handle(event, shared.time.now()).expect("source playback has not completed");
    }
}

/// `false` when interrupted while parked. Every source and every sink goes through here.
async fn wait_launch(shared: &Arc<SessionShared>, handle: &SpeechHandle) -> bool {
    let speech = handle.id();
    let level = &shared.view;
    if !level.with(|v| v.launch_holds.contains(&speech)) {
        return true;
    }
    shared.trace(lk_agents_voice::trace::InterruptStep::PlayoutGate {
        speech,
        op: lk_agents_voice::agent_session::effects::GateOp::Pause,
        cause: lk_agents_voice::agent_session::effects::GateCause::Launch,
    });
    tokio::select! {
        biased;
        () = handle.wait_for_interrupted() => return false,
        // An ended level (the loop is gone) holds nothing.
        _ = level.wait_map(|v| (!v.launch_holds.contains(&speech)).then_some(())) => {}
    }
    shared.report(GenEvent::LaunchReleased { speech });
    true
}

/// `flush()` then `clear_buffer()`: a cut segment reports `Clear`, never `Flush`+`End`. With
/// nothing taken since the last flush there is no segment to close, and a second flush would end
/// a synchronised segment that has none of its audio; a capture refused or cancelled since may
/// still have opened one, which no sink will report, so it is withdrawn.
fn clear_sink(shared: &Arc<SessionShared>, speech: SpeechId, out: &dyn AudioOutput, open: bool) {
    shared.trace(PlayoutStep::SinkCalled { speech: Some(speech), call: SinkCall::Clear });
    if open {
        out.cut();
    } else {
        out.clear_buffer();
        if let Err(error) = out.withdraw_capture() {
            log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR) = error.to_string().as_str();
                "failed to withdraw a refused capture from the audio output");
        }
    }
}

/// Built at the first off-rate frame. A sink that takes any rate gets the frames untouched. A rate
/// or channel change mid-segment drains the stream so far; the new one starts clean.
struct OutputChain(Option<AudioResampler>);

impl OutputChain {
    fn new(target: Option<u32>) -> Self {
        OutputChain(target.map(|rate| AudioResampler::new(rate, Quality::Medium, OnChange::Drain)))
    }

    fn push(&mut self, frame: &AudioFrame) -> Result<Vec<AudioFrame>, DriverError> {
        let Some(chain) = self.0.as_mut() else { return Ok(vec![frame.clone()]) };
        chain.push_frame(frame).map_err(|e| DriverError::Resample(e.to_string()))
    }

    fn flush(&mut self) -> Result<Vec<AudioFrame>, DriverError> {
        let Some(chain) = self.0.as_mut() else { return Ok(Vec::new()) };
        let tail = chain.flush().map_err(|e| DriverError::Resample(e.to_string()))?;
        Ok(tail.into_iter().collect())
    }
}

pub(super) fn silent(text: String, complete: bool) -> Heard {
    Heard { text, position: Duration::ZERO, complete, frames: 0, played: Duration::ZERO }
}

pub(super) fn unheard() -> Heard {
    silent(String::new(), false)
}

struct SinkReports(mpsc::UnboundedSender<SinkReport>);

impl PlaybackObserver for SinkReports {
    fn on_playback_event(&self, ev: &PlaybackEvent) {
        let _ = self.0.send(SinkReport::Playback(ev.clone()));
    }

    fn on_segment_finished(&self, segment: PlaybackSegment, ev: &PlaybackFinished) {
        let _ = self.0.send(SinkReport::Finished { segment, ev: ev.clone() });
    }

    fn on_transcript_shown(
        &self,
        segment: Option<PlaybackSegment>,
        word: &lk_agents_abi::TranscriptChunk,
    ) {
        let _ = self.0.send(SinkReport::Shown(segment, word.clone()));
    }

    fn on_transcript_cleared(&self, segment: PlaybackSegment, heard: &str) {
        let _ = self.0.send(SinkReport::Cleared { segment, heard: heard.to_owned() });
    }

    fn on_playback_reset(&self) {
        let _ = self.0.send(SinkReport::Reset);
    }

    fn is_closed(&self) -> bool {
        self.0.is_closed()
    }
}

/// A complete segment that pushed no audio but forwarded words: its audio leg ends with none, so
/// a synchroniser shows the words whole and pairs the next segment's audio with the next
/// segment's words. Nothing plays, so nothing is waited for.
pub(super) fn end_unvoiced(shared: &Arc<SessionShared>, speech: SpeechId, out: &dyn AudioOutput) {
    let shown: Arc<dyn PlaybackObserver> =
        Arc::new(ShownUnvoiced { shared: Arc::clone(shared), speech });
    out.tracker().observe(Arc::clone(&shown));
    out.flush();
    out.tracker().unobserve(&shown);
}

/// Journals the words a synchroniser shows as an unvoiced segment ends. With no audio there is no
/// playhead to be ahead of: each word counts as reached where it starts.
struct ShownUnvoiced {
    shared: Arc<SessionShared>,
    speech: SpeechId,
}

impl PlaybackObserver for ShownUnvoiced {
    fn on_playback_event(&self, _ev: &PlaybackEvent) {}

    fn on_transcript_shown(
        &self,
        _: Option<PlaybackSegment>,
        word: &lk_agents_abi::TranscriptChunk,
    ) {
        self.shared.trace(PlayoutStep::TranscriptShown {
            speech: self.speech,
            text: word.text.clone(),
            start: word.start_time.unwrap_or_default(),
            end: word.end_time.unwrap_or_default(),
            played: Duration::from_secs_f64(word.start_time.unwrap_or_default().max(0.0)),
            spoken: word.spoken,
        });
    }
}

/// One segment on its way to the sink. Never off a push. The segment is not held here, so its
/// `next()` can be pending while reports are folded (`watched`) and settled once it is free
/// (`settle`).
struct Playing<'a> {
    state: AudioPlayback,
    shared: &'a Arc<SessionShared>,
    handle: &'a SpeechHandle,
    out: &'a dyn AudioOutput,
    events: mpsc::UnboundedReceiver<SinkReport>,
    chain: OutputChain,
}

impl Playing<'_> {
    /// Performs one playback effect and returns what it observed.
    async fn perform<S: Segment>(
        &mut self,
        segment: &mut S,
        effect: AudioPlaybackEffect,
    ) -> AudioPlaybackEvent {
        let (shared, handle, out) = (self.shared, self.handle, self.out);
        match effect {
            AudioPlaybackEffect::CheckInterruption => {
                AudioPlaybackEvent::InterruptionChecked { interrupted: handle.interrupted() }
            }
            AudioPlaybackEffect::ReadSource => {
                // Source callbacks settle only after the read's borrow has ended.
                let next = self.watched(segment.next()).await;
                self.settle(segment);
                AudioPlaybackEvent::SourceRead { next, interrupted: handle.interrupted() }
            }
            AudioPlaybackEffect::WaitForLaunchPermission => {
                AudioPlaybackEvent::LaunchPermissionResolved {
                    allowed: wait_launch(shared, handle).await,
                }
            }
            AudioPlaybackEffect::ForwardFrame(frame) => {
                AudioPlaybackEvent::FrameForwarded(self.forward_frame(segment, &frame).await)
            }
            AudioPlaybackEffect::ForwardResamplerTail => {
                AudioPlaybackEvent::ResamplerTailForwarded(self.push_tail(segment).await)
            }
            AudioPlaybackEffect::FlushBoundary => {
                self.report_push();
                self.flush_batch();
                AudioPlaybackEvent::BoundaryFlushed
            }
            AudioPlaybackEffect::ReadSourceTranscript => {
                self.report_push();
                AudioPlaybackEvent::SourceTranscriptRead(segment.text())
            }
            AudioPlaybackEffect::WaitForPlaybackReceipt => {
                self.flush_batch();
                AudioPlaybackEvent::PlaybackReceiptReceived(
                    with_playout_controls(segment, self.played_out_report()).await,
                )
            }
            AudioPlaybackEffect::AcceptPlaybackReceipt(receipt) => {
                self.played_out(segment, &receipt);
                AudioPlaybackEvent::PlaybackReceiptAccepted(receipt)
            }
            AudioPlaybackEffect::ClearOutput => {
                // Interruption may not wait for a lock. Clear before any receipt polling.
                clear_sink(shared, handle.id(), out, self.state.pending_frames() > 0);
                self.drain(segment);
                AudioPlaybackEvent::OutputCleared
            }
            AudioPlaybackEffect::PollCutReceipt => {
                let report = shared.time.timeout(Duration::ZERO, out.wait_for_playout()).await.ok();
                AudioPlaybackEvent::CutReceiptPolled(report)
            }
            AudioPlaybackEffect::YieldForCutReceipt => {
                crate::process::yield_now().await;
                AudioPlaybackEvent::CutReceiptYielded { closing: shared.closing.is_cancelled() }
            }
            AudioPlaybackEffect::WaitForCutReceiptUntil(at) => {
                let left = at.saturating_duration_since(shared.time.now());
                let report = shared.time.timeout(left, out.wait_for_playout()).await.ok();
                AudioPlaybackEvent::CutReceiptWaited(report)
            }
            AudioPlaybackEffect::ResolveCutReceipt(report) => {
                if report.is_some() {
                    // Prior segments are credited before projecting this final cut.
                    self.drain_reports();
                }
                AudioPlaybackEvent::CutReceiptResolved {
                    report,
                    position: out.tracker().position(),
                }
            }
            AudioPlaybackEffect::FinishCut { heard, reported } => {
                self.drain(segment);
                // A cut the output never reported stopped no earlier than the progress it confirmed.
                match (self.state.has_started(), reported) {
                    (true, Some(interrupted)) => self.finished(heard.position, interrupted),
                    (true, None) => self.shared.report(GenEvent::PlayedTo {
                        speech: handle.id(),
                        position: heard.position,
                    }),
                    (false, _) => {}
                }
                AudioPlaybackEvent::CutFinished(heard)
            }
            AudioPlaybackEffect::ConfirmPlayed => {
                self.drain_reports();
                AudioPlaybackEvent::PlayedConfirmed
            }
            AudioPlaybackEffect::Complete(_) => unreachable!("the caller returns on completion"),
            AudioPlaybackEffect::Trace(_) | AudioPlaybackEffect::Started => {
                unreachable!("sink observations are performed when received")
            }
        }
    }

    /// Reports folded, the frame resampled to the sink's rate and pushed.
    async fn forward_frame<S: Segment>(
        &mut self,
        segment: &mut S,
        frame: &AudioFrame,
    ) -> Result<(), Ended> {
        self.drain(segment);
        match self.chain.push(frame) {
            Ok(frames) => self.push(segment, frames).await,
            Err(error) => Err(Ended::Provider(error)),
        }
    }

    fn trace(&self, step: PlayoutStep) {
        self.shared.trace(step);
    }

    fn sink_call(&self, call: SinkCall) {
        self.trace(PlayoutStep::SinkCalled { speech: Some(self.handle.id()), call });
    }

    fn finished(&self, position: Duration, interrupted: bool) {
        let speech = self.handle.id();
        self.trace(PlayoutStep::PlaybackFinished { speech, position, interrupted });
        self.shared.report(GenEvent::PlayedTo { speech, position });
    }

    /// The sink reported the segment played out; its `Finished` was emitted before the wait
    /// resolved.
    fn played_out<S: Segment>(&mut self, segment: &mut S, ev: &PlaybackFinished) {
        self.drain(segment);
        self.sink_call(SinkCall::End);
        // Cut before its first frame left: never started, so no finish.
        if self.state.has_started() || !(ev.interrupted && ev.playback_position.is_zero()) {
            self.finished(ev.playback_position, ev.interrupted);
        }
    }

    fn report_push(&self) {
        if self.state.pending_frames() > 0 {
            self.sink_call(SinkCall::Push { frames: self.state.pending_frames() });
        }
    }

    fn flush_batch(&mut self) {
        if self.state.take_flush() {
            self.sink_call(SinkCall::Flush);
            self.out.flush();
            let step = self.state.flushed(self.shared.time.now());
            self.trace(step);
        }
    }

    fn on_event(&mut self, report: SinkReport) {
        let now = self.shared.time.read();
        for effect in self.state.on_report(report, now) {
            match effect {
                AudioPlaybackEffect::Trace(step) => self.trace(step),
                AudioPlaybackEffect::Started => {
                    self.shared.report(GenEvent::PlaybackStarted { speech: self.handle.id() });
                }
                _ => unreachable!("a sink report only publishes accounting observations"),
            }
        }
    }

    /// Now that nothing borrows it.
    fn settle<S: Segment>(&mut self, segment: &mut S) {
        if let Some(at) = self.state.take_started() {
            segment.started_speaking(at);
        }
    }

    fn drain<S: Segment>(&mut self, segment: &mut S) {
        while let Ok(ev) = self.events.try_recv() {
            self.on_event(ev);
        }
        self.settle(segment);
    }

    /// `fut`, folding queued sink reports before the operation they may explain.
    async fn watched<T>(&mut self, fut: impl std::future::Future<Output = T>) -> Option<T> {
        tokio::pin!(fut);
        let mut listening = true;
        loop {
            tokio::select! {
                biased;
                () = self.handle.wait_for_interrupted() => return None,
                ev = self.events.recv(), if listening => match ev {
                    Some(ev) => {
                        self.on_event(ev);
                    }
                    None => listening = false,
                },
                v = &mut fut => return Some(v),
            }
        }
    }

    /// A missing report is bounded from the flush by delivered audio plus the lost-finish
    /// margin, not counting the time the session holds the output paused. Expiry reports
    /// uncertainty; it never manufactures heard audio or a leaf finish. The turn records the
    /// progress the sink confirmed, a true lower bound of where it stopped.
    async fn played_out_report(&mut self) -> PlaybackReceipt {
        let (speech, view) = (self.handle.id(), self.shared.view.clone());
        let clock = self.shared.time.clock();
        let mut played_out = self.out.wait_for_playout();
        loop {
            // an ended level (the loop is gone) pauses nothing
            let ended = view.ended();
            let paused = !ended && view.with(|v| v.paused == Some(speech));
            if let Some(step) = self.state.set_paused(paused, clock.now()) {
                self.trace(step);
            }
            let due = self.state.finish_deadline();
            assert!(paused || due.is_some(), "accepted audio was flushed before awaiting playback");
            let wait = async {
                tokio::select! {
                    biased;
                    () = view.until(|v| (v.paused == Some(speech)) != paused), if !ended => None,
                    report = lk_agents_abi::before(&*clock, due, &mut played_out) => Some(report),
                }
            };
            match self.watched(wait).await {
                None => return PlaybackReceipt::Interrupted,
                Some(None) => {}
                Some(Some(Ok(event))) => return PlaybackReceipt::Finished(event),
                Some(Some(Err(_))) => {
                    let position =
                        self.state.played_audio().saturating_sub(self.state.completed_audio());
                    let segment =
                        self.state.segment_key().expect("captured audio has a playback key");
                    log::warn!(target: lk_agents_abi::LOG_TARGET,
                        speech_id:% = speech,
                        audio_handed_over_ms = self.state.pushed_audio().as_millis() as u64,
                        audio_reported_played_ms = self.state.played_audio().as_millis() as u64;
                        "the audio output did not report playback finished; the reply is ended");
                    self.trace(PlayoutStep::FinishLost { speech, segment, position });
                    self.shared.report(GenEvent::PlayedTo { speech, position });
                    return PlaybackReceipt::Lost(segment);
                }
            }
        }
    }

    async fn push<S: Segment>(
        &mut self,
        segment: &mut S,
        frames: Vec<AudioFrame>,
    ) -> Result<(), Ended> {
        for frame in &frames {
            // Safe to race: a Rust-native future, dropping it only declines one push.
            let out = self.out;
            let pushed = self.watched(out.capture_frame(frame)).await;
            self.settle(segment);
            match pushed {
                Some(Ok(())) => {
                    let segment = self.out.tracker().current_segment();
                    self.state.captured(segment, frame_duration(frame));
                    self.shared.recorder.captured(segment, frame);
                }
                Some(Err(error)) => {
                    // The core cuts the speech for it; the cut is that interruption's.
                    let error = Box::new(error.into());
                    let speech = self.handle.id();
                    self.shared.report(GenEvent::OutputFailed { speech, error });
                    self.handle.wait_for_interrupted().await;
                    return Err(Ended::Cut);
                }
                None => return Err(Ended::Cut),
            }
        }
        Ok(())
    }

    /// The resampler's tail, pushed: it belongs to the stretch it ends.
    async fn push_tail<S: Segment>(&mut self, segment: &mut S) -> Result<(), Ended> {
        let tail = self.chain.flush().map_err(Ended::Provider)?;
        self.push(segment, tail).await
    }

    /// The sink's reports so far, folded without settling the segment (a cut has nothing owed).
    fn drain_reports(&mut self) {
        while let Ok(ev) = self.events.try_recv() {
            self.on_event(ev);
        }
    }
}
