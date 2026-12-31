use crate::telemetry;
use lk_agents_abi::voice::io::{AudioOutput, PlaybackSegment, PlaybackTracker};
use lk_agents_abi::voice::io::{IoError, Result};
use lk_agents_abi::voice::room_io::AudioOutputConfig;
use lk_agents_abi::voice::rtc::AudioOutputCapabilities;
use lk_agents_abi::voice::rtc::{AudioSource, PlaybackInfo, RtcError, RtcRoom, TrackSid};
use lk_agents_abi::{AudioFrame, Clock, Spawner, Ts};
use lk_agents_abi::{Closed, HOST_TEARDOWN_TIMEOUT, timeout};
use lk_agents_net::signal;
use lk_agents_net::task::{ScopedTask, TaskSet};
use lk_agents_voice::room_io::machine::output::Publication;
use lk_agents_voice::room_io::machine::output::{
    CaptureAdmission, ClearedAudio, Playback, PlaybackReport, capture_chunks,
};
use parking_lot::Mutex;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;

pub mod transcription;

const PROGRESS_TICK: Duration = Duration::from_millis(20);

/// The first tasks `begin_start` starts: the pump, the playout watcher and the progress
/// reporter, which the close stops before its terminal playback event.
const PRODUCERS: usize = 3;

struct State {
    playback: Playback,
    source: Option<Arc<dyn AudioSource>>,
    publication: Publication,
    cleanup_finished: bool,
    cleanup_outcome: Option<Closed>,
    cleanup_deadline: Option<Ts>,
}

struct Shared {
    clock: Arc<dyn Clock>,
    tracker: Arc<dyn PlaybackTracker>,
    state: Mutex<State>,
    /// One wake for every waiter; each re-checks its own condition. Waiters borrow the output,
    /// so it cannot end under them; its terminal state is `closed`.
    changed: signal::Producer<()>,
    sample_rate: u32,
}

impl Shared {
    fn wake(&self) {
        self.changed.modify(|()| ());
    }
    /// Never held across an await, nor across a call into the source: a host source takes the GIL,
    /// which a host thread calling into this leg already holds.
    fn lock(&self) -> parking_lot::MutexGuard<'_, State> {
        self.state.lock()
    }

    /// `clear_queue` on the source, closing the open run at what passed the speaker. A pause
    /// (`Parked`) resumes the timeline past the re-fed discard, which is where this run ended; a
    /// cut resumes where the source does. Returns what the cut discarded.
    fn clear_source(
        &self,
        src: &dyn AudioSource,
        audio: ClearedAudio,
    ) -> std::result::Result<(Option<PlaybackReport>, Duration), RtcError> {
        let before = src.playback_info()?;
        src.clear_queue()?;
        let after = src.playback_info()?;
        let now = self.clock.now();
        Ok(self.lock().playback.cleared(before, after, now, audio))
    }

    fn source_result<T>(
        &self,
        source: &dyn AudioSource,
        result: std::result::Result<T, RtcError>,
    ) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.fail_source(source, error.into(), None);
                None
            }
        }
    }

    fn report(&self, report: Option<PlaybackReport>) {
        let Some(report) = report else { return };
        match report {
            PlaybackReport::Started { segment, at } => {
                self.tracker.playback_started(segment, at);
            }
            PlaybackReport::Progressed { segment, progress } => {
                self.tracker.playback_progressed(
                    segment,
                    progress.started_at,
                    progress.offset,
                    progress.duration,
                );
            }
            PlaybackReport::Finished { segment, event } => {
                if self.tracker.current_segment() == Some(segment) {
                    self.tracker.note_flush();
                }
                self.tracker.playback_finished(segment, event);
            }
        }
    }

    fn fail_source(
        &self,
        source: &dyn AudioSource,
        error: IoError,
        source_played: Option<Duration>,
    ) {
        if !self.fail(error, source_played) {
            return;
        }
        if let Err(error) = source.clear_queue() {
            self.lock().cleanup_outcome = Some(Closed::Failed);
            log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "room audio queue cleanup failed");
        }
    }

    fn fail(&self, error: IoError, source_played: Option<Duration>) -> bool {
        let now = self.clock.now();
        let reports = {
            let mut state = self.lock();
            if state.playback.closed()
                || state.publication.outcome().is_some_and(|outcome| outcome.is_err())
            {
                return false;
            }
            state.publication.fail(error.clone());
            state.playback.interrupted(source_played, now)
        };
        log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "room audio source failed");
        for report in reports {
            self.report(Some(report));
        }
        self.wake();
        true
    }

    /// Park until `ready` holds. Armed before the check so a wake between isn't lost.
    async fn wait_until(&self, ready: impl Fn(&State) -> bool) {
        self.wait_for(|state| ready(state).then_some(())).await;
    }

    /// Return the observed outcome itself, rather than checking readiness then re-reading it.
    async fn wait_for<T>(&self, observe: impl Fn(&State) -> Option<T>) -> T {
        loop {
            let mut parked = self.changed.cell();
            if let Some(outcome) = observe(&self.lock()) {
                return outcome;
            }
            parked.changed().await.expect("the producer is a field of self");
        }
    }

    /// One frame at a time from the backlog into the source, paced by the source.
    async fn forward_audio(self: Arc<Self>) {
        loop {
            let frame = loop {
                let mut parked = self.changed.cell();
                {
                    let mut st = self.lock();
                    if st.playback.closed() {
                        return;
                    }
                    if let Some(frame) = st.playback.next_frame() {
                        break frame;
                    }
                }
                parked.changed().await.expect("the producer is a field of self");
            };

            let src = self.lock().source.clone();
            if let Some(src) = src {
                self.submit(&src, frame).await;
            }
            self.lock().playback.capture_settled();
            self.wake();
        }
    }

    async fn submit(&self, src: &Arc<dyn AudioSource>, frame: AudioFrame) {
        let now = self.clock.now();
        let (started, dry) = {
            let mut st = self.lock();
            (st.playback.submitted(now), st.playback.dry_at())
        };
        self.report(started);
        if let Some(dry) = dry.filter(|dry| now >= *dry) {
            let Some(info) = self.source_result(src.as_ref(), src.playback_info()) else { return };
            let progress = self.lock().playback.progressed(info, dry, None);
            self.report(progress);
        }

        if let Err(error) = src.capture(&telemetry::Cx::NONE, &frame).await {
            if !self.lock().playback.closed() {
                let (failure, played) = match src.playback_info() {
                    Ok(info) => (error.into(), Some(info.played)),
                    Err(position_error) => (
                        IoError::Rtc(format!(
                            "{error}; playback position failed: {position_error}"
                        )),
                        None,
                    ),
                };
                self.fail_source(src.as_ref(), failure, played);
            }
            return;
        }

        let Some(queued) = self.source_result(src.as_ref(), source_queued(src.as_ref())) else {
            return;
        };
        let (paused, cutting) = {
            let mut st = self.lock();
            st.playback.captured(frame.clone(), queued);
            (st.playback.paused(), st.playback.cutting())
        };
        if paused {
            let cleared = self.clear_source(src.as_ref(), ClearedAudio::Parked);
            let Some((report, discarded)) = self.source_result(src.as_ref(), cleared) else {
                return;
            };
            self.report(report);
            self.lock().playback.park_captured(frame, discarded);
        } else if cutting {
            if self.source_result(src.as_ref(), src.clear_queue()).is_none() {
                return;
            }
            let Some(info) = self.source_result(src.as_ref(), src.playback_info()) else { return };
            self.lock().playback.cut_captured(info);
        }
        let Some(queued) = self.source_result(src.as_ref(), source_queued(src.as_ref())) else {
            return;
        };
        self.lock().playback.source_queued(self.clock.now(), queued);
    }

    /// While a segment plays, its progress every [`PROGRESS_TICK`], as the run so far. The source
    /// is the playhead's one origin; a pause, a cut and the finish report their own runs.
    async fn report_progress(self: Arc<Self>) {
        let playing = |s: &State| s.playback.playing();
        loop {
            self.wait_until(|s| s.playback.closed() || playing(s)).await;
            let at = self.clock.now().saturating_add(PROGRESS_TICK);
            self.clock.wait_until(at).await;
            let (src, tick) = {
                let st = self.lock();
                if st.playback.closed() {
                    return;
                }
                if !playing(&st) {
                    continue;
                }
                (st.source.clone(), st.playback.progress_tick())
            };
            let Some(src) = src else { continue };
            let Some(info) = self.source_result(src.as_ref(), src.playback_info()) else {
                continue;
            };
            let now = self.clock.now();
            let run = {
                let mut st = self.lock();
                if !playing(&st) {
                    continue;
                }
                st.playback.progressed(info, now, Some(tick))
            };
            self.report(run);
        }
    }

    /// Per closed segment: wait for the drain, then finish the segment.
    async fn wait_for_playout(self: Arc<Self>) {
        loop {
            self.wait_until(|s| s.playback.closed() || s.playback.ready_to_finish()).await;
            if self.lock().playback.closed() {
                return;
            }
            let segment = self.lock().playback.segment();
            if self.finish_segment(segment).await.is_break() {
                return;
            }
        }
    }

    /// Waits for the closed segment to drain and play out, then finishes it. A failed source
    /// gives the segment up; `Break` once playback closed.
    async fn finish_segment(&self, segment: Option<PlaybackSegment>) -> ControlFlow<()> {
        loop {
            self.wait_until(|s| s.playback.closed() || s.playback.drained()).await;
            let src = {
                let st = self.lock();
                if st.playback.closed() {
                    return ControlFlow::Break(());
                }
                st.source.clone()
            };
            let window = match src {
                Some(src) => self
                    .source_result(src.as_ref(), src.wait_for_playout(&telemetry::Cx::NONE).await),
                None => Some(PlaybackInfo::default()),
            };
            let Some(window) = window else { return ControlFlow::Continue(()) };
            if !self.lock().playback.settled(segment, window) {
                return ControlFlow::Continue(());
            }
            // A pause holds the finish until the sink plays again or the pause becomes a cut.
            self.wait_until(|s| s.playback.closed() || !s.playback.finish_held()).await;
            let (drained, src) = {
                let st = self.lock();
                if st.playback.closed() {
                    return ControlFlow::Break(());
                }
                (st.playback.drained(), st.source.clone())
            };
            if !drained {
                continue;
            }
            let queued = match src {
                Some(src) => self.source_result(src.as_ref(), source_queued(src.as_ref())),
                None => Some(Duration::ZERO),
            };
            let Some(queued) = queued else { return ControlFlow::Continue(()) };
            let now = self.clock.now();
            let Some(reports) = self.lock().playback.finish(segment, queued, now) else {
                continue;
            };
            for report in reports {
                self.report(Some(report));
            }
            // Idle again: held captures may retry.
            self.wake();
            return ControlFlow::Continue(());
        }
    }

    /// The close's cleanup, once track creation settled: the source cleared, closed and its
    /// publication retired, then the outcome recorded.
    async fn retire(
        self: Arc<Self>,
        room: Arc<dyn RtcRoom>,
        spawner: (Arc<TaskSet>, Arc<dyn Spawner>),
        captured: bool,
    ) {
        self.wait_until(|s| !s.publication.creating()).await;
        let (source, sid) = {
            let mut state = self.lock();
            (state.source.take(), state.publication.retire())
        };
        let outcome = match source {
            Some(source) => self.release_source(source, sid, captured, room, spawner).await,
            None => Closed::Clean,
        };
        {
            let mut state = self.lock();
            state.cleanup_finished = true;
            state.cleanup_outcome =
                Some(state.cleanup_outcome.unwrap_or(Closed::Clean).and(outcome));
        }
        self.wake();
    }

    /// Clears what the source still queued when frames were captured, finishes the playback,
    /// then unpublishes the track or closes the unpublished source.
    async fn release_source(
        &self,
        source: Arc<dyn AudioSource>,
        sid: Option<TrackSid>,
        captured: bool,
        room: Arc<dyn RtcRoom>,
        spawner: (Arc<TaskSet>, Arc<dyn Spawner>),
    ) -> Closed {
        let mut outcome = Closed::Clean;
        if captured {
            match self.clear_source(source.as_ref(), ClearedAudio::Dropped) {
                Ok((run, _)) => self.report(run),
                Err(error) => outcome = outcome.and(cleanup_outcome(Err(error), "audio queue")),
            }
            let report = self.lock().playback.close_finished();
            self.report(report);
        }
        let released = match sid {
            Some(sid) => retire_publication(room, source, sid, spawner).await,
            None => cleanup_outcome(source.close(&telemetry::Cx::NONE).await, "audio source"),
        };
        outcome.and(released)
    }
}

/// The agent's audio on its published track: frames rebuffered into a backlog, forwarded into the
/// track's source by one pump, each flushed segment finished by one watcher.
pub struct ParticipantAudioOutput {
    room: Arc<dyn RtcRoom>,
    spawner: Arc<dyn Spawner>,
    config: AudioOutputConfig,
    shared: Arc<Shared>,
    /// The pump, the watcher, the progress reporter and the track creation: for the life of the
    /// output, not one per segment. Cancelled by the close.
    started: Mutex<Vec<ScopedTask>>,
    /// Those, the close's cleanup and the source closes that outlive a close waiter.
    tasks: Arc<TaskSet>,
}

impl ParticipantAudioOutput {
    pub fn new(
        room: Arc<dyn RtcRoom>,
        clock: Arc<dyn Clock>,
        spawner: Arc<dyn Spawner>,
        config: AudioOutputConfig,
    ) -> Arc<Self> {
        let sample_rate = config.publish.sample_rate;
        let num_channels = config.publish.num_channels;
        let state = State {
            playback: Playback::new(
                sample_rate,
                num_channels,
                lk_agents_voice::room_io::machine::output::TAKEN_AHEAD_MS,
            ),
            source: None,
            publication: Publication::default(),
            cleanup_finished: false,
            cleanup_outcome: None,
            cleanup_deadline: None,
        };
        Arc::new(ParticipantAudioOutput {
            room,
            spawner,
            shared: Arc::new(Shared {
                clock,
                tracker: Arc::new(crate::voice::playback::Tracker::new()),
                state: Mutex::new(state),
                changed: signal::signal(()).0,
                sample_rate,
            }),
            started: Mutex::new(Vec::new()),
            tasks: Arc::default(),
            config,
        })
    }

    fn begin_start(&self) {
        let mut started = self.started.lock();
        if self.shared.lock().publication.begin() {
            let (tasks, spawner) = (&self.tasks, self.spawner.as_ref());
            started.push(tasks.scoped(
                spawner,
                "audio output pump",
                self.shared.clone().forward_audio(),
            ));
            started.push(tasks.scoped(
                spawner,
                "playout watcher",
                self.shared.clone().wait_for_playout(),
            ));
            started.push(tasks.scoped(
                spawner,
                "progress reporter",
                self.shared.clone().report_progress(),
            ));
            let room = self.room.clone();
            let shared = self.shared.clone();
            let options = self.config.publish.clone();
            let self_spawner = (self.tasks.clone(), self.spawner.clone());
            // Creation belongs to the output, even when the caller abandons start(). Close drains
            // this task before releasing its handles, so a late SID can always be unpublished.
            started.push(tasks.scoped(spawner, "track creation", async move {
                let _settles = CreationGuard(shared.clone());
                let lk_agents_abi::voice::rtc::PublishedAudioTrack { source, publication } =
                    match room.local().publish_audio_track(&telemetry::Cx::NONE, options).await {
                        Ok(published) => published,
                        Err(error) => {
                            shared.lock().publication.fail(error.into());
                            shared.wake();
                            return;
                        }
                    };
                let adopted = {
                    let mut state = shared.lock();
                    if state.publication.adopt(publication.sid().clone()) {
                        state.source = Some(source.clone());
                        true
                    } else {
                        false
                    }
                };
                if !adopted {
                    let outcome = retire_publication(
                        room.clone(),
                        source,
                        publication.sid().clone(),
                        self_spawner,
                    )
                    .await;
                    let mut state = shared.lock();
                    state.cleanup_outcome =
                        Some(state.cleanup_outcome.unwrap_or(Closed::Clean).and(outcome));
                    drop(state);
                    shared.lock().publication.creation_retired();
                    shared.wake();
                    return;
                }
                shared.wake();
                match publication.wait_for_subscription(&telemetry::Cx::NONE).await {
                    Ok(()) => shared.lock().publication.ready(),
                    Err(error) => shared.lock().publication.fail(error.into()),
                }
                shared.wake();
            }));
        }
    }

    /// The published track's sid, once published.
    pub fn published(&self) -> Option<TrackSid> {
        self.shared.lock().publication.sid().cloned()
    }

    pub async fn start(&self) -> Result<()> {
        self.begin_start();
        self.shared.wait_for(|state| state.publication.outcome()).await
    }

    async fn capture_chunk(
        &self,
        segment: Option<PlaybackSegment>,
        frame: &AudioFrame,
    ) -> Result<()> {
        self.shared.wait_until(|s| s.publication.outcome().is_some()).await;
        loop {
            let mut parked = self.shared.changed.cell();
            let queued = {
                let mut st = self.shared.lock();
                if let Some(Err(error)) = st.publication.outcome() {
                    drop(st);
                    let open = self.shared.tracker.current_segment();
                    self.shared.report(Playback::capture_refused(open));
                    return Err(error);
                }
                match st.playback.capture(segment, frame) {
                    CaptureAdmission::Accepted { wake } => Some(wake),
                    CaptureAdmission::Wait => None,
                }
            };
            match queued {
                Some(woke) => {
                    if woke {
                        self.shared.wake();
                    }
                    return Ok(());
                }
                None => drop(parked.changed().await),
            }
        }
    }

    /// Stops the frame and progress producers before the terminal playback event. Creation keeps
    /// its separate obligation to deliver or retire the track, even if start() was cancelled.
    fn stop_producers(&self) {
        let stopped: Vec<_> = {
            let mut started = self.started.lock();
            let producers = started.len().min(PRODUCERS);
            started.drain(..producers).collect()
        };
        drop(stopped);
    }

    pub async fn aclose(&self) -> Closed {
        let requested_deadline = self.shared.clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        let (first, captured, deadline) = {
            let mut state = self.shared.lock();
            let first = !state.playback.closed();
            let captured = state.playback.close();
            state.publication.close();
            let deadline = *state.cleanup_deadline.get_or_insert(requested_deadline);
            (first, captured, deadline)
        };
        self.shared.wake();
        if first {
            self.stop_producers();
            let spawner = (self.tasks.clone(), self.spawner.clone());
            let cleanup = self.shared.clone().retire(self.room.clone(), spawner, captured);
            self.tasks.spawn(self.spawner.as_ref(), "audio output cleanup", cleanup);
        }
        let remaining = deadline.saturating_duration_since(self.shared.clock.now());
        let settled = timeout(
            self.shared.clock.as_ref(),
            remaining,
            self.shared.wait_until(|s| s.cleanup_finished),
        )
        .await
        .is_ok();
        let outcome = {
            let mut state = self.shared.lock();
            if !settled {
                state.cleanup_outcome = Some(Closed::TimedOut);
            }
            state.cleanup_outcome.unwrap_or(Closed::TimedOut)
        };
        if settled {
            let started = std::mem::take(&mut *self.started.lock());
            drop(started);
        }
        outcome
    }
}

/// An output dropped unclosed leaves its tasks to their set: track creation must still deliver
/// or retire the track.
impl Drop for ParticipantAudioOutput {
    fn drop(&mut self) {
        self.started.get_mut().drain(..).for_each(ScopedTask::release);
    }
}

async fn retire_publication(
    room: Arc<dyn RtcRoom>,
    source: Arc<dyn AudioSource>,
    sid: TrackSid,
    (tasks, spawner): (Arc<TaskSet>, Arc<dyn Spawner>),
) -> Closed {
    // Source closure and SID retirement are separate obligations: either SDK call may hang.
    // This task retains both receipts after a close waiter reports its deadline outcome.
    let (closed, closing) = tokio::sync::oneshot::channel();
    tasks.spawn(spawner.as_ref(), "audio source close", async move {
        let outcome = cleanup_outcome(source.close(&telemetry::Cx::NONE).await, "audio source");
        let _ = closed.send(outcome);
    });
    let unpublished = cleanup_outcome(
        room.local().unpublish_track(&telemetry::Cx::NONE, &sid).await,
        "audio publication",
    );
    unpublished.and(closing.await.unwrap_or(Closed::Failed))
}

/// A `Closed` carries no error, so a failed cleanup is logged here, where it happened.
fn cleanup_outcome(result: std::result::Result<(), RtcError>, resource: &str) -> Closed {
    let Err(error) = result else { return Closed::Clean };
    log::error!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "room {resource} cleanup failed");
    Closed::Failed
}

impl AudioOutput for ParticipantAudioOutput {
    fn label(&self) -> &str {
        "RoomIO"
    }

    fn tracker(&self) -> &Arc<dyn PlaybackTracker> {
        &self.shared.tracker
    }

    fn capabilities(&self) -> AudioOutputCapabilities {
        AudioOutputCapabilities { pause: true }
    }

    fn sample_rate(&self) -> Option<u32> {
        Some(self.shared.sample_rate)
    }

    fn capture<'a>(
        &'a self,
        _cx: &telemetry::Cx,
        frame: &'a AudioFrame,
    ) -> lk_agents_abi::BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            let segment = self.shared.tracker.current_segment();
            self.shared.lock().playback.validate(frame)?;
            for chunk in capture_chunks(frame) {
                self.capture_chunk(segment, &chunk).await?;
            }
            Ok(())
        })
    }

    fn begin_segment(&self, segment: PlaybackSegment) -> Result<()> {
        if !self.shared.tracker.begin_segment(segment) {
            return Err(lk_agents_abi::voice::io::IoError::Rtc(
                "playback segment is already active".into(),
            ));
        }
        self.shared.lock().playback.begin_segment(segment);
        Ok(())
    }

    fn flush_segment(&self) {
        if self.shared.lock().playback.flush() {
            self.shared.wake();
        }
    }

    fn clear_buffer(&self) {
        let src = {
            let mut st = self.shared.lock();
            if !st.playback.clear() {
                return;
            }
            st.source.clone()
        };
        self.shared.wake();
        if let Some(src) = src
            && let Some((report, _)) = self.shared.source_result(
                src.as_ref(),
                self.shared.clear_source(src.as_ref(), ClearedAudio::Dropped),
            )
        {
            self.shared.report(report);
        }
    }

    fn pause(&self) {
        let src = {
            let mut st = self.shared.lock();
            if !st.playback.pause() {
                return;
            }
            st.source.clone()
        };
        let Some(src) = src else { return };
        let cleared = self.shared.clear_source(src.as_ref(), ClearedAudio::Parked);
        let Some((report, discarded)) = self.shared.source_result(src.as_ref(), cleared) else {
            return;
        };
        self.shared.report(report);
        self.shared.lock().playback.paused_clear(discarded);
    }

    fn resume(&self) {
        if self.shared.lock().playback.resume() {
            self.shared.wake();
        }
    }
}

/// The source's queued audio; the SDK's figure is float seconds.
fn source_queued(src: &dyn AudioSource) -> std::result::Result<Duration, RtcError> {
    src.queued_seconds().map(lk_agents_abi::utils::clock::secs)
}

/// Fails the publication if its creation task ends before settling it (a cancel, a panic), so
/// no wait on the publication outlives the task.
struct CreationGuard(Arc<Shared>);

impl Drop for CreationGuard {
    fn drop(&mut self) {
        let unsettled = {
            let mut state = self.0.lock();
            let unsettled = state.publication.outcome().is_none();
            if unsettled {
                state.publication.fail(IoError::Rtc("the track creation ended".into()));
            }
            unsettled
        };
        if unsettled {
            self.0.wake();
        }
    }
}
