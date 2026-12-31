use lk_agents_abi::voice::io::{IoError, PlaybackFinished, PlaybackSegment, Result};
use lk_agents_abi::voice::rtc::{PlaybackInfo, TrackSid, frame_duration};
use lk_agents_abi::{AudioFrame, Ts};
use lk_agents_media::AudioByteStream;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::time::Duration;

/// Where the current segment is. A pause is beside it (`Playback::paused`), so resume plays on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Capturing,
    /// Flushed: closed to new frames, the source still playing what it holds.
    Flushed,
    /// A clear landed: backlog gone, source cut; the segment finishes interrupted.
    Cutting,
}

/// Frames handed to the source that may still be queued there, oldest first. A pause's cut returns
/// the last `discarded` of these to the backlog; pruned as the queue drains.
#[derive(Default)]
struct Handed {
    frames: VecDeque<AudioFrame>,
    total: Duration,
}

impl Handed {
    fn push(&mut self, frame: AudioFrame) {
        self.total += frame_duration(&frame);
        self.frames.push_back(frame);
    }

    /// Drop every frame that has fully played: `queued` is what the source still holds.
    fn prune(&mut self, queued: Duration) {
        while let Some(front) = self.frames.front() {
            let len = frame_duration(front);
            if self.total.saturating_sub(len) < queued {
                break;
            }
            self.total -= len;
            self.frames.pop_front();
        }
    }

    fn clear(&mut self) {
        self.frames.clear();
        self.total = Duration::ZERO;
    }

    /// The last `discarded` of audio handed, boundary frame trimmed to its unheard part.
    fn take_last(&mut self, discarded: Duration) -> Vec<AudioFrame> {
        let mut out = Vec::new();
        let mut taken = Duration::ZERO;
        while taken < discarded {
            let Some(frame) = self.frames.pop_back() else { break };
            let len = frame_duration(&frame);
            let need = discarded - taken;
            if len > need {
                out.push(tail_of(&frame, need));
                taken = discarded;
            } else {
                out.push(frame);
                taken += len;
            }
        }
        self.clear();
        out.reverse();
        out
    }
}

/// The last `keep` of `frame`, on a sample boundary.
fn tail_of(frame: &AudioFrame, keep: Duration) -> AudioFrame {
    let channels = usize::from(frame.num_channels.max(1));
    let keep_samples = ((keep.as_secs_f64() * f64::from(frame.sample_rate)).round() as u32)
        .min(frame.samples_per_channel);
    let drop_bytes =
        ((frame.samples_per_channel - keep_samples) as usize * channels * 2).min(frame.data.len());
    AudioFrame::new(
        frame.data[drop_bytes..].to_vec(),
        frame.sample_rate,
        frame.num_channels,
        keep_samples,
    )
}

/// A captured frame in 50 ms chunks, so one long frame cannot hold the whole backlog; a frame
/// that fits passes through unchanged.
pub fn capture_chunks(frame: &AudioFrame) -> Vec<Cow<'_, AudioFrame>> {
    let sample_bytes = usize::from(frame.num_channels) * 2;
    let chunk_bytes = (frame.sample_rate as usize / 20).max(1) * sample_bytes;
    if frame.data.len() <= chunk_bytes {
        return vec![Cow::Borrowed(frame)];
    }
    frame
        .data
        .chunks(chunk_bytes)
        .map(|bytes| {
            Cow::Owned(AudioFrame::new(
                bytes.to_vec(),
                frame.sample_rate,
                frame.num_channels,
                (bytes.len() / sample_bytes) as u32,
            ))
        })
        .collect()
}

/// The progressed-run ledger, in the segment's captured timeline; the playhead comes from
/// [`PlaybackInfo`].
#[derive(Debug, Default)]
struct Ledger {
    /// A frame of this segment reached the source (`playback_started` reported); not while paused.
    started: bool,
    run_offset: Duration,
    /// Source position at the end of all accepted frames, including re-fed audio.
    captured: Duration,
    /// Start of the next continuous stretch, independent of when progress is sampled.
    next_start: Option<Ts>,
    /// When the source runs dry if nothing more is captured.
    dry_at: Option<Ts>,
    /// What this segment has played: the closed runs' durations. A cut source reports nothing, so
    /// the finished position is read here.
    played: Duration,
    /// Audio a pause cut and re-fed: counted twice by the source, once here.
    refed: Duration,
    /// The source-side position the current window started at (the source resets per
    /// `wait_for_playout`, and a pause can drain it more than once).
    window_base: Duration,
    /// Heard audio from source windows already consumed by wait_for_playout.
    settled_played: Duration,
}

struct Run {
    started_at: Ts,
    offset: Duration,
    duration: Duration,
}

/// Queue boundary before a source read that can race the next capture.
pub struct ProgressTick {
    segment: Option<PlaybackSegment>,
    captured: Duration,
    dry_at: Option<Ts>,
}

impl Ledger {
    fn report_run(
        &mut self,
        playhead: Duration,
        ended_at: Ts,
        resumes_at: Option<Duration>,
    ) -> Option<Run> {
        // A run cannot outlast the audio the source actually held, however late we noticed.
        let ended_at = match self.dry_at {
            Some(dry) if dry < ended_at => dry,
            Some(_) | None => ended_at,
        };
        let duration = playhead.saturating_sub(self.run_offset);
        self.played += duration;
        let run = (!duration.is_zero()).then(|| Run {
            started_at: self.next_start.unwrap_or_else(|| ended_at.saturating_sub(duration)),
            offset: self.run_offset.saturating_sub(self.refed),
            duration,
        });
        self.run_offset = resumes_at.unwrap_or(playhead).max(self.run_offset);
        self.next_start = None;
        self.dry_at = None;
        run
    }
}

/// Speaker progress in the segment's captured timeline.
#[derive(Debug)]
pub struct Progress {
    pub started_at: Ts,
    pub offset: Duration,
    pub duration: Duration,
}

/// A source observation retains the segment that requested it across asynchronous execution.
#[derive(Debug)]
pub enum PlaybackReport {
    Started { segment: PlaybackSegment, at: Ts },
    Progressed { segment: PlaybackSegment, progress: Progress },
    Finished { segment: PlaybackSegment, event: PlaybackFinished },
}

/// What becomes of the audio a cleared source queue discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClearedAudio {
    /// A pause: re-fed on resume, so the timeline resumes past the discard.
    Parked,
    /// A cut: gone, so the timeline resumes where the source does.
    Dropped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureAdmission {
    Accepted { wake: bool },
    Wait,
}

/// How much of a reply the room output takes ahead of what it has sent: a voice synthesizes faster
/// than it plays, so the audio (and the pauses the transcript is placed by) is in hand long before
/// it is heard. The first frame is never held; a clear drops what is ahead.
pub const TAKEN_AHEAD_MS: u32 = 60_000;

/// The room output data plane. Resource handles and waits live in its performer.
pub struct Playback {
    segment: Option<PlaybackSegment>,
    phase: Phase,
    paused: bool,
    backlog: VecDeque<AudioFrame>,
    in_flight: bool,
    closed: bool,
    refed: usize,
    handed: Handed,
    ledger: Ledger,
    bstream: AudioByteStream,
    pending: usize,
    sample_rate: u32,
    num_channels: u16,
    max_buffer_bytes: usize,
}

impl Playback {
    pub fn new(sample_rate: u32, num_channels: u16, queue_size_ms: u32) -> Self {
        Self {
            segment: None,
            phase: Phase::Idle,
            paused: false,
            backlog: VecDeque::new(),
            in_flight: false,
            closed: false,
            refed: 0,
            handed: Handed::default(),
            ledger: Ledger::default(),
            bstream: AudioByteStream::new(sample_rate, num_channels, Some(sample_rate / 20), true),
            pending: 0,
            sample_rate,
            num_channels,
            max_buffer_bytes: (sample_rate as usize * usize::from(num_channels) * 2)
                .saturating_mul(queue_size_ms.max(100) as usize)
                / 1000,
        }
    }

    pub fn begin_segment(&mut self, segment: PlaybackSegment) {
        if self.phase == Phase::Idle {
            self.segment = Some(segment);
        }
    }

    pub fn segment(&self) -> Option<PlaybackSegment> {
        self.segment
    }
    pub fn closed(&self) -> bool {
        self.closed
    }
    pub fn drained(&self) -> bool {
        self.backlog.is_empty() && !self.in_flight
    }
    pub fn ready_to_finish(&self) -> bool {
        matches!(self.phase, Phase::Flushed | Phase::Cutting)
    }
    pub fn finish_held(&self) -> bool {
        self.paused && self.phase == Phase::Flushed
    }
    pub fn playing(&self) -> bool {
        self.ledger.started && !self.paused && self.phase != Phase::Idle
    }
    pub fn paused(&self) -> bool {
        self.paused
    }
    pub fn cutting(&self) -> bool {
        self.phase == Phase::Cutting
    }
    pub fn dry_at(&self) -> Option<Ts> {
        self.ledger.dry_at
    }
    pub fn window_position(&self, info: PlaybackInfo) -> Duration {
        self.ledger.window_base + playhead(info)
    }

    pub fn validate(&self, frame: &AudioFrame) -> Result<()> {
        if frame.sample_rate != self.sample_rate
            || frame.num_channels != self.num_channels
            || frame.num_channels == 0
            || self.max_buffer_bytes == 0
            || frame.data.len()
                != frame.samples_per_channel as usize * usize::from(frame.num_channels) * 2
        {
            return Err(IoError::Rtc("room audio frame must match the output format".into()));
        }
        Ok(())
    }

    pub fn capture(
        &mut self,
        segment: Option<PlaybackSegment>,
        frame: &AudioFrame,
    ) -> CaptureAdmission {
        if self.closed || !matches!(self.phase, Phase::Idle | Phase::Capturing) {
            return CaptureAdmission::Wait;
        }
        let buffered =
            self.pending + self.backlog.iter().map(|frame| frame.data.len()).sum::<usize>();
        if frame.data.len() > self.max_buffer_bytes.saturating_sub(buffered) {
            return CaptureAdmission::Wait;
        }
        if self.phase == Phase::Idle {
            self.segment = segment;
        }
        self.phase = Phase::Capturing;
        let already_framed = self.pending == 0
            && frame.sample_rate == self.sample_rate
            && frame.num_channels == self.num_channels
            && frame.samples_per_channel == self.sample_rate / 20;
        let frames = if already_framed {
            vec![frame.clone()]
        } else {
            self.pending += frame.data.len();
            let frames = self.bstream.push(&frame.data);
            let emitted: usize = frames.iter().map(|frame| frame.data.len()).sum();
            self.pending = self.pending.saturating_sub(emitted);
            frames
                .into_iter()
                .map(|frame| {
                    AudioFrame::new(
                        frame.data,
                        self.sample_rate,
                        self.num_channels,
                        frame.samples_per_channel,
                    )
                })
                .collect()
        };
        let wake = !frames.is_empty();
        self.backlog.extend(frames);
        CaptureAdmission::Accepted { wake }
    }

    pub fn next_frame(&mut self) -> Option<AudioFrame> {
        if self.paused || self.closed {
            return None;
        }
        let frame = self.backlog.pop_front()?;
        self.in_flight = true;
        self.refed = self.refed.saturating_sub(1);
        Some(frame)
    }

    pub fn captured(&mut self, frame: AudioFrame, queued: Duration) {
        // The first capture can start long after submission. Prefer its queue clock
        // while it still holds audio, but never move samples already reported.
        if self.ledger.captured.is_zero() && self.ledger.played.is_zero() && !queued.is_zero() {
            self.ledger.next_start = None;
        }
        self.ledger.captured += frame_duration(&frame);
        self.ledger.dry_at = None;
        self.handed.push(frame);
        self.handed.prune(queued);
    }

    pub fn capture_settled(&mut self) {
        self.in_flight = false;
    }

    pub fn submitted(&mut self, now: Ts) -> Option<PlaybackReport> {
        let first = !std::mem::replace(&mut self.ledger.started, true);
        if first {
            self.ledger.next_start = Some(now);
            self.segment.map(|segment| PlaybackReport::Started { segment, at: now })
        } else {
            None
        }
    }

    pub fn progress_tick(&self) -> ProgressTick {
        ProgressTick {
            segment: self.segment,
            captured: self.ledger.captured,
            dry_at: self.ledger.dry_at,
        }
    }

    pub fn progressed(
        &mut self,
        info: PlaybackInfo,
        now: Ts,
        tick: Option<ProgressTick>,
    ) -> Option<PlaybackReport> {
        let at = self.window_position(info);
        if tick.as_ref().is_some_and(|t| t.segment != self.segment || at < self.ledger.run_offset) {
            return None;
        }
        let ledger = &mut self.ledger;
        let dry = ledger.dry_at;
        let start = ledger.next_start;
        let run = ledger.report_run(at, now, None);
        if let Some(tick) = tick {
            // A timer tick cannot split continuous speech. Only a source position at
            // the observed queue end confirms that the last sample played.
            let drained = tick.dry_at.is_some_and(|end| now >= end) && at == tick.captured;
            if !drained {
                ledger.dry_at = dry;
                ledger.next_start =
                    run.as_ref().map(|r| r.started_at.saturating_add(r.duration)).or(start);
            } else if ledger.captured > at
                && let Some(end) = dry
            {
                // Capture completed while the source read was in flight. Its deadline
                // belongs to the refill, even though the report closes the old queue.
                ledger.dry_at = Some(end);
                ledger.next_start = Some(end.saturating_sub(ledger.captured - at));
            }
        }
        self.report(run)
    }

    pub fn cleared(
        &mut self,
        before: PlaybackInfo,
        after: PlaybackInfo,
        now: Ts,
        audio: ClearedAudio,
    ) -> (Option<PlaybackReport>, Duration) {
        let (before, after) = (self.window_position(before), self.window_position(after));
        let discarded = after.saturating_sub(before);
        let resumes_at = match audio {
            ClearedAudio::Parked => before + discarded,
            ClearedAudio::Dropped => after,
        };
        let run = self.ledger.report_run(before, now, Some(resumes_at));
        if audio == ClearedAudio::Parked {
            self.ledger.refed += discarded;
        }
        (self.report(run), discarded)
    }

    pub fn park_captured(&mut self, frame: AudioFrame, discarded: Duration) {
        self.handed.clear();
        if discarded.is_zero() || self.closed {
            return;
        }
        let owed =
            if discarded < frame_duration(&frame) { tail_of(&frame, discarded) } else { frame };
        let at = self.refed.min(self.backlog.len());
        self.backlog.insert(at, owed);
        self.refed = at + 1;
    }

    pub fn cut_captured(&mut self, info: PlaybackInfo) {
        self.ledger.run_offset = self.ledger.run_offset.max(self.window_position(info));
        self.handed.clear();
    }

    pub fn source_queued(&mut self, now: Ts, queued: Duration) {
        let dry = now.saturating_add(queued);
        self.ledger.dry_at = Some(dry);
        if self.ledger.next_start.is_none() && self.ledger.captured > self.ledger.run_offset {
            self.ledger.next_start =
                Some(dry.saturating_sub(self.ledger.captured - self.ledger.run_offset));
        }
    }

    /// One `wait_for_playout` window of `segment` drained. False when the segment is no longer
    /// the one finishing.
    pub fn settled(&mut self, segment: Option<PlaybackSegment>, info: PlaybackInfo) -> bool {
        if self.segment != segment {
            return false;
        }
        self.ledger.window_base += playhead(info);
        self.ledger.settled_played += info.played;
        true
    }

    /// The finish over every window settled so far (a pause can make the source run dry more than
    /// once). `None` while the source still holds `queued` audio: the pause put
    /// some back, so the watcher waits for playout again.
    pub fn finish(
        &mut self,
        segment: Option<PlaybackSegment>,
        queued: Duration,
        now: Ts,
    ) -> Option<Vec<PlaybackReport>> {
        if !queued.is_zero() {
            return None;
        }
        if self.segment != segment || !self.ready_to_finish() || self.finish_held() {
            return Some(Vec::new());
        }
        let interrupted = self.phase == Phase::Cutting;
        let run = self.ledger.report_run(self.ledger.window_base, now, None);
        let mut reports = self.report(run).into_iter().collect::<Vec<_>>();
        let ledger = std::mem::take(&mut self.ledger);
        self.handed.clear();
        self.phase = Phase::Idle;
        if let Some(segment) = self.segment.take() {
            reports.push(PlaybackReport::Finished {
                segment,
                event: PlaybackFinished {
                    playback_position: ledger.played.max(ledger.settled_played),
                    interrupted,
                    synchronized_transcript: None,
                },
            });
        }
        Some(reports)
    }

    pub fn flush(&mut self) -> bool {
        self.pending = 0;
        let frames = self
            .bstream
            .flush()
            .into_iter()
            .map(|frame| {
                AudioFrame::new(
                    frame.data,
                    self.sample_rate,
                    self.num_channels,
                    frame.samples_per_channel,
                )
            })
            .collect::<Vec<_>>();
        let tail = !frames.is_empty() && !self.closed;
        if !self.closed {
            self.backlog.extend(frames);
        }
        let watch = self.phase == Phase::Capturing;
        if watch {
            self.phase = Phase::Flushed;
        }
        tail || watch
    }

    pub fn clear(&mut self) -> bool {
        self.bstream.clear();
        self.pending = 0;
        if !matches!(self.phase, Phase::Capturing | Phase::Flushed) {
            return false;
        }
        self.phase = Phase::Cutting;
        self.discard_backlog();
        true
    }

    pub fn pause(&mut self) -> bool {
        !std::mem::replace(&mut self.paused, true)
    }
    pub fn paused_clear(&mut self, discarded: Duration) {
        let frames = self.handed.take_last(discarded);
        if !self.closed {
            self.refed += frames.len();
            for frame in frames.into_iter().rev() {
                self.backlog.push_front(frame);
            }
        }
    }
    pub fn resume(&mut self) -> bool {
        std::mem::replace(&mut self.paused, false)
    }

    pub fn close(&mut self) -> bool {
        let captured = self.phase != Phase::Idle;
        self.closed = true;
        self.phase = Phase::Idle;
        self.paused = false;
        self.discard_backlog();
        self.handed.clear();
        self.bstream.clear();
        self.pending = 0;
        captured
    }

    pub fn interrupted(&mut self, source_played: Option<Duration>, now: Ts) -> Vec<PlaybackReport> {
        let captured = self.phase != Phase::Idle;
        self.phase = Phase::Idle;
        self.paused = false;
        self.discard_backlog();
        self.handed.clear();
        self.bstream.clear();
        self.pending = 0;
        let played = source_played
            .map(|played| self.ledger.settled_played + played)
            .unwrap_or(self.ledger.played)
            .max(self.ledger.played);
        let at = self.ledger.run_offset + played.saturating_sub(self.ledger.played);
        let run = self.ledger.report_run(at, now, None);
        let mut reports = self.report(run).into_iter().collect::<Vec<_>>();
        self.ledger = Ledger::default();
        if captured && let Some(segment) = self.segment.take() {
            reports.push(PlaybackReport::Finished {
                segment,
                event: PlaybackFinished {
                    playback_position: played,
                    interrupted: true,
                    synchronized_transcript: None,
                },
            });
        }
        reports
    }

    /// A capture the failed publication refused: the segment the capture may already have
    /// opened finishes interrupted at 0.
    pub fn capture_refused(open: Option<PlaybackSegment>) -> Option<PlaybackReport> {
        Some(PlaybackReport::Finished {
            segment: open?,
            event: PlaybackFinished {
                playback_position: Duration::ZERO,
                interrupted: true,
                synchronized_transcript: None,
            },
        })
    }

    pub fn close_finished(&mut self) -> Option<PlaybackReport> {
        let segment = self.segment.take()?;
        Some(PlaybackReport::Finished {
            segment,
            event: PlaybackFinished {
                playback_position: self.ledger.played,
                interrupted: true,
                synchronized_transcript: None,
            },
        })
    }

    fn report(&self, run: Option<Run>) -> Option<PlaybackReport> {
        let segment = self.segment?;
        let run = run?;
        Some(PlaybackReport::Progressed {
            segment,
            progress: Progress {
                started_at: run.started_at,
                offset: run.offset,
                duration: run.duration,
            },
        })
    }
    fn discard_backlog(&mut self) {
        self.backlog.clear();
        self.refed = 0;
    }
}

fn playhead(info: PlaybackInfo) -> Duration {
    info.played + info.discarded
}

#[derive(Default)]
enum PublicationPhase {
    #[default]
    Idle,
    Creating,
    Subscribing(TrackSid),
    Ready(TrackSid),
    Failed {
        error: IoError,
        sid: Option<TrackSid>,
    },
    Closed {
        creating: bool,
        sid: Option<TrackSid>,
    },
}

#[derive(Default)]
pub struct Publication {
    phase: PublicationPhase,
}

impl Publication {
    pub fn begin(&mut self) -> bool {
        if !matches!(self.phase, PublicationPhase::Idle) {
            return false;
        }
        self.phase = PublicationPhase::Creating;
        true
    }

    /// Install the source in the same transition, or retain it for retirement.
    pub fn adopt(&mut self, sid: TrackSid) -> bool {
        if !matches!(self.phase, PublicationPhase::Creating) {
            return false;
        }
        self.phase = PublicationPhase::Subscribing(sid);
        true
    }

    /// The published track, once published and until closed.
    pub fn sid(&self) -> Option<&TrackSid> {
        match &self.phase {
            PublicationPhase::Subscribing(sid) | PublicationPhase::Ready(sid) => Some(sid),
            _ => None,
        }
    }

    pub fn creation_retired(&mut self) {
        if let PublicationPhase::Closed { creating, .. } = &mut self.phase {
            *creating = false;
        }
    }

    pub fn creating(&self) -> bool {
        matches!(
            self.phase,
            PublicationPhase::Creating | PublicationPhase::Closed { creating: true, .. }
        )
    }

    pub fn ready(&mut self) {
        if let PublicationPhase::Subscribing(sid) = &self.phase {
            self.phase = PublicationPhase::Ready(sid.clone());
        }
    }

    pub fn fail(&mut self, error: IoError) {
        self.phase = match std::mem::take(&mut self.phase) {
            PublicationPhase::Creating => PublicationPhase::Failed { error, sid: None },
            PublicationPhase::Subscribing(sid) | PublicationPhase::Ready(sid) => {
                PublicationPhase::Failed { error, sid: Some(sid) }
            }
            PublicationPhase::Closed { sid, .. } => {
                PublicationPhase::Closed { creating: false, sid }
            }
            other => other,
        };
    }

    pub fn outcome(&self) -> Option<Result<()>> {
        match &self.phase {
            PublicationPhase::Ready(_) => Some(Ok(())),
            PublicationPhase::Failed { error, .. } => Some(Err(error.clone())),
            PublicationPhase::Closed { .. } => {
                Some(Err(IoError::Rtc("room audio output is closed".into())))
            }
            PublicationPhase::Idle
            | PublicationPhase::Creating
            | PublicationPhase::Subscribing(_) => None,
        }
    }

    pub fn close(&mut self) {
        self.phase = match std::mem::take(&mut self.phase) {
            PublicationPhase::Creating => PublicationPhase::Closed { creating: true, sid: None },
            PublicationPhase::Subscribing(sid) | PublicationPhase::Ready(sid) => {
                PublicationPhase::Closed { creating: false, sid: Some(sid) }
            }
            PublicationPhase::Failed { sid, .. } => {
                PublicationPhase::Closed { creating: false, sid }
            }
            PublicationPhase::Idle => PublicationPhase::Closed { creating: false, sid: None },
            closed @ PublicationPhase::Closed { .. } => closed,
        };
    }

    pub fn retire(&mut self) -> Option<TrackSid> {
        match &mut self.phase {
            PublicationPhase::Closed { sid, .. } => sid.take(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_media::recorder::{PcmFrame, PcmRecordingEncoder, Recorder, SegmentPlacer};

    fn at(ms: u64) -> Ts {
        Ts::ZERO.saturating_add(Duration::from_millis(ms))
    }

    fn info(ms: u64) -> PlaybackInfo {
        PlaybackInfo { played: Duration::from_millis(ms), ..Default::default() }
    }

    fn start(delay: u64) -> (Playback, AudioFrame) {
        let mut playback = Playback::new(48_000, 1, 1000);
        let frame = AudioFrame::new(vec![0; 4800], 48_000, 1, 2400);
        playback.capture(Some(PlaybackSegment { attachment: 1, segment: 1 }), &frame);
        playback.submitted(at(0));
        playback.captured(frame.clone(), Duration::from_millis(50));
        playback.source_queued(at(delay), Duration::from_millis(50));
        (playback, frame)
    }

    fn tick_start(playback: &mut Playback, played: u64, now: u64) -> Ts {
        let Some(PlaybackReport::Progressed { progress, .. }) =
            playback.progressed(info(played), at(now), Some(playback.progress_tick()))
        else {
            panic!("missing playback progress");
        };
        progress.started_at
    }

    #[test]
    fn delayed_capture_and_late_ticks_do_not_move_the_first_samples() {
        let (mut playback, _) = start(100);
        assert_eq!(tick_start(&mut playback, 20, 122), at(100));
        assert_eq!(tick_start(&mut playback, 40, 143), at(120));
    }

    #[test]
    fn a_pause_after_a_tick_preserves_the_gap_even_without_new_audio() {
        let (mut playback, frame) = start(0);
        assert_eq!(tick_start(&mut playback, 20, 20), at(0));
        playback.pause();
        playback.cleared(
            info(20),
            PlaybackInfo {
                played: Duration::from_millis(20),
                discarded: Duration::from_millis(30),
            },
            at(21),
            ClearedAudio::Parked,
        );
        playback.resume();
        playback.submitted(at(60));
        playback.captured(tail_of(&frame, Duration::from_millis(30)), Duration::from_millis(30));
        playback.source_queued(at(65), Duration::from_millis(25));
        let resumed = PlaybackInfo {
            played: Duration::from_millis(40),
            discarded: Duration::from_millis(30),
        };
        let Some(PlaybackReport::Progressed { progress, .. }) =
            playback.progressed(resumed, at(83), Some(playback.progress_tick()))
        else {
            panic!("missing progress")
        };
        assert_eq!(progress.started_at, at(60));
    }

    #[test]
    fn a_refill_does_not_hide_a_drain_observed_before_capture_completed() {
        for (played, resumed) in [(50, 63), (49, 50)] {
            for refill_first in [false, true] {
                let (mut playback, frame) = start(0);
                playback.submitted(at(49));
                let tick = playback.progress_tick();
                let observation = info(played);
                let refill = |p: &mut Playback| {
                    let queued = Duration::from_millis(resumed + 50 - 63);
                    p.captured(frame.clone(), queued);
                    p.source_queued(at(63), queued);
                };
                if refill_first {
                    refill(&mut playback);
                }
                let Some(PlaybackReport::Progressed { progress, .. }) =
                    playback.progressed(observation, at(60), Some(tick))
                else {
                    panic!("missing pre-refill progress");
                };
                assert_eq!(progress.started_at, at(0));
                if !refill_first {
                    refill(&mut playback);
                }
                assert_eq!(
                    tick_start(&mut playback, 50 + 80 - resumed, 80),
                    at(if played == 50 { resumed } else { played })
                );
            }
        }
    }

    #[test]
    fn progress_tick_jitter_keeps_recorded_samples_contiguous_until_the_source_drains() {
        let rate = 48_000;
        let samples: Vec<i16> = (1..=3840).collect();
        let frame = AudioFrame::new(lk_agents_media::pcm_bytes(&samples), rate, 1, 3840);
        let mut playback = Playback::new(rate, 1, 1000);
        playback.capture(Some(PlaybackSegment { attachment: 1, segment: 1 }), &frame);
        playback.submitted(Ts::ZERO);
        playback.source_queued(Ts::ZERO, Duration::from_millis(60));

        let mut placer = SegmentPlacer::new();
        placer.capture_frame(0.0, &PcmFrame::from_audio_frame(&frame));
        let mut recorder = Recorder::new(PcmRecordingEncoder::default(), rate, 0.0);
        // The first two observations return 2 and 3 ms late. The queue drains at 60 ms and resumes at 70 ms.
        for (played, now, periodic) in
            [(20, 22, true), (40, 43, true), (60, 60, false), (80, 90, true)]
        {
            let info = PlaybackInfo { played: Duration::from_millis(played), ..Default::default() };
            let at = Ts::ZERO.saturating_add(Duration::from_millis(now));
            let Some(PlaybackReport::Progressed { progress, .. }) =
                playback.progressed(info, at, periodic.then(|| playback.progress_tick()))
            else {
                panic!("missing playback progress");
            };
            let placed = placer
                .on_playback_progressed(
                    progress.started_at.as_secs_f64(),
                    progress.offset.as_secs_f64(),
                    progress.duration.as_secs_f64(),
                )
                .expect("played audio");
            recorder.on_output_placed(&placed);
        }
        recorder.flush_until(0.09).expect("recorded");
        let agent: Vec<_> = recorder.encoder().pcm.iter().skip(1).step_by(2).copied().collect();
        let expected = [&samples[..2880], &[0; 480], &samples[2880..]].concat();
        assert_eq!(agent.len(), expected.len());
        assert_eq!(agent.iter().zip(expected).position(|(a, b)| *a != b), None);
    }
}
