use super::*;
use crate::telemetry;
use crate::websocket::liveness::{Beat, Liveness};
use gaps::Gaps;
use lk_agents_abi::Ts;
use lk_agents_abi::errors::{ErrorKind, Timeout};
use lk_agents_abi::metrics::base::ConnectionAcquired;
use lk_agents_media::Frame;
use lk_agents_media::media_queue::{self, Item};
use lk_agents_net::signal;
use std::ops::ControlFlow;
use transcript::TranscriptMachine;
use wire::Incoming;

// Some providers acknowledge finalization with `session.finalized`; others (Deepgram, AssemblyAI)
// answer with at most a final transcript and keep the socket open, so a quiet period after the
// input ended completes the stream.

/// Quiet period after a post-EOF final transcript that completes a stream with no acknowledgment.
pub(super) const FINAL_TRANSCRIPT_QUIET: Duration = Duration::from_secs(3);

pub(super) struct SttStreamExecutor {
    /// What its retries are announced as.
    pub(super) label: String,
    /// The host object it was built as, which hears each retried failure.
    pub(super) events: Option<Arc<dyn lk_agents_abi::types::provider::ProviderEvents>>,
    pub(super) ws: Arc<dyn WsTransport>,
    /// The context the stream was opened under: its connections carry the identity of its job.
    pub(super) cx: telemetry::Cx,
    pub(super) clock: Arc<dyn Clock>,
    /// The session keyterms when the stream opened; later ones arrive merged into `extra`.
    pub(super) keyterms: Vec<String>,
    pub(super) opts: SttOptions,
    pub(super) vad: Option<Arc<dyn crate::abi::Vad>>,
    /// Seconds added to every timestamp: the caller's, plus the time spent on failed attempts, so
    /// transcripts stay on one linear timeline across reconnects.
    pub(super) offset: f64,
    pub(super) audio_rx: media_queue::AudioReceiver<Flush>,
    pub(super) update_rx: mpsc::UnboundedReceiver<serde_json::Value>,
    pub(super) deferred: Arc<DeferredExtra>,
    pub(super) update_tx: mpsc::UnboundedSender<serde_json::Value>,
    pub(super) event_tx: lk_agents_net::outbox::Outbox<Result<SpeechEvent, ApiError>>,
    pub(super) gate: lk_agents_net::source::InputGate,
    pub(super) stop: tokio_util::sync::CancellationToken,
    pub(super) accepted: lk_agents_abi::Ts,
}

impl SttStreamExecutor {
    async fn failed(&self, error: ApiError) {
        self.gate.fail(error.clone().into());
        self.event_tx.send(Err(error)).await;
    }

    /// `RecognizeStream._main_task`: each failed attempt reconnects, under `conn_options`, with the
    /// audio pushed meanwhile still queued. An attempt that outlived the connect limit had
    /// connected, so the budget restarts.
    pub(super) async fn run(mut self) {
        let mut policy = Policy::from_options(&self.opts.conn_options);
        // The socket adapter observes phase progress within each attempt. Reopening it has one
        // retry owner and retains the operation's original acceptance deadline.
        policy.connect_timeout = None;
        policy.write_timeout = None;
        policy.read_timeout = None;
        let mut steps = Vec::new();
        let mut attempts = Request::start(policy, self.accepted, &mut steps);
        let mut last_start = self.clock.now();
        loop {
            if self.stop.is_cancelled() {
                attempts.cancel(self.clock.now(), &mut Vec::new());
                return;
            }
            let started = self.clock.now();
            attempts.wake(started, None, &mut steps);
            // no phase is timed here: a wake only launches the retry or ends at the total deadline
            if let Some(error) = steps.drain(..).find_map(|step| match step {
                Step::GiveUp(error) => Some(error),
                Step::Retry(backoff) => {
                    let error = backoff.error().clone();
                    let _ = backoff.announce(&self.label, &error);
                    None
                }
                _ => None,
            }) {
                self.failed(error).await;
                return;
            }
            steps.clear();
            let Some(id) = attempts.current() else { return };
            self.offset += started.saturating_duration_since(last_start).as_secs_f64();
            last_start = started;
            let Err(error) = self.attempt().await else {
                attempts.succeeded(id, self.clock.now());
                attempts.closed(id, self.clock.now(), &mut Vec::new());
                return;
            };
            let now = self.clock.now();
            if self
                .opts
                .conn_options
                .attempt_connected(now.saturating_duration_since(started).as_secs_f64(), &error)
            {
                attempts.reset_retries();
            }
            let at = match attempts.attempt_failed(error.clone(), now) {
                Retry::At(backoff) => {
                    let at = backoff.announce(&self.label, &error);
                    if let Some(events) = &self.events {
                        events.failed(error.into(), true);
                    }
                    at
                }
                Retry::GiveUp(_) => {
                    let error = match lk_agents_core::request::terminal_failure(
                        lk_agents_abi::types::retry::RequestKind::SttStream,
                        &error,
                        self.opts.conn_options.max_retry,
                        attempts.retries(),
                    ) {
                        lk_agents_abi::types::retry::RetryDecision::Exhausted(message) => {
                            ApiError::connection(Some(format!("{message}: {error}")))
                        }
                        _ => error,
                    };
                    self.failed(error).await;
                    return;
                }
            };
            use futures_util::future::{Either, select};
            if matches!(
                select(Box::pin(self.clock.wait_until(at)), Box::pin(self.stop.cancelled())).await,
                Either::Right(_)
            ) {
                attempts.cancel(self.clock.now(), &mut Vec::new());
                return;
            }
        }
    }

    /// One connection. `Ok` when the stream ended, the caller gone or the input finished.
    async fn attempt(&mut self) -> Result<(), ApiError> {
        let (headers, request_id) = self.connection_headers()?;
        let (opts, create_frame) = self.current_options()?;
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("model", opts.model.as_deref().unwrap_or(""))
            .finish();
        let url = format!("{}?{query}", join_url(&to_ws_url(&self.opts.base_url), "stt"));
        // `_speech_duration`: written by send, read by recv.
        let total_deadline = self
            .opts
            .conn_options
            .total_timeout
            .map(|seconds| self.accepted.saturating_add(Duration::from_secs_f64(seconds)));
        let progress = Arc::new(Mutex::new(Progress::new(
            request_id,
            opts.language.as_deref(),
            total_deadline,
        )));
        if let Some(ended) = progress.lock().settle(self.clock.now()) {
            return ended.unwrap_or(Ok(()));
        }
        let acquiring = self.clock.now();
        let (sender, mut receiver) = open_ws(
            self.ws.as_ref(),
            &url,
            headers,
            &*self.clock,
            &self.opts.conn_options,
            WHAT,
            &create_frame,
        )
        .await?;
        let acquire_time = self.clock.now().saturating_duration_since(acquiring).as_secs_f64();
        let connection = ConnectionAcquired { acquire_time, reused: false };

        // Built before the loops so the send half can push into it while the finalize half drains it.
        let (vad_sink, mut vad_source) = self.open_vad().await;

        // Wakes the settlement timer whenever the input or a message moves its deadline.
        let rearm = Arc::new(signal::Shared::new(0));
        let liveness =
            Arc::new(Mutex::new(Liveness::new(Duration::from_secs(30), self.clock.now())));
        let gaps = Arc::new(Mutex::new(Gaps::starting(self.offset)));
        let sample_rate = self.opts.sample_rate;
        let uplink = AudioUplink {
            sender: sender.clone(),
            gaps: gaps.clone(),
            vad_sink,
            vad_push_warned: false,
            sample_rate,
            progress: progress.clone(),
            clock: self.clock.clone(),
            rearm: rearm.clone(),
            bstream: AudioByteStream::new(
                sample_rate,
                GATEWAY_CHANNELS,
                Some(sample_rate / FRAMES_PER_SECOND),
                false,
            ),
            // `RecognizeStream.push_frame` resamples to the rate the gateway was told.
            resampler: AudioResampler::new(sample_rate, Quality::High, OnChange::Drain),
            audio: String::new(),
        };
        let send = uplink.run(&mut self.audio_rx, &mut self.update_rx);
        let recv = RecvCtx {
            event_tx: self.event_tx.clone(),
            deferred: self.deferred.clone(),
            update_tx: self.update_tx.clone(),
            clock: self.clock.clone(),
            ack_deadline: self.opts.conn_options.read_deadline(self.clock.now()),
            offset: self.offset,
            gaps,
            rearm: rearm.clone(),
            connection: Some(connection),
            awaiting_ack: true,
            liveness: liveness.clone(),
        }
        .run(receiver.as_mut(), progress.clone());
        let finalize = Self::vad_finalize_loop(sender.clone(), &mut vad_source);

        let settle = async {
            loop {
                let seen = rearm.with(|n| *n);
                let deadline = progress.lock().wake_at();
                let wait = async {
                    match deadline {
                        Some(deadline) => self.clock.wait_until(deadline).await,
                        None => std::future::pending().await,
                    }
                };
                tokio::select! {
                    biased;
                    () = rearm.wait_until(|n| (*n != seen).then_some(())) => continue,
                    _ = wait => {}
                }
                if let Some(Some(result)) = progress.lock().settle(self.clock.now()) {
                    return result;
                }
            }
        };
        let heartbeat = async {
            loop {
                let at = liveness.lock().wake_at();
                self.clock.wait_until(at).await;
                let beat = liveness.lock().tick(self.clock.now());
                match beat {
                    Beat::Wait => {}
                    Beat::Ping => {
                        sender.ping().await.map_err(|error| connect_error(WHAT, error))?
                    }
                    Beat::Lost => {
                        return Err(ApiError::connection(Some(
                            "LiveKit Inference STT stopped answering pings".into(),
                        )));
                    }
                }
            }
        };
        let outcome = tokio::select! {
            biased;
            () = self.stop.cancelled() => Ok(()),
            r = recv => r,
            r = send => r,
            r = settle => r,
            r = heartbeat => r,
            r = finalize => r,
        };
        if !progress.lock().server_closed && !sender.is_closed() {
            let close = sender.send_text(wire::session_close().to_string());
            if let Err(error) =
                within(&*self.clock, self.opts.conn_options.write_deadline(self.clock.now()), close)
                    .await
            {
                log::debug!(target: lk_agents_abi::LOG_TARGET,
                    (lk_agents_abi::telemetry::spans::common::log_keys::ERROR) = error.to_string().as_str(); "STT session close failed"
                );
            }
        }
        sender.close().await;
        if let Some(source) = vad_source {
            let deadline = self.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
            if source.close(deadline).await == lk_agents_abi::Closed::TimedOut {
                log::error!(target: lk_agents_abi::LOG_TARGET, "STT VAD cleanup incomplete");
            }
        }
        // the connection's open speech ends before the next one's events
        let ended = progress.lock().transcript.boundary();
        self.deferred.speaking.store(false, std::sync::atomic::Ordering::SeqCst);
        for event in ended {
            self.event_tx.send(Ok(event)).await;
        }
        outcome.map_err(|error| {
            // A reconnect sends only new audio, so it repeats no delivered transcript; once the
            // input ended there is nothing left to send and the pending transcript would be lost.
            if progress.lock().input_ended { error.into_final() } else { error }
        })
    }

    /// The options as updated so far, and the `session.create` that opens with them: a reconnect
    /// must not revert an update the previous connection was sent.
    fn current_options(&self) -> Result<(SttOptions, serde_json::Value), ApiError> {
        let mut opts = self.opts.clone();
        let live = self.deferred.options.lock();
        opts.model.clone_from(&live.model);
        opts.language.clone_from(&live.language);
        opts.extra_kwargs.extend(live.extra.clone());
        // Once an `extra` was sent, it carries the session keyterms as they are now.
        let keyterms = if live.extra.is_empty() { &self.keyterms[..] } else { &[] };
        let frame = wire::session_create(&opts, keyterms)?;
        Ok((opts, frame))
    }

    /// Gateway headers and the client's request identity, independent of gateway correlation.
    fn connection_headers(&self) -> Result<(Headers, String), ApiError> {
        let token = lk_agents_net::token::inference_bearer(
            self.cx.job(),
            &self.opts.api_key,
            &self.opts.api_secret,
        )?;
        let headers = gateway_headers(&self.cx, None, None, &token);
        let request_id = crate::ids::shortuuid(crate::ids::STT_REQUEST_ID_PREFIX);
        Ok((headers, request_id))
    }

    /// The client-side VAD's stream halves, when a VAD is set and its stream opens.
    async fn open_vad(&self) -> (Option<crate::abi::VadSink>, Option<crate::abi::VadSource>) {
        let Some(vad) = self.vad.as_ref() else { return (None, None) };
        match vad.stream(&telemetry::Cx::NONE).await {
            Ok(stream) => {
                let (sink, source) = stream.split();
                (Some(sink), Some(source))
            }
            Err(_) => (None, None),
        }
    }

    /// `vad_task`: every end of speech from the client-side VAD sends `session.finalize`.
    async fn vad_finalize_loop(
        sender: Arc<dyn WsSender>,
        source: &mut Option<crate::abi::VadSource>,
    ) -> Result<(), ApiError> {
        let Some(source) = source.as_mut() else {
            // No VAD: this arm must never resolve, or `select!` tears the socket down at once.
            std::future::pending::<()>().await;
            return Ok(());
        };
        while let Ok(Some(event)) = source.next().await {
            if event.kind != lk_agents_abi::VadEventType::EndOfSpeech {
                continue;
            }
            sender
                .send_text(wire::session_finalize().to_string())
                .await
                .map_err(|error| connect_error(WHAT, error))?;
        }
        std::future::pending::<()>().await;
        Ok(())
    }
}

/// The gateway takes audio in 50 ms frames: `samples_per_channel=self._opts.sample_rate // 20`.
const FRAMES_PER_SECOND: u32 = 20;

/// The gateway takes mono audio.
const GATEWAY_CHANNELS: u16 = 1;

/// The bytes of one 16-bit PCM sample.
const PCM_SAMPLE_BYTES: usize = std::mem::size_of::<i16>();

/// One connection's progress, shared by its send, receive and settlement halves: the transcript
/// assembly and the deadlines that end the stream.
#[derive(Debug)]
struct Progress {
    transcript: TranscriptMachine,
    total_deadline: Option<Ts>,
    finalization_deadline: Option<Ts>,
    transcript_deadline: Option<Ts>,
    input_ended: bool,
    finished: bool,
    server_closed: bool,
}

/// What one gateway message produced: transcripts to deliver, the end-of-speech edge that releases
/// a deferred update, and the stream's outcome when the message ended it.
#[derive(Debug, Default)]
struct Received {
    events: Vec<SpeechEvent>,
    end_of_speech: bool,
    outcome: Option<Result<(), ApiError>>,
}

impl Progress {
    fn new(request_id: String, language: Option<&str>, total_deadline: Option<Ts>) -> Self {
        Progress {
            transcript: TranscriptMachine::new(request_id, language),
            total_deadline,
            finalization_deadline: None,
            transcript_deadline: None,
            input_ended: false,
            finished: false,
            server_closed: false,
        }
    }

    fn wake_at(&self) -> Option<Ts> {
        self.total_deadline
            .into_iter()
            .chain(self.finalization_deadline)
            .chain(self.transcript_deadline)
            .min()
    }

    /// `None` while the stream runs at `now`. Once it ended, `Some` with the outcome when this
    /// call's deadline ended it, `Some(None)` when it had already ended.
    fn settle(&mut self, now: Ts) -> Option<Option<Result<(), ApiError>>> {
        if self.finished {
            return Some(None);
        }
        let outcome = if self.total_deadline.is_some_and(|deadline| now >= deadline) {
            Err(ApiError::timed_out(Timeout::Total).into_final())
        } else if self
            .finalization_deadline
            .into_iter()
            .chain(self.transcript_deadline)
            .any(|deadline| now >= deadline)
        {
            Ok(())
        } else {
            return None;
        };
        self.finished = true;
        Some(Some(outcome))
    }

    fn audio_written(&mut self, duration: f64, now: Ts) {
        if self.settle(now).is_none() {
            self.transcript.record_audio(duration);
        }
    }

    /// The input ended: whether the gateway is asked to finalize. The absolute drain starts.
    fn input_ended(&mut self, now: Ts) -> bool {
        if self.settle(now).is_some() || self.input_ended {
            return false;
        }
        self.input_ended = true;
        self.finalization_deadline = Some(now.saturating_add(FINALIZATION_TIMEOUT));
        true
    }

    fn server_eof(&mut self, now: Ts) -> Option<Result<(), ApiError>> {
        match self.settle(now) {
            Some(ended) => ended,
            None => Some(self.fail("STT server EOF before transcript completion")),
        }
    }

    fn message(&mut self, message: Incoming, now: Ts) -> Received {
        if let Some(outcome) = self.settle(now) {
            return Received { outcome, ..Received::default() };
        }
        let quiet = match &message {
            Incoming::SessionClosed { truncated } => {
                self.server_closed = true;
                if *truncated {
                    Duration::ZERO
                } else if self.input_ended {
                    self.finished = true;
                    return Received { outcome: Some(Ok(())), ..Received::default() };
                } else {
                    let error = self.fail("STT session closed before transcript completion");
                    return Received { outcome: Some(error), ..Received::default() };
                }
            }
            Incoming::FinalTranscript(_) => FINAL_TRANSCRIPT_QUIET,
            Incoming::InterimTranscript(data) | Incoming::PreflightTranscript(data)
                if self.transcript_deadline.is_some() && !data.transcript.is_empty() =>
            {
                FINAL_TRANSCRIPT_QUIET
            }
            _ => Duration::ZERO,
        };
        if self.input_ended && !quiet.is_zero() {
            self.transcript_deadline = Some(now.saturating_add(quiet));
        }
        // Finalize acks are uncorrelated and some providers send them before their finals.
        // Only the quiet period, absolute drain limit or session close completes the drain.
        let processed = self.transcript.process(message);
        let outcome = processed.error.map(Err);
        self.finished |= outcome.is_some();
        Received { events: processed.events, end_of_speech: processed.end_of_speech, outcome }
    }

    fn fail(&mut self, message: &str) -> Result<(), ApiError> {
        self.finished = true;
        Err(ApiError::connection(Some(message.into())))
    }
}

/// The send half of one connection: the input re-framed, resampled and written to the gateway,
/// with `session.update`s going ahead of the audio.
struct AudioUplink {
    sender: Arc<dyn WsSender>,
    /// Where this attempt's input dropped audio.
    gaps: Arc<Mutex<Gaps>>,
    vad_sink: Option<crate::abi::VadSink>,
    vad_push_warned: bool,
    sample_rate: u32,
    progress: Arc<Mutex<Progress>>,
    clock: Arc<dyn Clock>,
    rearm: Arc<signal::Shared<u64>>,
    bstream: AudioByteStream,
    resampler: AudioResampler,
    /// The base64 buffer each frame is encoded into.
    audio: String,
}

impl AudioUplink {
    async fn run(
        mut self,
        audio_rx: &mut media_queue::AudioReceiver<Flush>,
        update_rx: &mut mpsc::UnboundedReceiver<serde_json::Value>,
    ) -> Result<(), ApiError> {
        loop {
            let item = tokio::select! {
                // Biased so a pending `session.update` is not starved by continuous audio.
                biased;
                Some(frame) = update_rx.recv() => {
                    self.send_update(frame).await;
                    continue;
                }
                item = audio_rx.recv() => item,
            };
            let frames = match item {
                Some(Item::Media(frame)) => self.chunk_media(frame).await?,
                Some(Item::Gap(gap)) => {
                    self.gaps.lock().gap(gap);
                    continue;
                }
                Some(Item::Event(Flush)) => self.drain_tail()?,
                // `end_input()` or a dropped sink: the queue's end ends the send half.
                None => {
                    let frames = self.drain_tail()?;
                    self.send_frames(frames).await?;
                    break;
                }
            };
            self.send_frames(frames).await?;
        }
        self.finish_input().await
    }

    /// A lost update is not a failure: a reconnect sends the current options.
    async fn send_update(&mut self, frame: serde_json::Value) {
        if !self.sender.is_closed()
            && let Err(error) = self.sender.send_text(frame.to_string()).await
        {
            log::debug!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "failed to send session.update, ws may be closing");
        }
    }

    /// One input frame, to the VAD and cut into 50 ms chunks at the gateway's rate.
    async fn chunk_media(&mut self, frame: AudioFrame) -> Result<Vec<Frame>, ApiError> {
        self.gaps.lock().audio(lk_agents_abi::voice::rtc::frame_duration(&frame));
        if let Some(sink) = self.vad_sink.as_mut()
            && let Err(error) = sink.push(frame.clone())
            && !self.vad_push_warned
        {
            self.vad_push_warned = true;
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "STT VAD refused audio; suppressing repeats");
        }
        let samples = usize::try_from(frame.sample_rate / FRAMES_PER_SECOND).unwrap_or(0).max(1);
        let stride = usize::from(frame.num_channels) * PCM_SAMPLE_BYTES;
        if stride == 0 || frame.sample_rate == 0 || !frame.data.len().is_multiple_of(stride) {
            return Err(ApiError::new(ErrorKind::InvalidRequest, "Invalid STT audio frame"));
        }
        let mut frames = Vec::new();
        for start in (0..frame.data.len()).step_by(samples * stride) {
            let end = frame.data.len().min(start + samples * stride);
            let bytes = frame.data.slice(start..end);
            let chunk = AudioFrame::new(
                bytes.clone(),
                frame.sample_rate,
                frame.num_channels,
                (bytes.len() / stride) as u32,
            );
            let resampled = self
                .resampler
                .push_frame(&chunk)
                .map_err(|error| ApiError::new(ErrorKind::InvalidRequest, error.to_string()))?;
            frames.extend(resampled.iter().flat_map(|frame| self.bstream.push(&frame.data)));
            tokio::task::yield_now().await;
        }
        Ok(frames)
    }

    /// What the resampler and the framer still hold.
    fn drain_tail(&mut self) -> Result<Vec<Frame>, ApiError> {
        let tail = self
            .resampler
            .flush()
            .map_err(|error| ApiError::new(ErrorKind::InvalidRequest, error.to_string()))?;
        let mut frames: Vec<_> =
            tail.iter().flat_map(|frame| self.bstream.push(&frame.data)).collect();
        frames.extend(self.bstream.flush());
        Ok(frames)
    }

    async fn send_frames(&mut self, frames: Vec<Frame>) -> Result<(), ApiError> {
        for frame in frames {
            let duration = f64::from(frame.samples_per_channel) / f64::from(self.sample_rate);
            self.progress.lock().audio_written(duration, self.clock.now());
            self.audio.clear();
            base64::engine::general_purpose::STANDARD.encode_string(&frame.data, &mut self.audio);
            let sent = self.sender.send_text(wire::input_audio(&self.audio).to_string()).await;
            if let Err(err) = sent {
                return Err(match err {
                    TransportError::Closed => {
                        ApiError::connection(Some(format!("{WHAT} connection closed unexpectedly")))
                    }
                    other => ApiError::connection(Some(other.to_string())),
                });
            }
        }
        Ok(())
    }

    /// The input ended: the VAD hears it, the gateway may be asked the gateway to finalize, and the
    /// settlement timer re-arms. The receive half observes a session close; the timer observes
    /// transcript silence and the absolute drain limit.
    async fn finish_input(mut self) -> Result<(), ApiError> {
        if let Some(sink) = self.vad_sink.as_mut() {
            sink.end_input();
        }
        let finalize = self.progress.lock().input_ended(self.clock.now());
        if finalize {
            self.sender
                .send_text(wire::session_finalize().to_string())
                .await
                .map_err(|error| connect_error(WHAT, error))?;
        }
        self.rearm.modify(|n| *n += 1);
        std::future::pending().await
    }
}

/// The receive half of one connection: gateway messages assembled into transcripts.
struct RecvCtx {
    event_tx: lk_agents_net::outbox::Outbox<Result<SpeechEvent, ApiError>>,
    deferred: Arc<DeferredExtra>,
    update_tx: mpsc::UnboundedSender<serde_json::Value>,
    clock: Arc<dyn Clock>,
    /// `read_timeout` from the session-create frame: the acknowledgement is a response.
    ack_deadline: Option<lk_agents_abi::Ts>,
    offset: f64,
    /// Where this attempt's input dropped audio: its transcripts move past each gap.
    gaps: Arc<Mutex<Gaps>>,
    /// Counts the moves of the settlement deadline.
    rearm: Arc<signal::Shared<u64>>,
    /// The connection, until the first usage report it delivers carries it.
    connection: Option<ConnectionAcquired>,
    /// Only the first read (the `session.create` ack) is a response the session waits for;
    /// later silence is the user's.
    awaiting_ack: bool,
    liveness: Arc<Mutex<Liveness>>,
}

impl RecvCtx {
    async fn run(
        mut self,
        receiver: &mut dyn lk_agents_net::transport::WsReceiver,
        progress: Arc<Mutex<Progress>>,
    ) -> Result<(), ApiError> {
        loop {
            let received = match self.read(receiver).await? {
                WsMessage::Closed => {
                    let ended = progress.lock().server_eof(self.clock.now());
                    return ended.unwrap_or(Ok(()));
                }
                // "unexpected LiveKit Inference STT message type" -- logged and skipped.
                WsMessage::Binary(_) | WsMessage::Other => continue,
                WsMessage::Text(text) => self.handle_text(&progress, &text)?,
            };
            if let Some(result) = self.apply(received).await {
                return result;
            }
        }
    }

    /// The next message; the acknowledgement must arrive within its read deadline.
    async fn read(
        &self,
        receiver: &mut dyn lk_agents_net::transport::WsReceiver,
    ) -> Result<WsMessage, ApiError> {
        let recv = receiver.recv();
        let received = if self.awaiting_ack {
            within(&*self.clock, self.ack_deadline, recv).await
        } else {
            recv.await
        };
        match received {
            Ok(msg) => {
                self.liveness.lock().heard();
                Ok(msg)
            }
            Err(TransportError::Timeout) if self.awaiting_ack => {
                Err(ApiError::timed_out(lk_agents_abi::errors::Timeout::Read))
            }
            Err(err) => Err(connect_error(WHAT, err)),
        }
    }

    /// A gateway message assembled; the settlement timer re-arms after the lock.
    fn handle_text(
        &mut self,
        progress: &Mutex<Progress>,
        text: &str,
    ) -> Result<Received, ApiError> {
        let incoming = wire::decode(text)
            .ok_or_else(|| ApiError::protocol("Malformed STT gateway message", text))?;
        if matches!(incoming, wire::Incoming::SessionCreated) {
            self.awaiting_ack = false;
        }
        let received = {
            let mut progress = progress.lock();
            let received = progress.message(incoming, self.clock.now());
            self.deferred
                .speaking
                .store(progress.transcript.is_speaking(), std::sync::atomic::Ordering::SeqCst);
            received
        };
        self.rearm.modify(|n| *n += 1);
        Ok(received)
    }

    /// Delivers what a message produced; `Some` ends the stream.
    async fn apply(&mut self, received: Received) -> Option<Result<(), ApiError>> {
        for event in received.events {
            if self.deliver(event).await.is_break() {
                return Some(Ok(()));
            }
        }
        if received.end_of_speech
            && let Err(error) = self.send_deferred_update()
        {
            return Some(Err(error));
        }
        received.outcome
    }

    /// Sends a transcript on the caller's timeline; the first usage report carries the
    /// connection. Breaks once the caller is gone.
    async fn deliver(&mut self, mut event: SpeechEvent) -> ControlFlow<()> {
        if let Some(usage) = &mut event.recognition_usage {
            usage.connection = self.connection.take();
        }
        let event = self.gaps.lock().shift(shifted(event, self.offset));
        self.event_tx.send(Ok(event)).await;
        if self.event_tx.is_closed() {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    /// An end of speech releases the options update deferred until it.
    fn send_deferred_update(&self) -> Result<(), ApiError> {
        let extra = self.deferred.pending.lock().take();
        if let Some(extra) = extra {
            let mut options = self.deferred.options.lock();
            options.extra.extend(extra.clone());
            if let Some(frame) = wire::session_update(
                options.model.as_deref().unwrap_or(""),
                options.language.as_deref(),
                None,
                None,
                Some(&extra),
            )? {
                let _ = self.update_tx.send(frame);
            }
        }
        Ok(())
    }
}

/// The event on the caller's timeline: every alternative's and word's times moved by `offset`.
pub(super) fn shifted(mut event: SpeechEvent, offset: f64) -> SpeechEvent {
    for alt in &mut event.alternatives {
        alt.start_time += offset;
        alt.end_time += offset;
        for word in alt.words.iter_mut().flatten() {
            word.start_time = Some(word.start_time.unwrap_or(0.0) + offset);
            word.end_time = Some(word.end_time.unwrap_or(0.0) + offset);
            word.start_time_offset = Some(offset);
        }
    }
    event
}

#[cfg(test)]
mod tests {
    use super::*;

    // Catches: a stream whose input ended waiting for an acknowledgment the gateway never sends
    // (Deepgram and AssemblyAI keep the socket open with no `session.finalized` after
    // `session.finalize`), failing every `stt.stream()` read to its end with a read timeout.
    #[test]
    fn input_eof_completes_on_quiet_period_or_absolute_limit() {
        let now = Ts::ZERO;
        let at = |secs| now.saturating_add(Duration::from_secs(secs));
        let make = || Progress::new("r".into(), None, None);
        let final_transcript =
            || wire::decode(r#"{"type":"final_transcript","transcript":"hello"}"#).unwrap();

        let mut progress = make();
        assert!(progress.settle(now).is_none(), "the stream opens");
        progress.audio_written(0.1, now);
        assert!(progress.input_ended(now), "the gateway is asked to finalize");
        assert!(!progress.input_ended(now), "once");
        assert!(progress.message(final_transcript(), at(1)).outcome.is_none());
        let empty = wire::decode(r#"{"type":"interim_transcript","transcript":""}"#).unwrap();
        progress.message(empty, at(3));
        assert!(progress.settle(at(3)).is_none());
        assert!(matches!(progress.settle(at(4)), Some(Some(Ok(())))));
        assert!(matches!(progress.settle(at(5)), Some(None)), "ended once");

        let mut progress = make();
        progress.input_ended(now);
        let quiet = FINALIZATION_TIMEOUT.as_secs();
        assert!(progress.settle(at(quiet - 1)).is_none());
        assert!(matches!(progress.settle(at(quiet)), Some(Some(Ok(())))));

        let mut progress = make();
        progress.input_ended(now);
        let acknowledged = progress.message(Incoming::SessionFinalized { truncated: false }, now);
        assert!(acknowledged.outcome.is_none());

        let mut progress = make();
        progress.input_ended(now);
        assert!(matches!(progress.server_eof(now), Some(Err(_))));
    }
    // Catches an immediate or earlier VAD finalize ack discarding a later final transcript.
    #[test]
    fn a_finalize_ack_does_not_end_the_drain_before_its_transcript() {
        let mut progress = Progress::new("r".into(), None, None);
        progress.input_ended(Ts::ZERO);
        let ack = progress.message(Incoming::SessionFinalized { truncated: false }, Ts::ZERO);
        assert!(ack.outcome.is_none(), "an uncorrelated ack cannot confirm all audio");
        let final_ = wire::decode(r#"{"type":"final_transcript","transcript":"tail"}"#).unwrap();
        let received = progress.message(final_, Ts::from_nanos(1_000_000_000));
        assert!(received.events.iter().any(|e| e.alternatives.iter().any(|a| a.text == "tail")));
    }

    // Catches a provider extending EOF draining forever by continuing to send interims.
    #[test]
    fn transcript_progress_cannot_extend_the_absolute_drain_deadline() {
        let mut progress = Progress::new("r".into(), None, None);
        progress.input_ended(Ts::ZERO);
        let late = FINALIZATION_TIMEOUT - Duration::from_secs(1);
        let interim = wire::decode(r#"{"type":"interim_transcript","transcript":"tail"}"#).unwrap();
        progress.message(interim, Ts::ZERO.saturating_add(late));
        assert!(matches!(
            progress.settle(Ts::ZERO.saturating_add(FINALIZATION_TIMEOUT)),
            Some(Some(Ok(())))
        ));
    }
}
