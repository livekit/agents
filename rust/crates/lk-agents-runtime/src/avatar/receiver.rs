use crate::rtc::events::RpcHandler;
use crate::rtc::wait;
use crate::telemetry;
use lk_agents_abi::errors::{ApiError, ProviderError};
use lk_agents_abi::voice::avatar::{
    self, AudioReceiverObservation, AvatarAudio, AvatarAudioReceiver, ClearBufferListener,
};
use lk_agents_abi::voice::io::AvatarPlaybackSegment;
use lk_agents_abi::voice::rtc::{ByteStream, ParticipantIdentity, Receiver, RoomEvent, RtcRoom};
use lk_agents_abi::{BoxFuture, Clock, OwnedTask, Spawner, SpawnerExt};
use lk_agents_net::env::ProcessEnv;
use lk_agents_voice::avatar::machine::receiver::{
    PlaybackReport, ReaderState, ReceiverState, ReportStep, frame_size,
};
use lk_agents_voice::avatar::{
    AUDIO_STREAM_TOPIC, RPC_CLEAR_BUFFER, Received, ReceiverEnd, STREAM_IDLE_TIMEOUT,
};
use parking_lot::Mutex;
use std::num::NonZeroU32;
use std::sync::Arc;

/// A room event read while waiting for the sender; the room's events ending fails the wait.
fn room_still_open(
    event: std::result::Result<Option<RoomEvent>, ProviderError>,
) -> std::result::Result<(), ReceiverEnd> {
    match event.map_err(|error| ReceiverEnd::Failed(error.to_string()))? {
        Some(_) => Ok(()),
        None => Err(ReceiverEnd::Failed("the room closed".into())),
    }
}

struct RxInner {
    room: Arc<dyn RtcRoom>,
    sender_identity: Option<String>,
    frame_size: NonZeroU32,
    rpc_max_retries: u32,
    clock: Arc<dyn Clock>,
    on_clear: Option<Arc<dyn Fn() + Send + Sync>>,
    state: Mutex<ReceiverState>,
    /// Cancelled once the receiver ends.
    ended: tokio_util::sync::CancellationToken,
    out_ready: lk_agents_net::signal::Producer<()>,
    streams: Mutex<std::collections::VecDeque<lk_agents_abi::voice::rtc::ByteStream>>,
    streams_ready: lk_agents_net::signal::Producer<()>,
    superseded_wake: lk_agents_net::signal::Producer<()>,
    rpc: tokio::sync::mpsc::UnboundedSender<PlaybackReport>,
    rpc_rx: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<PlaybackReport>>>,
}

/// Held by the receiver's tasks: whichever ends first, however (its streams ending, a cancel, a
/// panic), ends the receiver, so no reader waits on a task that is gone.
struct EndsOnDrop(Arc<RxInner>);

impl Drop for EndsOnDrop {
    fn drop(&mut self) {
        if !self.0.ended() {
            self.0.end(ReceiverEnd::Closed);
        }
    }
}

impl RxInner {
    fn end(&self, end: ReceiverEnd) {
        self.state.lock().end(end);
        self.ended.cancel();
        self.out_ready.modify(|()| ());
        self.streams_ready.modify(|()| ());
    }
    fn ended(&self) -> bool {
        self.state.lock().ended()
    }
    fn on_clear_buffer(&self) -> String {
        {
            let mut state = self.state.lock();
            if state.check_open().is_err() {
                return "reject".into();
            }
            state.clear();
        }
        self.superseded_wake.modify(|()| ());
        if let Some(cb) = &self.on_clear {
            cb();
        }
        "ok".into()
    }
    async fn recv(self: Arc<Self>) -> std::result::Result<(), ReceiverEnd> {
        loop {
            let mut wake = self.streams_ready.cell();
            let next = self.streams.lock().pop_front();
            let Some(mut stream) = next else {
                if self.ended() {
                    return Ok(());
                }
                wake.changed().await.expect("the producer is a field of self");
                continue;
            };
            let mut reader = self.state.lock().begin(&stream.info, self.frame_size);
            let outcome = match &mut reader {
                Err(error) => Err(error.clone()),
                Ok(reader) => self.read_stream(&mut stream, reader).await,
            };
            let outcome = self.close_stream(stream, outcome).await;
            let mut state = self.state.lock();
            state.finish(if outcome.is_ok() { reader.as_mut().ok() } else { None });
            drop(state);
            outcome?;
            self.out_ready.modify(|()| ());
        }
    }

    /// Reads one stream's chunks into `reader` until its end, a clear, a newer stream or its idle
    /// bound, then flushes the reader.
    async fn read_stream(
        &self,
        stream: &mut ByteStream,
        reader: &mut ReaderState,
    ) -> std::result::Result<(), ReceiverEnd> {
        loop {
            match self.next_chunk(stream).await {
                Some(Ok(Some(data))) => {
                    let keep = self.state.lock().chunk(reader, &data);
                    self.out_ready.modify(|()| ());
                    if !keep {
                        break;
                    }
                }
                Some(Ok(None)) => break,
                Some(Err(error)) => return Err(ReceiverEnd::BadStream(error.to_string())),
                None => {
                    self.log_early_end(&stream.info.id);
                    break;
                }
            }
        }
        self.state.lock().flush(reader);
        self.out_ready.modify(|()| ());
        Ok(())
    }

    /// The stream's next chunk; `None` once a newer stream superseded it or it idled too long.
    async fn next_chunk(
        &self,
        stream: &mut ByteStream,
    ) -> Option<std::result::Result<Option<Vec<u8>>, ProviderError>> {
        let mut superseded = self.superseded_wake.cell();
        let gave_up = self.state.lock().superseded();
        let idle_until = self.clock.now().saturating_add(STREAM_IDLE_TIMEOUT);
        tokio::select! {
            biased;
            c = stream.chunks.next() => Some(c),
            () = async {}, if gave_up => None,
            _ = superseded.changed() => None,
            () = self.clock.wait_until(idle_until) => None,
        }
    }

    fn log_early_end(&self, stream_id: &str) {
        let (cleared, superseded) = {
            let state = self.state.lock();
            (state.cleared(), state.superseded())
        };
        if cleared {
            log::debug!(target: lk_agents_abi::LOG_TARGET, stream_id = stream_id; "audio stream ended early after clear_buffer");
            return;
        }
        let reason = if superseded {
            "superseded by a newer stream".to_owned()
        } else {
            format!("idle for {}s", STREAM_IDLE_TIMEOUT.as_secs())
        };
        log::warn!(target: lk_agents_abi::LOG_TARGET, stream_id = stream_id; "audio stream ended before its trailer arrived ({reason})");
    }

    /// Closes the stream within the host teardown bound; a failed cleanup fails the read too.
    async fn close_stream(
        &self,
        stream: ByteStream,
        outcome: std::result::Result<(), ReceiverEnd>,
    ) -> std::result::Result<(), ReceiverEnd> {
        let deadline = self.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
        match stream.close(deadline).await {
            lk_agents_abi::Closed::Clean => outcome,
            cleanup => Err(ReceiverEnd::BadStream(format!(
                "{}stream cleanup failed: {cleanup:?}",
                outcome.err().map(|e| format!("{e}; ")).unwrap_or_default()
            ))),
        }
    }

    /// Waits until the agent whose streams this receiver plays is in the room.
    async fn choose_sender(
        &self,
        events: &mut Receiver<RoomEvent>,
    ) -> std::result::Result<String, ReceiverEnd> {
        loop {
            self.state.lock().check_open()?;
            let participants = self
                .room
                .remote_participants()
                .map_err(|error| ReceiverEnd::Failed(error.to_string()))?;
            let chosen = self.state.lock().choose_sender(
                self.sender_identity.as_deref(),
                participants.iter().map(|p| (p.identity().0.as_str(), p.kind())),
            )?;
            if let Some(chosen) = chosen {
                return Ok(chosen);
            }
            tokio::select! {
                biased;
                () = self.ended.cancelled() => {}
                event = events.next() => room_still_open(event)?,
            }
        }
    }

    /// Queues the chosen sender's streams for [`Self::recv`]; a foreign stream is closed.
    async fn admit_streams(self: Arc<Self>, mut streams: Receiver<ByteStream>) {
        let _ends = EndsOnDrop(Arc::clone(&self));
        loop {
            let stream = match streams.next().await {
                Ok(Some(stream)) => stream,
                Ok(None) => return,
                Err(error) => {
                    self.end(ReceiverEnd::BadStream(error.to_string()));
                    return;
                }
            };
            if !self.admit(stream).await {
                return;
            }
        }
    }

    /// Queues `stream` when its sender is admitted, else closes it; `false` ends the pump.
    async fn admit(&self, stream: ByteStream) -> bool {
        let admitted = self.state.lock().admits(&stream.sender.0);
        if !admitted {
            let deadline = self.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
            if stream.close(deadline).await != lk_agents_abi::Closed::Clean {
                self.end(ReceiverEnd::Failed("foreign stream cleanup failed".into()));
                return false;
            }
            return true;
        }
        self.streams.lock().push_back(stream);
        if self.state.lock().stream_admitted() {
            self.superseded_wake.modify(|()| ());
        }
        self.streams_ready.modify(|()| ());
        true
    }

    /// Plays the streams and sends the reports until either ends; the receiver ends with the
    /// first failure.
    async fn serve(self: Arc<Self>) {
        let _ends = EndsOnDrop(Arc::clone(&self));
        let recv = Arc::clone(&self).recv();
        let send = Arc::clone(&self).send();
        let result = tokio::try_join!(recv, send);
        self.end(match result {
            Ok(_) => ReceiverEnd::Closed,
            Err(e) => e,
        });
    }

    /// Sends the playback reports, in order, each retried by its attempt policy.
    async fn send(self: Arc<Self>) -> std::result::Result<(), ReceiverEnd> {
        let Some(mut rx) = self.rpc_rx.lock().take() else {
            return Ok(());
        };
        let remote = self.state.lock().sender().unwrap_or_default().to_owned();
        while let Some(report) = rx.recv().await {
            let mut attempts = report.attempts(self.rpc_max_retries);
            while attempts.pending() {
                log::debug!(target: lk_agents_abi::LOG_TARGET, ("lk.pii.payload") = report.payload.as_str(), method = report.method.as_str(); "sending avatar notification");
                let reply = self
                    .room
                    .local()
                    .perform_rpc(
                        &telemetry::Cx::NONE,
                        ParticipantIdentity(remote.clone()),
                        report.method.clone(),
                        report.payload.clone(),
                    )
                    .await;
                let reply = match reply {
                    Ok(response) => Ok(response),
                    Err(error) => Err(error.rpc().ok_or(ReceiverEnd::Failed(error.to_string()))?),
                };
                match attempts.reply(&report.method, reply) {
                    ReportStep::Sent => break,
                    ReportStep::Failed(end) => return Err(end),
                    ReportStep::RetryAfter(delay) => {
                        self.clock.wait_until(self.clock.now().saturating_add(delay)).await;
                    }
                }
            }
        }
        Ok(())
    }
}

/// `DataStreamAudioReceiver`: the avatar worker's side of `DataStreamAudioOutput`. Reads the
/// agent's segments off `lk.audio_stream`, answers `lk.clear_buffer`, and reports playback.
pub struct DataStreamAudioReceiver {
    inner: Arc<RxInner>,
    spawner: Arc<dyn Spawner>,
    execution: Mutex<ReceiverExecution>,
}

/// Admission and retirement of this receiver's runtime resources happen under one lock. SDK
/// operations and task cancellation happen after it is released.
#[derive(Default)]
struct ReceiverExecution {
    tasks: Vec<OwnedTask>,
    route: Option<(String, u64)>,
    streams_registered: bool,
}

impl Drop for DataStreamAudioReceiver {
    fn drop(&mut self) {
        self.aclose();
    }
}

impl DataStreamAudioReceiver {
    /// `sender_identity` `None` follows the first agent participant; `on_clear` is the
    /// `clear_buffer` event the avatar runner listens to.
    pub fn new(
        room: Arc<dyn RtcRoom>,
        sender_identity: Option<String>,
        frame_size: NonZeroU32,
        rpc_max_retries: u32,
        on_clear: Option<Arc<dyn Fn() + Send + Sync>>,
        clock: Arc<dyn Clock>,
        spawner: Arc<dyn Spawner>,
    ) -> Self {
        let (rpc, rpc_rx) = tokio::sync::mpsc::unbounded_channel();
        DataStreamAudioReceiver {
            inner: Arc::new(RxInner {
                room,
                sender_identity,
                frame_size,
                rpc_max_retries,
                clock,
                on_clear,
                state: Mutex::default(),
                ended: tokio_util::sync::CancellationToken::new(),
                out_ready: lk_agents_net::signal::signal(()).0,
                streams: Mutex::default(),
                streams_ready: lk_agents_net::signal::signal(()).0,
                superseded_wake: lk_agents_net::signal::signal(()).0,
                rpc,
                rpc_rx: Mutex::new(Some(rpc_rx)),
            }),
            spawner,
            execution: Mutex::default(),
        }
    }

    /// `start()`: wait for the agent, then serve its streams and the clear RPC.
    pub async fn start(&self) -> std::result::Result<(), ReceiverEnd> {
        self.inner.state.lock().begin_start()?;
        let result = self.start_inner().await;
        if let Err(error) = &result {
            self.stop(error.clone());
        }
        result
    }

    async fn start_inner(&self) -> std::result::Result<(), ReceiverEnd> {
        let inner = &self.inner;
        inner.state.lock().check_open()?;
        let mut events = inner.room.events();
        // Taken before the sender is chosen: an agent streams as soon as this worker is in the
        // room (v1 agents that do not wait for its video), and the SDK drops a stream it has no
        // handler for. They wait in `streams` until the sender is known.
        let streams = self.register_streams().await?;
        let routed = match inner.choose_sender(&mut events).await {
            Ok(remote) => self.register_clear_buffer(remote),
            Err(error) => Err(error),
        };
        if let Err(error) = routed {
            let deadline = inner.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
            let closed = streams.close(deadline).await;
            if closed != lk_agents_abi::Closed::Clean {
                log::warn!(target: lk_agents_abi::LOG_TARGET, outcome:? = closed; "avatar audio streams cleanup incomplete");
            }
            return Err(error);
        }
        let pump = Arc::clone(inner).admit_streams(streams);
        let main = Arc::clone(inner).serve();
        let mut execution = self.execution.lock();
        inner.state.lock().check_open()?;
        execution.tasks.push(self.spawner.spawn(pump));
        execution.tasks.push(self.spawner.spawn(main));
        Ok(())
    }

    /// Takes the room's audio streams; a receiver stopped meanwhile undoes the registration.
    async fn register_streams(&self) -> std::result::Result<Receiver<ByteStream>, ReceiverEnd> {
        let inner = &self.inner;
        let streams = crate::rtc::events::byte_streams(inner.room.as_ref(), AUDIO_STREAM_TOPIC)
            .map_err(|e| ReceiverEnd::Failed(e.to_string()))?;
        let admitted = {
            let mut execution = self.execution.lock();
            let open = inner.state.lock().check_open();
            execution.streams_registered = open.is_ok();
            open
        };
        if let Err(error) = admitted {
            let _ = inner.room.unregister_byte_stream_handler(AUDIO_STREAM_TOPIC);
            let deadline = inner.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
            let closed = streams.close(deadline).await;
            if closed != lk_agents_abi::Closed::Clean {
                log::warn!(target: lk_agents_abi::LOG_TARGET, outcome:? = closed; "avatar audio streams cleanup incomplete");
            }
            return Err(error);
        }
        Ok(streams)
    }

    /// Registers the `clear_buffer` RPC and routes `remote`'s calls to this receiver.
    fn register_clear_buffer(&self, remote: String) -> std::result::Result<(), ReceiverEnd> {
        let inner = &self.inner;
        // Each receiver retains its registration. The room adapter owns the shared router.
        let receiver = Arc::downgrade(inner);
        let callback = RpcHandler::new(move |_, _| {
            receiver.upgrade().map_or_else(|| "reject".into(), |rx| rx.on_clear_buffer())
        });
        let routes = inner.room.rpc_router().clone();
        let rpc_routes = routes.clone();
        let handler = RpcHandler::new(move |caller, payload| {
            rpc_routes.call(RPC_CLEAR_BUFFER, caller, payload)
        });
        inner
            .room
            .local()
            .register_rpc_method(RPC_CLEAR_BUFFER.to_owned(), handler)
            .map_err(|e| ReceiverEnd::Failed(e.to_string()))?;
        let mut execution = self.execution.lock();
        inner.state.lock().check_open()?;
        // This native room-router operation is serialized with stop; no host call happens under
        // the execution lock.
        let registration = routes.insert(RPC_CLEAR_BUFFER, remote.clone(), callback);
        execution.route = Some((remote, registration));
        Ok(())
    }

    pub fn notify_playback_finished(
        &self,
        segment: AvatarPlaybackSegment,
        playback_position: f64,
        interrupted: bool,
    ) -> std::result::Result<(), ReceiverEnd> {
        let report = PlaybackReport::finished(&segment, playback_position, interrupted);
        self.inner.rpc.send(report).map_err(|_| ReceiverEnd::Closed)
    }

    pub fn notify_playback_started(
        &self,
        segment: AvatarPlaybackSegment,
    ) -> std::result::Result<(), ReceiverEnd> {
        let report = PlaybackReport::started(&segment);
        self.inner.rpc.send(report).map_err(|_| ReceiverEnd::Closed)
    }

    /// The next frame or segment end; the end once closed or failed.
    pub async fn recv(
        &self,
    ) -> std::result::Result<
        (u64, bool, Option<AvatarPlaybackSegment>, Option<Received>),
        ReceiverEnd,
    > {
        loop {
            let mut wake = self.inner.out_ready.cell();
            if let Some(item) = self.inner.state.lock().take()? {
                return Ok(item);
            }
            wake.changed().await.expect("the producer is a field of self");
        }
    }

    pub fn aclose(&self) {
        self.stop(ReceiverEnd::Closed);
    }

    fn stop(&self, end: ReceiverEnd) {
        let retired = {
            let mut execution = self.execution.lock();
            self.inner.end(end);
            std::mem::take(&mut *execution)
        };
        if retired.streams_registered
            && let Err(error) = self.inner.room.unregister_byte_stream_handler(AUDIO_STREAM_TOPIC)
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "avatar receive handler could not unregister");
        }
        if let Some((caller, id)) = retired.route {
            self.inner.room.rpc_router().remove(RPC_CLEAR_BUFFER, &caller, id);
        }
        // Cancelled, not awaited.
        drop(retired.tasks);
    }
}

fn failure(error: ReceiverEnd) -> ProviderError {
    ApiError::new(lk_agents_abi::errors::ErrorKind::Connection, error.to_string()).into()
}

impl avatar::DataStreamAudioReceiver for DataStreamAudioReceiver {
    type Env = ProcessEnv;

    fn new(
        env: &ProcessEnv,
        room: Arc<dyn RtcRoom>,
        sender_identity: Option<String>,
        frame_size_ms: u32,
        rpc_max_retries: u32,
        on_clear_buffer: Option<Arc<dyn ClearBufferListener>>,
    ) -> Result<Self, ProviderError> {
        let frame_size = frame_size(frame_size_ms).map_err(failure)?;
        let spawner = (env.spawner)().map_err(|e| {
            ApiError::new(lk_agents_abi::errors::ErrorKind::InvalidRequest, e.to_string())
        })?;
        let on_clear = on_clear_buffer.map(|listener| {
            Arc::new(move || listener.clear_buffer()) as Arc<dyn Fn() + Send + Sync>
        });
        Ok(DataStreamAudioReceiver::new(
            room,
            sender_identity,
            frame_size,
            rpc_max_retries,
            on_clear,
            env.clock.clone(),
            spawner,
        ))
    }

    async fn start(&self) -> Result<(), ProviderError> {
        DataStreamAudioReceiver::start(self).await.map_err(failure)
    }

    async fn next_audio(&self) -> Result<AudioReceiverObservation, ProviderError> {
        match self.recv().await {
            Ok((epoch, starts_segment, segment, frame)) => {
                Ok(AudioReceiverObservation { epoch, starts_segment, segment, frame })
            }
            Err(ReceiverEnd::Closed) => Ok(AudioReceiverObservation::default()),
            Err(error) => Err(failure(error)),
        }
    }

    fn notify_playback_started(&self, segment: AvatarPlaybackSegment) -> Result<(), ProviderError> {
        DataStreamAudioReceiver::notify_playback_started(self, segment).map_err(failure)
    }

    fn notify_playback_finished(
        &self,
        segment: AvatarPlaybackSegment,
        playback_position: f64,
        interrupted: bool,
    ) -> Result<(), ProviderError> {
        DataStreamAudioReceiver::notify_playback_finished(
            self,
            segment,
            playback_position,
            interrupted,
        )
        .map_err(failure)
    }

    fn aclose(&self) -> Result<(), ProviderError> {
        DataStreamAudioReceiver::aclose(self);
        Ok(())
    }
}

/// The runner reads the native receiver directly; its host `start()` already started it.
impl AvatarAudio for DataStreamAudioReceiver {
    fn next_audio(&self) -> BoxFuture<'_, Result<AudioReceiverObservation, ProviderError>> {
        Box::pin(avatar::DataStreamAudioReceiver::next_audio(self))
    }
    fn next_clear(&self, after: u64) -> BoxFuture<'_, Option<u64>> {
        Box::pin(async move {
            loop {
                let mut wake = self.inner.superseded_wake.cell();
                {
                    let state = self.inner.state.lock();
                    if state.epoch() > after {
                        return Some(state.epoch());
                    }
                    if state.ended() {
                        return None;
                    }
                }
                tokio::select! {
                    biased;
                    () = self.inner.ended.cancelled() => {}
                    _ = wake.changed() => {}
                }
            }
        })
    }
}

impl AvatarAudioReceiver for DataStreamAudioReceiver {
    fn notify_playback_started(
        &self,
        segment: AvatarPlaybackSegment,
    ) -> BoxFuture<'_, Result<(), ProviderError>> {
        Box::pin(
            async move { avatar::DataStreamAudioReceiver::notify_playback_started(self, segment) },
        )
    }
    fn notify_playback_finished(
        &self,
        playback_position: f64,
        interrupted: bool,
        segment: AvatarPlaybackSegment,
    ) -> BoxFuture<'_, Result<(), ProviderError>> {
        Box::pin(async move {
            avatar::DataStreamAudioReceiver::notify_playback_finished(
                self,
                segment,
                playback_position,
                interrupted,
            )
        })
    }
    fn aclose(&self) -> BoxFuture<'_, Result<(), ProviderError>> {
        Box::pin(async move { avatar::DataStreamAudioReceiver::aclose(self) })
    }
}

/// The join wait uses the supplied room and clock; no executor lives in the avatar core.
pub async fn wait_avatar_join_room(
    room: Arc<dyn RtcRoom>,
    identity: String,
    clock: Arc<dyn Clock>,
) -> std::result::Result<(f64, f64), lk_agents_abi::voice::rtc::RtcError> {
    let mut events = room.events();
    while room.connection_state()? == lk_agents_abi::voice::rtc::ConnectionState::Disconnected {
        if events.next().await?.is_none() {
            return Err(lk_agents_abi::voice::rtc::RtcError::NotConnected);
        }
    }
    let started = lk_agents_abi::unix_secs(clock.wall());
    wait::participant(room.as_ref(), Some(identity.clone()), None, true).await?;
    let video = Some(vec![lk_agents_abi::voice::rtc::TRACK_KIND_VIDEO]);
    wait::track_publication(
        room.as_ref(),
        Some(identity),
        video,
        wait::TrackOptions { include_local: true, ..Default::default() },
    )
    .await?;
    Ok((started, lk_agents_abi::unix_secs(clock.wall())))
}
