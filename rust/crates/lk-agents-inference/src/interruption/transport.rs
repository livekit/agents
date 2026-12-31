use crate::effects::InterruptionEffect;
use crate::headers::gateway_headers;
use crate::interruption::event::OverlappingSpeechEvent;
use crate::interruption::machine::{
    InputEvent, InterruptionEvent, InterruptionMachine, RequestIdentity, StreamError,
};
use crate::interruption::options::InterruptionOptions;
use crate::interruption::proto::{
    ClientMessage, ENCODING_S16LE, ServerMessage, SessionCreateSettings, frame_request,
};
use lk_agents_abi::ApiConnectOptions;
use lk_agents_abi::AudioFrame;
use lk_agents_abi::Clock;
use lk_agents_abi::errors::{ApiError, ErrorKind};
use lk_agents_abi::turn::detector::ReqId;
use lk_agents_abi::types::retry::{RequestKind, RetryDecision};
use lk_agents_abi::{OwnedTask, Spawner, SpawnerExt, TaskError};
use lk_agents_core::request::{Request, Retry};
use lk_agents_media::media_queue::{self, AudioSender, Item, Policy};
use lk_agents_net::signal;
use lk_agents_net::token::{INFERENCE_TOKEN_TTL, inference_bearer_with_ttl};
use lk_agents_net::transport::{
    TransportError, WsMessage, WsReceiver, WsSender, WsTransport, close_status, connect_error,
};
use lk_agents_telemetry as telemetry;
use parking_lot::{MappedMutexGuard, Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, UNIX_EPOCH};
use tokio::sync::mpsc;

// The `Mutex<InterruptionMachine>` is never held across an `.await`.

/// One connection's two halves.
struct Socket {
    sender: Arc<dyn WsSender>,
    receiver: Box<dyn WsReceiver>,
}

/// Everything the reference reads off the ambient job context, supplied by the driver.
#[derive(Clone)]
pub struct ConnectionConfig {
    pub conn_options: ApiConnectOptions,
    /// The socket: the native one, or the caller's own (`AdaptiveInterruptionDetector(
    /// http_session=..)`, whose `ws_connect` the reference dials through).
    pub transport: Arc<dyn WsTransport>,
    pub token_ttl_secs: u64,
}

impl Default for ConnectionConfig {
    fn default() -> Self {
        ConnectionConfig {
            conn_options: ApiConnectOptions::default(),
            transport: Arc::new(lk_agents_net::websocket::TungsteniteTransport),
            token_ttl_secs: INFERENCE_TOKEN_TTL.as_secs(),
        }
    }
}

/// `AdaptiveInterruptionDetector` (`inference/interruption.py:264`).
pub struct AdaptiveInterruptionDetector {
    opts: Arc<Mutex<InterruptionOptions>>,
    config: ConnectionConfig,
    clock: Arc<dyn Clock>,
    /// Runs each stream's task, which the stream owns.
    spawner: Arc<dyn Spawner>,
    /// `weakref.WeakSet[InterruptionWebSocketStream]`, so `update_options` reaches live streams
    /// without keeping dead ones alive.
    streams: Mutex<Vec<Weak<Reconnect>>>,
}

impl AdaptiveInterruptionDetector {
    pub fn new(
        opts: InterruptionOptions,
        config: ConnectionConfig,
        clock: Arc<dyn Clock>,
        spawner: Arc<dyn Spawner>,
    ) -> Self {
        AdaptiveInterruptionDetector {
            opts: Arc::new(Mutex::new(opts)),
            config,
            clock,
            spawner,
            streams: Mutex::new(Vec::new()),
        }
    }

    /// `update_options` (`inference/interruption.py:391`). The options are shared with live
    /// streams, which are only nudged to reconnect; the next `session.create` carries them.
    pub fn update_options(&self, threshold: Option<f64>, min_interruption_duration: Option<f64>) {
        self.opts.lock().update(threshold, min_interruption_duration);
        let mut streams = self.streams.lock();
        streams.retain(|s| match s.upgrade() {
            Some(reconnect) => {
                reconnect.request();
                true
            }
            None => false,
        });
    }

    /// `stream(conn_options=...)`: its verdicts and errors reach only this stream's reader; its
    /// connections carry the identity of the job `cx` runs for.
    pub fn stream(&self, cx: &telemetry::Cx) -> InterruptionStream {
        let reconnect = Arc::new(Reconnect(signal::Shared::new(0)));
        self.streams.lock().push(Arc::downgrade(&reconnect));

        let (queue, input_rx) = media_queue::audio(
            INPUT_POLICY,
            telemetry::AudioConsumer::Interruption,
            self.clock.clone(),
        );
        let input_failure = Arc::new(signal::Shared::new(None));
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let closed = Arc::new(AtomicBool::new(false));

        let ctx = StreamContext {
            opts: self.opts.clone(),
            config: self.config.clone(),
            clock: self.clock.clone(),
            spawner: self.spawner.clone(),
            stream_events: event_tx,
            reconnect: reconnect.clone(),
            closed: closed.clone(),
            input_failure: input_failure.clone(),
            cx: cx.clone(),
        };
        let input_tx = InterruptionInput(Arc::new(InputShared {
            queue: Mutex::new(Some(queue)),
            failure: input_failure,
        }));
        let task = self.spawner.spawn(main_task(ctx, input_rx));
        InterruptionStream { input_tx: Some(input_tx), event_rx, reconnect, closed, task }
    }
}

/// What one stream reports to its caller: a verdict, the failure (recoverable or not) that
/// explains why none came, so the session can hand interruption back to the VAD (I-24).
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Overlap { request: Option<ReqId>, event: Box<OverlappingSpeechEvent> },
    Error { request: Option<ReqId>, error: ApiError, recoverable: bool },
}

#[derive(Clone)]
struct StreamContext {
    opts: Arc<Mutex<InterruptionOptions>>,
    config: ConnectionConfig,
    clock: Arc<dyn Clock>,
    spawner: Arc<dyn Spawner>,
    stream_events: mpsc::UnboundedSender<StreamEvent>,
    reconnect: Arc<Reconnect>,
    closed: Arc<AtomicBool>,
    input_failure: Arc<signal::Shared<Option<ApiError>>>,
    /// The context the stream was opened under: its connections carry its job's identity.
    cx: telemetry::Cx,
}

/// Reconnect requests, counted; a connection ends once one arrives after the last it served.
struct Reconnect(signal::Shared<u64>);

impl Reconnect {
    fn request(&self) {
        self.0.modify(|n| *n += 1);
    }

    /// The next request after `served`, which becomes the latest served.
    async fn after(&self, served: &mut u64) {
        *served = self.0.wait_until(|n| (*n != *served).then_some(*n)).await;
    }
}

impl StreamContext {
    async fn input_failed(&self) -> StreamError {
        self.input_failure.wait_until(|failure| failure.clone()).await.into()
    }

    fn wall(&self) -> f64 {
        self.clock.wall().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO).as_secs_f64()
    }

    fn emit_overlap(&self, request: Option<ReqId>, ev: OverlappingSpeechEvent) {
        let event = Box::new(ev);
        let _ = self.stream_events.send(StreamEvent::Overlap { request, event });
    }

    fn emit_effect(&self, effect: InterruptionEffect) -> Option<(RequestIdentity, Vec<i16>)> {
        match effect {
            InterruptionEffect::InterruptionInference { identity, samples } => {
                Some((identity, samples))
            }
            InterruptionEffect::Overlap { request, event } => {
                self.emit_overlap(request, *event);
                None
            }
        }
    }

    /// The `"error"` channel, and the same failure on the stream's own channel.
    fn emit_error(&self, request: Option<ReqId>, error: ApiError, recoverable: bool) {
        let _ = self.stream_events.send(StreamEvent::Error { request, error, recoverable });
    }
}

/// Only current audio: past 500 ms of lag the window restarts on the newest.
const INPUT_POLICY: Policy = Policy::Now(Duration::from_millis(500));

/// The input queue: audio, and the sentinels in order with it.
type InputRx = media_queue::AudioReceiver<InputEvent>;

/// The stream's synchronous input half. Audio the queue drops reaches the detector as a
/// [`InputEvent::Gap`], which restarts its window; a sentinel is never dropped, so a detector
/// that stops draining them fails the stream instead.
#[derive(Clone)]
pub struct InterruptionInput(Arc<InputShared>);

struct InputShared {
    /// `None` once the input ended.
    queue: Mutex<Option<AudioSender<InputEvent>>>,
    failure: Arc<signal::Shared<Option<ApiError>>>,
}

impl InterruptionInput {
    pub fn send(&self, event: InputEvent) -> Result<(), StreamClosed> {
        let queue = self.open()?;
        match event {
            InputEvent::Audio(frame) => {
                queue.push(frame);
            }
            event => queue.event(event).map_err(|stuck| {
                self.0.failure.modify(|failure| {
                    *failure = Some(ApiError::new(ErrorKind::InvalidRequest, stuck.to_string()))
                });
                StreamClosed::Stuck
            })?,
        }
        Ok(())
    }

    /// Pre-connect audio: kept in full where `Audio` would drop to stay current.
    pub fn head(&self, frame: AudioFrame) -> Result<(), StreamClosed> {
        self.open()?.head(frame);
        Ok(())
    }

    /// The open queue: `Stuck` once a sentinel was refused, `InputEnded` once the input ended.
    fn open(&self) -> Result<MappedMutexGuard<'_, AudioSender<InputEvent>>, StreamClosed> {
        if self.0.failure.with(|failure| failure.is_some()) {
            return Err(StreamClosed::Stuck);
        }
        MutexGuard::try_map(self.0.queue.lock(), |queue| {
            queue.as_mut().filter(|queue| !queue.is_closed())
        })
        .map_err(|_| StreamClosed::InputEnded)
    }

    /// Measures the queue under `cx`'s job.
    pub fn observe(&self, cx: telemetry::Cx) {
        if let Some(queue) = self.0.queue.lock().as_ref() {
            queue.observe(cx);
        }
    }

    /// Ends the input for every clone: the detector drains what was queued, then closes.
    fn end(&self) {
        drop(self.0.queue.lock().take());
    }
}

async fn while_input_open<F: std::future::Future>(
    ctx: &StreamContext,
    future: F,
) -> Result<F::Output, StreamError> {
    use futures_util::future::{Either, select};
    match select(Box::pin(ctx.input_failed()), Box::pin(future)).await {
        Either::Left((error, _)) => Err(error),
        Either::Right((value, _)) => Ok(value),
    }
}

/// `InterruptionWebSocketStream`, from the caller's side.
pub struct InterruptionStream {
    /// `Option` so `end_input()` can drop the sender (`self._input_ch.close()`).
    input_tx: Option<InterruptionInput>,
    event_rx: mpsc::UnboundedReceiver<StreamEvent>,
    reconnect: Arc<Reconnect>,
    closed: Arc<AtomicBool>,
    task: OwnedTask<Result<(), ApiError>>,
}

/// `RuntimeError("... is closed")` / `RuntimeError("... input ended")`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StreamClosed {
    #[error("livekit.agents.inference.InterruptionWebSocketStream is closed")]
    Closed,
    #[error("livekit.agents.inference.InterruptionWebSocketStream input ended")]
    InputEnded,
    #[error("interruption input stopped draining")]
    Stuck,
}

impl From<StreamClosed> for lk_agents_abi::errors::ProviderError {
    fn from(error: StreamClosed) -> Self {
        ApiError::new(ErrorKind::InvalidRequest, error.to_string()).into()
    }
}

impl InterruptionStream {
    /// `push_frame`. Event channel closed = the stream failed; input channel closed = the caller
    /// already ended input.
    pub fn push(&self, ev: InputEvent) -> Result<(), StreamClosed> {
        if self.closed.load(Ordering::Acquire) {
            return Err(StreamClosed::Closed);
        }
        let tx = self.input_tx.as_ref().ok_or(StreamClosed::InputEnded)?;
        tx.send(ev)
    }

    /// `flush()`.
    pub fn flush(&self) -> Result<(), StreamClosed> {
        self.push(InputEvent::Flush)
    }

    /// A clone of the input sender, for pushing from another thread than the one reading
    /// verdicts.
    pub fn sender(&self) -> Option<InterruptionInput> {
        self.input_tx.clone()
    }

    /// Close input after all accepted events, for this stream and every [`sender`](Self::sender)
    /// clone. The core's flush is a no-op, so EOF does not take another queue entry.
    pub fn end_input(&mut self) {
        if let Some(input) = self.input_tx.take() {
            input.end();
        }
    }

    /// The next verdict, or `None` once finished. Failures are skipped (as `async for ev in
    /// stream`); [`recv_event`](Self::recv_event) yields verdicts and failures.
    pub async fn recv(&mut self) -> Option<OverlappingSpeechEvent> {
        loop {
            if let StreamEvent::Overlap { event, .. } = self.event_rx.recv().await? {
                return Some(*event);
            }
        }
    }

    pub async fn recv_event(&mut self) -> Option<StreamEvent> {
        self.event_rx.recv().await
    }

    /// The options are shared, so this only forces a reconnect.
    pub fn request_reconnect(&self) {
        self.reconnect.request();
    }

    /// `__anext__`'s tail (`inference/interruption.py:527`): once the events are exhausted, the
    /// task's exception belongs to the caller.
    pub async fn finish(mut self) -> Result<(), ApiError> {
        self.end_input();
        join_task(self.task).await?
    }

    /// `aclose()` -- cancel immediately, without waiting for the gateway to close back.
    pub async fn aclose(mut self) -> Result<(), ApiError> {
        self.end_input();
        self.task.cancel();
        join_task(self.task).await.map(|_| ())
    }
}

/// Joining settles the task separately from the provider's operation result. `finish`
/// retrieves that result; `aclose` only owns cancellation and settlement.
async fn join_task(
    task: OwnedTask<Result<(), ApiError>>,
) -> Result<Result<(), ApiError>, ApiError> {
    match task.await {
        Ok(result) => Ok(result),
        Err(TaskError::Cancelled) => Ok(Ok(())),
        Err(error) => Err(ApiError::new(
            ErrorKind::InvalidRequest,
            format!("interruption stream task panicked: {error}"),
        )),
    }
}

/// What the stream's retries are announced as.
const SUBJECT: &str = "interruption detection";

/// `_main_task` (`inference/interruption.py:462`): the retry ladder around [`run`].
async fn main_task(ctx: StreamContext, input_rx: InputRx) -> Result<(), ApiError> {
    let result = main_task_inner(&ctx, input_rx).await;
    // `self._task.add_done_callback(lambda _: self._event_ch.close())` -- the consumer has to stop
    // waiting whether the task succeeded or failed.
    ctx.closed.store(true, Ordering::Release);
    result
}

async fn main_task_inner(ctx: &StreamContext, mut input_rx: InputRx) -> Result<(), ApiError> {
    let mut request = Request::retrying(&ctx.config.conn_options, ctx.clock.now());
    loop {
        let err = match run(ctx, &mut input_rx).await {
            Ok(()) => return Ok(()),
            Err(e) => e,
        };
        if let Retry::At(backoff) = request.attempt_failed(err.error.clone(), ctx.clock.now()) {
            let resume = backoff.announce(SUBJECT, &err.error);
            ctx.emit_error(err.request, err.error, true);
            if let Err(error) = while_input_open(ctx, ctx.clock.wait_until(resume)).await {
                ctx.emit_error(error.request, error.error.clone(), false);
                return Err(error.error);
            }
            request.wake(ctx.clock.now(), None, &mut Vec::new());
        } else {
            ctx.emit_error(err.request, err.error.clone(), false);
            return match lk_agents_core::request::terminal_failure(
                RequestKind::Interruption,
                &err.error,
                ctx.config.conn_options.max_retry,
                request.retries(),
            ) {
                RetryDecision::Exhausted(message) => Err(ApiError::connection(Some(message))),
                _ => Err(err.error),
            };
        }
    }
}

/// `_run`'s outer `while True` (`inference/interruption.py:944`): connect, pump, and go round again
/// if `update_options` asked for a reconnect.
async fn run(ctx: &StreamContext, input_rx: &mut InputRx) -> Result<(), StreamError> {
    // The core outlives a reconnect, as in the reference: a mid-turn `update_options` keeps the
    // buffered agent audio.
    let core = {
        let opts = ctx.opts.lock().clone();
        Arc::new(Mutex::new(InterruptionMachine::new(opts)))
    };
    let mut served = 0;
    loop {
        let socket = connect_ws(ctx).await?;
        if run_once(ctx, input_rx, &core, socket, &mut served).await? == ConnectionEnd::InputEnded {
            return Ok(());
        }
    }
}

/// One connection's lifetime.
async fn run_once(
    ctx: &StreamContext,
    input_rx: &mut InputRx,
    core: &Arc<Mutex<InterruptionMachine>>,
    socket: Socket,
    served: &mut u64,
) -> Result<ConnectionEnd, StreamError> {
    let Socket { sender: sink, receiver: mut source } = socket;
    let opened =
        core.lock().handle(InterruptionEvent::ConnectionOpened, ctx.clock.now(), ctx.wall());
    if let Err(error) = opened {
        sink.close().await;
        return Err(error);
    }
    let connection = core.lock().connection();
    let (data_tx, data_rx) = mpsc::unbounded_channel();
    // `closing_ws`: per connection, reset on reconnect; tells an orderly shutdown from a hang-up.
    let closing = Arc::new(AtomicBool::new(false));
    let mut send_task =
        ctx.spawner.spawn(send_task(core.clone(), Arc::clone(&sink), data_rx, closing.clone()));
    let mut send_finished = false;
    let mut input_open = true;
    let mut data_tx = Some(data_tx);

    let outcome = loop {
        let deadline = core.lock().next_deadline();
        let inference_deadline = async {
            match deadline {
                Some(deadline) => ctx.clock.wait_until(deadline).await,
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            // Biased: a verdict closes the overlap and must not be raced by audio that would open
            // another request.
            biased;

            error = ctx.input_failed() => break Err(error),
            _ = inference_deadline => {
                let outcome = core.lock().handle(
                    InterruptionEvent::Deadline, ctx.clock.now(), ctx.wall(),
                );
                if let Err(error) = outcome {
                    break Err(error);
                }
            }
            msg = source.recv() => {
                let status = close_status(source.close_code());
                match handle_incoming(ctx, core, connection, msg, status, &closing) {
                    Err(error) => break Err(error),
                    Ok(Incoming::Continue) => (),
                    // The gateway closed after we asked it to: this is the orderly end.
                    Ok(Incoming::Closed) => break Ok(ConnectionEnd::InputEnded),
                }
            }
            joined = &mut send_task => {
                send_finished = true;
                break send_outcome(joined);
            }
            () = ctx.reconnect.after(served) => break Ok(ConnectionEnd::Reconnect),
            ev = input_rx.recv(), if input_open => match ev {
                Some(item) => if let Err(error) = forward_input(ctx, core, item, data_tx.as_ref()) {
                    break Err(error);
                },
                // `output_ch.close()` at the end of `_forward_data`: the send task drains what is
                // queued, writes `session.close`, and the gateway closes back.
                None => {
                    input_open = false;
                    data_tx = None;
                }
            },
        }
    };

    send_task.cancel();
    if !send_finished {
        match send_task.await {
            Ok(Err(error)) => log::debug!(
                target: lk_agents_abi::LOG_TARGET,
                (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "interruption send failed after the connection ended"
            ),
            // cancelled here, or a panic the executor reported
            Ok(Ok(())) | Err(TaskError::Cancelled | TaskError::Panicked(_)) => {}
        }
    }
    sink.close().await;
    outcome.map_err(|mut error| {
        if error.request.is_none() {
            error.request = core.lock().overlap_request();
        }
        error
    })
}

/// Hands one input item to the core and carries out its effects; an inference request goes to
/// the send task while the input is open.
fn forward_input(
    ctx: &StreamContext,
    core: &Arc<Mutex<InterruptionMachine>>,
    item: Item<AudioFrame, InputEvent>,
    data_tx: Option<&mpsc::UnboundedSender<(RequestIdentity, Vec<i16>)>>,
) -> Result<(), StreamError> {
    let ev = match item {
        Item::Media(frame) => InputEvent::Audio(frame),
        Item::Gap(_) => InputEvent::Gap,
        Item::Event(ev) => ev,
    };
    let wall = ctx.wall();
    let effects = core.lock().handle(InterruptionEvent::Input(ev), ctx.clock.now(), wall)?;
    for effect in effects {
        if let Some(request) = ctx.emit_effect(effect)
            && let Some(tx) = data_tx
        {
            let _ = tx.send(request);
        }
    }
    Ok(())
}

/// How one connection ended without failing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConnectionEnd {
    /// `update_options` asked for a new connection.
    Reconnect,
    /// The input ended and the gateway closed back.
    InputEnded,
}

/// The send task ending ends the connection: cleanly as the input's end, or with its failure.
fn send_outcome(
    joined: Result<Result<(), StreamError>, TaskError>,
) -> Result<ConnectionEnd, StreamError> {
    match joined {
        Ok(Ok(())) => Ok(ConnectionEnd::InputEnded),
        Ok(Err(e)) => Err(e),
        Err(e) => Err(ApiError::new(
            ErrorKind::InvalidRequest,
            format!("interruption send task panicked: {e}"),
        )
        .into()),
    }
}

enum Incoming {
    Continue,
    Closed,
}

fn handle_incoming(
    ctx: &StreamContext,
    core: &Arc<Mutex<InterruptionMachine>>,
    connection: u64,
    msg: Result<WsMessage, TransportError>,
    close_status: i64,
    closing: &AtomicBool,
) -> Result<Incoming, StreamError> {
    let msg = match msg {
        Ok(WsMessage::Text(text)) => text,
        // `ws_msg.type in (CLOSED, CLOSE, CLOSING)`: expected if we asked for it; with the input
        // still open, the gateway hung up (`ws.close_code or -1`).
        Ok(WsMessage::Closed) => {
            return if closing.load(Ordering::Acquire) {
                Ok(Incoming::Closed)
            } else {
                Err(StreamError::closed_unexpectedly(close_status, "", ""))
            };
        }
        Ok(WsMessage::Binary(_) | WsMessage::Other) => return Ok(Incoming::Continue),
        Err(e) => {
            return Err(ApiError::connection(Some(format!(
                "LiveKit Adaptive Interruption connection error: {e}"
            )))
            .into());
        }
    };

    // A known message whose fields this client reads does not match them: the server broke
    // the protocol.
    let parsed: ServerMessage = serde_json::from_str(&msg).map_err(|e| {
        StreamError::from(ApiError::protocol(
            format!("failed to parse LiveKit Adaptive Interruption message: {e}"),
            msg.to_string(),
        ))
    })?;

    let now = ctx.clock.now();
    let wall = ctx.wall();
    let effects = core.lock().handle(
        InterruptionEvent::ServerMessage { connection, message: parsed },
        now,
        wall,
    )?;
    for effect in effects {
        ctx.emit_effect(effect);
    }
    Ok(Incoming::Continue)
}

/// `send_task` (`inference/interruption.py:796`).
async fn send_task(
    core: Arc<Mutex<InterruptionMachine>>,
    sink: Arc<dyn WsSender>,
    mut data_rx: mpsc::UnboundedReceiver<(RequestIdentity, Vec<i16>)>,
    closing: Arc<AtomicBool>,
) -> Result<(), StreamError> {
    while let Some((identity, samples)) = data_rx.recv().await {
        if !core.lock().request_eligible(identity) {
            continue;
        }
        let payload = frame_request(identity.request_id, &samples);
        sink.send_binary(payload).await.map_err(send_failed)?;
    }

    closing.store(true, Ordering::Release);
    let close = serde_json::to_string(&ClientMessage::SessionClose)
        .expect("ClientMessage::SessionClose is a two-field struct with no failure mode");
    sink.send_text(close).await.map_err(send_failed)?;
    Ok(())
}

fn send_failed(e: TransportError) -> ApiError {
    ApiError::connection(Some(format!("failed to send to LiveKit Adaptive Interruption: {e}")))
}

/// `_connect_ws` (`inference/interruption.py:977`).
async fn connect_ws(ctx: &StreamContext) -> Result<Socket, StreamError> {
    let (url, settings, api_key, api_secret) = {
        let opts = ctx.opts.lock();
        (
            // `_connect_ws`'s URL (`inference/interruption.py:986`).
            lk_agents_net::transport::join_url(
                &lk_agents_net::transport::to_ws_url(&opts.base_url),
                "bargein",
            ),
            SessionCreateSettings {
                sample_rate: opts.sample_rate,
                num_channels: 1,
                threshold: opts.threshold,
                min_frames: opts.min_frames,
                encoding: ENCODING_S16LE,
            },
            opts.api_key.clone(),
            opts.api_secret.clone(),
        )
    };

    let token = inference_bearer_with_ttl(
        ctx.cx.job(),
        &api_key,
        &api_secret,
        Duration::from_secs(ctx.config.token_ttl_secs),
    )
    .map_err(|e| {
        ApiError::new(ErrorKind::Auth, format!("failed to mint an inference access token: {e}"))
    })?;

    // An unusable URL is the caller's mistake, which no retry fixes.
    {
        use lk_agents_net::websocket::tungstenite::client::IntoClientRequest as _;
        if let Err(e) = url.as_str().into_client_request() {
            return Err(ApiError::new(
                ErrorKind::InvalidRequest,
                format!("invalid inference base_url {url:?}: {e}"),
            )
            .into());
        }
    }
    let headers = gateway_headers(&ctx.cx, None, None, &token);

    let deadline = ctx.config.conn_options.connect_deadline(ctx.clock.now());
    let connect = ctx.config.transport.connect(&url, headers);
    let (sender, receiver) =
        match while_input_open(ctx, lk_agents_abi::before(&*ctx.clock, deadline, connect)).await? {
            Err(_) => {
                return Err(connect_error(
                    "LiveKit Adaptive Interruption",
                    TransportError::Timeout,
                )
                .into());
            }
            Ok(Err(error)) => {
                return Err(connect_error("LiveKit Adaptive Interruption", error).into());
            }
            Ok(Ok(halves)) => halves,
        };

    let create = ClientMessage::SessionCreate { settings };
    let json = serde_json::to_string(&create)
        .expect("SessionCreateSettings is plain data with no non-finite defaults");
    let written = while_input_open(ctx, sender.send_text(json)).await.and_then(|outcome| {
        outcome.map_err(|error| connect_error("LiveKit Adaptive Interruption", error).into())
    });
    if let Err(error) = written {
        sender.close().await;
        return Err(error);
    }
    Ok(Socket { sender, receiver })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interruption::{
        AUDIO_PREFIX_DURATION, DETECTION_INTERVAL, MAX_AUDIO_DURATION, MIN_INTERRUPTION_DURATION,
        OverlapStart, REMOTE_INFERENCE_TIMEOUT,
    };
    use crate::testkit::FakeWs;

    fn detector(transport: Arc<FakeWs>) -> AdaptiveInterruptionDetector {
        let opts = InterruptionOptions::new(
            Some(0.7),
            MIN_INTERRUPTION_DURATION,
            MAX_AUDIO_DURATION,
            AUDIO_PREFIX_DURATION,
            DETECTION_INTERVAL,
            REMOTE_INFERENCE_TIMEOUT,
            "ws://localhost".into(),
            "key".into(),
            "secret".into(),
        )
        .unwrap();
        AdaptiveInterruptionDetector::new(
            opts,
            ConnectionConfig {
                transport,
                conn_options: ApiConnectOptions { max_retry: 0, ..Default::default() },
                ..Default::default()
            },
            Arc::new(lk_agents_net::clock::RealClock::new()),
            Arc::new(lk_agents_net::task::TokioSpawner::current()),
        )
    }

    // Catches: a detector that cannot connect failing on the audio piling up meanwhile, or one
    // whose sentinels stop draining still accepting them silently.
    #[tokio::test]
    async fn a_stalled_stream_keeps_current_audio_and_fails_only_once_its_sentinels_pile_up() {
        let detector = detector(Arc::new(FakeWs::hanging()));
        let mut stream = detector.stream(&telemetry::Cx::NONE);
        let audio = InputEvent::Audio(lk_agents_abi::AudioFrame {
            data: vec![0; 3200].into(),
            sample_rate: 16_000,
            num_channels: 1,
            samples_per_channel: 1600,
        });
        for _ in 0..100 {
            stream.push(audio.clone()).expect("a stall drops old audio, it never refuses it");
        }
        for _ in 0..media_queue::MAX_EVENTS {
            stream.flush().unwrap();
        }
        assert_eq!(stream.flush(), Err(StreamClosed::Stuck));
        assert_eq!(stream.push(audio), Err(StreamClosed::Stuck));
        let event = lk_agents_abi::timeout(
            &lk_agents_net::clock::RealClock::new(),
            Duration::from_secs(1),
            stream.recv_event(),
        )
        .await
        .expect("a stuck input must reach the caller without waiting for connect timeout");
        assert!(matches!(event, Some(StreamEvent::Error { error, recoverable: false, .. })
            if error.message.contains("stopped draining")));
        assert!(stream.finish().await.is_err());
    }

    // Catches: a pre-connect head drained at real time (a per-frame wait or round trip), or not
    // measured, while the agent speaks and every frame fills the window.
    #[tokio::test]
    async fn a_ten_second_head_drains_far_faster_than_real_time() {
        let detector = detector(Arc::new(FakeWs::new(Vec::new()).keep_open()));
        let mut stream = detector.stream(&telemetry::Cx::NONE);
        let input = stream.sender().unwrap();
        let measurements = crate::testkit::Measurements::default();
        input.observe(measurements.cx());
        let frame = || AudioFrame::new(vec![0; 640], 16_000, 1, 320);
        stream.push(InputEvent::AgentSpeechStarted).unwrap();
        let began = std::time::Instant::now();
        for _ in 0..500 {
            input.head(frame()).unwrap();
        }
        let measured = lk_agents_abi::timeout(
            &lk_agents_net::clock::RealClock::new(),
            Duration::from_secs(1),
            async {
                loop {
                    if let [seconds] = measurements.of("lk.agents.audio.catch_up_time")[..] {
                        return seconds;
                    }
                    tokio::task::yield_now().await;
                }
            },
        )
        .await
        .expect("10 s of head drains within a second");
        eprintln!("interruption: 10.0 s head drained in {:?}", began.elapsed());
        assert!(measured < 1.0, "{measured}");
        stream.end_input();
    }

    #[tokio::test]
    async fn end_input_sends_accepted_audio_before_session_close() {
        let peer = Arc::new(FakeWs::new(Vec::new()).keep_open());
        let detector = detector(peer.clone());
        let mut stream = detector.stream(&telemetry::Cx::NONE);
        stream.push(InputEvent::AgentSpeechStarted).unwrap();
        stream
            .push(InputEvent::OverlapSpeechStarted(OverlapStart {
                speech_duration: 0.0,
                started_at: 1.0,
            }))
            .unwrap();
        stream
            .push(InputEvent::Audio(lk_agents_abi::AudioFrame {
                data: vec![0; 3200].into(),
                sample_rate: 16_000,
                num_channels: 1,
                samples_per_channel: 1600,
            }))
            .unwrap();
        for _ in 2..media_queue::MAX_EVENTS {
            stream.flush().unwrap();
        }
        stream.end_input();
        lk_agents_abi::timeout(
            &lk_agents_net::clock::RealClock::new(),
            Duration::from_secs(1),
            stream.finish(),
        )
        .await
        .expect("accepted input must drain before close")
        .unwrap();
        let sent = peer.sent();
        assert_eq!(sent.len(), 3, "create, accepted inference, then close: {sent:?}");
        assert!(sent[1].starts_with('<'), "accepted audio was discarded: {sent:?}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&sent[2]).unwrap()["type"],
            serde_json::json!("session.close")
        );
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod driver_tests;
