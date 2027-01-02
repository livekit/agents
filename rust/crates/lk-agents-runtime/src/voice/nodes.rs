use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::telemetry;
use lk_agents_abi::errors::{HostError, ProviderError};
use lk_agents_abi::metrics::base::{AgentMetrics, ConnectionAcquired};
use lk_agents_abi::utils::stream::{CallLedger, Entry, RetryReport};
use lk_agents_abi::voice::io::{IoError, TranscriptionOutput};
use lk_agents_abi::voice::nodes::{NodeChunk, NodeFactory, ProviderCalls, SessionNodes, TextNode};
use lk_agents_abi::{
    AudioFrame, ChatRequest, ChoiceDelta, Clock, Closed, HOST_TEARDOWN_TIMEOUT, LanguageCode, Llm,
    LlmChunk, LlmStream, Role, Spawner, SpeechChunk, SpeechEvent, StreamInput, StreamOutput, Stt,
    SttCapabilities, SttSink, SttSource, SynthesizedAudio, TextSink, TranscriptChunk, Ts, Tts,
    TtsCapabilities, TtsSink, TtsSource,
};
use lk_agents_media::media_queue::{self, Item, Policy};
use lk_agents_net::env::ProcessEnv;
use lk_agents_net::owned::Background;
use lk_agents_net::signal;
use lk_agents_net::source::{Gated, InputGate};
use lk_agents_net::task::TaskSet;
use std::convert::Infallible;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// The numbers in a node's chunk and request ids; nothing reads them but a trace.
static NODE_IDS: AtomicU64 = AtomicU64::new(0);

fn node_id(prefix: &str) -> String {
    format!("{prefix}{}", NODE_IDS.fetch_add(1, Ordering::Relaxed))
}

/// The session's registered nodes over the host's `_SessionNodes`.
pub struct AgentNodes {
    host: Arc<dyn SessionNodes>,
    clock: Arc<dyn Clock>,
    spawner: fn() -> Result<Arc<dyn Spawner>, lk_agents_net::env::ProcessError>,
}

impl lk_agents_abi::voice::nodes::AgentNodes for AgentNodes {
    type Env = ProcessEnv;

    fn new(env: &ProcessEnv, host: Arc<dyn SessionNodes>) -> Self {
        AgentNodes { host, clock: Arc::clone(&env.clock), spawner: env.spawner }
    }
}

impl NodeFactory for AgentNodes {
    fn text_node(
        &self,
        below: Arc<dyn TranscriptionOutput>,
    ) -> Result<Arc<dyn TextNode>, HostError> {
        let (complete, completion) = signal::once();
        Ok(Arc::new(TranscriptionNode {
            opener: self.opener()?,
            below,
            segment: Mutex::new(None),
            complete: Mutex::new(Some(complete)),
            completion,
            retained: Arc::new(Mutex::new(None)),
            started: AtomicBool::new(false),
            cancelled: CancellationToken::new(),
            tasks: Arc::new(TaskSet::default()),
        }))
    }

    fn llm_node<'a>(
        &'a self,
        cx: &telemetry::Cx,
        req: &'a ChatRequest,
        calls: Arc<dyn ProviderCalls>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<LlmStream, ProviderError>> {
        let cx = cx.clone();
        Box::pin(async move {
            let out = self.host.llm(&cx, req, calls).await?;
            Ok(Box::new(Mapped { source: out, map: llm_chunk, calls: None }) as LlmStream)
        })
    }

    fn tts_node(
        &self,
        cx: &telemetry::Cx,
        calls: Arc<dyn ProviderCalls>,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<lk_agents_abi::DuplexStream<TextSink, TtsSource>, ProviderError>,
    > {
        let cx = cx.clone();
        let calls = NodeCalls::of(calls);
        Box::pin(async move {
            let (sink, input) = channel();
            let gate = sink.gate.clone();
            let out = self.host.tts(&cx, Box::new(input), calls.clone()).await?;
            let request_id = node_id("tts_node_");
            let relay = calls.clone();
            let map = move |audio: SynthesizedAudio| SynthesizedAudio {
                request_id: request_id.clone(),
                connection: audio.connection.or_else(|| relay.take_connection()),
                ..audio
            };
            let out = Gated::new(Mapped { source: out, map, calls: Some(calls) }, gate);
            Ok(lk_agents_abi::DuplexStream::new(
                Box::new(sink) as TextSink,
                Box::new(out) as TtsSource,
            ))
        })
    }

    fn stt_node(
        &self,
        cx: &telemetry::Cx,
        calls: Arc<dyn ProviderCalls>,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<lk_agents_abi::DuplexStream<SttSink, SttSource>, ProviderError>,
    > {
        let cx = cx.clone();
        let calls = NodeCalls::of(calls);
        Box::pin(async move {
            let (sink, input) = audio_channel(Arc::clone(&self.clock), cx.clone());
            let gate = sink.gate.clone();
            let out = self.host.stt(&cx, Box::new(input), calls.clone()).await?;
            let map = move |mut event: SpeechEvent| {
                if let Some(usage) = &mut event.recognition_usage
                    && usage.connection.is_none()
                {
                    usage.connection = calls.take_connection();
                }
                event
            };
            let out = Gated::new(Mapped { source: out, map, calls: None }, gate);
            Ok(lk_agents_abi::DuplexStream::new(
                Box::new(sink) as SttSink,
                Box::new(out) as SttSource,
            ))
        })
    }
}

impl AgentNodes {
    fn opener(&self) -> Result<Opener, HostError> {
        let spawner = (self.spawner)().map_err(|error| HostError::new(error.to_string()))?;
        Ok(Opener { host: Arc::clone(&self.host), clock: Arc::clone(&self.clock), spawner })
    }
}

/// What an `llm_node` yielded, as the core reads a model's chunks.
fn llm_chunk(chunk: NodeChunk) -> LlmChunk {
    match chunk {
        NodeChunk::Text(text) => LlmChunk {
            id: node_id("chunk_"),
            delta: Some(ChoiceDelta {
                role: Some(Role::Assistant),
                content: Some(text),
                ..ChoiceDelta::default()
            }),
            node_text: true,
            ..LlmChunk::default()
        },
        NodeChunk::Flush => LlmChunk { flush: true, ..LlmChunk::default() },
        NodeChunk::Chunk(chunk) => chunk,
    }
}

/// Opens the node invocations of one transcription leg.
struct Opener {
    host: Arc<dyn SessionNodes>,
    clock: Arc<dyn Clock>,
    spawner: Arc<dyn Spawner>,
}

impl Opener {
    /// One invocation of a node that reads a stream and emits into the leg below: `deliver` takes
    /// each item it yields until the leg refuses one, `done` runs once it has ended. Cancelled, it
    /// stops reading and closes the node's output under the teardown deadline.
    fn open<I, T, O, D, F>(
        &self,
        name: &'static str,
        call: O,
        deliver: D,
        done: impl FnOnce(Result<(), IoError>) + Send + 'static,
        tasks: &Arc<TaskSet>,
        cancelled: CancellationToken,
    ) -> ChannelSink<I>
    where
        I: Send + 'static,
        T: Send + 'static,
        O: FnOnce(Arc<dyn SessionNodes>, ChannelSource<I>) -> OpenNode<T> + Send + 'static,
        D: Fn(T) -> F + Send + 'static,
        F: std::future::Future<Output = Result<bool, IoError>> + Send,
    {
        let (sink, input) = channel();
        let gate = sink.gate.clone();
        let (host, clock) = (Arc::clone(&self.host), Arc::clone(&self.clock));
        let deadline = move || clock.now().saturating_add(HOST_TEARDOWN_TIMEOUT);
        let drain = async move {
            let opened = tokio::select! {
                biased;
                () = cancelled.cancelled() => return done(Ok(())),
                opened = call(host, input) => opened,
            };
            // the node's failure is what its input answers from then on
            let mut out = match opened {
                Ok(out) => Gated::new(out, gate),
                Err(error) => {
                    gate.fail(error.clone());
                    return done(Err(error.into()));
                }
            };
            let outcome = loop {
                let next = tokio::select! {
                    biased;
                    () = cancelled.cancelled() => break Ok(()),
                    next = out.next() => next,
                };
                let item = match next {
                    Ok(Some(item)) => item,
                    Ok(None) => break Ok(()),
                    Err(e) => break Err(IoError::from(e)),
                };
                let delivered = tokio::select! {
                    biased;
                    () = cancelled.cancelled() => break Ok(()),
                    delivered = deliver(item) => delivered,
                };
                match delivered {
                    Ok(true) => {}
                    Ok(false) => break Ok(()),
                    Err(error) => break Err(error),
                }
            };
            let cleanup = Box::new(out).close(deadline()).await;
            done(outcome.and_then(|()| match cleanup {
                Closed::Clean => Ok(()),
                _ => Err(IoError::Rtc("node output cleanup did not settle".into())),
            }));
        };
        tasks.spawn(self.spawner.as_ref(), name, drain);
        sink
    }
}

type OpenNode<T> =
    lk_agents_abi::BoxFuture<'static, Result<Box<dyn StreamOutput<T>>, ProviderError>>;

/// The node's drain outcome, once it ended.
type Completion = Option<Result<(), IoError>>;

/// `Agent.transcription_node`: one invocation per segment, opened by its first text and ended by
/// its flush. What the node yields goes down the leg below, flushed once the node has ended.
struct TranscriptionNode {
    opener: Opener,
    below: Arc<dyn TranscriptionOutput>,
    /// The open segment's input, while the node reads it.
    segment: Mutex<Option<ChannelSink<TranscriptChunk>>>,
    /// Moved into the node's drain task as it opens, so the task's end, however it comes, ends
    /// the wait on `completion`.
    complete: Mutex<Option<signal::Producer<Completion>>>,
    completion: signal::Cell<Completion>,
    retained: Arc<Mutex<Option<Box<dyn Send>>>>,
    started: AtomicBool,
    cancelled: CancellationToken,
    tasks: Arc<TaskSet>,
}

impl TranscriptionNode {
    fn push(&self, text: TranscriptChunk) {
        let mut segment = self.segment.lock();
        if segment.is_none() {
            let (below, flushed) = (Arc::clone(&self.below), Arc::clone(&self.below));
            self.started.store(true, Ordering::SeqCst);
            let done = self.complete.lock().take();
            let retained = self.retained.clone();
            *segment = Some(self.opener.open(
                "transcription",
                |host, input| {
                    Box::pin(async move {
                        host.transcription(&telemetry::Cx::NONE, Box::new(input)).await
                    }) as OpenNode<TranscriptChunk>
                },
                move |t: TranscriptChunk| {
                    let below = Arc::clone(&below);
                    async move {
                        let timed = t.start_time.is_some() || t.end_time.is_some();
                        let sent = if timed {
                            below.capture_timed(&telemetry::Cx::NONE, &t).await
                        } else {
                            below.capture_text(&telemetry::Cx::NONE, &t.text).await
                        };
                        sent.map(|()| true)
                    }
                },
                move |outcome| {
                    flushed.flush();
                    let owner = {
                        let mut owner = retained.lock();
                        if let Some(done) = done {
                            done.resolve(outcome);
                        }
                        owner.take()
                    };
                    drop(owner);
                },
                &self.tasks,
                self.cancelled.clone(),
            ));
        }
        if let Some(sink) = segment.as_ref() {
            let _ = sink.push(text);
        }
    }
}

impl TextNode for TranscriptionNode {
    fn capture_text(&self, text: &str) {
        self.push(TranscriptChunk::new(text));
    }

    fn capture_timed(&self, text: &TranscriptChunk) {
        self.push(text.clone());
    }

    fn retain_until_drained(&self, owner: Box<dyn Send>) {
        let mut retained = self.retained.lock();
        let pending = self.completion.with(Option::is_none) && !self.completion.ended();
        if self.started.load(Ordering::SeqCst) && pending {
            assert!(retained.is_none(), "a segment has one binding owner");
            *retained = Some(owner);
        } else {
            drop(retained);
            drop(owner);
        }
    }

    fn cancel(&self) {
        self.cancelled.cancel();
    }

    fn drain(&self) -> lk_agents_abi::BoxFuture<'_, Result<(), IoError>> {
        Box::pin(async move {
            if !self.started.load(Ordering::SeqCst) {
                return Ok(());
            }
            let result = self.completion.wait().await;
            result.map_err(|_| IoError::Rtc("transcription node completion was lost".into()))?
        })
    }

    /// A segment the node never saw a word of ends at once.
    fn flush(&self) {
        match self.segment.lock().take() {
            Some(sink) => sink.end_input(),
            None => self.below.flush(),
        }
    }
}

impl Drop for TranscriptionNode {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Items a node's input holds before a push is refused.
const NODE_INPUT: usize = 256;

/// What the core hands a node as its input: the node reads what was pushed until the input ends.
/// Admission is bounded; a stalled consumer refuses further input, and once the node ended or
/// failed every call answers with that.
pub(super) struct ChannelSink<I> {
    tx: Mutex<Option<mpsc::Sender<I>>>,
    /// The node's failure, read from its output, or its end.
    gate: InputGate,
}

pub(super) struct ChannelSource<I>(mpsc::Receiver<I>);

pub(super) fn channel<I>() -> (ChannelSink<I>, ChannelSource<I>) {
    let (tx, rx) = mpsc::channel(NODE_INPUT);
    (ChannelSink { tx: Mutex::new(Some(tx)), gate: InputGate::default() }, ChannelSource(rx))
}

impl<I> ChannelSink<I> {
    /// The node's queue while its input is open and the node reads it; else the gate's answer.
    fn sender(&self) -> Result<mpsc::Sender<I>, ProviderError> {
        self.gate.admit()?;
        let tx = self.tx.lock().clone().filter(|tx| !tx.is_closed());
        tx.ok_or_else(|| self.gate.refused())
    }
}

impl<I: Send + 'static> StreamInput<I> for ChannelSink<I> {
    fn push(&self, item: I) -> Result<(), ProviderError> {
        self.sender()?.try_send(item).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => lk_agents_abi::errors::ApiError::new(
                lk_agents_abi::errors::ErrorKind::Server,
                format!("the node is not taking its input: {NODE_INPUT} items are waiting"),
            )
            .into(),
            mpsc::error::TrySendError::Closed(_) => self.gate.refused(),
        })
    }

    /// Node input has no segment marker, but closed input must still refuse it.
    fn flush(&self) -> Result<(), ProviderError> {
        self.sender().map(drop)
    }

    fn end_input(&self) {
        self.gate.end();
        self.tx.lock().take();
    }

    /// Waits for room: a node behind holds the feed, it never refuses what was said.
    fn send(
        &self,
        entry: Entry<I>,
    ) -> lk_agents_abi::BoxFuture<'static, Result<(), ProviderError>> {
        match entry {
            Entry::Item(item) => {
                let (tx, gate) = (self.sender(), self.gate.clone());
                Box::pin(async move { tx?.send(item).await.map_err(|_| gate.refused()) })
            }
            Entry::Flush => Box::pin(std::future::ready(self.flush())),
            Entry::EndInput => {
                self.end_input();
                Box::pin(std::future::ready(Ok(())))
            }
        }
    }
}

impl<I: Send + 'static> StreamOutput<I> for ChannelSource<I> {
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<I>, ProviderError>> {
        Box::pin(async move { Ok(self.0.recv().await) })
    }

    fn cancel_safe(&self) -> bool {
        true
    }

    fn close(self: Box<Self>, _: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
        Box::pin(async { Closed::Clean })
    }
}

impl<I: Send + 'static> lk_agents_abi::utils::stream::ProviderStream<I> for ChannelSource<I> {}

/// A slow `stt_node` hears what was said, late: everything up to 10 s.
const NODE_AUDIO_POLICY: Policy = Policy::CatchUp(Duration::from_secs(10));

/// A `stt_node`'s audio: a media queue, never refusing for a node that falls behind. Node input
/// has no segment marker, so nothing but audio travels in it.
struct AudioSink {
    /// `None` once the input ended.
    audio: Mutex<Option<media_queue::AudioSender<Infallible>>>,
    /// The node's failure, read from its output, or its end.
    gate: InputGate,
}

struct AudioSource(media_queue::AudioReceiver<Infallible>);

/// The queue measures its drops and head drain under `cx`'s job.
fn audio_channel(clock: Arc<dyn Clock>, cx: telemetry::Cx) -> (AudioSink, AudioSource) {
    let (tx, rx) = media_queue::audio(NODE_AUDIO_POLICY, telemetry::AudioConsumer::SttNode, clock);
    tx.observe(cx);
    (AudioSink { audio: Mutex::new(Some(tx)), gate: InputGate::default() }, AudioSource(rx))
}

impl AudioSink {
    /// `op` on the queue while the input is open and the node reads it; else the gate's answer.
    fn with(
        &self,
        op: impl FnOnce(&media_queue::AudioSender<Infallible>),
    ) -> Result<(), ProviderError> {
        self.gate.admit()?;
        let audio = self.audio.lock();
        if let Some(audio) = audio.as_ref().filter(|audio| !audio.is_closed()) {
            op(audio);
            return Ok(());
        }
        drop(audio);
        Err(self.gate.refused())
    }
}

impl StreamInput<AudioFrame> for AudioSink {
    fn push(&self, frame: AudioFrame) -> Result<(), ProviderError> {
        self.with(|audio| {
            audio.push(frame);
        })
    }

    fn head(&self, frame: AudioFrame) -> Result<(), ProviderError> {
        self.with(|audio| audio.head(frame))
    }

    fn filler(&self, frame: AudioFrame) -> Result<(), ProviderError> {
        self.with(|audio| {
            audio.filler(frame);
        })
    }

    fn flush(&self) -> Result<(), ProviderError> {
        self.with(|_| {})
    }

    fn end_input(&self) {
        self.gate.end();
        drop(self.audio.lock().take());
    }
}

impl StreamOutput<AudioFrame> for AudioSource {
    /// A gap is skipped: the node has no timeline of its own to move past it.
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<AudioFrame>, ProviderError>> {
        Box::pin(async move {
            loop {
                match self.0.recv().await {
                    Some(Item::Media(frame)) => return Ok(Some(frame)),
                    Some(Item::Gap(_)) => {}
                    Some(Item::Event(never)) => match never {},
                    None => return Ok(None),
                }
            }
        })
    }

    fn cancel_safe(&self) -> bool {
        true
    }

    fn close(self: Box<Self>, _: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
        Box::pin(async { Closed::Clean })
    }
}

impl lk_agents_abi::utils::stream::ProviderStream<AudioFrame> for AudioSource {}

/// A node's output, each item read as the core reads it; a `tts_node`'s metered by the calls of
/// the default node it runs.
struct Mapped<A, M> {
    source: Box<dyn lk_agents_abi::ProviderStream<A>>,
    map: M,
    calls: Option<Arc<NodeCalls>>,
}

impl<A: Send + 'static, T, M: FnMut(A) -> T + Send> StreamOutput<T> for Mapped<A, M> {
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<T>, ProviderError>> {
        Box::pin(async move { Ok(self.source.next().await?.map(&mut self.map)) })
    }

    fn cancel_safe(&self) -> bool {
        self.source.cancel_safe()
    }

    fn close(self: Box<Self>, deadline: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
        self.source.close(deadline)
    }
}

impl<A: Send + 'static, T, M: FnMut(A) -> T + Send> lk_agents_abi::utils::stream::ProviderStream<T>
    for Mapped<A, M>
{
    fn started_time(&self) -> Option<f64> {
        self.source.started_time()
    }
    fn take_call_metrics(&mut self, in_flight: bool) -> Option<Vec<AgentMetrics>> {
        self.calls.as_ref()?.take(in_flight)
    }
    fn report_retries(&mut self, report: RetryReport) {
        self.source.report_retries(report)
    }
}

/// The provider calls of the default node a registered node runs, as the reference meters a TTS's
/// streams and not the node's output, the connection its provider acquired, which the node's
/// output does not carry across the host, the step's trace its request records for, and the
/// session whose tasks run its request.
#[derive(Default)]
pub struct NodeCalls {
    state: Mutex<NodeCallState>,
    connection: Mutex<Option<ConnectionAcquired>>,
    /// The step's node span, job and conversation; `None` outside a step.
    pub(super) step: Option<telemetry::Cx>,
    /// The session's tasks, which its close joins; `None` outside a session.
    pub(super) owner: Option<Background>,
}

#[derive(Default)]
enum NodeCallState {
    /// No default node: the node makes its own audio, which no provider call stands behind.
    #[default]
    Unused,
    /// A provider stream that is one call: the node's output stands for it.
    Streamed,
    /// Providers that meter their own calls (a `StreamAdapter`'s sentences).
    Metered(Vec<CallLedger>),
}

impl NodeCalls {
    /// The runtime's own calls; another `ProviderCalls` meters and owns nothing.
    pub(super) fn of(calls: Arc<dyn ProviderCalls>) -> Arc<NodeCalls> {
        (calls as Arc<dyn std::any::Any + Send + Sync>).downcast().unwrap_or_default()
    }

    pub(super) fn record(&self, ledger: Option<CallLedger>) {
        let mut state = self.state.lock();
        match (ledger, &mut *state) {
            (_, NodeCallState::Streamed) => {}
            (None, _) => *state = NodeCallState::Streamed,
            (Some(ledger), NodeCallState::Metered(ledgers)) => ledgers.push(ledger),
            (Some(ledger), NodeCallState::Unused) => *state = NodeCallState::Metered(vec![ledger]),
        }
    }

    /// Reported by the node's next output that can carry it.
    pub(super) fn connected(&self, connection: Option<ConnectionAcquired>) {
        if connection.is_some() {
            *self.connection.lock() = connection;
        }
    }

    fn take_connection(&self) -> Option<ConnectionAcquired> {
        self.connection.lock().take()
    }

    fn take(&self, in_flight: bool) -> Option<Vec<AgentMetrics>> {
        match &*self.state.lock() {
            NodeCallState::Unused => in_flight.then(Vec::new),
            NodeCallState::Streamed => None,
            NodeCallState::Metered(ledgers) => {
                Some(ledgers.iter().flat_map(|take| take(in_flight)).collect())
            }
        }
    }
}

impl ProviderCalls for NodeCalls {}

impl lk_agents_abi::voice::nodes::NodeCalls for NodeCalls {}

/// The nodes the session registers; a leg without one is the provider itself.
#[derive(Default, Clone)]
pub struct Nodes {
    pub llm: Option<Arc<dyn NodeFactory>>,
    pub tts: Option<Arc<dyn NodeFactory>>,
    pub stt: Option<Arc<dyn NodeFactory>>,
    /// The session's tasks, where the default nodes they run make their requests; `None` leaves
    /// those to the process.
    pub owner: Option<Background>,
}

impl Nodes {
    pub fn llm(&self, below: Arc<dyn Llm>) -> Arc<dyn Llm> {
        match &self.llm {
            Some(host) => Arc::new(self.node(below, host)),
            None => below,
        }
    }

    pub fn tts(&self, below: Arc<dyn Tts>) -> Arc<dyn Tts> {
        match &self.tts {
            Some(host) => Arc::new(self.node(below, host)),
            None => below,
        }
    }

    pub fn stt(&self, below: Arc<dyn Stt>) -> Arc<dyn Stt> {
        match &self.stt {
            Some(host) => Arc::new(self.node(below, host)),
            None => below,
        }
    }

    fn node<P: ?Sized>(&self, below: Arc<P>, host: &Arc<dyn NodeFactory>) -> Node<P> {
        Node { below, host: Arc::clone(host), owner: self.owner.clone() }
    }
}

struct Node<P: ?Sized> {
    below: Arc<P>,
    host: Arc<dyn NodeFactory>,
    owner: Option<Background>,
}

impl<P: ?Sized> Node<P> {
    /// One invocation's calls, recording for `step` when it runs in one.
    fn calls(&self, step: Option<&telemetry::Cx>) -> Arc<NodeCalls> {
        Arc::new(NodeCalls {
            step: step.cloned(),
            owner: self.owner.clone(),
            ..NodeCalls::default()
        })
    }
}

/// The engine does not retry a node: the provider the node calls retries below it, and the node's
/// own code runs once per request, as in the reference.
fn final_error(error: ProviderError) -> ProviderError {
    error.into_final()
}

struct Final<T>(Box<dyn lk_agents_abi::ProviderStream<T>>);

impl<T: Send + 'static> StreamOutput<T> for Final<T> {
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<T>, ProviderError>> {
        Box::pin(async move { self.0.next().await.map_err(final_error) })
    }

    fn cancel_safe(&self) -> bool {
        self.0.cancel_safe()
    }

    fn close(
        self: Box<Self>,
        deadline: Ts,
    ) -> lk_agents_abi::BoxFuture<'static, lk_agents_abi::Closed> {
        self.0.close(deadline)
    }
}

impl<T: Send + 'static> lk_agents_abi::utils::stream::ProviderStream<T> for Final<T> {
    fn started_time(&self) -> Option<f64> {
        self.0.started_time()
    }
    fn take_call_metrics(
        &mut self,
        in_flight: bool,
    ) -> Option<Vec<lk_agents_abi::metrics::base::AgentMetrics>> {
        self.0.take_call_metrics(in_flight)
    }
    fn call_ledger(&self) -> Option<lk_agents_abi::utils::stream::CallLedger> {
        self.0.call_ledger()
    }
}

/// A provider's duplex stream, as it opened.
pub(super) type Opened<I, O> = Result<
    lk_agents_abi::DuplexStream<Box<dyn StreamInput<I>>, Box<dyn lk_agents_abi::ProviderStream<O>>>,
    ProviderError,
>;

fn duplex<I, T: Send + 'static>(opened: Opened<I, T>) -> Opened<I, T> {
    let (sink, source) = opened.map_err(final_error)?.split();
    Ok(lk_agents_abi::DuplexStream::new(sink, Box::new(Final(source))))
}

impl Llm for Node<dyn Llm> {
    fn label(&self) -> String {
        self.below.label()
    }

    fn model(&self) -> String {
        self.below.model()
    }

    fn id(&self) -> lk_agents_abi::ProviderId {
        self.below.id()
    }

    fn prewarm(&self, cx: &telemetry::Cx) {
        self.below.prewarm(cx);
    }

    /// The node's own requests retry and report on their providers: a request over the node
    /// runs it once, and its give-up is not the provider's to hear again.
    fn retries_itself(&self) -> bool {
        true
    }

    fn conn_options(&self) -> Option<lk_agents_abi::ApiConnectOptions> {
        self.below.conn_options()
    }

    fn request_span(&self) -> telemetry::RequestSpan {
        telemetry::RequestSpan::Node
    }

    fn chat<'a>(
        &'a self,
        cx: &telemetry::Cx,
        req: &'a ChatRequest,
    ) -> lk_agents_abi::BoxFuture<'a, Result<LlmStream, ProviderError>> {
        let cx = cx.clone();
        Box::pin(async move {
            let calls = self.calls(Some(&cx));
            let stream = self.host.llm_node(&cx, req, calls).await.map_err(final_error)?;
            Ok(Box::new(Final(stream)) as LlmStream)
        })
    }
}

impl Tts for Node<dyn Tts> {
    fn prewarm_primary(&self, cx: &telemetry::Cx) {
        self.below.prewarm_primary(cx);
    }

    fn session_lease(
        &self,
        cx: &telemetry::Cx,
    ) -> Option<lk_agents_abi::tts::types::TtsSessionLease> {
        self.below.session_lease(cx)
    }

    fn label(&self) -> String {
        self.below.label()
    }

    /// The node takes the text as written: its own synthesis prepares it for its provider.
    fn capabilities(&self) -> TtsCapabilities {
        TtsCapabilities {
            streaming: true,
            text_unit: lk_agents_abi::tts::types::TextUnit::Text,
            max_text_len: None,
            ..self.below.capabilities()
        }
    }

    fn id(&self) -> lk_agents_abi::ProviderId {
        self.below.id()
    }

    fn prewarm(&self, cx: &telemetry::Cx) {
        self.below.prewarm(cx);
    }

    /// The node's own requests retry and report on their providers: a request over the node
    /// runs it once, and its give-up is not the provider's to hear again.
    fn retries_itself(&self) -> bool {
        true
    }

    fn request_span(&self) -> telemetry::RequestSpan {
        telemetry::RequestSpan::Node
    }

    fn sample_rate(&self) -> Result<u32, lk_agents_abi::errors::HostError> {
        self.below.sample_rate()
    }

    fn num_channels(&self) -> u16 {
        self.below.num_channels()
    }

    fn markup_provider(&self) -> String {
        self.below.markup_provider()
    }

    /// One text, through the node all the same.
    fn synthesize<'a>(
        &'a self,
        cx: &telemetry::Cx,
        chunk: &'a SpeechChunk,
    ) -> lk_agents_abi::BoxFuture<'a, Result<TtsSource, ProviderError>> {
        let cx = cx.clone();
        Box::pin(async move {
            let opened = self.host.tts_node(&cx, self.calls(Some(&cx))).await;
            let (sink, source) = duplex(opened)?.split();
            sink.push(chunk.text.clone()).map_err(final_error)?;
            sink.end_input();
            Ok(source)
        })
    }

    fn stream(
        &self,
        cx: &telemetry::Cx,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<lk_agents_abi::DuplexStream<TtsSink, TtsSource>, ProviderError>,
    > {
        let cx = cx.clone();
        Box::pin(async move {
            let opened = self.host.tts_node(&cx, self.calls(Some(&cx))).await;
            let (sink, source) = duplex(opened)?.split();
            Ok(lk_agents_abi::DuplexStream::new(Box::new(AsWritten(sink)) as TtsSink, source))
        })
    }
}

/// A text input as a [`TextUnit::Text`](lk_agents_abi::tts::types::TextUnit::Text) TTS's: each
/// chunk is the text as written.
struct AsWritten(TextSink);

impl StreamInput<SpeechChunk> for AsWritten {
    fn push(&self, chunk: SpeechChunk) -> Result<(), ProviderError> {
        self.0.push(chunk.text)
    }
    fn flush(&self) -> Result<(), ProviderError> {
        self.0.flush()
    }
    fn end_input(&self) {
        self.0.end_input();
    }
    fn send(
        &self,
        entry: Entry<SpeechChunk>,
    ) -> lk_agents_abi::BoxFuture<'static, Result<(), ProviderError>> {
        self.0.send(match entry {
            Entry::Item(chunk) => Entry::Item(chunk.text),
            Entry::Flush => Entry::Flush,
            Entry::EndInput => Entry::EndInput,
        })
    }
}

impl Stt for Node<dyn Stt> {
    fn label(&self) -> String {
        self.below.label()
    }

    fn capabilities(&self) -> SttCapabilities {
        SttCapabilities { streaming: true, ..self.below.capabilities() }
    }

    fn id(&self) -> lk_agents_abi::ProviderId {
        self.below.id()
    }

    fn prewarm(&self, cx: &telemetry::Cx) {
        self.below.prewarm(cx);
    }

    /// The node's own requests retry and report on their providers: a request over the node
    /// runs it once, and its give-up is not the provider's to hear again.
    fn retries_itself(&self) -> bool {
        true
    }

    fn update_keyterms(&self, keyterms: &[String]) {
        self.below.update_keyterms(keyterms);
    }

    fn push_conversation_item(&self, role: &str, text: &str) {
        self.below.push_conversation_item(role, text);
    }

    /// `stt_node` is a stream; a batch recognition is the provider's.
    fn recognize(
        &self,
        cx: &telemetry::Cx,
        buffer: &[AudioFrame],
        language: Option<&LanguageCode>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<SpeechEvent, ProviderError>> {
        self.below.recognize(cx, buffer, language)
    }

    fn stream(
        &self,
        cx: &telemetry::Cx,
        _language: Option<&LanguageCode>,
        _start_time_offset: Option<f64>,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<Option<lk_agents_abi::DuplexStream<SttSink, SttSource>>, ProviderError>,
    > {
        // The stream outlives every turn: it runs under the activity that opened it.
        let cx = cx.clone();
        Box::pin(async move { duplex(self.host.stt_node(&cx, self.calls(None)).await).map(Some) })
    }
}

#[cfg(test)]
#[path = "nodes_tests.rs"]
mod tests;

/// VoiceRuntime callback snapshot; the decision core carries only its registered identity.
#[derive(Default, Clone)]
pub struct OutputNodes {
    pub transcription: Option<Arc<dyn NodeFactory>>,
}
