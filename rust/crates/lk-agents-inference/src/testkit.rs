#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "tests drive tokio's sync primitives directly"
)]
use async_trait::async_trait;
use lk_agents_net::transport::{TransportError, WsMessage, WsReceiver, WsSender, WsTransport};
use std::sync::Arc;

use parking_lot::Mutex;

/// A recorded `connect` call: the URL and its headers.
pub type ConnectRecord = (String, lk_agents_net::transport::Headers);

/// An [`ImageResolver`](lk_agents_abi::llm::provider_format::ImageResolver) that refuses every image.
pub struct NoImages;

impl lk_agents_abi::llm::provider_format::ImageResolver for NoImages {
    fn resolve(
        &self,
        image: &lk_agents_abi::ImageContent,
    ) -> Result<
        lk_agents_abi::llm::provider_format::SerializedImage,
        lk_agents_abi::llm::provider_format::FormatError,
    > {
        Err(lk_agents_abi::llm::provider_format::FormatError::Image {
            image_id: image.id.clone(),
            reason: "no image resolver is attached to this inference client".into(),
        })
    }
}

/// A scripted WebSocket: records sends, replays canned incoming messages unsynchronised with them.
type Incoming = Arc<Mutex<std::collections::VecDeque<Result<WsMessage, TransportError>>>>;

pub struct FakeWs {
    incoming: Incoming,
    sent: Arc<Mutex<Vec<String>>>,
    connects: Mutex<Vec<ConnectRecord>>,
    /// Fail the handshake instead of connecting.
    connect_error: Option<TransportError>,
    /// Park after the script instead of reporting a close.
    keep_open: bool,
    /// Never complete the handshake; the client's connect bound ends it.
    hang_connect: bool,
    /// Never complete a send: a peer that stopped reading, its TCP window full.
    stall_sends: bool,
    refuse_finalize: bool,
    /// Hold each handshake until notified: a slow connect.
    connect_gate: Option<Arc<tokio::sync::Notify>>,
    /// Answer only once the client flushed its input, as the gateway finishes a synthesis.
    after_flush: bool,
    answers_pings: bool,
    pings: Arc<Mutex<usize>>,
    closes: Arc<Mutex<usize>>,
}

impl FakeWs {
    pub fn new(incoming: Vec<Result<WsMessage, TransportError>>) -> Self {
        FakeWs {
            incoming: Arc::new(Mutex::new(incoming.into_iter().collect())),
            sent: Arc::new(Mutex::new(Vec::new())),
            connects: Mutex::new(Vec::new()),
            connect_error: None,
            keep_open: false,
            hang_connect: false,
            stall_sends: false,
            refuse_finalize: false,
            connect_gate: None,
            after_flush: false,
            answers_pings: true,
            pings: Arc::new(Mutex::new(0)),
            closes: Arc::new(Mutex::new(0)),
        }
    }

    /// A gateway that accepts the TCP connection and never finishes the WebSocket handshake.
    pub fn hanging() -> Self {
        FakeWs { hang_connect: true, ..FakeWs::new(Vec::new()) }
    }

    /// Stay connected once the script runs out instead of reporting a close (for send-side tests).
    pub fn keep_open(mut self) -> Self {
        self.keep_open = true;
        self
    }

    /// Connected and kept open, but no send ever completes.
    pub fn stalling_sends() -> Self {
        FakeWs { stall_sends: true, ..FakeWs::new(Vec::new()).keep_open() }
    }

    /// Finish each handshake only once `gate` is notified.
    pub fn connect_on(mut self, gate: Arc<tokio::sync::Notify>) -> Self {
        self.connect_gate = Some(gate);
        self
    }

    /// Hold the script until the client sends its final `session.flush`: a gateway answers a
    /// synthesis once its input is complete.
    pub fn after_flush(mut self) -> Self {
        self.after_flush = true;
        self
    }

    /// A half-open connection accepts writes but never answers a ping.
    pub fn unresponsive(mut self) -> Self {
        self.answers_pings = false;
        self
    }

    /// A socket whose finalization write fails instead of reaching its peer.
    pub fn refusing_finalize(mut self) -> Self {
        self.refuse_finalize = true;
        self
    }

    pub fn close_count(&self) -> usize {
        *self.closes.lock()
    }

    pub fn ping_count(&self) -> usize {
        *self.pings.lock()
    }

    pub fn failing(err: TransportError) -> Self {
        FakeWs { connect_error: Some(err), ..FakeWs::new(vec![]) }
    }

    /// Queue another incoming message after the stream is running. Only meaningful with
    /// [`keep_open`](Self::keep_open).
    pub fn feed(&self, msg: Result<WsMessage, TransportError>) {
        self.incoming.lock().push_back(msg);
    }

    pub fn sent(&self) -> Vec<String> {
        self.sent.lock().clone()
    }

    /// Panics on a non-JSON frame.
    pub fn sent_json(&self) -> Vec<serde_json::Value> {
        self.sent().iter().map(|s| serde_json::from_str(s).expect("a JSON frame")).collect()
    }

    pub fn connect_count(&self) -> usize {
        self.connects.lock().len()
    }

    pub fn last_connect(&self) -> Option<ConnectRecord> {
        self.connects.lock().last().cloned()
    }

    /// Every `connect` call, in order.
    pub fn connects(&self) -> Vec<ConnectRecord> {
        self.connects.lock().clone()
    }
}

#[async_trait]
impl WsTransport for FakeWs {
    async fn connect(
        &self,
        url: &str,
        headers: lk_agents_net::transport::Headers,
    ) -> Result<(Arc<dyn WsSender>, Box<dyn WsReceiver>), TransportError> {
        self.connects.lock().push((url.to_owned(), headers));
        if let Some(err) = self.connect_error.clone() {
            return Err(err);
        }
        if self.hang_connect {
            std::future::pending::<()>().await;
        }
        if let Some(gate) = &self.connect_gate {
            gate.notified().await;
        }
        let sender = Arc::new(FakeWsSender {
            sent: self.sent.clone(),
            closed: Default::default(),
            stall: self.stall_sends,
            refuse_finalize: self.refuse_finalize,
            pings: self.pings.clone(),
            closes: self.closes.clone(),
            replies: self.answers_pings.then(|| self.incoming.clone()),
        });
        let receiver = Box::new(FakeWsReceiver {
            incoming: self.incoming.clone(),
            keep_open: self.keep_open,
            flushed: self.after_flush.then(|| self.sent.clone()),
        });
        Ok((sender, receiver))
    }
}

struct FakeWsSender {
    sent: Arc<Mutex<Vec<String>>>,
    closed: Mutex<bool>,
    stall: bool,
    refuse_finalize: bool,
    pings: Arc<Mutex<usize>>,
    closes: Arc<Mutex<usize>>,
    replies: Option<Incoming>,
}

#[async_trait]
impl WsSender for FakeWsSender {
    async fn send_text(&self, text: String) -> Result<(), TransportError> {
        if *self.closed.lock() {
            return Err(TransportError::Closed);
        }
        if self.stall {
            std::future::pending::<()>().await;
        }
        if self.refuse_finalize && text.contains("\"session.finalize\"") {
            return Err(TransportError::Io("finalize write failed".into()));
        }
        self.sent.lock().push(text);
        Ok(())
    }

    /// Recorded as its length, so a test can count the audio sent.
    async fn send_binary(&self, data: Vec<u8>) -> Result<(), TransportError> {
        if *self.closed.lock() {
            return Err(TransportError::Closed);
        }
        self.sent.lock().push(format!("<{} bytes>", data.len()));
        Ok(())
    }

    async fn ping(&self) -> Result<(), TransportError> {
        *self.pings.lock() += 1;
        if let Some(replies) = &self.replies {
            replies.lock().push_back(Ok(WsMessage::Other));
        }
        Ok(())
    }

    fn is_closed(&self) -> bool {
        *self.closed.lock()
    }

    async fn close(&self) {
        *self.closed.lock() = true;
        *self.closes.lock() += 1;
    }
}

struct FakeWsReceiver {
    incoming: Incoming,
    keep_open: bool,
    /// What the client sent, when the script waits for its flush.
    flushed: Option<Arc<Mutex<Vec<String>>>>,
}

#[async_trait]
impl WsReceiver for FakeWsReceiver {
    async fn recv(&mut self) -> Result<WsMessage, TransportError> {
        loop {
            let waiting = self.flushed.as_ref().is_some_and(|sent| {
                !sent.lock().iter().any(|frame| frame.contains("\"session.flush\""))
            });
            if waiting {
                tokio::task::yield_now().await;
                continue;
            }
            if let Some(msg) = self.incoming.lock().pop_front() {
                return msg;
            }
            if !self.keep_open {
                // The default: hang up once the script is done.
                return Ok(WsMessage::Closed);
            }
            // Yield rather than park, so `feed` can still deliver.
            tokio::task::yield_now().await;
        }
    }
}

pub fn text(json: serde_json::Value) -> Result<WsMessage, TransportError> {
    Ok(WsMessage::Text(json.to_string()))
}

/// Let the wait under test arm its deadline, then move the virtual clock past it by `by`.
pub async fn arm_then_advance(clock: &lk_agents_abi::VirtualClock, by: std::time::Duration) {
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }
    clock.advance(by);
}
pub mod fallback {
    use crate::fallback::{ChainObserver, IgnoreEvents};
    use lk_agents_abi::errors::{ApiError, ProviderError};
    use lk_agents_abi::tokenize::language::LanguageCode;
    use lk_agents_abi::{
        ApiConnectOptions, AudioFrame, BoxFuture, Clock, Closed, Spawner, SpeechEvent,
        SpeechEventType, StreamInput, StreamOutput, Stt, SttCapabilities, SttSink, SttSource,
        SynthesizedAudio, Ts, Tts, TtsCapabilities, TtsSink, TtsSource, VirtualClock,
    };
    use lk_agents_net::task::TokioSpawner;
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::mpsc;

    /// Every stream closed here is native and ignores the deadline.
    pub const NO_DEADLINE: Ts = Ts::from_nanos(u64::MAX);

    const LIMIT: Duration = Duration::from_secs(5);

    /// `f`, or a panic once [`LIMIT`] passes on Tokio's (possibly paused) clock.
    pub async fn within<F: std::future::Future>(what: &str, f: F) -> F::Output {
        match lk_agents_abi::timeout(&lk_agents_net::clock::RealClock::new(), LIMIT, f).await {
            Ok(v) => v,
            Err(_) => panic!("timed out after {LIMIT:?} waiting for {what}"),
        }
    }

    pub async fn until(what: &str, mut cond: impl FnMut() -> bool) {
        let clock = lk_agents_net::clock::RealClock::new();
        within(what, async {
            while !cond() {
                clock.wait_until(clock.now().saturating_add(Duration::from_millis(2))).await;
            }
        })
        .await;
    }

    pub fn parts() -> (Arc<dyn Clock>, Arc<dyn Spawner>, Arc<dyn ChainObserver>) {
        (
            Arc::new(VirtualClock::new()) as Arc<dyn Clock>,
            Arc::new(TokioSpawner::current()) as Arc<dyn Spawner>,
            Arc::new(IgnoreEvents) as Arc<dyn ChainObserver>,
        )
    }

    pub fn boom(what: &str) -> ProviderError {
        ProviderError::Local(ApiError::new(
            lk_agents_abi::errors::ErrorKind::Server,
            what.to_owned(),
        ))
    }

    pub struct Frames {
        pub left: usize,
        pub rate: u32,
        pub channels: u16,
        pub dies: bool,
    }

    impl StreamOutput<SynthesizedAudio> for Frames {
        fn next(&mut self) -> BoxFuture<'_, Result<Option<SynthesizedAudio>, ProviderError>> {
            Box::pin(async move {
                if self.left == 0 {
                    return if self.dies {
                        Err(boom("the provider's socket died"))
                    } else {
                        Ok(None)
                    };
                }
                self.left -= 1;
                // 10 ms of interleaved silence at the provider's own rate.
                let n = (self.rate / 100) as usize;
                let ch = self.channels as usize;
                let mut a = SynthesizedAudio::new(
                    AudioFrame::new(vec![0u8; n * ch * 2], self.rate, self.channels, n as u32),
                    "r",
                );
                a.is_final = self.left == 0 && !self.dies;
                Ok(Some(a))
            })
        }
        fn close(self: Box<Self>, _deadline: Ts) -> BoxFuture<'static, Closed> {
            Box::pin(async move { Closed::Clean })
        }
    }

    impl lk_agents_abi::utils::stream::ProviderStream<SynthesizedAudio> for Frames {}

    #[derive(Clone)]
    pub struct PolicyProvider {
        pub conn: ApiConnectOptions,
        pub calls: mpsc::Sender<ApiConnectOptions>,
        pub streaming: bool,
    }

    impl PolicyProvider {
        fn record(&self) {
            self.calls.try_send(self.conn).expect("the test's call log has room and a reader");
        }
    }

    impl Tts for PolicyProvider {
        fn label(&self) -> String {
            "policy-tts".into()
        }
        fn capabilities(&self) -> TtsCapabilities {
            TtsCapabilities {
                streaming: self.streaming,
                aligned_transcript: false,
                ..Default::default()
            }
        }
        fn sample_rate(&self) -> Result<u32, lk_agents_abi::errors::HostError> {
            Ok(24_000)
        }
        fn num_channels(&self) -> u16 {
            1
        }
        fn with_conn_options(&self, conn: &ApiConnectOptions) -> Option<Arc<dyn Tts>> {
            Some(Arc::new(Self { conn: *conn, ..self.clone() }))
        }
        fn synthesize<'a>(
            &'a self,
            _cx: &crate::telemetry::Cx,
            _chunk: &'a lk_agents_abi::SpeechChunk,
        ) -> lk_agents_abi::BoxFuture<'a, Result<TtsSource, ProviderError>> {
            Box::pin(async move {
                self.record();
                Ok(Box::new(Frames { left: 1, rate: 24_000, channels: 1, dies: false })
                    as TtsSource)
            })
        }
        fn stream(
            &self,
            _cx: &crate::telemetry::Cx,
        ) -> lk_agents_abi::BoxFuture<
            '_,
            Result<lk_agents_abi::DuplexStream<TtsSink, TtsSource>, ProviderError>,
        > {
            Box::pin(async move {
                self.record();
                Ok(lk_agents_abi::DuplexStream::new(
                    Box::new(DiscardText) as TtsSink,
                    Box::new(Frames { left: 1, rate: 24_000, channels: 1, dies: false })
                        as TtsSource,
                ))
            })
        }
    }

    struct DiscardText;
    impl StreamInput<lk_agents_abi::SpeechChunk> for DiscardText {
        fn push(&self, _item: lk_agents_abi::SpeechChunk) -> Result<(), ProviderError> {
            Ok(())
        }
        fn flush(&self) -> Result<(), ProviderError> {
            Ok(())
        }
        fn end_input(&self) {}
    }

    impl Stt for PolicyProvider {
        fn label(&self) -> String {
            "policy-stt".into()
        }
        fn capabilities(&self) -> SttCapabilities {
            SttCapabilities { streaming: true, reports_usage: true, ..Default::default() }
        }
        fn with_conn_options(&self, conn: &ApiConnectOptions) -> Option<Arc<dyn Stt>> {
            Some(Arc::new(Self { conn: *conn, ..self.clone() }))
        }
        fn recognize(
            &self,
            _cx: &crate::telemetry::Cx,
            _buffer: &[AudioFrame],
            _language: Option<&LanguageCode>,
        ) -> lk_agents_abi::BoxFuture<'_, Result<SpeechEvent, ProviderError>> {
            Box::pin(async move {
                self.record();
                Ok(SpeechEvent::new(SpeechEventType::FinalTranscript))
            })
        }
        fn stream(
            &self,
            _cx: &crate::telemetry::Cx,
            _language: Option<&LanguageCode>,
            _offset: Option<f64>,
        ) -> lk_agents_abi::BoxFuture<
            '_,
            Result<Option<lk_agents_abi::DuplexStream<SttSink, SttSource>>, ProviderError>,
        > {
            Box::pin(async move {
                self.record();
                Ok(Some(lk_agents_abi::DuplexStream::new(
                    Box::new(DiscardAudio) as SttSink,
                    Box::new(EmptySpeech) as SttSource,
                )))
            })
        }
    }

    struct DiscardAudio;
    impl StreamInput<AudioFrame> for DiscardAudio {
        fn push(&self, _item: AudioFrame) -> Result<(), ProviderError> {
            Ok(())
        }
        fn flush(&self) -> Result<(), ProviderError> {
            Ok(())
        }
        fn end_input(&self) {}
    }
    struct EmptySpeech;
    impl StreamOutput<SpeechEvent> for EmptySpeech {
        fn next(
            &mut self,
        ) -> lk_agents_abi::BoxFuture<'_, Result<Option<SpeechEvent>, ProviderError>> {
            Box::pin(async move { Ok(None) })
        }
        fn close(self: Box<Self>, _deadline: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
            Box::pin(async move { Closed::Clean })
        }
    }

    impl lk_agents_abi::utils::stream::ProviderStream<SpeechEvent> for EmptySpeech {}

    pub fn policy(read: f64) -> ApiConnectOptions {
        ApiConnectOptions {
            max_retry: 7,
            retry_interval: 0.0,
            pool_timeout: None,
            connect_timeout: Some(0.75),
            write_timeout: Some(0.5),
            read_timeout: Some(read),
            total_timeout: Some(9.0),
        }
    }
}

/// The test's Tokio runtime and wall clock.
pub fn env() -> lk_agents_net::env::ProcessEnv {
    lk_agents_net::env::ProcessEnv::current_runtime()
}

/// What a job measured, collected for assertions.
#[derive(Clone, Default)]
pub struct Measurements(Arc<Mutex<Vec<(&'static str, f64)>>>);

impl lk_agents_abi::telemetry::record::RecordSink for Measurements {
    fn record(&self, record: lk_agents_abi::telemetry::record::Record) {
        if let lk_agents_abi::telemetry::record::Record::Measurement(m) = record {
            let value = match m.value {
                lk_agents_abi::telemetry::record::Number::Double(v) => v,
                lk_agents_abi::telemetry::record::Number::Int(v) => v as f64,
            };
            self.0.lock().push((m.instrument, value));
        }
    }
}

impl Measurements {
    /// The job to observe a consumer under.
    pub fn cx(&self) -> lk_agents_telemetry::Cx {
        let clock = Arc::new(lk_agents_abi::VirtualClock::new());
        lk_agents_telemetry::Tracer::new(Arc::new(self.clone()), clock, 7).root()
    }

    /// The values recorded for `instrument`, in order.
    pub fn of(&self, instrument: &str) -> Vec<f64> {
        let measured = self.0.lock();
        measured.iter().filter(|(name, _)| *name == instrument).map(|(_, v)| *v).collect()
    }
}

/// A context running for a job of `identity`, registered under a key of its own: what a gateway
/// request made under it carries.
pub fn job_cx(identity: lk_agents_net::job_identity::JobIdentity) -> lk_agents_abi::telemetry::Cx {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let key = lk_agents_abi::telemetry::record::JobKey(format!("AJ_testkit_{n}"));
    lk_agents_net::job_identity::open(key.clone(), identity);
    lk_agents_abi::telemetry::Cx::NONE.with_job(Some(key))
}

pub mod decisions {
    use lk_agents_abi::errors::{ApiError, HostError, ProviderError};
    use lk_agents_abi::invoke::Cancellation;
    use lk_agents_abi::llm::decisions::{
        Decision, DecisionBatch, DecisionCapabilities, DecisionKind, DecisionModel,
        DecisionResponse, DecisionResult, Probability, ProbabilityResult,
    };
    use lk_agents_abi::metrics::base::DecisionMetrics;
    use lk_agents_abi::telemetry::Cx;
    use lk_agents_abi::{ApiConnectOptions, BoxFuture, ProviderId};
    use std::sync::Arc;
    use tokio::sync::{mpsc, oneshot};

    pub fn batch(input: &str) -> DecisionBatch {
        let question = Decision::Probability(Probability { prompt: "Ready?".into() });
        DecisionBatch {
            decisions: [("ready".into(), question)].into(),
            input: input.into(),
            audio: None,
            extra_headers: Default::default(),
        }
    }

    /// Keep the provider waiting until the test answers or the executor cancels it.
    pub struct Call {
        pub batch: DecisionBatch,
        pub cancel: Arc<dyn Cancellation>,
        pub reply: oneshot::Sender<Result<DecisionResponse, ProviderError>>,
    }

    impl Call {
        pub fn answer(self, value: f64) {
            let answer = DecisionResult::Probability(ProbabilityResult {
                value,
                provider_data: Default::default(),
            });
            self.reply
                .send(Ok(DecisionResponse {
                    results: [("ready".into(), answer)].into(),
                    ..Default::default()
                }))
                .expect("decision caller dropped before the test answered");
        }
    }

    struct Model {
        name: &'static str,
        calls: mpsc::UnboundedSender<Call>,
    }

    pub fn model(name: &'static str) -> (Arc<dyn DecisionModel>, mpsc::UnboundedReceiver<Call>) {
        let (calls, rx) = mpsc::unbounded_channel();
        (Arc::new(Model { name, calls }), rx)
    }

    impl DecisionModel for Model {
        fn label(&self) -> String {
            self.name.into()
        }

        fn read_id(&self) -> Result<Option<ProviderId>, HostError> {
            Ok(Some(ProviderId {
                label: self.label(),
                model: self.name.into(),
                provider: "test".into(),
            }))
        }

        fn capabilities(&self) -> DecisionCapabilities {
            DecisionCapabilities {
                decision_kinds: vec![DecisionKind::Probability],
                input_modalities: vec!["text".into()],
            }
        }

        fn attempt<'a>(
            &'a self,
            _: &Cx,
            cancel: Arc<dyn Cancellation>,
            batch: &'a DecisionBatch,
            _: ApiConnectOptions,
        ) -> BoxFuture<'a, Result<DecisionResponse, ProviderError>> {
            Box::pin(async move {
                let (reply, response) = oneshot::channel();
                self.calls
                    .send(Call { batch: batch.clone(), cancel: cancel.clone(), reply })
                    .expect("test stopped listening for decision calls");
                tokio::select! {
                    _ = cancel.cancelled() => Err(ApiError::cancelled("cancelled by test subject").into()),
                    result = response => result.expect("missing decision response"),
                }
            })
        }

        fn metrics<'a>(
            &'a self,
            _: &Cx,
            _: DecisionMetrics,
        ) -> BoxFuture<'a, Result<(), HostError>> {
            Box::pin(std::future::ready(Ok(())))
        }
    }
}
