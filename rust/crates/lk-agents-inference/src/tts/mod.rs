use crate::abi::{
    StreamInput, StreamOutput, SynthesizedAudio, Tts, TtsCapabilities, TtsSink, TtsSource,
};
use crate::headers::{HEADER_AGENT_ID, Headers, gateway_headers};
use crate::ids::{RequestKind, create_inference_request_id};
use crate::telemetry;
use futures_util::future::{Either, select};
use lk_agents_abi::Spawner;
use lk_agents_abi::errors::Invalid;
use lk_agents_abi::errors::{ApiError, ErrorKind, ProviderError};
use lk_agents_abi::inference::fallback::{TtsFallbackEntry, TtsFallbacks};
use lk_agents_abi::inference::models::InferenceProvider;
use lk_agents_abi::inference::tts_client::InferenceTts;
use lk_agents_abi::tokenize::language::LanguageCode;
use lk_agents_abi::types::provider::{NativeLabel, ProviderEvents};
use lk_agents_abi::utils::stream::Entry;
use lk_agents_abi::{ApiConnectOptions, BoxFuture, Clock, SpeechChunk, Ts};
use lk_agents_net::env::ProcessEnv;
use lk_agents_net::task::TaskSet;
use lk_agents_net::transport::{WsReceiver, WsSender, WsTransport, join_url, open_ws, to_ws_url};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::pin::pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use wire::FallbackModel;

// A synthesis takes a configured socket from the client's pool and gives it back only once the
// gateway said `done`.

pub mod emitter;
pub(crate) mod fed;
pub mod options;
pub mod pacing;
mod provider_options;
mod pump;
pub(crate) mod request;
pub mod segments;
pub mod sentence_adapter;
pub use request::{stream, synthesize};
pub(crate) mod stage;
pub mod stream;
pub mod wire;

const WHAT: &str = "LiveKit Inference TTS";

#[derive(Debug, Clone)]
pub struct TtsOptions {
    pub model: String,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub encoding: String,
    pub sample_rate: u32,
    pub base_url: String,
    pub api_key: String,
    pub api_secret: String,
    pub extra_kwargs: serde_json::Map<String, serde_json::Value>,
    pub fallback: Vec<FallbackModel>,
    /// Not an `Option`: `__init__` substitutes the default; its `timeout` also bounds the
    /// handshake and the gateway's first message.
    pub conn_options: ApiConnectOptions,
}

impl Default for TtsOptions {
    fn default() -> Self {
        TtsOptions {
            model: String::new(),
            voice: None,
            language: None,
            encoding: wire::DEFAULT_ENCODING.to_owned(),
            sample_rate: wire::DEFAULT_SAMPLE_RATE,
            base_url: String::new(),
            api_key: String::new(),
            api_secret: String::new(),
            extra_kwargs: Default::default(),
            fallback: Vec::new(),
            conn_options: lk_agents_abi::DEFAULT_API_CONNECT_OPTIONS,
        }
    }
}

/// One gateway TTS client. Every job it is handed to shares it; each request carries the identity
/// of the job its telemetry context runs for, so two jobs sharing an instance bill each its own.
#[derive(Clone)]
pub struct GatewayTts {
    shared: Arc<TtsClient>,
    conn_options: Option<ApiConnectOptions>,
    /// The name logs and metrics give it: its host class's when its host built it.
    label: String,
    /// The host object it was built as, which hears each failure the core reports.
    events: Option<Arc<dyn ProviderEvents>>,
    /// How its text is split and paced, which every synthesis over it reads.
    options: Arc<options::OptionsCell>,
}

impl std::ops::Deref for GatewayTts {
    type Target = TtsClient;

    fn deref(&self) -> &TtsClient {
        &self.shared
    }
}

/// What every session's view of one client shares: its options and its pooled connections.
pub struct TtsClient {
    opts: Arc<Mutex<TtsOptions>>,
    ws: Arc<dyn WsTransport>,
    spawner: Arc<dyn Spawner>,
    /// Prewarms and stream pumps: each ends on its own (a pump once its handles are gone).
    tasks: Arc<TaskSet>,
    clock: Arc<dyn Clock>,
    connections: Arc<Mutex<Connections>>,
}

/// Registrations follow the job and attempt options across changes to the shared voice.
/// A room join can change the agent SID without changing the lease. Socket reuse
/// requires both the SID and the full session.create frame to match.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Configuration {
    session: String,
    agent_sid: Option<String>,
    frame: String,
}

impl Configuration {
    fn new(conn: &ApiConnectOptions, headers: &Headers, frame: &serde_json::Value) -> Self {
        Self {
            session: session_key(conn, headers),
            agent_sid: headers.get(HEADER_AGENT_ID).map(str::to_owned),
            frame: frame.to_string(),
        }
    }
}

fn session_key(conn: &ApiConnectOptions, headers: &Headers) -> String {
    let identity: Vec<_> = headers
        .iter()
        .filter(|(name, _)| {
            !name.eq_ignore_ascii_case("authorization")
                && !name.eq_ignore_ascii_case(HEADER_AGENT_ID)
        })
        .collect();
    serde_json::to_string(&(crate::extra::Connection::from(conn), identity))
        .expect("connection options and headers serialize")
}

struct Connection {
    sender: Arc<dyn WsSender>,
    receiver: Box<dyn WsReceiver>,
    configuration: Configuration,
    refreshed: Ts,
    generation: u64,
}

#[derive(Default)]
struct Connections {
    idle: Vec<Connection>,
    registrations: BTreeMap<String, usize>,
    warming: BTreeMap<Configuration, CancellationToken>,
    generation: u64,
    closed: bool,
}

impl Connections {
    /// Keep other sessions' sockets, but retire expired and superseded configurations.
    fn prune(&mut self, wanted: &Configuration, now: Ts) -> Vec<Connection> {
        let keep = |c: &Configuration| {
            c == wanted
                || (c.session != wanted.session && self.registrations.contains_key(&c.session))
        };
        self.warming.retain(|c, token| {
            if !keep(c) {
                token.cancel();
            }
            !token.is_cancelled()
        });
        self.idle
            .extract_if(.., |c| {
                !keep(&c.configuration)
                    || c.sender.is_closed()
                    || now.saturating_duration_since(c.refreshed) > Duration::from_secs(300)
            })
            .collect()
    }

    fn take(&mut self, configuration: &Configuration, now: Ts) -> Option<Connection> {
        let index = self.idle.iter().position(|c| &c.configuration == configuration)?;
        let mut connection = self.idle.swap_remove(index);
        connection.refreshed = now;
        Some(connection)
    }

    fn give_back(&mut self, connection: Connection) -> Option<Connection> {
        let session = &connection.configuration.session;
        if self.closed || connection.generation != self.generation {
            return Some(connection);
        }
        // A previous voice can finish while its replacement is still connecting.
        if self.warming.keys().any(|c| c.session == *session && c != &connection.configuration) {
            return Some(connection);
        }
        if !self.registrations.is_empty() {
            let limit = self.registrations.get(session).copied().unwrap_or(0);
            let idle = self.idle.iter().filter(|c| c.configuration.session == *session).count();
            if idle >= limit {
                return Some(connection);
            }
        }
        self.idle.push(connection);
        None
    }

    fn release(&mut self, session: &str) -> Vec<Connection> {
        let count = self.registrations.get_mut(session).expect("registered session");
        *count -= 1;
        let remaining = *count;
        if remaining == 0 {
            self.registrations.remove(session);
            if self.registrations.is_empty() {
                return self.drain();
            }
            self.warming.retain(|c, token| {
                if c.session == session {
                    token.cancel();
                    return false;
                }
                true
            });
        }
        let mut kept = 0;
        self.idle
            .extract_if(.., |c| {
                if c.configuration.session != session {
                    return false;
                }
                kept += 1;
                kept > remaining
            })
            .collect()
    }

    /// A synthesis in flight may finish but cannot return its socket to the next session.
    fn drain(&mut self) -> Vec<Connection> {
        self.generation += 1;
        for token in std::mem::take(&mut self.warming).into_values() {
            token.cancel();
        }
        std::mem::take(&mut self.idle)
    }
}

fn close_idle(tasks: &Arc<TaskSet>, spawner: &dyn Spawner, idle: Vec<Connection>) {
    for connection in idle {
        tasks.cleanup(spawner, "tts socket close", async move {
            connection.sender.close().await;
        });
    }
}

struct SessionLease {
    client: Arc<TtsClient>,
    session: String,
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        let idle = self.client.connections.lock().release(&self.session);
        close_idle(&self.client.tasks, self.client.spawner.as_ref(), idle);
    }
}

impl GatewayTts {
    fn configured(&self, conn_options: Option<ApiConnectOptions>) -> Self {
        Self { conn_options: conn_options.or(self.conn_options), ..self.clone() }
    }

    pub fn new(
        opts: TtsOptions,
        ws: Arc<dyn WsTransport>,
        spawner: Arc<dyn Spawner>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        let shared = TtsClient {
            opts: Arc::new(Mutex::new(opts)),
            ws,
            spawner,
            tasks: Arc::default(),
            clock,
            connections: Arc::default(),
        };
        let options = lk_agents_abi::tts::types::TtsOptions {
            pacing: TtsCapabilities {
                streaming: true,
                aligned_transcript: false,
                ..Default::default()
            }
            .default_pacing(),
            ..Default::default()
        };
        GatewayTts {
            shared: Arc::new(shared),
            conn_options: None,
            label: NativeLabel::InferenceTts.as_str().into(),
            events: None,
            options: Arc::new(options::OptionsCell::native(options)),
        }
    }

    fn prewarm_conn(&self, opts: &TtsOptions) -> ApiConnectOptions {
        // The session owns retries, so the gateway sees just one attempt.
        self.conn_options.map_or(opts.conn_options, |conn| crate::retry::owner(false, conn).0)
    }

    /// `prewarm()`: a socket configured for the job `cx` runs for waits in the pool for its first
    /// synthesis.
    pub fn prewarm_for(&self, cx: &telemetry::Cx) {
        let mut opts = self.opts.lock().clone();
        opts.conn_options = self.prewarm_conn(&opts);
        // In token mode, there is no token before the job starts. The job's own prewarm runs
        // later.
        let Ok(token) =
            lk_agents_net::token::inference_bearer(cx.job(), &opts.api_key, &opts.api_secret)
        else {
            return;
        };
        let headers = gateway_headers(cx, None, None, &token);
        let (ws, clock, connections) =
            (self.ws.clone(), self.clock.clone(), self.connections.clone());
        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("model", &opts.model)
            .finish();
        let url = format!("{}?{query}", join_url(&to_ws_url(&opts.base_url), "tts"));
        let Ok(create_frame) = wire::session_create(&opts) else { return };
        let configuration = Configuration::new(&opts.conn_options, &headers, &create_frame);
        let warming = CancellationToken::new();
        let (generation, retired, needed) = {
            let mut state = connections.lock();
            if state.closed {
                return;
            }
            let retired = state.prune(&configuration, clock.now());
            let needed = !state.idle.iter().any(|c| c.configuration == configuration)
                && !state.warming.contains_key(&configuration);
            if needed {
                state.warming.insert(configuration.clone(), warming.clone());
            }
            (state.generation, retired, needed)
        };
        close_idle(&self.tasks, self.spawner.as_ref(), retired);
        if !needed {
            return;
        }
        // Wake a synthesis waiting for this handshake even if the task fails or is cancelled.
        let finished = warming.clone().drop_guard();
        self.tasks.spawn(self.spawner.as_ref(), "tts prewarm", async move {
            let _finished = finished;
            let opened = open_ws(
                ws.as_ref(),
                &url,
                headers,
                &*clock,
                &opts.conn_options,
                WHAT,
                &create_frame,
            );
            let opened = tokio::select! {
                biased;
                () = warming.cancelled() => return,
                result = opened => result,
            };
            let (sender, receiver) = match opened {
                Ok(opened) => opened,
                Err(error) => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "TTS prewarm failed");
                    return;
                }
            };
            let refused = {
                let mut connections = connections.lock();
                let connection = Connection {
                    sender,
                    receiver,
                    configuration,
                    refreshed: clock.now(),
                    generation,
                };
                if warming.is_cancelled() {
                    Some(connection)
                } else {
                    connections.give_back(connection)
                }
            };
            if let Some(connection) = refused {
                connection.sender.close().await;
            }
        });
    }

    /// One synthesis for the job `cx` runs for.
    pub fn stream_for(
        &self,
        cx: &telemetry::Cx,
    ) -> Result<(SynthesisInput, SynthesisOutput), ProviderError> {
        self.open(cx)
    }
}

/// `inference/tts.py`'s WebSocket, over `lk-agents-inference::tts::GatewayTts`.
impl GatewayTts {
    pub fn model(&self) -> String {
        self.opts.lock().model.clone()
    }

    pub fn sample_rate(&self) -> u32 {
        self.opts.lock().sample_rate
    }

    /// `TTSCapabilities.aligned_transcript`, recomputed from the model and extra kwargs.
    pub fn aligned_transcript(&self) -> bool {
        let opts = self.opts.lock();
        wire::has_aligned_transcript(&opts.model, &opts.extra_kwargs)
    }

    /// `update_options`. Unlike the LLM's, `extra` merges (`.update()`).
    pub fn update_options(
        &self,
        model: Option<&str>,
        voice: Option<&str>,
        language: Option<&str>,
        extra: Option<&serde_json::Map<String, serde_json::Value>>,
    ) {
        let mut opts = self.opts.lock();
        if let Some(model) = model {
            opts.model = model.to_owned();
        }
        if let Some(voice) = voice {
            opts.voice = Some(voice.to_owned());
        }
        if let Some(language) = language {
            opts.language = Some(
                lk_agents_abi::tokenize::language::LanguageCode::new(language).as_str().to_owned(),
            );
        }
        if let Some(extra) = extra {
            for (k, v) in extra.iter() {
                opts.extra_kwargs.insert(k.clone(), v.clone());
            }
        }
    }

    fn open(&self, cx: &telemetry::Cx) -> Result<(SynthesisInput, SynthesisOutput), ProviderError> {
        let mut opts = self.opts.lock().clone();
        if let Some(conn) = self.conn_options {
            opts.conn_options = conn;
        }
        let provider = InferenceProvider::of_model(&opts.model);

        opts.conn_options
            .validate()
            .map_err(|error| ApiError::new(ErrorKind::InvalidRequest, error.to_string()))?;
        let (text_tx, text_rx) = mpsc::channel::<String>(TEXT_QUEUE_CAPACITY);
        let (audio_tx, audio_rx) =
            mpsc::channel::<Result<SynthesizedAudio, ApiError>>(AUDIO_QUEUE_CAPACITY);
        let stop = CancellationToken::new();
        let (done, settled) = oneshot::channel();
        let (failure, failed) = lk_agents_net::signal::signal(None);
        let gate = lk_agents_net::source::InputGate::default();
        let clock = self.clock.clone();
        let accepted_at = clock.now();

        let token =
            lk_agents_net::token::inference_bearer(cx.job(), &opts.api_key, &opts.api_secret)?;
        let headers = gateway_headers(cx, None, None, &token);
        let session_id = Some(crate::ids::shortuuid(crate::ids::SESSION_ID_PREFIX));

        let query = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("model", &opts.model)
            .finish();
        let pump = Pump {
            connections: self.connections.clone(),
            generation: self.connections.lock().generation,
            tasks: self.tasks.clone(),
            spawner: self.spawner.clone(),
            session_id,
            ws: self.ws.clone(),
            url: format!("{}?{query}", join_url(&to_ws_url(&opts.base_url), "tts")),
            headers,
            clock: clock.clone(),
            accepted_at,
            stopped: stop.clone(),
            done: Some(done),
            failure,
            gate: gate.clone(),
            create_frame: wire::session_create(&opts)?,
            sample_rate: opts.sample_rate,
            opts,
            provider,
            transcript: std::collections::BTreeMap::new(),
            text_rx,
            audio_tx,
        };
        self.tasks.spawn(self.spawner.as_ref(), "tts stream", pump.run());

        Ok((
            SynthesisInput { text: Mutex::new(Some(text_tx)), gate: gate.clone() },
            SynthesisOutput {
                audio: audio_rx,
                done: false,
                stop,
                settled: Some(settled),
                failed,
                gate,
                clock,
            },
        ))
    }
}

impl Tts for GatewayTts {
    fn session_lease(
        &self,
        cx: &telemetry::Cx,
    ) -> Option<lk_agents_abi::tts::types::TtsSessionLease> {
        let conn = self.prewarm_conn(&self.opts.lock());
        let session = session_key(&conn, &gateway_headers(cx, None, None, ""));
        *self.connections.lock().registrations.entry(session.clone()).or_default() += 1;
        Some(Arc::new(SessionLease { client: self.shared.clone(), session }))
    }

    fn with_conn_options(&self, conn: &ApiConnectOptions) -> Option<Arc<dyn Tts>> {
        Some(Arc::new(self.configured(Some(*conn))))
    }

    fn conn_options(&self) -> Option<ApiConnectOptions> {
        self.conn_options
    }

    /// The provider's `error` event, on the host object it was built as.
    fn failed(&self, error: ProviderError, recoverable: bool) {
        if let Some(events) = &self.events {
            events.failed(error, recoverable);
        }
    }

    fn label(&self) -> String {
        self.label.clone()
    }

    fn id(&self) -> lk_agents_abi::ProviderId {
        lk_agents_abi::ProviderId {
            label: Tts::label(self),
            model: self.model(),
            provider: "livekit".into(),
        }
    }

    /// `streaming` is always `True`; `aligned_transcript` reads the live extra kwargs.
    fn capabilities(&self) -> TtsCapabilities {
        TtsCapabilities {
            streaming: true,
            aligned_transcript: self.aligned_transcript(),
            ..Default::default()
        }
    }

    fn sample_rate(&self) -> Result<u32, lk_agents_abi::errors::HostError> {
        Ok(GatewayTts::sample_rate(self))
    }

    fn num_channels(&self) -> u16 {
        1
    }

    fn markup_provider(&self) -> String {
        wire::markup_provider(&self.model()).map_or("", |p| p.as_str()).to_owned()
    }

    fn options(&self) -> Arc<dyn lk_agents_abi::tts::types::SharedTtsOptions> {
        self.options.clone()
    }

    fn prewarm(&self, cx: &telemetry::Cx) {
        self.prewarm_for(cx);
    }

    /// `synthesize(text)` = `_synthesize_with_stream(text)`: the gateway has no one-shot endpoint.
    fn synthesize<'a>(
        &'a self,
        cx: &telemetry::Cx,
        chunk: &'a SpeechChunk,
    ) -> lk_agents_abi::BoxFuture<'a, Result<TtsSource, ProviderError>> {
        let opened = self.open(cx);
        Box::pin(async move {
            let (sink, source) = opened?;
            if !chunk.text.trim().is_empty() {
                sink.queue(chunk.text.clone())?;
            }
            sink.end_input();
            Ok(Box::new(source) as TtsSource)
        })
    }

    fn stream(
        &self,
        cx: &telemetry::Cx,
    ) -> lk_agents_abi::BoxFuture<
        '_,
        Result<lk_agents_abi::DuplexStream<TtsSink, TtsSource>, ProviderError>,
    > {
        let opened = self.open(cx);
        Box::pin(async move {
            opened.map(|(sink, source)| {
                lk_agents_abi::DuplexStream::new(
                    Box::new(sink) as TtsSink,
                    Box::new(source) as TtsSource,
                )
            })
        })
    }
}

/// `SynthesizeStream`'s input side: each chunk its stage prepared, sent to the gateway as is. The
/// input ends when the sender goes: the pump reads what was queued, then the end.
pub struct SynthesisInput {
    text: Mutex<Option<mpsc::Sender<String>>>,
    /// What a refused call answers: the synthesis's failure, else its end.
    gate: lk_agents_net::source::InputGate,
}

impl SynthesisInput {
    fn sender(&self) -> Result<mpsc::Sender<String>, ProviderError> {
        self.gate.admit()?;
        let sender = self.text.lock().clone();
        sender.ok_or_else(|| self.gate.refused())
    }

    /// Queues `text` without waiting: refused when the queue is full.
    fn queue(&self, text: String) -> Result<(), ProviderError> {
        self.sender()?.try_send(text).map_err(|error| match error {
            mpsc::error::TrySendError::Full(_) => {
                ApiError::new(ErrorKind::InvalidRequest, "TTS pending text queue is full").into()
            }
            mpsc::error::TrySendError::Closed(_) => self.gate.refused(),
        })
    }
}

impl StreamInput<SpeechChunk> for SynthesisInput {
    fn push(&self, chunk: SpeechChunk) -> Result<(), ProviderError> {
        self.queue(chunk.text)
    }

    /// Each chunk is a whole request already: a segment's end sends nothing more.
    fn flush(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn end_input(&self) {
        self.gate.end();
        drop(self.text.lock().take());
    }

    /// Waits for room in the queue: a provider behind holds the feed, it never refuses text.
    fn send(&self, entry: Entry<SpeechChunk>) -> BoxFuture<'static, Result<(), ProviderError>> {
        let sender = match entry {
            Entry::Item(_) => self.sender(),
            Entry::Flush => return Box::pin(std::future::ready(Ok(()))),
            Entry::EndInput => {
                self.end_input();
                return Box::pin(std::future::ready(Ok(())));
            }
        };
        let gate = self.gate.clone();
        Box::pin(async move {
            let Entry::Item(chunk) = entry else { unreachable!("only an item is sent") };
            sender?.send(chunk.text).await.map_err(|_| gate.refused())
        })
    }
}

pub struct SynthesisOutput {
    audio: mpsc::Receiver<Result<SynthesizedAudio, ApiError>>,
    done: bool,
    stop: CancellationToken,
    settled: Option<oneshot::Receiver<Result<(), ApiError>>>,
    failed: lk_agents_net::signal::Cell<Option<ApiError>>,
    /// Its input's: ended with the synthesis, the failure kept by the pump as it happens.
    gate: lk_agents_net::source::InputGate,
    clock: Arc<dyn Clock>,
}

impl SynthesisOutput {
    /// The next audio or failure; what is already queued goes first, then whichever of audio or
    /// a published failure comes first.
    async fn next_item(&mut self) -> Option<Result<SynthesizedAudio, ApiError>> {
        if let Ok(item) = self.audio.try_recv() {
            return Some(item);
        }
        let audio = match select(pin!(self.audio.recv()), pin!(self.failed.changed())).await {
            Either::Left((next, _)) => Some(next),
            Either::Right(_) => None,
        };
        audio.unwrap_or_else(|| self.failed.get().map(Err))
    }

    /// The pump's terminal outcome once the audio ended.
    async fn settle(&mut self) -> Result<Option<SynthesizedAudio>, ProviderError> {
        let Some(settled) = self.settled.take() else { return Ok(None) };
        match settled.await {
            Ok(Ok(())) => Ok(None),
            Ok(Err(error)) => Err(error.into()),
            Err(_) => Err(ApiError::new(
                ErrorKind::InvalidRequest,
                "TTS pump ended without a terminal outcome",
            )
            .into()),
        }
    }
}

impl StreamOutput<SynthesizedAudio> for SynthesisOutput {
    fn next(
        &mut self,
    ) -> lk_agents_abi::BoxFuture<'_, Result<Option<SynthesizedAudio>, ProviderError>> {
        Box::pin(async move {
            if self.done {
                return Ok(None);
            }
            let next = match self.next_item().await {
                Some(Ok(audio)) => return Ok(Some(audio)),
                Some(Err(error)) => Err(error.into()),
                None => self.settle().await,
            };
            self.done = true;
            match &next {
                Err(error) => self.gate.fail(error.clone()),
                Ok(_) => self.gate.end(),
            }
            next
        })
    }

    fn cancel_safe(&self) -> bool {
        true
    }

    fn close(
        mut self: Box<Self>,
        deadline: lk_agents_abi::Ts,
    ) -> lk_agents_abi::BoxFuture<'static, lk_agents_abi::Closed> {
        Box::pin(async move {
            self.gate.end();
            self.stop.cancel();
            self.done = true;
            self.audio.close();
            let Some(settled) = self.settled.take() else { return lk_agents_abi::Closed::Clean };
            let limit = deadline.saturating_duration_since(self.clock.now());
            match lk_agents_abi::timeout(self.clock.as_ref(), limit, settled).await {
                // a failed synthesis already reached its reader through `failed`
                Ok(Ok(Err(_))) => lk_agents_abi::Closed::Failed,
                // settled, or its pump ended without a word
                Ok(Ok(Ok(())) | Err(_)) => lk_agents_abi::Closed::Clean,
                Err(_) => lk_agents_abi::Closed::TimedOut,
            }
        })
    }
}

impl lk_agents_abi::utils::stream::ProviderStream<SynthesizedAudio> for SynthesisOutput {}

impl Drop for SynthesisOutput {
    fn drop(&mut self) {
        self.gate.end();
        self.stop.cancel();
    }
}

pub const TEXT_QUEUE_CAPACITY: usize = 64;
pub const AUDIO_QUEUE_CAPACITY: usize = 8;

struct Pump {
    connections: Arc<Mutex<Connections>>,
    generation: u64,
    /// Where a checked-out connection dropped unreleased is closed.
    tasks: Arc<TaskSet>,
    spawner: Arc<dyn Spawner>,
    session_id: Option<String>,
    ws: Arc<dyn WsTransport>,
    url: String,
    headers: Headers,
    clock: Arc<dyn Clock>,
    accepted_at: Ts,
    stopped: CancellationToken,
    done: Option<oneshot::Sender<Result<(), ApiError>>>,
    failure: lk_agents_net::signal::Producer<Option<ApiError>>,
    /// The input's answer: the failure, recorded as it is published.
    gate: lk_agents_net::source::InputGate,
    create_frame: serde_json::Value,
    opts: TtsOptions,
    provider: Option<InferenceProvider>,
    sample_rate: u32,
    /// Each segment's aligned words, waiting for the frame that carries them.
    transcript: std::collections::BTreeMap<String, Vec<lk_agents_abi::TranscriptChunk>>,
    text_rx: mpsc::Receiver<String>,
    audio_tx: mpsc::Sender<Result<SynthesizedAudio, ApiError>>,
}

impl InferenceTts for GatewayTts {
    type Env = ProcessEnv;
    type Options = options::OptionsCell;

    #[allow(clippy::too_many_arguments, reason = "Preserve the public host operation signature")]
    fn new(
        env: &ProcessEnv,
        label: String,
        events: Arc<dyn ProviderEvents>,
        sentence_tokenizer: lk_agents_abi::tts::types::OptionsTokenizer,
        model: String,
        voice: Option<String>,
        language: Option<String>,
        encoding: Option<String>,
        sample_rate: Option<u32>,
        base_url: Option<String>,
        api_key: Option<String>,
        api_secret: Option<String>,
        extra_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
        fallback: Option<TtsFallbacks>,
        conn_options: Option<ApiConnectOptions>,
    ) -> Result<Self, Invalid> {
        use lk_agents_abi::inference::InferenceCredentials as _;
        let credentials =
            crate::credentials::Credentials::inference_credentials(base_url, api_key, api_secret)?;
        let (model, parsed_voice) = wire::parse_model_string(&model);
        let entries = fallback.map_or_else(Vec::new, TtsFallbacks::entries);
        let opts = TtsOptions {
            model: model.to_owned(),
            voice: voice.or(parsed_voice.map(str::to_owned)),
            language: language.map(|l| LanguageCode::new(&l).as_str().to_owned()),
            encoding: encoding.unwrap_or_else(|| wire::DEFAULT_ENCODING.to_owned()),
            sample_rate: sample_rate.unwrap_or(wire::DEFAULT_SAMPLE_RATE),
            base_url: credentials.base_url,
            api_key: credentials.api_key,
            api_secret: credentials.api_secret,
            conn_options: conn_options.unwrap_or(lk_agents_abi::DEFAULT_API_CONNECT_OPTIONS),
            extra_kwargs: extra_kwargs.unwrap_or_default(),
            fallback: entries
                .into_iter()
                .map(|entry| match entry {
                    TtsFallbackEntry::Model(model) => model,
                    TtsFallbackEntry::Name(name) => wire::normalize_fallback_str(&name),
                })
                .collect(),
        };
        let tts = GatewayTts::new(
            opts,
            Arc::new(lk_agents_net::websocket::TungsteniteTransport),
            (env.spawner)().map_err(|e| Invalid(e.to_string()))?,
            env.clock.clone(),
        );
        let capabilities = Tts::capabilities(&tts);
        let options = options::OptionsCell::host(sentence_tokenizer, capabilities);
        Ok(GatewayTts { label, events: Some(events), options: Arc::new(options), ..tts })
    }

    fn model(&self) -> String {
        GatewayTts::model(self)
    }
    fn sample_rate(&self) -> u32 {
        GatewayTts::sample_rate(self)
    }
    fn capabilities(&self) -> TtsCapabilities {
        Tts::capabilities(self)
    }
    fn num_channels(&self) -> u16 {
        Tts::num_channels(self)
    }
    fn conn_options(&self) -> ApiConnectOptions {
        self.opts.lock().conn_options
    }
    fn options(&self) -> Arc<options::OptionsCell> {
        self.options.clone()
    }
    fn prewarm(&self, cx: telemetry::Cx) {
        self.prewarm_for(&cx);
    }
    async fn aclose(&self) {
        let idle = {
            let mut connections = self.connections.lock();
            connections.closed = true;
            connections.drain()
        };
        for connection in idle {
            connection.sender.close().await;
        }
    }
    fn update_options(
        &self,
        voice: Option<String>,
        model: Option<String>,
        language: Option<String>,
        extra_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    ) {
        self.update_options(
            model.as_deref(),
            voice.as_deref(),
            language.as_deref(),
            extra_kwargs.as_ref(),
        );
    }
}

#[cfg(test)]
#[path = "tts_tests.rs"]
mod tests;
