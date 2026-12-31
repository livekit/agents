#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "tests drive tokio's sync primitives directly"
)]
use super::{ActiveConnection, ConnectionEvent, Heartbeat, Outbox, WriteCompletion};
use crate::transport::{
    Connected, TransportError, TransportEvent, WorkerSink, WorkerStream, WorkerTransport,
};
use crate::*;
use async_trait::async_trait;
use futures_util::FutureExt;
use livekit_protocol::{self as protocol, RegisterWorkerResponse, ServerMessage, server_message};
use lk_agents_abi::{Clock, Ts};
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

pub(super) enum Step {
    /// The connect attempt fails.
    ConnectFails,
    /// The connect attempt succeeds and the socket yields these messages, then blocks forever.
    Serves(Vec<Result<ServerMessage, TransportError>>),
}

#[derive(Default)]
pub(super) struct Wire {
    pub(super) sent: Vec<protocol::WorkerMessage>,
    pub(super) attempts: u32,
    pub(super) headers: Vec<Vec<(String, String)>>,
}

pub(super) struct ScriptedTransport {
    pub(super) script: Mutex<std::collections::VecDeque<Step>>,
    pub(super) wire: Arc<Mutex<Wire>>,
}

pub(super) struct Sink(pub(super) Arc<Mutex<Wire>>);

#[async_trait]
impl WorkerSink for Sink {
    async fn send(&self, message: protocol::WorkerMessage) -> Result<(), TransportError> {
        self.0.lock().sent.push(message);
        Ok(())
    }
    async fn close(&self) {}
}

pub(super) struct Stream(
    pub(super) std::collections::VecDeque<Result<ServerMessage, TransportError>>,
);

#[async_trait]
impl WorkerStream for Stream {
    async fn recv(&mut self) -> Result<TransportEvent, TransportError> {
        match self.0.pop_front() {
            Some(message) => message.map(Box::new).map(TransportEvent::ServerMessage),
            // An exhausted script means the peer went quiet, like a real idle socket; `Closed`
            // would make every test look like a drop.
            None => std::future::pending().await,
        }
    }
}

#[async_trait]
impl WorkerTransport for ScriptedTransport {
    async fn connect(
        &self,
        _url: &str,
        _token: Option<&str>,
        headers: Vec<(String, String)>,
    ) -> Result<Connected, TransportError> {
        self.wire.lock().attempts += 1;
        self.wire.lock().headers.push(headers);
        match self.script.lock().pop_front() {
            Some(Step::ConnectFails) | None => Err(TransportError::Failed("refused".into())),
            Some(Step::Serves(frames)) => Ok(Connected {
                sink: Arc::new(Sink(self.wire.clone())),
                stream: Box::new(Stream(frames.into())),
            }),
        }
    }
}

/// Rejects every job, fails every launch, and answers `load_fnc` with `user` (`None`: none given).
#[derive(Default)]
pub(super) struct LoadHost {
    pub(super) user: Option<f32>,

    /// How many times `load_fnc` was asked.
    pub(super) user_calls: Arc<Mutex<u32>>,
}

#[async_trait]
impl WorkerHost for LoadHost {
    async fn on_job_request(&self, _r: crate::JobRequest) -> JobDecision {
        JobDecision::Reject
    }
    async fn launch_job(&self, _i: crate::RunningJobInfo) -> Result<JobId, HostError> {
        Err(HostError::new("no pool"))
    }
    async fn terminate_job(&self, _id: JobId) -> Result<(), HostError> {
        Ok(())
    }
    async fn user_load(&self) -> Option<HostResult<f32>> {
        *self.user_calls.lock() += 1;
        self.user.map(Ok)
    }
}

pub(super) fn runtime_cfg(max_retry: u32) -> RuntimeConfig {
    RuntimeConfig {
        server_url: "wss://gw".into(),
        worker_token: None,
        headers: vec![],
        api_key: String::new(),
        api_secret: String::new(),
        token: Default::default(),
        max_retry,
        connection_timeout: Duration::from_secs(10),
    }
}

pub(super) fn register_message(worker_id: &str) -> Result<ServerMessage, TransportError> {
    let msg = ServerMessage {
        message: Some(server_message::Message::Register(RegisterWorkerResponse {
            worker_id: worker_id.to_owned(),
            ..Default::default()
        })),
    };
    Ok(msg)
}

fn pong_message(last_timestamp: i64) -> ServerMessage {
    ServerMessage {
        message: Some(server_message::Message::Pong(protocol::WorkerPong {
            last_timestamp,
            ..Default::default()
        })),
    }
}

pub(super) fn conn(steps: Vec<Step>, max_retry: u32) -> (Worker, Arc<Mutex<Wire>>, WorkerClient) {
    conn_with(
        steps,
        max_retry,
        WorkerConfig { ws_url: "wss://gw".into(), ..Default::default() },
        LoadHost::default(),
    )
}

pub(super) fn conn_with(
    steps: Vec<Step>,
    max_retry: u32,
    cfg_worker: WorkerConfig,
    host: LoadHost,
) -> (Worker, Arc<Mutex<Wire>>, WorkerClient) {
    let wire = Arc::new(Mutex::new(Wire::default()));
    let t = ScriptedTransport { script: Mutex::new(steps.into()), wire: wire.clone() };
    let (c, h) = Worker::with_components(
        Arc::new(t),
        runtime_cfg(max_retry),
        cfg_worker,
        Arc::new(host),
        rt(Arc::new(TestClock(tokio::time::Instant::now()))),
        blocking_io(),
    );
    (c, wire, h)
}

pub(super) fn load_conn(host: LoadHost) -> (Worker, WorkerClient) {
    // Finite, so `worker_load` is actually compared against something (devmode's is `inf`).
    let cfg = WorkerConfig {
        ws_url: "wss://gw".into(),
        load_threshold: EnvOption::Fixed(0.7),
        ..Default::default()
    };
    let (c, _wire, h) = conn_with(vec![], 0, cfg, host);
    (c, h)
}

/// The test's runtime, on `clock`.
pub(super) fn rt(clock: Arc<dyn Clock>) -> lk_agents_net::owned::Background {
    let spawner = Arc::new(lk_agents_net::task::TokioSpawner::current());
    lk_agents_net::owned::Background::new(Default::default(), spawner, clock)
}

pub(super) struct TestClock(pub(super) tokio::time::Instant);
impl Clock for TestClock {
    fn now(&self) -> Ts {
        Ts::from_nanos(self.0.elapsed().as_nanos() as u64)
    }
    fn wall(&self) -> SystemTime {
        SystemTime::UNIX_EPOCH + self.0.elapsed()
    }

    fn wait_until(&self, at: Ts) -> lk_agents_abi::BoxFuture<'_, ()> {
        Box::pin(async move {
            tokio::time::sleep(at.saturating_duration_since(self.now())).await;
        })
    }
}

pub(super) struct ChannelTransport {
    pub(super) stall_writes: Arc<std::sync::atomic::AtomicBool>,
    answer_pings: Arc<std::sync::atomic::AtomicBool>,

    /// One peer per connection, in dial order.
    pub(super) incoming: Connections,

    pub(super) sent: tokio::sync::mpsc::UnboundedSender<protocol::WorkerMessage>,
    pub(super) closed: Arc<std::sync::atomic::AtomicUsize>,
}
pub(super) struct ChannelSink {
    pub(super) stall_writes: Arc<std::sync::atomic::AtomicBool>,
    pub(super) sent: tokio::sync::mpsc::UnboundedSender<protocol::WorkerMessage>,
    pub(super) closed: Arc<std::sync::atomic::AtomicUsize>,
    peer: tokio::sync::mpsc::WeakUnboundedSender<Result<ServerMessage, TransportError>>,
    answer_pings: Arc<std::sync::atomic::AtomicBool>,
}
#[async_trait]
impl WorkerSink for ChannelSink {
    async fn send(&self, message: protocol::WorkerMessage) -> Result<(), TransportError> {
        if self.stall_writes.load(std::sync::atomic::Ordering::SeqCst) {
            return std::future::pending().await;
        }
        if self.answer_pings.load(std::sync::atomic::Ordering::SeqCst)
            && let Some(protocol::worker_message::Message::Ping(ping)) = &message.message
            && let Some(peer) = self.peer.upgrade()
        {
            peer.send(Ok(pong_message(ping.timestamp)))
                .map_err(|e| TransportError::Failed(e.to_string()))?;
        }
        self.sent.send(message).map_err(|e| TransportError::Failed(e.to_string()))
    }
    async fn close(&self) {
        self.closed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

pub(super) struct ChannelStream(
    pub(super) tokio::sync::mpsc::UnboundedReceiver<Result<ServerMessage, TransportError>>,
);
#[async_trait]
impl WorkerStream for ChannelStream {
    async fn recv(&mut self) -> Result<TransportEvent, TransportError> {
        self.0
            .recv()
            .await
            .unwrap_or_else(|| Err(TransportError::Failed("peer ended".into())))
            .map(Box::new)
            .map(TransportEvent::ServerMessage)
    }
}
#[async_trait]
impl WorkerTransport for ChannelTransport {
    async fn connect(
        &self,
        _: &str,
        _: Option<&str>,
        _: Vec<(String, String)>,
    ) -> Result<Connected, TransportError> {
        let (peer, incoming) = self
            .incoming
            .lock()
            .pop_front()
            .ok_or_else(|| TransportError::Failed("no more connections".into()))?;
        Ok(Connected {
            sink: Arc::new(ChannelSink {
                sent: self.sent.clone(),
                closed: self.closed.clone(),
                stall_writes: self.stall_writes.clone(),
                peer,
                answer_pings: self.answer_pings.clone(),
            }),
            stream: Box::new(ChannelStream(incoming)),
        })
    }
}

pub(super) type Peer = tokio::sync::mpsc::UnboundedSender<Result<ServerMessage, TransportError>>;
type ChannelConnection = (
    tokio::sync::mpsc::WeakUnboundedSender<Result<ServerMessage, TransportError>>,
    tokio::sync::mpsc::UnboundedReceiver<Result<ServerMessage, TransportError>>,
);
pub(super) type Connections = Arc<Mutex<std::collections::VecDeque<ChannelConnection>>>;

/// The load the host reports, its sample count, and a gate it waits on when closed.
pub(super) struct HostLoad {
    pub(super) value: Mutex<f32>,
    pub(super) samples: std::sync::atomic::AtomicUsize,
    pub(super) gated: std::sync::atomic::AtomicBool,
    pub(super) gate: tokio::sync::Semaphore,
}

impl Default for HostLoad {
    fn default() -> Self {
        Self {
            value: Mutex::new(0.0),
            samples: Default::default(),
            gated: Default::default(),
            gate: tokio::sync::Semaphore::new(0),
        }
    }
}

/// Holds decisions and launches at explicit gates so tests control completion order.
pub(super) struct GatedHost {
    pub(super) load: Arc<HostLoad>,
    pub(super) launched: Arc<Mutex<Vec<crate::RunningJobInfo>>>,
    pub(super) started: tokio::sync::mpsc::UnboundedSender<&'static str>,
    pub(super) decisions: Arc<tokio::sync::Semaphore>,
    pub(super) launches: Arc<tokio::sync::Semaphore>,
    pub(super) terminations: Arc<tokio::sync::Semaphore>,
    pub(super) terminated: Arc<Mutex<Vec<JobId>>>,
    pub(super) dropped: Arc<std::sync::atomic::AtomicUsize>,
    /// Launches fail with a host error.
    pub(super) failing_launches: Arc<std::sync::atomic::AtomicBool>,
}

pub(super) struct OperationGuard(pub(super) Arc<std::sync::atomic::AtomicUsize>);
impl Drop for OperationGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}
#[async_trait]
impl WorkerHost for GatedHost {
    async fn on_job_request(&self, _: crate::JobRequest) -> JobDecision {
        let _guard = OperationGuard(self.dropped.clone());
        self.started.send("decision").unwrap();
        self.decisions.acquire().await.unwrap().forget();
        JobDecision::Accept(crate::AcceptArguments {
            identity: "agent-identity".into(),
            name: "Agent Name".into(),
            metadata: "participant-metadata".into(),
            attributes: [(lk_agents_abi::ATTRIBUTE_AGENT_NAME.into(), "per-job-agent".into())]
                .into(),
        })
    }
    async fn launch_job(&self, info: crate::RunningJobInfo) -> Result<JobId, HostError> {
        let _guard = OperationGuard(self.dropped.clone());
        self.launched.lock().push(info.clone());
        self.started.send("launch").unwrap();
        self.launches.acquire().await.unwrap().forget();
        if self.failing_launches.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(HostError::new("launch failed"));
        }
        Ok(info.job.id)
    }
    async fn terminate_job(&self, id: JobId) -> HostResult {
        self.terminated.lock().push(id);
        self.started.send("terminate").unwrap();
        let _permit =
            self.terminations.acquire().await.map_err(|_| HostError::new("termination failed"))?;
        Ok(())
    }
    async fn user_load(&self) -> Option<HostResult<f32>> {
        if self.load.gated.load(std::sync::atomic::Ordering::SeqCst) {
            self.load.gate.acquire().await.unwrap().forget();
        }
        self.load.samples.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Some(Ok(*self.load.value.lock()))
    }
}

pub(super) struct RuntimeRig {
    pub(super) connections: Connections,
    pub(super) load: Arc<HostLoad>,
    pub(super) launched: Arc<Mutex<Vec<crate::RunningJobInfo>>>,
    pub(super) stall_writes: Arc<std::sync::atomic::AtomicBool>,
    answer_pings: Arc<std::sync::atomic::AtomicBool>,
    pub(super) runtime: Worker,
    pub(super) handle: WorkerClient,
    pub(super) peer: tokio::sync::mpsc::UnboundedSender<Result<ServerMessage, TransportError>>,
    pub(super) sent: tokio::sync::mpsc::UnboundedReceiver<protocol::WorkerMessage>,
    pub(super) started: tokio::sync::mpsc::UnboundedReceiver<&'static str>,
    pub(super) decisions: Arc<tokio::sync::Semaphore>,
    pub(super) launches: Arc<tokio::sync::Semaphore>,
    pub(super) terminations: Arc<tokio::sync::Semaphore>,
    pub(super) terminated: Arc<Mutex<Vec<JobId>>>,
    pub(super) dropped: Arc<std::sync::atomic::AtomicUsize>,
    pub(super) closed: Arc<std::sync::atomic::AtomicUsize>,
    pub(super) failing_launches: Arc<std::sync::atomic::AtomicBool>,
}
pub(super) fn runtime_rig() -> RuntimeRig {
    runtime_rig_with_retry(0)
}

pub(super) fn runtime_rig_with_retry(max_retry: u32) -> RuntimeRig {
    let cfg = WorkerConfig { load_threshold: EnvOption::Fixed(0.7), ..Default::default() };
    runtime_rig_with(max_retry, cfg)
}

pub(super) fn runtime_rig_with(max_retry: u32, cfg: WorkerConfig) -> RuntimeRig {
    let stall_writes = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let answer_pings = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (peer, incoming) = tokio::sync::mpsc::unbounded_channel();
    let (send, sent) = tokio::sync::mpsc::unbounded_channel();
    let (start, started) = tokio::sync::mpsc::unbounded_channel();
    let decisions = Arc::new(tokio::sync::Semaphore::new(0));
    let launches = Arc::new(tokio::sync::Semaphore::new(0));
    let terminated = Arc::new(Mutex::new(Vec::new()));
    let terminations = Arc::new(tokio::sync::Semaphore::new(1));
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let closed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let failing_launches = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let connections: Connections = Arc::new(Mutex::new([(peer.downgrade(), incoming)].into()));
    let load = Arc::new(HostLoad::default());
    let launched = Arc::new(Mutex::new(Vec::new()));
    let (runtime, handle) = Worker::with_components(
        Arc::new(ChannelTransport {
            stall_writes: stall_writes.clone(),
            answer_pings: answer_pings.clone(),
            incoming: connections.clone(),
            sent: send,
            closed: closed.clone(),
        }),
        runtime_cfg(max_retry),
        cfg,
        Arc::new(GatedHost {
            load: load.clone(),
            launched: launched.clone(),
            started: start,
            decisions: decisions.clone(),
            launches: launches.clone(),
            terminations: terminations.clone(),
            terminated: terminated.clone(),
            dropped: dropped.clone(),
            failing_launches: failing_launches.clone(),
        }),
        rt(Arc::new(TestClock(tokio::time::Instant::now()))),
        blocking_io(),
    );
    RuntimeRig {
        connections,
        load,
        launched,
        runtime,
        handle,
        peer,
        sent,
        started,
        decisions,
        launches,
        terminations,
        terminated,
        dropped,
        closed,
        stall_writes,
        answer_pings,
        failing_launches,
    }
}
pub(super) fn offer(id: &str) -> ServerMessage {
    ServerMessage {
        message: Some(server_message::Message::Availability(protocol::AvailabilityRequest {
            job: Some(protocol::Job { id: id.into(), ..Default::default() }),
            ..Default::default()
        })),
    }
}
pub(super) fn assignment_message(id: &str) -> ServerMessage {
    ServerMessage {
        message: Some(server_message::Message::Assignment(protocol::JobAssignment {
            job: Some(protocol::Job { id: id.into(), ..Default::default() }),
            token: "token".into(),
            url: Some("wss://assigned-sfu".into()),
        })),
    }
}

pub(super) async fn until_sent(
    sent: &mut tokio::sync::mpsc::UnboundedReceiver<protocol::WorkerMessage>,
    predicate: impl Fn(&protocol::WorkerMessage) -> bool,
) -> protocol::WorkerMessage {
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let message = sent.recv().await.expect("runtime stopped");
            if predicate(&message) {
                break message;
            }
        }
    })
    .await
    .expect("expected worker message")
}

/// A server that never answers the dial.
pub(super) struct HangingTransport(tokio::sync::Notify, crate::transport::TransportKind);
impl HangingTransport {
    pub(super) fn new(kind: crate::transport::TransportKind) -> Self {
        Self(tokio::sync::Notify::new(), kind)
    }
}
#[async_trait]
impl WorkerTransport for HangingTransport {
    async fn connect(
        &self,
        _: &str,
        _: Option<&str>,
        _: Vec<(String, String)>,
    ) -> Result<Connected, TransportError> {
        self.0.notify_one();
        std::future::pending().await
    }

    fn kind(&self) -> crate::transport::TransportKind {
        self.1
    }
}

// Each test owns its blocking service so saturation cannot affect other tests.
pub(super) fn blocking_io() -> lk_agents_net::blocking_io::BlockingIo {
    lk_agents_net::blocking_io::BlockingIo::with_limits("lk-test-io", 4, &[4]).unwrap()
}

// Catches: the register message not being the first thing written to the socket.

#[tokio::test(start_paused = true)]
async fn register_is_the_first_message_written_and_the_worker_id_lands() {
    let (mut c, wire, _h) = conn_with(
        vec![Step::Serves(vec![register_message("W-7")])],
        0,
        WorkerConfig { version: "2.0.0-test".into(), ..Default::default() },
        LoadHost::default(),
    );
    // The stream blocks after the register response, so drive one connection with a deadline.
    let _ = tokio::time::timeout(Duration::from_millis(50), c.run()).await;
    let sent = &wire.lock().sent;
    assert!(!sent.is_empty(), "nothing was written to the socket");
    let first = &sent[0];
    assert!(
        matches!(first.message, Some(livekit_protocol::worker_message::Message::Register(_))),
        "first message was {:?}",
        first.message
    );
    assert_eq!(c.snapshot_now().worker_id, "W-7");
    let Some(livekit_protocol::worker_message::Message::Register(registration)) = &first.message
    else {
        panic!("the first message must register the worker");
    };
    assert_eq!(registration.version, "2.0.0-test");
}

#[tokio::test(start_paused = true)]
async fn a_custom_user_agent_is_preserved_without_adding_a_duplicate() {
    let wire = Arc::new(Mutex::new(Wire::default()));
    let transport = Arc::new(ScriptedTransport {
        script: Mutex::new(vec![Step::Serves(vec![])].into()),
        wire: wire.clone(),
    });
    let mut config = runtime_cfg(0);
    config.headers = vec![("user-agent".into(), "custom-client/1.0".into())];
    super::dial(transport, &config, Arc::new(TestClock(tokio::time::Instant::now())))
        .unwrap()
        .await
        .unwrap();
    assert_eq!(wire.lock().headers, vec![config.headers]);
}

// Catches: an off-by-one in the retry ladder; `max_retry = 2` means three attempts, not two.
#[tokio::test(start_paused = true)]
async fn max_retry_two_means_three_connect_attempts() {
    let (mut c, wire, _h) =
        conn(vec![Step::ConnectFails, Step::ConnectFails, Step::ConnectFails], 2);
    let err = c.run().await.unwrap_err();
    assert!(matches!(err, RuntimeError::RetriesExhausted { retries: 2, .. }), "got {err:?}");
    assert_eq!(wire.lock().attempts, 3);
}

// Catches: treating a mid-session close as fatal instead of reconnecting, or the server's health
// not told of the lost registration until its next poll.

#[tokio::test(start_paused = true)]
async fn a_closed_connection_reconnects_and_the_machine_is_told() {
    let (mut c, wire, h) = conn(
        vec![
            Step::Serves(vec![
                register_message("W-1"),
                Err(TransportError::Failed("peer disconnected".into())),
            ]),
            Step::Serves(vec![register_message("W-2")]),
        ],
        5,
    );
    let mut notifications = h.subscribe();
    let _ = tokio::time::timeout(Duration::from_millis(50), c.run()).await;
    assert_eq!(wire.lock().attempts, 2, "did not reconnect after the close");
    let user_agent = lk_agents_net::job_identity::user_agent();
    for headers in &wire.lock().headers {
        let agents: Vec<_> = headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("User-Agent"))
            .map(|(_, value)| value)
            .collect();
        assert_eq!(agents, vec![&user_agent]);
    }
    assert_eq!(c.snapshot_now().worker_id, "W-2", "did not re-register on the new socket");
    let told: Vec<_> = std::iter::from_fn(|| notifications.try_recv().ok())
        .filter(|event| !matches!(event, WorkerNotification::Stopped(_)))
        .map(|event| matches!(event, WorkerNotification::Disconnected))
        .collect();
    assert_eq!(told, [false, true, false], "registered, lost, registered again");
}

#[tokio::test(start_paused = true)]
async fn an_open_connection_reconnects_when_a_ping_goes_unanswered() {
    use protocol::worker_message::Message::Ping;

    let RuntimeRig { mut runtime, handle, peer, mut sent, connections, answer_pings, .. } =
        runtime_rig_with_retry(1);
    answer_pings.store(false, std::sync::atomic::Ordering::SeqCst);
    let (next_peer, incoming) = tokio::sync::mpsc::unbounded_channel();
    connections.lock().push_back((next_peer.downgrade(), incoming));
    let mut notifications = handle.subscribe();
    let task = tokio::spawn(async move { runtime.run().await });

    assert!(matches!(
        sent.recv().await.unwrap().message,
        Some(protocol::worker_message::Message::Register(_))
    ));
    assert!(sent.try_recv().is_err());
    peer.send(register_message("W-1")).unwrap();
    assert!(matches!(notifications.recv().await.unwrap(), WorkerNotification::Registered(_)));

    let is_ping = |m: &protocol::WorkerMessage| matches!(m.message, Some(Ping(_)));
    let Some(Ping(first)) = until_sent(&mut sent, is_ping).await.message else { unreachable!() };
    peer.send(Ok(pong_message(first.timestamp))).unwrap();
    let Some(Ping(second)) = until_sent(&mut sent, is_ping).await.message else { unreachable!() };
    assert_eq!(second.timestamp - first.timestamp, 1000);

    // The old pong must not clear the new deadline. Keep the peer open.
    peer.send(Ok(pong_message(first.timestamp))).unwrap();
    let before_deadline = tokio::time::timeout(Duration::from_millis(1999), notifications.recv());
    assert!(before_deadline.await.is_err());
    let disconnected =
        tokio::time::timeout(Duration::from_millis(100), notifications.recv()).await.unwrap();
    assert_eq!(disconnected.unwrap(), WorkerNotification::Disconnected);
    assert!(peer.is_closed(), "worker did not drop the first connection");

    next_peer.send(register_message("W-2")).unwrap();
    let registered =
        tokio::time::timeout(Duration::from_secs(1), notifications.recv()).await.unwrap().unwrap();
    assert!(matches!(registered, WorkerNotification::Registered(info) if info.worker_id == "W-2"));
    until_sent(&mut sent, is_ping).await;
    handle.send(WorkerCommand::Close).unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn a_queued_ping_gets_its_full_pong_deadline_after_the_write() {
    use lk_agents_net::clock::RealClock;

    let clock: Arc<dyn Clock> = Arc::new(RealClock::new());
    let mut outbox = Outbox::new(Duration::from_secs(10), clock.clone());
    let wire = Arc::new(Mutex::new(Wire::default()));
    let (release, earlier_write) = tokio::sync::oneshot::channel();
    let mut connection = ActiveConnection {
        transport: Connected {
            sink: Arc::new(Sink(wire.clone())),
            stream: Box::new(Stream(Default::default())),
        },
        registration_deadline: None,
        heartbeat: Some(Heartbeat::SendPingAt(clock.now())),
        writing: Some(
            async move {
                earlier_write.await.unwrap();
                Ok(WriteCompletion::Message)
            }
            .boxed(),
        ),
    };

    assert!(matches!(
        connection.next_event(&mut outbox, &clock).await,
        Ok(ConnectionEvent::Progress)
    ));
    let event = connection.next_event(&mut outbox, &clock);
    assert!(tokio::time::timeout(Duration::from_secs(3), event).await.is_err());
    assert!(wire.lock().sent.is_empty());

    release.send(()).unwrap();
    assert!(matches!(
        connection.next_event(&mut outbox, &clock).await,
        Ok(ConnectionEvent::Progress)
    ));
    assert!(matches!(
        connection.next_event(&mut outbox, &clock).await,
        Ok(ConnectionEvent::Progress)
    ));
    assert!(matches!(
        wire.lock().sent[0].message,
        Some(protocol::worker_message::Message::Ping(_))
    ));

    let event = connection.next_event(&mut outbox, &clock);
    assert!(tokio::time::timeout(Duration::from_millis(1999), event).await.is_err());
    let event = connection.next_event(&mut outbox, &clock);
    let result = tokio::time::timeout(Duration::from_millis(100), event).await.unwrap();
    assert!(
        matches!(result, Err(RuntimeError::Connection(TransportError::Failed(reason))) if reason.contains("waiting for LiveKit pong"))
    );
}

#[tokio::test(start_paused = true)]
async fn a_ready_matching_pong_wins_at_the_deadline() {
    use lk_agents_net::clock::RealClock;

    let clock: Arc<dyn Clock> = Arc::new(RealClock::new());
    let mut outbox = Outbox::new(Duration::from_secs(10), clock.clone());
    let timestamp = 1234;
    let mut connection = ActiveConnection {
        transport: Connected {
            sink: Arc::new(Sink(Arc::new(Mutex::new(Wire::default())))),
            stream: Box::new(Stream([Ok(pong_message(timestamp))].into())),
        },
        registration_deadline: None,
        heartbeat: Some(Heartbeat::AwaitingPong { timestamp, sent_at: clock.now() }),
        writing: None,
    };
    tokio::time::advance(Duration::from_secs(2)).await;

    let event = connection.next_event(&mut outbox, &clock).await;
    assert!(matches!(event, Ok(ConnectionEvent::ServerMessage(_))));
    assert!(matches!(connection.heartbeat, Some(Heartbeat::SendPingAt(_))));
}

#[tokio::test(start_paused = true)]
async fn a_pong_received_before_the_write_completes_is_kept() {
    use lk_agents_net::clock::RealClock;

    let clock: Arc<dyn Clock> = Arc::new(RealClock::new());
    let mut outbox = Outbox::new(Duration::from_secs(10), clock.clone());
    let timestamp = 1234;
    let (release, write) = tokio::sync::oneshot::channel();
    let mut connection = ActiveConnection {
        transport: Connected {
            sink: Arc::new(Sink(Arc::new(Mutex::new(Wire::default())))),
            stream: Box::new(Stream([Ok(pong_message(timestamp))].into())),
        },
        registration_deadline: None,
        heartbeat: Some(Heartbeat::SendingPing { timestamp, pong_received: false }),
        writing: Some(
            async move {
                write.await.unwrap();
                Ok(WriteCompletion::Ping)
            }
            .boxed(),
        ),
    };

    let event = connection.next_event(&mut outbox, &clock).await;
    assert!(matches!(event, Ok(ConnectionEvent::ServerMessage(_))));
    release.send(()).unwrap();

    let event = connection.next_event(&mut outbox, &clock).await;
    assert!(matches!(event, Ok(ConnectionEvent::Progress)));
    assert!(matches!(connection.heartbeat, Some(Heartbeat::SendPingAt(_))));
}

// Catches: the reconnect budget spent over the worker's lifetime instead of per outage (the
// reference resets it on each connect): with `max_retry = 1`, an outage after a recovered one
// still gets its retry.

#[tokio::test(start_paused = true)]
async fn a_connection_restores_the_retry_budget() {
    let (mut c, wire, _h) = conn(
        vec![
            Step::ConnectFails,
            Step::Serves(vec![
                register_message("W-1"),
                Err(TransportError::Failed("peer disconnected".into())),
            ]),
            Step::Serves(vec![register_message("W-2")]),
        ],
        1,
    );
    let _ = tokio::time::timeout(Duration::from_millis(50), c.run()).await;
    assert_eq!(wire.lock().attempts, 3);
    assert_eq!(c.snapshot_now().worker_id, "W-2", "gave up after the second outage");
}

// Catches: `Drain` not reaching the machine while `run()` is in flight.

#[tokio::test(start_paused = true)]
async fn drain_reaches_a_running_connection_from_another_task() {
    let (mut c, _wire, h) = conn(vec![Step::Serves(vec![register_message("W-1")])], 0);
    let h2 = h.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(5)).await;
        h2.send(WorkerCommand::Drain { timeout: None }).unwrap();
    });
    let _ = tokio::time::timeout(Duration::from_millis(200), c.run()).await;
    assert!(c.snapshot_now().draining, "drain never reached the machine");
    assert!(h.snapshot().draining, "the snapshot did not follow the machine");
}

// Catches: `Close` being ignored during the reconnect backoff.

#[tokio::test(start_paused = true)]
async fn close_during_the_reconnect_backoff_stops_the_ladder() {
    // enough failures to exhaust patience if Close were ignored
    let steps = (0..20).map(|_| Step::ConnectFails).collect();
    let (mut c, wire, h) = conn(steps, 50);
    let h2 = h.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_secs(3)).await;
        h2.send(WorkerCommand::Close).unwrap();
    });
    c.run().await.expect("close should be a clean return, not GaveUp");
    // 0s + 2s of backoff elapsed, so only a handful of attempts -- nowhere near 50
    assert!(wire.lock().attempts < 5, "kept reconnecting after Close");
    assert_eq!(h.snapshot().finished.as_deref(), Some("closed"));
}

// Catches: the idle-process target being computed and then dropped before it reaches the handle,
// a snapshot read stealing it from the next reader, or devmode's infinite threshold ("leave the
// pool alone") turned into a target of zero.

#[tokio::test(start_paused = true)]
async fn registering_leaves_the_idle_process_target_on_the_handle() {
    let prod = WorkerConfig { ws_url: "wss://gw".into(), ..Default::default() };
    let dev = WorkerConfig {
        devmode: true,
        load_threshold: EnvOption::Split { dev: f32::INFINITY, prod: 0.75 },
        ..prod.clone()
    };
    for (cfg, want) in [(prod, Some(4)), (dev, None)] {
        let steps = vec![Step::Serves(vec![register_message("W-1")])];
        let (mut c, _wire, h) = conn_with(steps, 0, cfg, LoadHost::default());
        let _ = tokio::time::timeout(Duration::from_millis(50), c.run()).await;
        assert_eq!(h.snapshot().target_idle_processes, want);
        assert_eq!(h.snapshot().target_idle_processes, want, "a read must not consume it");
    }
}

// Catches: the host inventing a load when there is no `load_fnc`; `None` must make the core sample.
#[tokio::test(start_paused = true)]
async fn no_user_load_function_means_the_core_samples_for_itself() {
    let (mut c, _h) = load_conn(LoadHost::default());
    c.sample_load_now().await.expect("sampled");
    c.sample_load_now().await.expect("sampled");
    let load = c.snapshot_now().worker_load;
    assert!(load.is_finite() && (0.0..=1.0).contains(&load), "load out of range: {load}");
}

// Catches: the user's `load_fnc` being ignored for the CPU reading, or asked twice per sample.

#[tokio::test(start_paused = true)]
async fn a_user_load_function_wins_and_is_asked_exactly_once() {
    let user_calls = Arc::new(Mutex::new(0));
    let (mut c, h) = load_conn(LoadHost { user: Some(0.42), user_calls: user_calls.clone() });
    c.sample_load_now().await.expect("sampled");
    assert!((c.snapshot_now().worker_load - 0.42).abs() < 1e-6, "{}", c.snapshot_now().worker_load);
    assert_eq!(*user_calls.lock(), 1);
    assert_eq!(h.snapshot().worker_load, c.snapshot_now().worker_load);
}

/// A job the host rejects is refused under its own id and leaves nothing held for it.
/// https://github.com/livekit/agents/pull/226 https://github.com/livekit/agents/pull/4172
#[tokio::test(start_paused = true)]
async fn a_rejected_job_is_refused_by_id_and_holds_nothing() {
    let cfg = WorkerConfig {
        ws_url: "wss://gw".into(),
        devmode: true,
        load_threshold: EnvOption::Fixed(f32::INFINITY),
        ..Default::default()
    };
    let steps = vec![Step::Serves(vec![register_message("W-1"), Ok(offer("rejected"))])];
    let (mut c, wire, h) = conn_with(steps, 0, cfg, LoadHost::default());
    let _ = tokio::time::timeout(Duration::from_millis(50), c.run()).await;
    let replies: Vec<_> = wire
        .lock()
        .sent
        .iter()
        .filter_map(|m| match &m.message {
            Some(livekit_protocol::worker_message::Message::Availability(reply)) => {
                Some((reply.job_id.clone(), reply.available))
            }
            _ => None,
        })
        .collect();
    assert_eq!(replies, vec![("rejected".to_owned(), false)]);
    let snapshot = h.snapshot();
    assert_eq!((snapshot.reserved_slots, snapshot.active_jobs), (0, 0));
}

#[tokio::test]
async fn acceptance_delivers_the_job_and_participant_fields_to_the_peer() {
    let RuntimeRig { mut runtime, handle, peer, mut sent, decisions, started: _started, .. } =
        runtime_rig();
    peer.send(register_message("worker")).unwrap();
    decisions.add_permits(1);
    let task = tokio::spawn(async move { runtime.run().await });
    peer.send(Ok(offer("accepted-job"))).unwrap();
    let message = until_sent(&mut sent, |message| {
        matches!(&message.message,
        Some(livekit_protocol::worker_message::Message::Availability(reply)) if reply.available)
    })
    .await;
    handle.send(WorkerCommand::Close).unwrap();
    task.await.unwrap().unwrap();
    let Some(livekit_protocol::worker_message::Message::Availability(reply)) = message.message
    else {
        unreachable!()
    };
    assert_eq!(reply.job_id, "accepted-job");
    assert_eq!(reply.participant_identity, "agent-identity");
    assert_eq!(reply.participant_name, "Agent Name");
    assert_eq!(reply.participant_metadata, "participant-metadata");
    assert_eq!(reply.participant_attributes[lk_agents_abi::ATTRIBUTE_AGENT_NAME], "per-job-agent");
}

#[tokio::test(start_paused = true)]
async fn slow_decisions_do_not_block_other_requests_status_timers_or_close() {
    let RuntimeRig { mut runtime, handle, peer, mut sent, mut started, dropped, .. } =
        runtime_rig();
    peer.send(register_message("worker")).unwrap();
    let task = tokio::spawn(async move { runtime.run().await });
    peer.send(Ok(offer("a"))).unwrap();
    peer.send(Ok(offer("b"))).unwrap();
    for _ in 0..2 {
        assert_eq!(started.recv().await, Some("decision"));
    }
    until_sent(&mut sent, |m| {
        matches!(m.message, Some(livekit_protocol::worker_message::Message::UpdateWorker(_)))
    })
    .await;
    assert_eq!(handle.snapshot().reserved_slots, 2);
    handle.send(WorkerCommand::Close).unwrap();
    tokio::time::timeout(Duration::from_secs(1), task).await.unwrap().unwrap().unwrap();
    assert_eq!(handle.snapshot().reserved_slots, 0, "closed decisions hold no capacity");
    assert!(!handle.snapshot().registered, "a closed worker is not registered");
    assert_eq!(
        dropped.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "close must cancel outstanding host work"
    );
}

#[tokio::test(start_paused = true)]
async fn drain_timeout_is_reported_while_a_host_decision_is_pending() {
    let RuntimeRig { mut runtime, handle, peer, mut started, sent: _sent, .. } = runtime_rig();
    peer.send(register_message("worker")).unwrap();
    peer.send(Ok(offer("a"))).unwrap();
    let mut notifications = handle.subscribe();
    let task = tokio::spawn(async move { runtime.run().await });
    assert_eq!(started.recv().await, Some("decision"));
    assert_eq!(handle.drain(Some(Duration::from_secs(1))).await, Err(DrainError::TimedOut));
    assert_eq!(handle.snapshot().drain_outcome, Some(DrainOutcome::TimedOut));
    let mut observed = false;
    while let Ok(event) = notifications.try_recv() {
        observed |= matches!(event, WorkerNotification::Drained(DrainOutcome::TimedOut));
    }
    assert!(observed);
    handle.send(WorkerCommand::Close).unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn late_running_status_cannot_undo_job_completion_before_launch_receipt() {
    for terminal in [protocol::JobStatus::JsSuccess, protocol::JobStatus::JsFailed] {
        early_completion_survives_late_running_status(terminal).await;
    }
}

async fn early_completion_survives_late_running_status(terminal: protocol::JobStatus) {
    let RuntimeRig {
        mut runtime, handle, peer, mut sent, mut started, decisions, launches, ..
    } = runtime_rig();
    decisions.add_permits(1);
    peer.send(register_message("worker")).unwrap();
    peer.send(Ok(offer("a"))).unwrap();
    let task = tokio::spawn(async move { runtime.run().await });
    assert_eq!(started.recv().await, Some("decision"));
    until_sent(&mut sent, |m| {
        matches!(m.message, Some(livekit_protocol::worker_message::Message::Availability(_)))
    })
    .await;
    peer.send(Ok(assignment_message("a"))).unwrap();
    assert_eq!(started.recv().await, Some("launch"));
    until_sent(&mut sent, |m| {
        matches!(m.message, Some(livekit_protocol::worker_message::Message::UpdateWorker(_)))
    })
    .await;
    handle.send(WorkerCommand::JobStatus { job_id: "a".into(), status: terminal }).unwrap();
    handle
        .send(WorkerCommand::JobStatus {
            job_id: "a".into(),
            status: protocol::JobStatus::JsRunning,
        })
        .unwrap();
    let h = handle.clone();
    let drain = tokio::spawn(async move { h.drain(Some(Duration::from_secs(5))).await });
    tokio::task::yield_now().await;
    assert!(!drain.is_finished(), "drain must wait for launch completion");
    launches.add_permits(1);
    drain.await.unwrap().unwrap();
    assert_eq!(handle.snapshot().active_jobs, 0);
    until_sent(&mut sent, |m| {
        matches!(&m.message, Some(livekit_protocol::worker_message::Message::UpdateJob(update))
            if update.job_id == "a" && update.status == terminal as i32)
    })
    .await;
    handle.send(WorkerCommand::Close).unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn registration_failure_closes_the_transport_and_emits_stopped() {
    let RuntimeRig { mut runtime, handle, peer, closed, sent: _sent, .. } = runtime_rig();
    peer.send(Ok(offer("not-a-registration"))).unwrap();
    let mut notifications = handle.subscribe();
    assert!(matches!(runtime.run().await, Err(RuntimeError::RetriesExhausted { retries: 0, .. })));
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(matches!(notifications.recv().await.unwrap(), WorkerNotification::Stopped(_)));
    assert!(handle.send(WorkerCommand::Close).is_err());
}

#[tokio::test(start_paused = true)]
async fn close_during_registration_does_not_wait_for_the_peer() {
    let RuntimeRig { mut runtime, handle, peer: _peer, mut sent, closed, .. } = runtime_rig();
    let task = tokio::spawn(async move { runtime.run().await });
    sent.recv().await.expect("register must be sent");
    handle.send(WorkerCommand::Close).unwrap();
    tokio::time::timeout(Duration::from_secs(1), task).await.unwrap().unwrap().unwrap();
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn closing_cancels_an_unfinished_dial() {
    let (mut runtime, handle) = Worker::with_components(
        Arc::new(HangingTransport::new(crate::transport::TransportKind::WebSocket)),
        runtime_cfg(0),
        WorkerConfig::default(),
        Arc::new(LoadHost::default()),
        rt(Arc::new(TestClock(tokio::time::Instant::now()))),
        blocking_io(),
    );
    let h = handle.clone();
    let driver = async { runtime.run().await };
    let closer = async {
        tokio::time::sleep(Duration::from_millis(1)).await;
        h.send(WorkerCommand::Close).unwrap();
    };
    let (result, ()) =
        tokio::time::timeout(Duration::from_secs(1), async { tokio::join!(driver, closer) })
            .await
            .unwrap();
    result.unwrap();
    assert_eq!(handle.snapshot().finished.as_deref(), Some("closed"));
}

// Catches: a worker with endpoints retrying forever, silently, against a server that does not
// accept WebTransport (LiveKit Cloud production), instead of failing startup with what to fix.
#[tokio::test(start_paused = true)]
async fn an_unanswered_webtransport_dial_fails_startup_with_the_reason() {
    let (mut runtime, _handle) = Worker::with_components(
        Arc::new(HangingTransport::new(crate::transport::TransportKind::WebTransport)),
        runtime_cfg(16),
        WorkerConfig::default(),
        Arc::new(LoadHost::default()),
        rt(Arc::new(TestClock(tokio::time::Instant::now()))),
        blocking_io(),
    );
    let result = tokio::time::timeout(Duration::from_secs(11), runtime.run()).await.unwrap();
    let error = result.unwrap_err();
    assert!(matches!(error, RuntimeError::WebTransportUnreachable { .. }), "{error:?}");
    assert!(error.to_string().contains("WebTransport (QUIC over UDP)"), "{error}");
}

#[tokio::test(start_paused = true)]
async fn dropping_command_handles_does_not_starve_registration_deadlines() {
    let RuntimeRig { mut runtime, handle, peer: _peer, sent: _sent, closed, .. } = runtime_rig();
    drop(handle);
    let started = tokio::time::Instant::now();
    let error =
        tokio::time::timeout(Duration::from_secs(11), runtime.run()).await.unwrap().unwrap_err();
    assert!(matches!(error, RuntimeError::RetriesExhausted { retries: 0, .. }));
    assert!(error.to_string().contains("registration timed out"));
    assert!(started.elapsed() >= Duration::from_secs(10));
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn write_failure_closes_connection_and_exposes_cause() {
    let RuntimeRig { mut runtime, handle, peer: _peer, sent, closed, .. } = runtime_rig();
    drop(sent);
    let error = runtime.run().await.unwrap_err().to_string();
    assert!(error.contains("channel closed"), "{error}");
    assert_eq!(handle.snapshot().finished.as_deref(), Some(error.as_str()));
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(handle.send(WorkerCommand::Close).is_err());
}

#[tokio::test(start_paused = true)]
async fn dropping_runtime_notifies_waiters_and_closes_command_queue() {
    let RuntimeRig { runtime, handle, .. } = runtime_rig();
    let mut notifications = handle.subscribe();
    drop(runtime);
    assert_eq!(
        notifications.recv().await.unwrap(),
        WorkerNotification::Stopped(WorkerStopped { reason: "worker runtime cancelled".into() })
    );
    assert!(handle.snapshot().finished.is_some());
    assert!(handle.send(WorkerCommand::Close).is_err());
}

#[tokio::test(start_paused = true)]
async fn a_stalled_write_after_registration_expires_and_closes_the_connection() {
    let RuntimeRig { mut runtime, handle, peer, sent: _sent, closed, stall_writes, .. } =
        runtime_rig();
    runtime.runtime_cfg.connection_timeout = Duration::from_secs(1);
    let mut notifications = handle.subscribe();
    peer.send(register_message("worker")).unwrap();
    let task = tokio::spawn(async move { runtime.run().await });
    assert!(matches!(notifications.recv().await.unwrap(), WorkerNotification::Registered(_)));
    stall_writes.store(true, std::sync::atomic::Ordering::SeqCst);
    // A periodic status write must expire even while load/status timers continue firing.
    let error = tokio::time::timeout(Duration::from_secs(15), task)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err()
        .to_string();
    assert!(error.contains("control write deadline exceeded"), "{error}");
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(handle.snapshot().finished.as_deref(), Some(error.as_str()));
}

#[tokio::test(start_paused = true)]
async fn disconnect_cancels_pending_host_decisions_before_reconnect_finishes() {
    let RuntimeRig { mut runtime, handle, peer, mut started, sent: _sent, dropped, .. } =
        runtime_rig_with_retry(5);
    peer.send(register_message("worker")).unwrap();
    peer.send(Ok(offer("pending"))).unwrap();
    let task = tokio::spawn(async move { runtime.run().await });
    assert_eq!(started.recv().await, Some("decision"));
    peer.send(Err(TransportError::Failed("peer disconnected".into()))).unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while dropped.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("disconnect must cancel the outstanding decision");
    assert!(!task.is_finished(), "worker should still be reconnecting");
    assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 1);
    handle.send(WorkerCommand::Close).unwrap();
    task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn worker_command_saturation_control() {
    let (mut worker, _, handle) = conn(vec![Step::Serves(vec![register_message("W")])], 0);
    for index in 0..64 {
        handle
            .send(WorkerCommand::JobStatus {
                job_id: format!("job-{index}"),
                status: protocol::JobStatus::JsRunning,
            })
            .unwrap();
    }
    assert!(
        handle
            .send(WorkerCommand::JobStatus {
                job_id: "overflow".into(),
                status: protocol::JobStatus::JsRunning,
            })
            .is_err()
    );
    assert!(
        handle.send(WorkerCommand::Drain { timeout: None }).is_ok(),
        "drain needs reserved admission"
    );
    assert!(handle.send(WorkerCommand::Close).is_ok(), "close needs reserved admission");
    worker.run().await.unwrap();
    assert_eq!(handle.snapshot().finished.as_deref(), Some("closed"));
}

#[tokio::test(start_paused = true)]
async fn worker_sampler_off_loop() {
    let (mut worker, _, handle) = conn(vec![Step::Serves(vec![register_message("ready")])], 0);
    let blocking_io = worker.blocking_io.clone();
    let mut permits = Vec::new();
    for _ in 0..4 {
        permits.push(blocking_io.try_admit(()).unwrap());
    }
    let run = worker.run();
    tokio::pin!(run);
    tokio::time::timeout(Duration::from_secs(1), async {
        while handle.snapshot().worker_id != "ready" {
            assert!(futures_util::poll!(&mut run).is_pending());
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("CPU admission must not stall registration");
    handle.send(WorkerCommand::Drain { timeout: None }).unwrap();
    handle.send(WorkerCommand::Close).unwrap();
    tokio::time::timeout(Duration::from_millis(2), run)
        .await
        .expect("close must not wait for a sampler admission")
        .unwrap();
    assert_eq!(handle.snapshot().drain_outcome, Some(DrainOutcome::Finished));
    drop(permits);
}

#[tokio::test(start_paused = true)]
async fn accepting_tcp_without_registering_does_not_restore_the_retry_budget() {
    let (mut worker, wire, _) = conn(vec![Step::Serves(vec![]), Step::Serves(vec![])], 1);
    let error = worker.run().await.unwrap_err();
    assert!(matches!(&error, RuntimeError::RetriesExhausted { retries: 1, .. }));
    assert_eq!(wire.lock().attempts, 2, "only registration restores the retry budget");
    assert!(error.to_string().contains("registration timed out"));
}

#[tokio::test(start_paused = true)]
async fn future_control_messages_do_not_break_registration_or_the_registered_worker() {
    use prost::Message as _;
    // A future oneof member (field 127) is retained by protobuf as no known message.
    let future = ServerMessage::decode(&b"\xfa\x07\x00"[..]).unwrap();
    assert!(future.message.is_none());
    let (mut worker, wire, handle) = conn(
        vec![Step::Serves(vec![Ok(future.clone()), register_message("ready"), Ok(future)])],
        0,
    );
    let _ = tokio::time::timeout(Duration::from_millis(50), worker.run()).await;
    assert_eq!(wire.lock().attempts, 1);
    assert_eq!(handle.snapshot().worker_id, "ready");
    assert!(handle.snapshot().finished.is_none());
}

#[tokio::test(start_paused = true)]
async fn future_control_messages_do_not_replace_the_required_registration() {
    let (mut worker, wire, _) = conn(vec![Step::Serves(vec![Ok(ServerMessage::default())])], 0);
    let error = worker.run().await.unwrap_err();
    assert!(error.to_string().contains("registration timed out"), "{error}");
    assert_eq!(wire.lock().attempts, 1);
}
