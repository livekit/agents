//! A quiet event stream's keep-alive: a client that left is noticed by a write failing.

use super::*;

// A gate each: one test's turn must not be let go by the other's.
static IDLE_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);
static END_GATE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(0);

host!(IdleHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    IDLE_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

host!(EndHost, |_ctx, turn| {
    turn.progress("started".into()).await;
    END_GATE.acquire().await.unwrap().forget();
    HandlerOutput { output: Some(json!("done")), ..Default::default() }
});

/// An exchange whose client leaves: every write after `gone` fails.
struct Leaving {
    head: RequestHead,
    body: parking_lot::Mutex<std::collections::VecDeque<ExchangeEvent>>,
    writes: std::sync::atomic::AtomicUsize,
    gone: std::sync::atomic::AtomicBool,
}

impl HttpExchange for Leaving {
    fn head(&self) -> RequestHead {
        self.head.clone()
    }
    async fn receive(&self) -> Result<ExchangeEvent, ExchangeError> {
        Ok(self.body.lock().pop_front().unwrap_or(ExchangeEvent::Disconnected))
    }
    async fn send(&self, _message: ExchangeMessage) -> Result<(), ExchangeError> {
        if self.gone.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(ExchangeError::Closed("the client left".into()));
        }
        self.writes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
}

/// A subscription to a task with nothing new writes a keep-alive, so a client that left is
/// noticed and its subscription ends, instead of long-polling for as long as the task is quiet.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_quiet_subscription_ends_once_its_client_left() {
    quiet_subscription_left(false).await;
}

/// The same for one resuming at the end of the stream: it has no event to start its response
/// with, so the keep-alive starts it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_subscription_resuming_at_a_quiet_end_notices_its_client_left() {
    quiet_subscription_left(true).await;
}

/// A subscription to a running task with nothing new, from its start or from its last cursor,
/// whose client leaves after the replayed events, if any.
async fn quiet_subscription_left(at_end: bool) {
    let (host, gate): (Arc<dyn TurnHost>, _) =
        if at_end { (Arc::new(EndHost), &END_GATE) } else { (Arc::new(IdleHost), &IDLE_GATE) };
    let store = Backend::streaming_store().await;
    let clock = Arc::new(lk_agents_abi::VirtualClock::new());
    let mut env = lk_agents_net::env::ProcessEnv::current_runtime();
    env.clock = clock.clone();
    let door = Door::new(&env, store.namespace.clone(), config(), host, None).unwrap();
    let sent = door.dispatch(body("SendStreamingMessage", json!({"message": {"messageId": "go", "role": "ROLE_USER", "parts": [{"text": "go"}]}})), principal(true), None, None, None, None, None).await;
    let task = frame_of(&sent.next().await.unwrap().unwrap()).1["task"].clone();
    // Started: the task's stream holds its events, and nothing follows until the gate opens.
    let cursor = loop {
        let (cursor, result) = frame_of(&sent.next().await.unwrap().unwrap());
        if result.to_string().contains("started") {
            break cursor;
        }
    };

    let authorization = thread_authorization("customer:42");
    let mut params = json!({"id": task["id"], "contextId": task["contextId"]});
    if at_end {
        params["offset"] = json!(cursor.unwrap());
    }
    let subscribe = body("SubscribeToTask", params);
    let leaving = Leaving {
        head: RequestHead {
            method: "POST".into(),
            path: "/desk/v1".into(),
            raw_path: b"/desk/v1".to_vec(),
            headers: vec![
                (b"host".to_vec(), b"agents.test".to_vec()),
                (b"authorization".to_vec(), authorization.into_bytes()),
            ],
            ..Default::default()
        },
        body: parking_lot::Mutex::new(
            [ExchangeEvent::Body { data: subscribe, more: false }].into(),
        ),
        writes: Default::default(),
        gone: std::sync::atomic::AtomicBool::new(at_end),
    };
    let cx = lk_agents_telemetry::Tracer::disabled(clock.clone()).root();
    let served = serve(&door, &leaving, serving(), cx);
    let client = async {
        // From the start: the head and the replayed events, then the client leaves.
        while !at_end && leaving.writes.load(std::sync::atomic::Ordering::SeqCst) < 3 {
            tokio::task::yield_now().await;
        }
        leaving.gone.store(true, std::sync::atomic::Ordering::SeqCst);
        // Resuming at the end, the response begins at once: no time passes. Otherwise it
        // writes again only once `KEEP_ALIVE` passes with nothing to send.
        loop {
            if !at_end {
                clock.advance(Duration::from_secs(1));
            }
            tokio::task::yield_now().await;
        }
    };
    let ended = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::select! {
            ended = served => ended,
            () = client => unreachable!(),
        }
    })
    .await
    .expect("the subscription ends once its client left");
    let failed = ended.expect_err("a write after the client left fails").to_string();
    assert!(failed.contains("the client left"), "{failed}");
    gate.add_permits(1);
    while sent.next().await.unwrap().is_some() {}
    door.aclose().await;
    store.close().await;
}
