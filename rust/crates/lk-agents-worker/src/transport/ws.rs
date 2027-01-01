use lk_agents_abi::{Clock, OwnedTask, SpawnerExt, Ts};
use lk_agents_net::owned::Background;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use lk_agents_net::websocket::{Message, RawWebSocket, connect_with_limit};
use tokio::sync::Mutex;

use super::{Connected, WorkerSink, WorkerStream, WorkerTransport};
use super::{TransportError, TransportEvent};
use livekit_protocol::{ServerMessage, WorkerMessage};
use prost::Message as _;

pub struct WebSocketTransport {
    pub heartbeat: Duration,
    /// Where the pinger runs, and the clock the heartbeat is read on.
    pub rt: Background,
}

#[async_trait]
impl WorkerTransport for WebSocketTransport {
    async fn connect(
        &self,
        url: &str,
        worker_token: Option<&str>,
        headers: Vec<(String, String)>,
    ) -> Result<Connected, TransportError> {
        let heartbeat = self.heartbeat;
        if heartbeat.is_zero() {
            return Err(TransportError::Failed("heartbeat must be positive".into()));
        }
        let url = super::agent_url(url, worker_token, false);
        let ws = connect_with_limit(
            &url,
            headers.into_iter().collect(),
            Some(super::MAX_CONTROL_MESSAGE),
        )
        .await
        .map_err(|error| TransportError::Failed(error.to_string()))?;
        let (write, read) = ws.split();
        let write = Arc::new(Mutex::new(write));

        // tungstenite originates no pings, so without this a half-open connection is invisible
        // and every offered job times out.
        let (pinger, clock) = (write.clone(), self.rt.clock.clone());
        let pinger = self.rt.spawner.spawn(async move {
            let mut next = clock.now();
            loop {
                next = next.saturating_add(heartbeat).max(clock.now());
                clock.wait_until(next).await;
                if pinger.lock().await.send(Message::Ping(Vec::new().into())).await.is_err() {
                    return;
                }
            }
        });

        let (idle, clock) = (heartbeat.saturating_mul(2), self.rt.clock.clone());
        let idle_deadline = clock.now().saturating_add(idle);
        Ok(Connected {
            sink: Arc::new(WsSink { write, pinger }),
            stream: Box::new(WsStream { read, idle, idle_deadline, clock }),
        })
    }
}

struct WsSink {
    /// Cancelled with the sink.
    pinger: OwnedTask,
    write: Arc<Mutex<futures_util::stream::SplitSink<RawWebSocket, Message>>>,
}

#[async_trait]
impl WorkerSink for WsSink {
    async fn send(&self, message: WorkerMessage) -> Result<(), TransportError> {
        let bytes = message.encode_to_vec();
        if bytes.len() > super::MAX_CONTROL_MESSAGE {
            return Err(TransportError::Failed("control message exceeds 1 MiB".into()));
        }
        self.write
            .lock()
            .await
            .send(Message::Binary(bytes.into()))
            .await
            .map_err(|e| TransportError::Failed(e.to_string()))
    }

    async fn close(&self) {
        self.pinger.cancel();
        if let Err(error) = self.write.lock().await.close().await {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "worker WebSocket close failed");
        }
    }
}

struct WsStream {
    read: futures_util::stream::SplitStream<RawWebSocket>,
    idle: Duration,
    idle_deadline: Ts,
    clock: Arc<dyn Clock>,
}

#[async_trait]
impl WorkerStream for WsStream {
    async fn recv(&mut self) -> Result<TransportEvent, TransportError> {
        loop {
            let reading = self.read.next();
            let next = match lk_agents_abi::before(&*self.clock, Some(self.idle_deadline), reading)
                .await
            {
                Ok(n) => n,
                // No frame and no pong for two heartbeats: fail so the caller reconnects.
                Err(_) => {
                    return Err(TransportError::Failed("websocket heartbeat timed out".into()));
                }
            };
            if matches!(next, Some(Ok(_))) {
                self.idle_deadline = self.clock.now().saturating_add(self.idle);
            }
            match next {
                None => return Err(TransportError::Failed("websocket ended".into())),
                Some(Err(e)) => return Err(TransportError::Failed(e.to_string())),
                Some(Ok(Message::Binary(b))) => {
                    return ServerMessage::decode(b.as_ref())
                        .map(Box::new)
                        .map(TransportEvent::ServerMessage)
                        .map_err(|e| {
                            TransportError::Failed(format!("invalid control message: {e}"))
                        });
                }
                Some(Ok(Message::Close(c))) => {
                    let reason = c
                        .map(|c| format!("websocket code {}: {}", c.code, c.reason))
                        .unwrap_or_else(|| "websocket closed without a status code".into());
                    return Err(TransportError::Failed(format!("connection closed: {reason}")));
                }
                Some(Ok(Message::Text(t))) => {
                    log::warn!(target: lk_agents_abi::LOG_TARGET, ws_data = truncate_ws_data(&t).as_str();
                        "unexpected message type");
                }
                // Tungstenite handles ping/pong internally.
                Some(Ok(_)) => {}
            }
        }
    }
}

/// Truncated to 128 characters for logging.
fn truncate_ws_data(data: &str) -> String {
    let n = data.chars().count();
    if n <= 128 {
        return data.to_owned();
    }
    let head: String = data.chars().take(128).collect();
    format!("{head}...(+{} more)", n - 128)
}

#[cfg(test)]
mod tests {
    use super::*;
    // Catches: truncating by bytes; `&s[..128]` panics mid-codepoint on a non-ASCII payload.
    #[test]
    fn the_unexpected_frame_warning_truncates_by_characters_not_bytes() {
        let s = "é".repeat(200);
        let out = truncate_ws_data(&s);
        assert!(out.starts_with(&"é".repeat(128)));
        assert!(out.ends_with("...(+72 more)"));
        assert_eq!(truncate_ws_data("short"), "short");
        assert_eq!(truncate_ws_data(&"x".repeat(128)), "x".repeat(128));
    }
    #[tokio::test]
    async fn control_messages_hide_websocket_frames_and_preserve_close_details() {
        use tokio_tungstenite::tungstenite::protocol::{CloseFrame, frame::coding::CloseCode};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let mut ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
            assert_eq!(ws.next().await.unwrap().unwrap(), Message::Binary(Vec::new().into()));
            ws.send(Message::Text("hello".into())).await.unwrap();
            ws.send(Message::Ping(b"ping".to_vec().into())).await.unwrap();
            ws.send(Message::Binary(Vec::new().into())).await.unwrap();
            ws.send(Message::Binary(Vec::new().into())).await.unwrap();
            ws.send(Message::Close(Some(CloseFrame {
                code: CloseCode::Away,
                reason: "draining".into(),
            })))
            .await
            .unwrap();
        });
        let Connected { sink, mut stream, .. } =
            WebSocketTransport { heartbeat: Duration::from_secs(30), rt: crate::test_rt() }
                .connect(&url, None, vec![])
                .await
                .unwrap();
        sink.send(WorkerMessage::default()).await.unwrap();
        let received = tokio::time::timeout(Duration::from_secs(5), async {
            assert!(matches!(stream.recv().await.unwrap(), TransportEvent::ServerMessage(m) if m.message.is_none()));
            assert!(matches!(stream.recv().await.unwrap(), TransportEvent::ServerMessage(m) if m.message.is_none()));
            let err = stream.recv().await.unwrap_err();
            assert!(matches!(&err, TransportError::Failed(reason) if reason.contains("1001") && reason.contains("draining")), "{err:?}");
        }).await;
        received.expect("control receive must skip text and ping without stalling");
        sink.close().await;
        server.await.unwrap();
    }
    #[tokio::test(start_paused = true)]
    async fn cancelling_receive_does_not_restart_the_liveness_deadline() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let (release, hold) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            let _ws = tokio_tungstenite::accept_async(tcp).await.unwrap();
            let _ = hold.await;
        });
        let Connected { sink, mut stream } =
            WebSocketTransport { heartbeat: Duration::from_secs(1), rt: crate::test_rt() }
                .connect(&url, None, vec![])
                .await
                .unwrap();
        for _ in 0..7 {
            assert!(tokio::time::timeout(Duration::from_millis(250), stream.recv()).await.is_err());
        }
        let result = tokio::time::timeout(Duration::from_millis(500), stream.recv()).await.unwrap();
        assert!(
            matches!(result, Err(TransportError::Failed(reason)) if reason.contains("heartbeat"))
        );
        sink.close().await;
        let _ = release.send(());
        server.await.unwrap();
    }
}
