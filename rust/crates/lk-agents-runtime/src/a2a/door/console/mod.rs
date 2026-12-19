mod session;

use super::Door;
use crate::tcp::{Connection, Connector, Tcp};
use crate::voice::remote_session::framing::{FrameDecoder, frame};
use lk_agents_abi::a2a::client::{MessageInput, Reply as _};
use lk_agents_abi::a2a::turn::{HandlerOutput, HandlerPort, TurnContext, TurnHost};
use lk_agents_abi::errors::{HostError, ProviderError};
use lk_agents_abi::invoke::Cancellation;
use lk_agents_abi::{BoxFuture, ChatItem};
use lk_agents_core::a2a::client::message_to_wire;
use lk_agents_net::a2a_client::AgentClient;
use lk_agents_storage::shortuuid;
use lk_agents_voice::remote_session::proto::{
    AgentSessionMessage, SessionRequest, agent_session_message::Message,
};
use parking_lot::Mutex;
use prost::Message as _;
use session::{Outcome, Session};
use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, OnceLock};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

/// Only the local console observes private tools. Never add them to the A2A wire.
type Captures = Mutex<BTreeMap<String, Captured>>;

#[derive(Default)]
struct Captured {
    items: Vec<ChatItem>,
    stop: CancellationToken,
}

struct HandlerCancel {
    parent: Arc<dyn Cancellation>,
    stop: CancellationToken,
}

impl Cancellation for HandlerCancel {
    fn is_cancelled(&self) -> bool {
        self.stop.is_cancelled() || self.parent.is_cancelled()
    }

    fn cancelled(&self) -> BoxFuture<'_, ()> {
        Box::pin(async move {
            tokio::select! {
                () = self.stop.cancelled() => {},
                () = self.parent.cancelled() => {},
            }
        })
    }
}

pub(super) struct Host {
    handler: Arc<dyn TurnHost>,
    captures: OnceLock<Captures>,
}

impl Host {
    pub(super) fn new(handler: Arc<dyn TurnHost>) -> Self {
        Self { handler, captures: OnceLock::new() }
    }

    fn capture(&self, id: String) -> Capture<'_> {
        let captures = self.captures.get_or_init(Captures::default);
        let entry = Captured::default();
        let stop = entry.stop.clone();
        captures.lock().insert(id.clone(), entry);
        Capture { captures, id, stop }
    }
}

struct Capture<'a> {
    captures: &'a Captures,
    id: String,
    stop: CancellationToken,
}

impl Capture<'_> {
    fn finish(self) -> Vec<ChatItem> {
        let mut captures = self.captures.lock();
        captures.get_mut(&self.id).map(|entry| std::mem::take(&mut entry.items)).unwrap_or_default()
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        self.captures.lock().remove(&self.id);
    }
}

impl TurnHost for Host {
    fn handle<'a>(
        &'a self,
        cx: &crate::telemetry::Cx,
        ctx: &'a TurnContext,
        turn: Arc<dyn HandlerPort>,
        cancel: Arc<dyn lk_agents_abi::invoke::Cancellation>,
    ) -> BoxFuture<'a, Result<HandlerOutput, ProviderError>> {
        let Some(captures) = self.captures.get() else {
            return self.handler.handle(cx, ctx, turn, cancel);
        };
        // A shared handler must not be stopped on behalf of just one batched input.
        let cancel: Arc<dyn Cancellation> = match ctx.batch.as_slice() {
            [message]
                if let Some(id) = &message.message_id
                    && let Some(entry) = captures.lock().get(id) =>
            {
                Arc::new(HandlerCancel { parent: cancel, stop: entry.stop.clone() })
            }
            _ => cancel,
        };
        let call = self.handler.handle(cx, ctx, turn, cancel);
        Box::pin(async move {
            let output = call.await?;
            let mut captures = captures.lock();
            for id in ctx.batch.iter().filter_map(|m| m.message_id.as_ref()) {
                if let Some(entry) = captures.get_mut(id) {
                    entry.items.extend(
                        output
                            .new_items
                            .iter()
                            .filter(|item| {
                                matches!(
                                    item,
                                    ChatItem::FunctionCall(_) | ChatItem::FunctionCallOutput(_)
                                )
                            })
                            .cloned(),
                    );
                }
            }
            Ok(output)
        })
    }
}

fn error(e: impl std::fmt::Display) -> HostError {
    HostError::new(e.to_string())
}

pub(super) async fn run(
    door: &Door,
    addr: String,
    url: String,
    agent_name: String,
) -> Result<(), HostError> {
    if !url.starts_with("http://127.0.0.1:") {
        return Err(error("console requires a loopback endpoint"));
    }
    let client = AgentClient::new(&door.env, url, None, Default::default()).map_err(error)?;
    let result = async {
        client.connect().await.map_err(error)?;
        let socket = Tcp::new(door.env.spawner).connect(&addr).await.map_err(error)?;
        let mut console = Console {
            socket,
            decoder: FrameDecoder::new(),
            session: Session::new(agent_name, door.inner.clock.clone()),
        };
        connected_result(console.serve(door, &client).await)
    }
    .await;
    client.aclose().await;
    result
}

// A debugger can quit during either half of a turn. Connection setup failures
// still propagate to the launcher.
fn connected_result(result: io::Result<()>) -> Result<(), HostError> {
    use io::ErrorKind::{
        BrokenPipe, ConnectionAborted, ConnectionReset, NotConnected, UnexpectedEof,
    };
    match result {
        Err(e)
            if matches!(
                e.kind(),
                BrokenPipe | ConnectionAborted | ConnectionReset | NotConnected | UnexpectedEof
            ) =>
        {
            Ok(())
        }
        other => other.map_err(error),
    }
}

struct Console {
    socket: Connection,
    decoder: FrameDecoder,
    session: Session,
}

impl Console {
    async fn read(&mut self) -> io::Result<Option<SessionRequest>> {
        let mut buf = [0; 8192];
        loop {
            while let Some(bytes) = self.decoder.next_frame().map_err(io::Error::other)? {
                if let Some(Message::Request(req)) =
                    AgentSessionMessage::decode(bytes.as_slice()).map_err(io::Error::other)?.message
                {
                    return Ok(Some(req));
                }
            }
            let n = self.socket.read.read(&mut buf).await?;
            if n == 0 {
                return Ok(None);
            }
            self.decoder.push(&buf[..n]);
        }
    }

    async fn flush(&mut self) -> io::Result<()> {
        for msg in self.session.outbox.drain(..) {
            let bytes = frame(&msg.encode_to_vec()).map_err(io::Error::other)?;
            self.socket.write.write_all(&bytes).await?;
        }
        Ok(())
    }

    // Keep reading control requests during a turn. EOF drops the in-flight exchange.
    async fn wait<T>(&mut self, future: impl Future<Output = T>) -> io::Result<Option<T>> {
        tokio::pin!(future);
        loop {
            tokio::select! {
                result = &mut future => return Ok(Some(result)),
                req = self.read() => {
                    let Some(req) = req? else { return Ok(None) };
                    self.session.request(req);
                    self.flush().await?;
                }
            }
        }
    }

    async fn serve(&mut self, door: &Door, client: &AgentClient) -> io::Result<()> {
        self.flush().await?;
        while let Some(req) = self.read().await? {
            let input = self.session.request(req);
            self.flush().await?;
            let Some(input) = input else { continue };
            let capture = door.inner.host.capture(input.message_id.clone());
            let message = message_to_wire(MessageInput::Text(input.text), input.message_id)
                .map_err(io::Error::other)?;
            let cx = door.inner.tracer.root();
            let Some(sent) =
                self.wait(client.send(message, None, input.task_id.as_deref(), None, &cx)).await?
            else {
                return Ok(());
            };
            let outcome = match sent {
                Err(e) => Err(e.to_string()),
                Ok(reply) => {
                    let result = loop {
                        let Some(update) = self.wait(reply.next()).await? else { return Ok(()) };
                        match update {
                            Ok(Some(update)) => match self.session.update(update) {
                                None => self.flush().await?,
                                Some(Outcome::Done(result)) => break result,
                                Some(Outcome::Cancel { task, error }) => {
                                    capture.stop.cancel();
                                    let cancel = client.cancel(task, Some(&error), &cx, None);
                                    let Some(result) = self.wait(cancel).await? else {
                                        return Ok(());
                                    };
                                    let status = match result {
                                        Ok(update) if update.state == a2a::TaskState::Canceled => {
                                            "task canceled"
                                        }
                                        _ => "cancellation unconfirmed",
                                    };
                                    break Err(format!(
                                        "{error} ({status}). Check for tool side effects before retrying."
                                    ));
                                }
                            },
                            Ok(None) => break Err("endpoint closed without a final reply".into()),
                            Err(e) => break Err(e.to_string()),
                        }
                    };
                    lk_agents_abi::a2a::client::Reply::aclose(&reply).await;
                    result
                }
            };
            let items = capture.finish();
            self.session.finish(items, outcome);
            self.flush().await?;
        }
        Ok(())
    }
}
