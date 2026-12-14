pub(crate) mod input;

#[cfg(test)]
#[path = "run_stream_tests.rs"]
mod tests;

use crate::agent_run::resources::RunResources;
use input::{Input, Message};
use lk_agents_abi::ChatMessage;
use lk_agents_abi::agent::resources::RunResources as _;
use lk_agents_abi::agent::run::SayOutcome;
use lk_agents_abi::agent::stream::PresentedEvent;
use lk_agents_abi::agent::stream::{self, StreamError, StreamOutcome, StreamRefused};
use lk_agents_abi::errors::{HostError, Invalid};
use lk_agents_abi::text_session::TextSessionDelivery;
use lk_agents_abi::usage::Usage;
use lk_agents_abi::{BoxFuture, Spawner};
use lk_agents_core::run_stream::{
    Stream as Policy, View,
    projection::{Item, Projection},
};
use lk_agents_net::{env::ProcessEnv, signal, task::TaskSet};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, Weak};
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

type Outcome = Result<StreamOutcome, StreamError>;
type ExactDelivery = signal::Producer<Option<SayOutcome>>;

pub struct RunStream(Arc<Inner>);

struct Inner {
    env: ProcessEnv,
    policy: Mutex<Policy>,
    projection: Mutex<Projection>,
    source: AsyncMutex<Option<Box<dyn Input>>>,
    resources: OnceLock<Arc<RunResources>>,
    spawner: OnceLock<Arc<dyn Spawner>>,
    usage: Mutex<Option<signal::Cell<Usage>>>,
    terminal: Mutex<Option<Outcome>>,
    closing: CancellationToken,
    /// The settlement's writer, moved into the settlement task by the first `finish`.
    settle: Mutex<Option<signal::Producer<Option<()>>>>,
    closed: signal::Cell<Option<()>>,
    tasks: Arc<TaskSet>,
    exact_outputs: Mutex<BTreeMap<String, ExactDelivery>>,
}

/// Weak adapter to this stream's existing accepted-read boundary, never a second consumer.
#[derive(Clone)]
pub(crate) struct Output(Weak<Inner>);
impl Output {
    /// Delivered at the consumer's accepted read; a stream closed or dropped first interrupted
    /// it, and one that no longer accepts output cannot deliver it.
    pub(crate) fn prepare(&self, message: ChatMessage) -> BoxFuture<'static, SayOutcome> {
        let Some(inner) = self.0.upgrade() else {
            return Box::pin(async { SayOutcome::Interrupted });
        };
        let (done, receipt) = signal::once();
        {
            let mut outputs = inner.exact_outputs.lock();
            if !inner.policy.lock().accepts_output() {
                return Box::pin(async { SayOutcome::Failed });
            }
            let previous = outputs.insert(message.id, done);
            assert!(previous.is_none(), "core exact output IDs are unique within their source");
        }
        Box::pin(async move { receipt.wait().await.unwrap_or(SayOutcome::Interrupted) })
    }
}

impl RunStream {
    pub(crate) fn output(&self) -> crate::agent_run::output::Target {
        crate::agent_run::output::Target::Stream(Output(Arc::downgrade(&self.0)))
    }

    /// Reserve the binding before starting a runner. Failure still owns resource settlement.
    pub(crate) fn bind(
        &self,
        resources: Arc<RunResources>,
        build: impl FnOnce(crate::telemetry::Cx) -> Result<Box<dyn Input>, Invalid>,
    ) -> Result<(), Invalid> {
        let spawner = (self.0.env.spawner)().map_err(|e| Invalid(e.to_string()))?;
        self.0.policy.lock().attach().map_err(|e| Invalid(e.to_string()))?;
        let _ = self.0.spawner.set(spawner);
        let resources = self.0.resources.get_or_init(|| resources);
        let input = resources
            .telemetry_thread()
            .map_err(|error| Invalid(error.to_string()))
            .and_then(|thread| {
                build(
                    self.0
                        .env
                        .tracer
                        .root()
                        .with_thread(thread.as_deref())
                        .with_channel(resources.channel()),
                )
            });
        match input {
            Ok(input) => {
                let usage = input.usage();
                let retired = self.0.usage.lock().replace(usage);
                drop(retired);
                *self.0.source.try_lock().expect("unready stream cannot be read") = Some(input);
                self.0.policy.lock().ready();
                Ok(())
            }
            Err(error) => {
                self.0.finish(Err(StreamError::Start(error.clone())));
                Err(error)
            }
        }
    }
}

impl Inner {
    fn telemetry_thread(&self) -> Option<String> {
        self.resources.get()?.telemetry_thread().ok().flatten()
    }

    fn channel(&self) -> Option<&str> {
        self.resources.get()?.channel()
    }

    fn fail_outputs(&self) {
        let pending = std::mem::take(&mut *self.exact_outputs.lock());
        for (_, done) in pending {
            done.resolve(SayOutcome::Interrupted);
        }
    }
    fn accept_output(&self, id: &str, accepted: bool) {
        let done = self.exact_outputs.lock().remove(id);
        if let Some(done) = done {
            done.resolve(if accepted { SayOutcome::Delivered } else { SayOutcome::Failed });
        }
    }

    fn finish(self: &Arc<Self>, outcome: Outcome) {
        if !self.policy.lock().close() {
            return;
        }
        self.closing.cancel();
        self.fail_outputs();
        let Some(settle) = self.settle.lock().take() else {
            return;
        };
        let inner = self.clone();
        let spawner = self.spawner.get().expect("bound stream owns its spawner");
        self.tasks.spawn_settling(&**spawner, "run stream settlement", settle, async move {
            let source = inner.source.lock().await.take();
            if let Some(source) = source {
                let deadline =
                    inner.env.clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
                let closed = source.close(deadline).await;
                if !matches!(closed, lk_agents_abi::Closed::Clean) {
                    log::error!(target: lk_agents_abi::LOG_TARGET, (crate::telemetry::log_keys::THREAD_ID) = inner.telemetry_thread().as_deref(), (crate::telemetry::log_keys::CHANNEL) = inner.channel(); "the run's source cleanup missed its deadline: {closed:?}");
                }
            }
            let cleanup = match inner.resources.get() {
                Some(resources) => {
                    let success = outcome.as_ref().is_ok_and(lk_agents_core::run_stream::accepts_application_writes);
                    let session = resources.settle_session(success).await.map_err(StreamError::Resources);
                    let clock = &inner.env.clock;
                    let deadline = clock.now().saturating_add(lk_agents_abi::HOST_TEARDOWN_TIMEOUT);
                    let closed = tokio::select! {
                        biased;
                        closed = resources.aclose() => closed.map_err(StreamError::Resources),
                        () = clock.wait_until(deadline) => Err(StreamError::Resources(
                            HostError::new("the run's resources missed their close deadline").into(),
                        )),
                    };
                    session.and(closed)
                }
                None => Ok(()),
            };
            let projection = std::mem::take(&mut *inner.projection.lock());
            drop(projection);
            let result = cleanup.and(outcome);
            let retired = inner.terminal.lock().replace(result);
            drop(retired);
            inner.policy.lock().settled();
        });
    }
    async fn settled(&self) -> Outcome {
        // Ended unset: the settlement was dropped before it recorded an outcome.
        self.closed.wait().await.map_err(|_| StreamError::Cancelled)?;
        self.terminal.lock().as_ref().cloned().ok_or(StreamError::OutcomeTaken)?
    }
    async fn exhausted(&self) -> Result<(), StreamError> {
        match self.settled().await {
            Ok(_) | Err(StreamError::OutcomeTaken) => Ok(()),
            Err(error) => Err(error),
        }
    }
    async fn pull(
        self: &Arc<Self>,
        consumer: u64,
        cursor_closed: Option<&CancellationToken>,
    ) -> Result<Option<Item>, StreamError> {
        let (view, _reading) = if cursor_closed.is_some() {
            (self.policy.lock().read_view(consumer)?, None)
        } else {
            let view = self.policy.lock().begin_read(consumer)?;
            (view, Some(Reading { inner: self.clone(), consumer }))
        };
        loop {
            if cursor_closed.is_some_and(CancellationToken::is_cancelled) {
                return Ok(None);
            }
            if self.closing.is_cancelled() {
                self.exhausted().await?;
                return Ok(None);
            }
            let mut input = self.source.lock().await;
            // A cancelled bridge waiter leaves its item pending for the next consumer. Check
            // under source ownership too: an older in-flight read may have just completed.
            let pending = self.projection.lock().retry(view, consumer);
            if pending.is_some() {
                return Ok(pending);
            }
            let Some(source) = input.as_mut() else {
                drop(input);
                self.exhausted().await?;
                return Ok(None);
            };
            let next = tokio::select! {
                biased;
                _ = closed_cursor(cursor_closed) => return Ok(None),
                () = self.closing.cancelled() => { drop(input); self.exhausted().await?; return Ok(None); },
                next = source.next() => next,
            };
            match next {
                Ok(Some(Message::Event(event))) => {
                    if matches!(view, View::Result)
                        && let lk_agents_abi::agent::run::StreamEvent::TextDelta {
                            message_id, ..
                        } = &event.event
                    {
                        self.accept_output(message_id, false);
                    }
                    let selected = self.projection.lock().select(event, view, consumer);
                    if selected.is_some() {
                        return Ok(selected);
                    }
                }
                Ok(Some(Message::Release(invocation_id))) => {
                    let messages = self.projection.lock().release();
                    if let Err(error) =
                        source.release(TextSessionDelivery { invocation_id, messages })
                    {
                        drop(input);
                        self.finish(Err(StreamError::Start(error)));
                        self.exhausted().await?;
                        return Ok(None);
                    }
                }
                Ok(Some(Message::Incomplete(pending))) => {
                    log::error!(target: lk_agents_abi::LOG_TARGET, (crate::telemetry::log_keys::THREAD_ID) = self.telemetry_thread().as_deref(), (crate::telemetry::log_keys::CHANNEL) = self.channel(); "the run's cleanup missed its deadline: {pending:?}");
                }
                other => {
                    drop(input);
                    let outcome = match other {
                        Ok(Some(Message::Terminal(outcome))) => Ok(outcome),
                        Err(error) => Err(StreamError::Provider(error)),
                        _ => Err(StreamError::Cancelled),
                    };
                    self.finish(outcome);
                    self.exhausted().await?;
                    return Ok(None);
                }
            }
        }
    }
    fn release(&self, consumer: u64) {
        self.policy.lock().release(consumer);
    }
}

async fn closed_cursor(closed: Option<&CancellationToken>) {
    match closed {
        Some(closed) => closed.cancelled().await,
        None => std::future::pending::<()>().await,
    }
}
struct Reading {
    inner: Arc<Inner>,
    consumer: u64,
}
impl Drop for Reading {
    fn drop(&mut self) {
        self.inner.policy.lock().end_read(self.consumer);
    }
}
impl Drop for RunStream {
    fn drop(&mut self) {
        self.0.finish(Err(StreamError::Cancelled));
    }
}

impl stream::RunStream for RunStream {
    type Env = ProcessEnv;
    type Events = Events;
    type Text = Text;
    fn new(env: &ProcessEnv) -> Self {
        let (settle, closed) = signal::once();
        Self(Arc::new(Inner {
            env: env.clone(),
            policy: Mutex::default(),
            projection: Mutex::default(),
            source: AsyncMutex::new(None),
            resources: OnceLock::new(),
            spawner: OnceLock::new(),
            usage: Mutex::default(),
            terminal: Mutex::default(),
            closing: CancellationToken::new(),
            settle: Mutex::new(Some(settle)),
            closed,
            tasks: Arc::default(),
            exact_outputs: Mutex::default(),
        }))
    }
    fn enter(&self) -> Result<(), StreamRefused> {
        self.0.policy.lock().enter()
    }
    fn events(&self) -> Result<Events, StreamRefused> {
        let consumer = self.0.policy.lock().claim(View::Events)?;
        Ok(Events(Cursor::new(self.0.clone(), consumer)))
    }
    fn text(&self, delta: bool) -> Result<Text, StreamRefused> {
        let consumer = self.0.policy.lock().claim(View::Text { delta })?;
        Ok(Text(Cursor::new(self.0.clone(), consumer)))
    }
    fn begin_result(&self) -> Result<u64, StreamRefused> {
        self.0.policy.lock().claim(View::Result)
    }
    fn end_result(&self, consumer: u64, hydrated: bool) {
        self.0.release(consumer);
        if hydrated {
            let retired = self.0.terminal.lock().take();
            drop(retired);
        }
    }
    fn result(&self, consumer: u64) -> BoxFuture<'static, Outcome> {
        let inner = self.0.clone();
        Box::pin(async move {
            inner.pull(consumer, None).await?;
            inner.settled().await
        })
    }
    fn cancel(&self) {
        self.0.finish(Err(StreamError::Cancelled));
    }
    fn aclose(&self) -> BoxFuture<'static, Result<(), StreamError>> {
        if !self.0.policy.lock().attached() {
            return Box::pin(async { Ok(()) });
        }
        self.0.finish(Err(StreamError::Cancelled));
        let inner = self.0.clone();
        Box::pin(async move {
            match inner.settled().await {
                Err(StreamError::Cancelled | StreamError::OutcomeTaken) | Ok(_) => Ok(()),
                Err(error) => Err(error),
            }
        })
    }
    fn rollback(&self) -> BoxFuture<'static, ()> {
        let thread = self.0.telemetry_thread();
        let channel = self.0.channel().map(str::to_owned);
        let closing = <Self as stream::RunStream>::aclose(self);
        Box::pin(async move {
            if let Err(error) = closing.await {
                log::warn!(target: lk_agents_abi::LOG_TARGET, (crate::telemetry::log_keys::THREAD_ID) = thread.as_deref(), (crate::telemetry::log_keys::CHANNEL) = channel.as_deref(); "the failed stream could not close: {error}");
            }
        })
    }
    fn done(&self) -> bool {
        self.0.policy.lock().done()
    }
    fn cancelled(&self) -> bool {
        matches!(&*self.0.terminal.lock(), Some(Err(StreamError::Cancelled)))
    }
    fn usage(&self) -> Usage {
        self.0.usage.lock().as_ref().map(signal::Cell::get).unwrap_or_default()
    }
}

// A cursor owns consumer admission even before its first `next()` is polled.

struct Cursor {
    inner: Arc<Inner>,
    consumer: u64,
    closed: CancellationToken,
}
impl Cursor {
    fn new(inner: Arc<Inner>, consumer: u64) -> Self {
        Self { inner, consumer, closed: CancellationToken::new() }
    }
    fn close(&self) {
        self.closed.cancel();
        self.inner.release(self.consumer);
        self.inner.fail_outputs();
    }
    fn begin_read(&self) -> Result<bool, StreamError> {
        if self.closed.is_cancelled() {
            return Ok(false);
        }
        self.inner.policy.lock().begin_read(self.consumer)?;
        Ok(true)
    }
    fn end_read(&self, accepted: bool) {
        let delivered = self.inner.projection.lock().acknowledge(self.consumer, accepted);
        if let Some(id) = delivered {
            self.inner.accept_output(&id, true);
        }
        self.inner.policy.lock().end_read(self.consumer);
    }
    fn close_idle(&self) -> Result<(), StreamError> {
        self.inner.policy.lock().close_cursor(self.consumer)?;
        self.closed.cancel();
        self.inner.fail_outputs();
        Ok(())
    }
    async fn next(&self) -> Result<Option<Item>, StreamError> {
        if self.closed.is_cancelled() {
            return Ok(None);
        }
        let item = self.inner.pull(self.consumer, Some(&self.closed)).await;
        if !matches!(item, Ok(Some(_))) {
            self.close();
        }
        item
    }
}
impl Drop for Cursor {
    fn drop(&mut self) {
        self.close();
    }
}
pub struct Events(Cursor);
pub struct Text(Cursor);
impl stream::StreamEvents for Events {
    fn begin_read(&self) -> Result<bool, StreamError> {
        self.0.begin_read()
    }
    fn end_read(&self, accepted: bool) {
        self.0.end_read(accepted);
    }
    async fn recv(&self) -> Result<Option<PresentedEvent>, StreamError> {
        match self.0.next().await? {
            Some(Item::Event(event)) => Ok(Some(*event)),
            _ => Ok(None),
        }
    }
    async fn aclose(&self) -> Result<(), StreamError> {
        self.0.close_idle()
    }
}
impl stream::StreamText for Text {
    fn begin_read(&self) -> Result<bool, StreamError> {
        self.0.begin_read()
    }
    fn end_read(&self, accepted: bool) {
        self.0.end_read(accepted);
    }
    async fn recv(&self) -> Result<Option<String>, StreamError> {
        match self.0.next().await? {
            Some(Item::Text(text)) => Ok(Some(text)),
            _ => Ok(None),
        }
    }
    async fn aclose(&self) -> Result<(), StreamError> {
        self.0.close_idle()
    }
}
