use crate::persistence::context::store::ContextStore;
use lk_agents_abi::agent::resources::{BindingCleanup, ContextHydration, ResourceError};
use lk_agents_abi::llm::toolsets::{ToolsetGroup as _, ToolsetHooks};
use lk_agents_abi::storage::Storage as _;
use lk_agents_abi::storage::context::ContextActivation as _;
use lk_agents_abi::{BoxFuture, errors::HostError};
use lk_agents_core::resource_lifecycle::{CloseOwner, OwnerLifecycle, StartOwner, StoragePlan};
use lk_agents_net::{env::ProcessEnv, signal, task::TaskSet};
use lk_agents_storage::storage::Namespace;
use parking_lot::Mutex;
use std::sync::{Arc, OnceLock};

type Outcome = Result<(), ResourceError>;
type Reply = signal::Cell<Option<Outcome>>;
type Settle = signal::Producer<Option<Outcome>>;

#[cfg(test)]
#[path = "resources_tests.rs"]
mod tests;

pub struct RunResources(Arc<Inner>);

struct Inner {
    env: ProcessEnv,
    lifecycle: Mutex<OwnerLifecycle>,
    plan: StoragePlan,
    inputs: Mutex<Option<Inputs>>,
    opened: OnceLock<Opened>,
    toolsets: crate::toolsets::group::Group,
    hydration: Mutex<Hydration>,
    tasks: Arc<TaskSet>,
    closing: tokio_util::sync::CancellationToken,
    /// The opening and closing writers, taken once by the task that settles them: its end, however
    /// it ends, ends every wait.
    settle: Mutex<Option<(Settle, Settle)>>,
    started: Reply,
    closed: Reply,
}

struct Inputs {
    namespace: Option<Arc<Namespace>>,
    thread_id: Option<String>,
    activation: Option<ContextStore>,
    partition_key: String,
}

#[derive(Default)]
struct Opened {
    // Retain partial acquisition before the next fallible operation.
    namespace: Option<Arc<Namespace>>,
    thread_id: Option<String>,
    activation: Option<ContextStore>,
}

#[derive(Default)]
struct Hydration {
    closed: bool,
    views: Vec<Arc<dyn ContextHydration>>,
    bindings: Vec<Arc<dyn BindingCleanup>>,
}

fn text_channel(channel: Option<&str>) -> &str {
    channel.unwrap_or(crate::telemetry::CHAT_CHANNEL)
}

impl Inner {
    fn resolved_thread(&self) -> Option<&str> {
        self.opened.get()?.activation.as_ref()?.resolved_thread()
    }

    async fn acquire(&self) -> Outcome {
        let inputs = self.inputs.lock().take().ok_or(ResourceError::Closed)?;
        let mut acquired = Opened::default();
        let result = async {
            acquired.namespace = inputs.namespace;
            acquired.thread_id = inputs.thread_id;
            acquired.activation = Some(match inputs.activation {
                Some(activation) => activation,
                None => match acquired.namespace.as_ref().zip(acquired.thread_id.clone()) {
                    Some((namespace, thread_id)) => {
                        let storage = namespace.storage().await?;
                        let cx = namespace.cx();
                        ContextStore::bound(storage, thread_id, inputs.partition_key, cx).await?
                    }
                    None => ContextStore::new(Vec::new(), None, false)?,
                },
            });
            let bound = !self.hydration.lock().bindings.is_empty();
            if bound {
                acquired
                    .activation
                    .as_ref()
                    .expect("activation was installed")
                    .begin_session()
                    .await?;
            }
            Ok(())
        }
        .await;
        // Even a failed context open retains the temporary namespace for cleanup.
        let _ = self.opened.set(acquired);
        result
    }

    async fn cleanup(&self) -> Outcome {
        // Toolset callbacks may still use their thread/context while closing.
        let mut result = self.toolsets.aclose().await.map_err(ResourceError::Host);
        if let Some(opened) = self.opened.get() {
            if let Some(activation) = &opened.activation {
                let session =
                    activation.finish_session(false).await.map_err(ResourceError::Storage);
                result = result.and(session);
            }
            if self.plan.own_activation
                && let Some(activation) = &opened.activation
            {
                activation.close();
            }
            self.release_hydration();
            if self.plan.own_namespace
                && let Some(namespace) = &opened.namespace
            {
                namespace.aclose().await;
            }
        } else {
            self.release_hydration();
        }
        let retired = self.inputs.lock().take();
        drop(retired);
        result
    }

    fn release_hydration(&self) {
        let (views, bindings) = {
            let mut hydration = self.hydration.lock();
            hydration.closed = true;
            (std::mem::take(&mut hydration.views), std::mem::take(&mut hydration.bindings))
        };
        for binding in bindings {
            if let Err(error) = binding.release() {
                log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the session binding could not release");
            }
        }
        for view in views {
            if let Err(error) = view.release() {
                log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the run's context hydration could not release");
            }
        }
    }

    async fn run(self: Arc<Self>, started: Settle, closed: Settle) {
        let result = if self.closing.is_cancelled() {
            Err(ResourceError::Cancelled)
        } else {
            self.acquire().await
        };
        // Toolsets open before run_stream. Use the channel inherited from the opening call.
        let caller = crate::net::task::log_scope().unwrap_or_default();
        let scope = crate::net::task::LogScope {
            channel: Some(Arc::from(text_channel(caller.channel.as_deref()))),
            ..crate::net::task::LogScope::new(self.resolved_thread(), None)
        };
        crate::net::task::in_log_scope(scope, self.serve(result, started, closed)).await
    }

    async fn serve(&self, mut result: Outcome, started: Settle, closed: Settle) {
        let mut started = Some(started);
        if result.is_ok() {
            if self.closing.is_cancelled() {
                result = Err(ResourceError::Cancelled);
            } else {
                result = tokio::select! {
                    biased;
                    () = self.closing.cancelled() => Err(ResourceError::Cancelled),
                    result = self.toolsets.start() => result.map_err(ResourceError::Host),
                };
            }
        }
        if result.is_ok() {
            if let Some(started) = started.take() {
                started.resolve(Ok(()));
            }
            self.closing.cancelled().await;
        } else {
            let _ = self.lifecycle.lock().close();
            self.closing.cancel();
        }
        let cleanup = self.cleanup().await;
        if let Some(started) = started {
            // Startup reports its original failure only after partial acquisition settles.
            started.resolve(result);
        }
        closed.resolve(cleanup);
    }

    fn request_close(self: &Arc<Self>) {
        let action = self.lifecycle.lock().close();
        self.closing.cancel();
        if let CloseOwner::Close { wait_start: false } = action {
            let Some((started, closed)) = self.settle.lock().take() else { return };
            drop(started);
            match (self.env.spawner)() {
                Ok(spawner) => {
                    let inner = self.clone();
                    let close = async move { inner.cleanup().await };
                    self.tasks.spawn_settling(
                        &*spawner,
                        "unopened run resources close",
                        closed,
                        close,
                    );
                }
                Err(error) => closed.resolve(Err(HostError::new(error.to_string()).into())),
            }
        }
    }

    fn ready(&self) -> Result<&Opened, ResourceError> {
        if self.started.with(|started| matches!(started, Some(Ok(())))) {
            self.opened.get().ok_or(ResourceError::NotReady)
        } else {
            Err(ResourceError::NotReady)
        }
    }
}

impl Drop for RunResources {
    fn drop(&mut self) {
        self.0.request_close();
    }
}

impl RunResources {
    pub(crate) async fn settle_session(&self, success: bool) -> Outcome {
        if let Some(activation) = self.0.opened.get().and_then(|opened| opened.activation.as_ref())
        {
            activation.finish_session(success).await?;
        }
        Ok(())
    }
}

struct OpeningWait {
    inner: Arc<Inner>,
    armed: bool,
}
impl OpeningWait {
    fn disarm(&mut self) {
        self.armed = false;
    }
}
impl Drop for OpeningWait {
    fn drop(&mut self) {
        if self.armed {
            self.inner.request_close();
        }
    }
}

async fn wait(reply: &Reply) -> Outcome {
    reply.wait().await.unwrap_or(Err(ResourceError::Closed))
}

impl RunResources {
    /// The thread and channel of a run on these resources that `caller` starts, and nothing
    /// else of the caller. The thread is the one their storage resolved, else the caller's: a
    /// run on a store bound to another thread reports that thread, and a thread handle with no
    /// opened partition resolves none. The channel is the caller's; a run no request started
    /// is on the chat channel.
    pub(crate) fn run_cx(&self, caller: &crate::telemetry::Cx) -> crate::telemetry::Cx {
        crate::telemetry::Cx::NONE
            .with_thread(self.0.resolved_thread().or(caller.thread()))
            .with_channel(Some(text_channel(caller.channel())))
    }
}

impl lk_agents_abi::agent::resources::RunResources for RunResources {
    type Env = ProcessEnv;
    type Namespace = Namespace;
    type Activation = ContextStore;

    fn new(
        env: &ProcessEnv,
        namespace: Option<Arc<Namespace>>,
        thread_id: Option<String>,
        activation: Option<ContextStore>,
        partition_key: String,
        toolsets: Vec<Arc<dyn ToolsetHooks>>,
    ) -> Result<Self, ResourceError> {
        let plan = StoragePlan::new(namespace.is_some(), thread_id.is_some(), activation.is_some())
            .ok_or(ResourceError::ThreadStorage)?;
        let ((started_tx, started), (closed_tx, closed)) = (signal::once(), signal::once());
        Ok(Self(Arc::new(Inner {
            env: env.clone(),
            lifecycle: Mutex::default(),
            plan,
            inputs: Mutex::new(Some(Inputs { namespace, thread_id, activation, partition_key })),
            opened: OnceLock::new(),
            toolsets: crate::toolsets::group::Group::new(env, toolsets),
            hydration: Mutex::default(),
            tasks: Arc::default(),
            closing: tokio_util::sync::CancellationToken::new(),
            settle: Mutex::new(Some((started_tx, closed_tx))),
            started,
            closed,
        })))
    }

    fn open(&self) -> Result<BoxFuture<'static, Outcome>, ResourceError> {
        let spawner = (self.0.env.spawner)().map_err(|e| HostError::new(e.to_string()))?;
        let action = self.0.lifecycle.lock().start();
        match action {
            StartOwner::Closed => return Err(ResourceError::Closed),
            StartOwner::Join => {}
            StartOwner::Start => {
                let (started, closed) = self.0.settle.lock().take().expect("started once");
                let inner = self.0.clone();
                self.0.tasks.spawn(&*spawner, "text run resources", inner.run(started, closed));
            }
        }
        let mut guard = OpeningWait { inner: self.0.clone(), armed: true };
        Ok(Box::pin(async move {
            let result = wait(&guard.inner.started).await;
            guard.disarm();
            result
        }))
    }

    fn namespace(&self) -> Result<Option<Arc<Namespace>>, ResourceError> {
        Ok(self.0.ready()?.namespace.clone())
    }
    fn thread_id(&self) -> Result<Option<String>, ResourceError> {
        Ok(self.0.ready()?.thread_id.clone())
    }
    fn activation(&self) -> Result<ContextStore, ResourceError> {
        self.0.ready()?.activation.clone().ok_or(ResourceError::NotReady)
    }
    fn closed(&self) -> bool {
        self.0.closed.ended()
    }
    fn retain_hydration(&self, view: Arc<dyn ContextHydration>) {
        if !self.0.plan.own_activation {
            return;
        }
        let retired = {
            let mut hydration = self.0.hydration.lock();
            if hydration.closed {
                Some(view)
            } else {
                hydration.views.push(view);
                None
            }
        };
        if let Some(view) = retired
            && let Err(error) = view.release()
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the run's context hydration could not release");
        }
    }

    fn retain_binding(&self, view: Arc<dyn BindingCleanup>) {
        let retired = {
            let mut hydration = self.0.hydration.lock();
            if hydration.closed {
                Some(view)
            } else {
                hydration.bindings.push(view);
                None
            }
        };
        if let Some(view) = retired
            && let Err(error) = view.release()
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the session binding could not release");
        }
    }

    fn aclose(&self) -> BoxFuture<'static, Outcome> {
        self.0.request_close();
        let inner = self.0.clone();
        Box::pin(async move { wait(&inner.closed).await })
    }
    fn rollback(&self) -> BoxFuture<'static, ()> {
        let closed = self.aclose();
        Box::pin(async move {
            if let Err(error) = closed.await {
                log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "the failed run's resources could not close");
            }
        })
    }
}
