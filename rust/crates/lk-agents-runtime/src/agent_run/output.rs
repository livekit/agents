use super::*;
use lk_agents_abi::a2a::turn::HandlerPort;
use lk_agents_abi::agent::run::SayOutcome;
use lk_agents_abi::{BoxFuture, ChatMessage, SpawnerExt as _};
use lk_agents_net::task::ScopedTask;

#[derive(Clone)]
pub(crate) enum Target {
    Handler(Arc<dyn HandlerPort>),
    Delegate {
        host: Arc<dyn lk_agents_abi::a2a::remote::DelegationHost>,
        cx: Box<telemetry::Cx>,
        context: lk_agents_abi::invoke::CallContext,
    },
    Stream(crate::run_stream::Output),
}
impl Target {
    pub(super) fn is_stream(&self) -> bool {
        matches!(self, Self::Stream(_))
    }
    /// The closing of the endpoint turn the run belongs to.
    pub(super) fn closing(&self) -> Option<Arc<dyn lk_agents_abi::invoke::Cancellation>> {
        match self {
            Self::Handler(port) => port.closing(),
            Self::Delegate { .. } | Self::Stream(_) => None,
        }
    }
    /// Registers receipt ownership synchronously before the following text event can be read.
    fn prepare(&self, message: ChatMessage) -> BoxFuture<'static, SayOutcome> {
        match self {
            Self::Handler(port) => port.say(message),
            Self::Stream(output) => output.prepare(message),
            // This hop's boundary is the parent's admission of its own owned exact output.
            Self::Delegate { host, cx, context } => {
                let (host, cx, context) = (host.clone(), cx.clone(), context.clone());
                let text = message.raw_text_content().unwrap_or_default();
                Box::pin(async move {
                    match host.say(&cx, &context, text, Default::default()).await {
                        Ok(()) => SayOutcome::Delivered,
                        Err(_) => SayOutcome::Failed,
                    }
                })
            }
        }
    }
    /// Keeps a run's work with the endpoint turn whose handler started it: a tool that ignores
    /// its cancel outlives the handler's call. A live endpoint retains only its session.
    pub(crate) fn retain(
        &self,
        driving: Arc<TaskSet>,
        spawner: &Arc<dyn Spawner>,
        clock: Arc<dyn Clock>,
    ) {
        let Self::Handler(port) = self else { return };
        if port.inbox_policy() == lk_agents_abi::a2a::options::Policy::Live {
            return;
        }
        port.retain_run(spawner.spawn(async move {
            driving.wait_empty(&*clock, None).await;
        }));
    }
    pub(crate) async fn progress(&self, text: String, silent: bool) {
        if let Self::Handler(port) = self {
            port.progress_with_policy(text, !silent).await;
        }
    }
}

pub(super) enum Pending {
    Admitted(super::progress::Receipt),
    Delivering {
        receipt: super::progress::Receipt,
        result: signal::Cell<Option<SayOutcome>>,
        task: Option<ScopedTask>,
    },
    Delivered {
        receipt: super::progress::Receipt,
        _task: Option<ScopedTask>,
    },
}

impl Execution {
    pub(super) fn deliver_output(
        &mut self,
        output: lk_agents_core::agent_run::ToolOutputId,
        message: ChatMessage,
    ) {
        let Some(Pending::Admitted(receipt)) = self.tool_outputs.remove(&output) else {
            return;
        };
        let future = match &self.output {
            Some(target) => target.prepare(message),
            None => Box::pin(async { SayOutcome::Failed }),
        };
        let (done, result) = signal::once();
        let task = self.progress.spawn_output(done, future);
        // A refused spawn drops its producer. The same death input clears core ownership;
        // it cannot leave a pending source checkpoint merely because no task was admitted.
        self.tool_outputs.insert(output, Pending::Delivering { receipt, result, task });
    }
    pub(super) fn settle_output(
        &mut self,
        output: lk_agents_core::agent_run::ToolOutputId,
        outcome: SayOutcome,
    ) {
        let Some(pending) = self.tool_outputs.remove(&output) else {
            return;
        };
        let receipt = match pending {
            Pending::Admitted(receipt)
            | Pending::Delivering { receipt, .. }
            | Pending::Delivered { receipt, .. } => receipt,
        };
        receipt.finish(Ok(outcome));
    }
    /// Both the host invoker and exact subwork report death to their existing driver. A closing
    /// turn cuts the callbacks that were only asked to stop.
    pub(crate) async fn settled(&mut self) -> Option<AgentRunEvent> {
        let closing = self.output.as_ref().and_then(Target::closing);
        let closing = closing.filter(|_| !self.asked.is_empty());
        tokio::select! {
            biased;
            (output, outcome) = delivered(&self.tool_outputs) => {
                let pending = self.tool_outputs.remove(&output).expect("selected owned output");
                let Pending::Delivering { receipt, task, .. } = pending else { unreachable!("selected delivering output") };
                self.tool_outputs.insert(output, Pending::Delivered { receipt, _task: task });
                Some(AgentRunEvent::ToolOutputDelivered { output, outcome })
            }
            () = async {
                match &closing {
                    Some(closing) => closing.cancelled().await,
                    None => std::future::pending().await,
                }
            } => {
                for work in std::mem::take(&mut self.asked) {
                    self.cancel(work);
                }
                None
            }
            _ = self.invoker.settled() => None,
        }
    }
}
async fn delivered(
    outputs: &BTreeMap<lk_agents_core::agent_run::ToolOutputId, Pending>,
) -> (lk_agents_core::agent_run::ToolOutputId, SayOutcome) {
    let futures: Vec<_> = outputs
        .iter()
        .filter_map(|(id, pending)| {
            let Pending::Delivering { result, .. } = pending else {
                return None;
            };
            // A delivery task lost before settling lost its output.
            Some(Box::pin(async move { (*id, result.wait().await.unwrap_or(SayOutcome::Failed)) }))
        })
        .collect();
    if futures.is_empty() {
        std::future::pending().await
    } else {
        futures_util::future::select_all(futures).await.0
    }
}
