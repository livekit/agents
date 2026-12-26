use parking_lot::Mutex;
use std::sync::Arc;

use lk_agents_abi::agent::run::{AgentRunner, RunRequest, RunUpdate, SayOutcome};
use lk_agents_abi::agent::{AgentCallbacks, AgentDefinition, Invocation};
use lk_agents_abi::errors::Invalid;
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::resources::{LlmRef, ResourceId};
use lk_agents_abi::usage::Usage;
use lk_agents_abi::utils::stream::StreamOutput;
use lk_agents_abi::{ChatItem, Clock, Closed, Llm, Spawner, Ts, WallAnchor};
use lk_agents_core::tool_outcome::Mode;
use lk_agents_core::{Opening, RunInput};
use lk_agents_net::signal;
use tokio::sync::mpsc;

use super::{ActiveRun, Progress, RunSetup};
use crate::telemetry;
use lk_agents_abi::a2a::turn::RunRecording;
use lk_agents_net::env::ProcessEnv;

/// Updates the consumer may lag behind by before the run waits for it.
const UPDATE_QUEUE: usize = 16;

pub struct Runner {
    definition: AgentDefinition,
    llm: Arc<dyn Llm>,
    host: Arc<dyn AgentCallbacks>,
    clock: Arc<dyn Clock>,
    /// Each running invocation's progress port and usage, by invocation id; ended ones are pruned
    /// when the next one starts.
    running: Mutex<Vec<(String, Progress, signal::Cell<Usage>)>>,
    spawner: fn() -> Result<Arc<dyn Spawner>, lk_agents_net::env::ProcessError>,
    tracer: telemetry::Tracer,
}

impl AgentRunner for Runner {
    type Updates = Updates;
    type Stream = crate::run_stream::RunStream;
    type Resources = super::resources::RunResources;
    type Env = ProcessEnv;

    fn new(
        env: &ProcessEnv,
        definition: AgentDefinition,
        llm: Arc<dyn Llm>,
        host: Arc<dyn AgentCallbacks>,
    ) -> Result<Self, Invalid> {
        lk_agents_core::agent::validate(&definition).map_err(|e| Invalid(e.to_string()))?;
        Ok(Runner {
            definition,
            // what the model writes that is not for the person never reaches the run
            llm: lk_agents_inference::llm::model_text::ModelText::wrap(llm),
            host,
            clock: env.clock.clone(),
            running: Mutex::new(Vec::new()),
            spawner: env.spawner,
            tracer: env.tracer.clone(),
        })
    }

    fn run(&self, request: RunRequest) -> Result<Updates, Invalid> {
        self.start(request, None, &telemetry::Cx::NONE)
    }

    fn run_stream(
        &self,
        request: RunRequest,
        stream: Arc<Self::Stream>,
        resources: Arc<Self::Resources>,
        cx: telemetry::Cx,
    ) -> Result<(), Invalid> {
        // The run's entry: its thread and channel are decided here, and its log scope mirrors
        // them.
        let run = resources.run_cx(&cx);
        let scope = crate::net::task::LogScope::of(&run);
        crate::net::task::starting_in_log_scope(scope, || {
            stream.bind(resources, || {
                let invocation = request.invocation_id.clone();
                let updates = self.start(request, Some(stream.output()), &run)?;
                let usage = updates.run.usage();
                Ok(Box::new(crate::run_stream::input::Direct {
                    source: Box::new(updates),
                    usage,
                    agent: self.definition.name.clone(),
                    invocation,
                }))
            })
        })
    }

    fn usage(&self, invocation_id: &str) -> Result<Usage, Invalid> {
        let running = self.running.lock();
        let usage = running.iter().find(|(id, ..)| id == invocation_id).map(|(.., u)| u);
        let usage = usage.ok_or_else(|| Invalid(format!("no invocation {invocation_id}")))?;
        Ok(usage.get())
    }

    fn progress(
        &self,
        invocation_id: &str,
        operation: u64,
        message: String,
        silent: bool,
    ) -> lk_agents_abi::BoxFuture<'static, Result<(), ProviderError>> {
        self.port(invocation_id).map_or_else(
            |error| Box::pin(async move { Err(error) }) as _,
            |port| port.enqueue(operation, message, silent),
        )
    }
    fn say(
        &self,
        invocation_id: &str,
        operation: u64,
        message: String,
    ) -> Result<lk_agents_abi::BoxFuture<'static, SayOutcome>, ProviderError> {
        self.port(invocation_id)?.say(operation, message)
    }
}

impl Runner {
    fn port(&self, invocation: &str) -> Result<Progress, ProviderError> {
        self.running
            .lock()
            .iter()
            .find(|(id, ..)| id == invocation)
            .map(|(_, port, _)| port.clone())
            .ok_or_else(|| {
                lk_agents_abi::errors::HostError::new(format!(
                    "invocation {invocation} is not running"
                ))
                .into()
            })
    }
    fn start(
        &self,
        request: RunRequest,
        fallback: Option<super::output::Target>,
        run: &telemetry::Cx,
    ) -> Result<Updates, Invalid> {
        let target = request.output.clone().map(super::output::Target::Handler).or(fallback);
        let ChatItem::Message(mut message) = request.message else {
            return Err(Invalid("a run's message is a chat message".into()));
        };
        let spawner = (self.spawner)().map_err(|error| Invalid(error.to_string()))?;
        let execution_id = lk_agents_core::agent_run::execution::bind(
            &mut message,
            &request.history,
            request.execution_id.as_deref(),
            &request.invocation_id,
        );
        let input = RunInput {
            invocation_id: request.invocation_id.clone(),
            id_seed: telemetry::random_seed(),
            opening: Opening::Message(Box::new(message)),
            history: request.history,
            delegated: request.delegated,
            mode: Mode::Text,
            llm: Some(LlmRef { id: ResourceId(0), provider: self.llm.id() }),
            wall: WallAnchor::of(&*self.clock),
            cleanup_timeout: lk_agents_abi::HOST_TEARDOWN_TIMEOUT,
        };
        let parent = request.parent.and_then(telemetry::SpanContext::valid);
        let recording = request.output.as_ref().and_then(|port| port.start_recording(None));
        let mut cx = self.tracer.root().continuing(parent).in_request(run);
        if let Some(recording) = &recording {
            cx = recording.context(cx);
        }
        let span = telemetry::start(
            &cx,
            telemetry::AgentRun {
                operation: telemetry::GenAiOperation::InvokeAgent,
                agent_name: self.definition.name.clone(),
            },
        );
        let setup = RunSetup {
            input_answers: Default::default(),
            tools_host: request.tools_host,
            llm: self.llm.clone(),
            host: self.host.clone(),
            clock: self.clock.clone(),
            conn_options: request.conn_options,
            entry: Invocation {
                operation: 0,
                speech: None,
                invocation_id: request.invocation_id,
                agent_name: self.definition.name.clone(),
                execution_id: Some(execution_id),
                frame_id: None,
                history: input
                    .history
                    .iter()
                    .cloned()
                    .chain(input.opening.message().cloned().map(ChatItem::Message))
                    .collect(),
                function_call: None,
                approval: None,
                host_context: Some(request.host_context),
            },
        };
        let invocation_id = input.invocation_id.clone();
        let (handle, updates) = super::start_with_output(
            &spawner,
            self.definition.clone(),
            input,
            setup,
            span,
            UPDATE_QUEUE,
            target,
        )
        .map_err(|e| Invalid(e.to_string()))?;
        let mut running = self.running.lock();
        running.retain(|(_, progress, _)| !progress.ended());
        running.push((invocation_id, handle.progress(), handle.usage()));
        Ok(Updates { run: handle, updates, clock: self.clock.clone(), recording })
    }
}

/// One invocation's updates. Dropping it cancels the run; its work still settles.
pub struct Updates {
    recording: Option<Arc<dyn RunRecording>>,
    run: ActiveRun,
    updates: mpsc::Receiver<RunUpdate>,
    clock: Arc<dyn Clock>,
}

impl StreamOutput<RunUpdate> for Updates {
    /// A model failure stays with its terminal metadata until the public result is hydrated.
    fn next(&mut self) -> lk_agents_abi::BoxFuture<'_, Result<Option<RunUpdate>, ProviderError>> {
        Box::pin(async move {
            let update = self.updates.recv().await;
            if let Some(RunUpdate::Finished(settled)) = &update
                && let Some(recording) = self.recording.take()
            {
                recording.finish_run(&settled.result);
            }
            Ok(update)
        })
    }

    fn cancel_safe(&self) -> bool {
        true
    }

    /// Cancels the run and waits, until `deadline`, for its work to settle.
    fn close(mut self: Box<Self>, deadline: Ts) -> lk_agents_abi::BoxFuture<'static, Closed> {
        Box::pin(async move {
            self.run.cancel();
            let clock = self.clock.clone();
            Closed::bounded(&*clock, deadline, async move {
                while self.updates.recv().await.is_some() {}
            })
            .await
        })
    }
}
