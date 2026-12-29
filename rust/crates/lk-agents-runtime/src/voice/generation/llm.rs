use super::ReplyExecution;
use super::tools::ToolStep;
use crate::telemetry;
use crate::voice::session::SessionShared;
use crate::voice::speech_handle::SpeechHandle;
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::metrics::base::AgentMetrics;
use lk_agents_abi::utils::stream::Entry;
use lk_agents_abi::{ChatRequest, FunctionCall, LlmStream, ProviderId, StreamInput};
use lk_agents_core::lexer::Vocabulary;
use lk_agents_core::usage::ModelKind;
use lk_agents_voice::agent_session::DriverError;
use lk_agents_voice::events::SessionEvent;
use lk_agents_voice::generation::SpeechSegmentEvent;
pub(super) use lk_agents_voice::generation::machine::llm::LlmGenerationData;
use lk_agents_voice::generation::machine::llm::{LlmRead, before_read};
use lk_agents_voice::generation::{GenEvent, ReplySource};
use lk_agents_voice::trace::{FailureClass, GenerationStep, ProviderKind};
use lk_agents_voice::transcription::Visible;
use std::sync::Arc;
use tokio::sync::mpsc;

/// `_produce_segments`. The dispatched tools come back on every path, failure included.
pub(super) async fn produce_segments(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    ctx: &ReplyExecution,
    tx: mpsc::UnboundedSender<SpeechSegmentEvent>,
    speeches: &crate::voice::SpeechTasks,
) -> (Result<LlmGenerationData, DriverError>, ToolStep) {
    let mut tools = ToolStep::new(speeches.clone());
    match &ctx.plan.source {
        ReplySource::Llm | ReplySource::Realtime => {
            if let Some(action) = ctx.plan.guardrail.as_ref().filter(|a| !a.tool_calls.is_empty()) {
                tools.reply = lk_agents_voice::tool_executor::ToolFollowUp::Direct {
                    required: action.tool_choice.is_some(),
                };
                for (index, raw) in action.tool_calls.iter().enumerate() {
                    let call = mint_call(shared, &ctx.plan.message_id, index, raw);
                    tools.dispatch(shared, handle, ctx, call);
                }
                return (
                    Ok(LlmGenerationData::new(
                        shared.time.wall_secs(),
                        String::new(),
                        None,
                        ctx.vocab(shared),
                    )),
                    tools,
                );
            }
            let inference = LlmInference { shared, handle, ctx, tx: &tx, tools: &mut tools };
            let data = inference.run().await;
            return (data, tools);
        }
        ReplySource::Text(text) => {
            if !text.is_empty() {
                send_segment(&tx, text, &ctx.vocab(shared));
            }
        }
        // The caller's frames are the segment, with words or without.
        ReplySource::Audio { text, .. } => send_segment(&tx, text, &ctx.vocab(shared)),
        ReplySource::TextStream => forward_text_stream(handle, &tx, &ctx.vocab(shared)).await,
    }
    let vocab = ctx.vocab(shared);
    (Ok(LlmGenerationData::new(shared.time.wall_secs(), String::new(), None, vocab)), tools)
}

/// One whole segment. A closed receiver means the voice gave up; dropping the chunk is right.
fn send_segment(tx: &mpsc::UnboundedSender<SpeechSegmentEvent>, text: &str, vocab: &Vocabulary) {
    let _ = tx.send(SpeechSegmentEvent::Chunk(Visible::of(text, vocab)));
    let _ = tx.send(SpeechSegmentEvent::End);
}

/// The host's text stream, each chunk a segment. Taken off the host's handle: a second read finds
/// `None`. Read until the voice gives up or the speech is interrupted (`_tts_task` cancels its
/// forwarding).
async fn forward_text_stream(
    handle: &SpeechHandle,
    tx: &mpsc::UnboundedSender<SpeechSegmentEvent>,
    vocab: &Vocabulary,
) {
    let Some(mut rx) = handle.take_text_stream() else { return };
    loop {
        let stopped = async {
            tokio::select! {
                biased;
                () = handle.wait_for_interrupted() => {}
                () = tx.closed() => {}
            }
        };
        let Some(chunk) = until_stopped(stopped, rx.recv()).await.flatten() else {
            break;
        };
        if !chunk.is_empty() {
            send_segment(tx, &chunk, vocab);
        }
    }
}

/// The step's request with the agent's instructions rendered for it.
async fn chat_request(
    shared: &SessionShared,
    handle: &Arc<SpeechHandle>,
    ctx: &ReplyExecution,
) -> Result<ChatRequest, ProviderError> {
    let mut chat_ctx = ctx.plan.request.chat_ctx.clone();
    // The guide teaches the dialect the TTS speaks now: `update_options(model=..)` can change it.
    let markup = (ctx.resources.tts.as_ref())
        .map(|tts| lk_agents_abi::tts::markup::Markup::from_provider_key(&tts.markup_provider()));
    lk_agents_voice::generation::render_expressive(
        &mut chat_ctx,
        ctx.plan.request.expressive.as_deref(),
        markup,
    );
    // Rendered per request, so a tool's state change reaches the step after it.
    if let Some(dynamic) = &ctx.resources.dynamic_instructions {
        let rendered = dynamic.render(&ctx.turn_cx(shared), handle.object()).await;
        lk_agents_voice::generation::append_instructions(&mut chat_ctx, rendered)?;
    }
    if let Some(text) = ctx.plan.guardrail.as_ref().and_then(|a| a.instructions.as_ref()) {
        lk_agents_voice::generation::append_instructions(&mut chat_ctx, Ok(text.clone()))?;
    }
    Ok(base_request(shared, ctx, chat_ctx))
}

pub(super) fn base_request(
    shared: &SessionShared,
    ctx: &ReplyExecution,
    chat_ctx: lk_agents_abi::ChatContext,
) -> ChatRequest {
    ChatRequest {
        chat_ctx,
        tool_choice: ctx.plan.tool_choice.clone(),
        tools_host: ctx
            .plan
            .toolset
            .as_ref()
            .map_or_else(|| ctx.resources.toolset.host.clone(), |t| t.host.clone()),
        tools_host_extra: ctx.resources.tools_host_extra.clone(),
        // Already filtered by `plan_request` to the tools this step may call.
        tools: ctx.plan.request.tools.clone(),
        conn_options: shared.conn.llm.unwrap_or_default(),
        ..ChatRequest::default()
    }
}

/// One step's words and tool calls, retried per the request's budget while nothing was produced.
struct LlmInference<'a> {
    shared: &'a Arc<SessionShared>,
    handle: &'a Arc<SpeechHandle>,
    ctx: &'a ReplyExecution,
    tx: &'a mpsc::UnboundedSender<SpeechSegmentEvent>,
    tools: &'a mut ToolStep,
}

impl LlmInference<'_> {
    async fn run(mut self) -> Result<LlmGenerationData, DriverError> {
        let (shared, handle) = (self.shared, self.handle);
        // Held for the step: a mid-reply handoff must not swap the model under a live request.
        let llm = self.ctx.resources.llm.clone().ok_or(DriverError::Missing("llm"))?;
        let req = chat_request(shared, handle, self.ctx).await?;
        let node = LlmNodeTrace::start(shared, self.ctx.span, &req);
        let mut trace = telemetry::LlmTrace::start(node.cx(shared), llm.as_ref(), &req);
        let attempt = trace.attempt();
        let id = llm.id();
        let (label, metadata) = (id.label.clone(), Some(id.metadata()));
        let vocab = self.ctx.vocab(shared);
        let mut data = LlmGenerationData::new(shared.time.wall_secs(), label, metadata, vocab);
        let observer = give_up_observer(shared, handle, ProviderKind::Llm);
        // An open is still owned by nobody, so an interrupt drops it: the step has no words. The
        // request is announced in the open's first poll, so an open dropped unpolled requested
        // nothing.
        let mut requested = false;
        let open = async {
            self.announce_request(&req, id);
            requested = true;
            let clock = shared.time.clock();
            lk_agents_inference::llm::chat(llm.clone(), trace.cx(), &req, clock, Some(observer))
                .await
        };
        let opened = until_interrupted(handle, open).await;
        let ended = match opened {
            None if !requested => Ok(()),
            None => {
                self.request_finished(None);
                report_llm_metrics(&data, false, shared, handle);
                Ok(())
            }
            Some(Err(error)) => {
                self.request_finished(Some(&error));
                Err(error)
            }
            Some(Ok(stream)) => {
                // Owned before the first read: a cancelled reply still closes it.
                let mut stream = lk_agents_net::owned::Owned::stream(&shared.background(), stream);
                report_retries(shared, handle, ProviderKind::Llm, &mut stream);
                let ended = self.read_stream(&mut stream, &mut data, &mut trace).await;
                self.settle_attempt(stream, &data, ended).await
            }
        };
        trace.end_attempt(attempt, ended.as_ref().err());
        match ended {
            Ok(()) => {
                node.end(&trace, llm.as_ref(), None);
                trace.end(telemetry::LlmEnd {
                    interrupted: handle.interrupted(),
                    speech_id: Some(handle.speech_id()),
                });
                Ok(data)
            }
            Err(error) => {
                trace.fail(&error);
                node.end(&trace, llm.as_ref(), Some(&error));
                Err(DriverError::from(error))
            }
        }
    }

    /// Journals the request and reports its start.
    fn announce_request(&self, req: &ChatRequest, id: ProviderId) {
        let (shared, speech, step) = (self.shared, self.handle.id(), self.ctx.plan.step);
        shared.trace(GenerationStep::ChatRequested {
            speech,
            step,
            ctx_hash: lk_agents_voice::generation::stable_hash(&format!(
                "{:?}",
                req.chat_ctx.items
            )),
            tools: req.tools.iter().map(|t| t.name.clone()).collect(),
            instructions_hash: self.ctx.plan.request.instructions_hash,
            ctx_ids: req.chat_ctx.items.iter().map(|it| it.id().to_owned()).collect(),
            tool_choice: req.tool_choice.clone(),
        });
        shared.report(GenEvent::RequestStarted {
            speech,
            kind: ModelKind::Llm,
            provider: id.provider,
            model: id.model,
        });
    }

    fn request_finished(&self, error: Option<&ProviderError>) {
        let (speech, step) = (self.handle.id(), self.ctx.plan.step);
        let error = error.map(FailureClass::of);
        self.shared.report(GenEvent::LlmRequestFinished { speech, step, error });
    }

    /// A read attempt reported and its stream closed. A retried attempt produced nothing, so it
    /// dispatched no call.
    async fn settle_attempt(
        &self,
        stream: lk_agents_net::owned::Owned<LlmStream>,
        data: &LlmGenerationData,
        ended: Result<(), ProviderError>,
    ) -> Result<(), ProviderError> {
        self.request_finished(ended.as_ref().err());
        report_llm_metrics(data, ended.is_err(), self.shared, self.handle);
        close_until_interrupted(self.handle, stream.close()).await;
        ended
    }

    /// Split the raw text before markup, synthesis and history see it. The gate runs
    /// concurrently with the provider, so later sentences can be checked during playout.
    async fn read_stream(
        &mut self,
        stream: &mut LlmStream,
        data: &mut LlmGenerationData,
        trace: &mut telemetry::LlmTrace,
    ) -> Result<(), ProviderError> {
        let (shared, handle, tx, ctx) = (self.shared, self.handle, self.tx, self.ctx);
        let Some(guardrail) = &ctx.resources.guardrail else {
            return self.read_provider(stream, data, trace, None).await;
        };
        if !guardrail.checks_sentences() {
            return self.read_provider(stream, data, trace, None).await;
        }
        let (sink, input) = crate::voice::nodes::channel();
        let drain = crate::voice::guardrail::gate(
            guardrail.as_ref(),
            input,
            ctx,
            shared,
            handle.speech_id(),
            tx,
        );
        let result = until_interrupted(handle, async {
            tokio::pin!(drain);
            tokio::select! {
                biased;
                result = &mut drain => result,
                result = self.read_provider(stream, data, trace, Some(sink)) => {
                    let block = drain.await?;
                    result.map(|()| block)
                },
            }
        })
        .await;
        data.sentence_block = result.transpose()?.flatten();
        Ok(())
    }

    /// Tool calls are dispatched on arrival; the inference stream guards against replay.
    async fn read_provider(
        &mut self,
        stream: &mut LlmStream,
        data: &mut LlmGenerationData,
        trace: &mut telemetry::LlmTrace,
        gate: Option<crate::voice::nodes::ChannelSink<String>>,
    ) -> Result<(), ProviderError> {
        let (shared, handle, tx) = (self.shared, self.handle, self.tx);
        let mut calls = 0;
        let ended = loop {
            let read = before_read(handle.interrupted(), tx.is_closed(), stream.cancel_safe());
            let next = match read {
                LlmRead::End => break Ok(()),
                LlmRead::CancellableProvider => {
                    let polled =
                        until_stopped(tx.closed(), until_interrupted(handle, stream.next())).await;
                    let Some(next) = polled.flatten() else { break Ok(()) };
                    next
                }
                LlmRead::Provider => stream.next().await,
            };
            let chunk = match next {
                Ok(None) => break Ok(()),
                Err(error) => break Err(error),
                Ok(Some(chunk)) => chunk,
            };
            trace.observe(&chunk);
            for raw in chunk.delta.iter().flat_map(|delta| &delta.tool_calls) {
                let call = mint_call(shared, &self.ctx.plan.message_id, calls, raw);
                calls += 1;
                self.tools.dispatch(shared, handle, self.ctx, call);
            }
            let at = shared.time.now().as_secs_f64();
            let effects = data.chunk(&chunk, at, || shared.time.wall_secs());
            if let Some(gate) = &gate {
                if let Some(s) = chunk.delta.and_then(|d| d.content).filter(|s| !s.is_empty()) {
                    gate.send(Entry::Item(s)).await?;
                }
                if matches!(effects.last(), Some(SpeechSegmentEvent::End)) {
                    gate.send(Entry::Item(String::new())).await?;
                }
            } else {
                for effect in effects {
                    let _ = tx.send(effect);
                }
            }
        };
        for effect in data.finish_stream() {
            if let Some(gate) = &gate {
                if matches!(effect, SpeechSegmentEvent::End) {
                    gate.send(Entry::Item(String::new())).await?;
                }
            } else {
                let _ = tx.send(effect);
            }
        }
        ended
    }
}

fn report_llm_metrics(
    data: &LlmGenerationData,
    failed: bool,
    shared: &SessionShared,
    handle: &SpeechHandle,
) {
    let (now, cut) = (shared.time.wall_secs(), handle.interrupted());
    if let Some(record) = data.collect_metrics(failed, now, cut, handle.speech_id()) {
        report_metrics(shared, handle, AgentMetrics::Llm(record));
    }
}

/// The reply's `index`th call, `{message}/fnc_{index}` as `AgentRun` and v1 name it: the shared
/// prefix keeps a reply's words and calls in one assistant message.
fn mint_call(
    shared: &Arc<SessionShared>,
    message_id: &str,
    index: usize,
    raw: &lk_agents_abi::FunctionToolCall,
) -> FunctionCall {
    FunctionCall {
        id: format!("{message_id}/fnc_{index}"),
        call_id: raw.call_id.clone(),
        arguments: raw.arguments.clone(),
        name: raw.name.clone(),
        created_at: shared.time.wall(),
        extra: raw.extra.clone().unwrap_or_default(),
        group_id: None,
    }
}

/// The request gave up: the session's unrecoverable error. Its retries reach the session through
/// [`report_retries`].
pub(super) fn give_up_observer(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    leg: ProviderKind,
) -> lk_agents_inference::retry::Observer {
    let (shared, handle) = (shared.clone(), handle.clone());
    Arc::new(move |error, retry, _| {
        if retry.is_none() {
            shared.report(GenEvent::ProviderFailed {
                speech: handle.id(),
                leg,
                recoverable: false,
                error: Box::new(error.clone()),
            });
        }
    })
}

/// Every retry of a leg's stream, its own or a voice's that retries its sentences itself, is the
/// session's recoverable error and a retry the journal waits out, whichever reply opened it.
pub(super) fn report_retries<T>(
    shared: &Arc<SessionShared>,
    handle: &SpeechHandle,
    leg: ProviderKind,
    source: &mut Box<dyn lk_agents_abi::ProviderStream<T>>,
) {
    let (on, speech) = (Arc::clone(shared), handle.id());
    source.report_retries(Arc::new(move |error, attempt, wait| {
        on.report(GenEvent::ProviderFailed {
            speech,
            leg,
            recoverable: true,
            error: Box::new(error),
        });
        let at = on.time.now().saturating_add(wait);
        on.trace(GenerationStep::RetryArmed { speech, leg, attempt, at });
    }));
}

/// A reply's stream closed, or left to close as the session's cleanup once the reply is
/// interrupted. A failed close was logged by the stream; one that ran out of time is reported here.
pub(crate) async fn close_until_interrupted(
    handle: &SpeechHandle,
    closing: lk_agents_net::owned::Closing,
) {
    if until_interrupted(handle, closing).await == Some(lk_agents_abi::Closed::TimedOut) {
        log::warn!(target: lk_agents_abi::LOG_TARGET, "a reply's provider stream did not close in time");
    }
}

pub(crate) async fn until_interrupted<T>(
    handle: &SpeechHandle,
    fut: impl std::future::Future<Output = T>,
) -> Option<T> {
    until_stopped(handle.wait_for_interrupted(), fut).await
}

/// Cancellation-safe waits only: finishing or dropping this future joins no host operation.
async fn until_stopped<T>(
    stopped: impl std::future::Future<Output = ()>,
    work: impl std::future::Future<Output = T>,
) -> Option<T> {
    use std::future::poll_fn;
    use std::task::Poll;
    let (mut stopped, mut work) = (std::pin::pin!(stopped), std::pin::pin!(work));
    poll_fn(|cx| {
        if stopped.as_mut().poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        work.as_mut().poll(cx).map(Some)
    })
    .await
}

pub(super) fn report_metrics(shared: &SessionShared, handle: &SpeechHandle, record: AgentMetrics) {
    let ev = SessionEvent::MetricsCollected {
        metrics: Box::new(record),
        speech: Some(handle.id()),
        counted: false,
    };
    shared.report(GenEvent::Emit(Box::new(ev)));
}

/// A step's `llm_node`, under the speech's `agent_turn`: the context sent, the tools offered, and
/// the response with its time to first token measured from the node's start. The model and
/// provider are its request's: the LLM's labels only its time to first token measurement.
struct LlmNodeTrace {
    span: Option<telemetry::ScopedSpan<telemetry::LlmNode>>,
    started: u64,
}

impl LlmNodeTrace {
    fn start(
        shared: &SessionShared,
        turn: Option<telemetry::SpanContext>,
        req: &ChatRequest,
    ) -> Self {
        let span = turn.map(|turn| {
            let (provider, function): (Vec<_>, Vec<_>) =
                req.tools.iter().partition(|tool| tool.provider_tool.is_some());
            let names = |tools: Vec<&lk_agents_abi::ToolSpec>| {
                tools.into_iter().map(|tool| tool.name.clone()).collect()
            };
            telemetry::start(
                &shared.trace.clone().under::<telemetry::AgentTurn>(turn),
                telemetry::LlmNode {
                    chat_ctx: telemetry::Content(telemetry::Json(telemetry::gen_ai::chat_ctx(
                        &req.chat_ctx.items,
                        &lk_agents_abi::ToDictOptions {
                            exclude_metrics: true,
                            ..Default::default()
                        },
                    ))),
                    function_tools: names(function),
                    provider_tools: names(provider),
                    tool_sets: Vec::new(),
                },
            )
        });
        LlmNodeTrace { span, started: shared.tracer.now_nanos() }
    }

    /// What the request runs under: the node, or the session outside a turn.
    fn cx<'a>(&'a self, shared: &'a SessionShared) -> &'a telemetry::Cx {
        self.span.as_ref().map_or(&shared.trace, |span| span.cx())
    }

    fn end(
        self,
        trace: &telemetry::LlmTrace,
        llm: &dyn lk_agents_abi::Llm,
        failed: Option<&ProviderError>,
    ) {
        let Some(span) = self.span else { return };
        let (text, calls) = (trace.text(), trace.calls());
        let ttft = trace.first_chunk_at().map(|at| at.saturating_sub(self.started) as f64 / 1e9);
        if let Some(ttft) = ttft {
            let model = telemetry::model_labels(&llm.id());
            telemetry::measure(span.cx(), &telemetry::TurnLlmTtft { model }, ttft);
        }
        let end = telemetry::LlmNodeEnd {
            response_text: telemetry::Content(text.to_owned()),
            function_calls: telemetry::Content(telemetry::Json(calls.to_vec())),
            ttft: telemetry::Measured(ttft.map(telemetry::Seconds)),
        };
        match failed {
            Some(error) => {
                telemetry::end(span, telemetry::Failed { end, error });
            }
            None => {
                telemetry::end(span, end);
            }
        }
    }
}
