use std::sync::Arc;
use std::time::UNIX_EPOCH;

use lk_agents_abi::delegation::routing::{CallRoute, CallRoutingRequest};
use lk_agents_abi::errors::{ApiError, ProviderError};
use lk_agents_abi::usage::Usage;
use lk_agents_abi::{
    ApiConnectOptions, ChatContext, ChatMessage, ChatRequest, Llm, Role, ToolChoice,
};
use lk_agents_core::delegation::remote::routing;
use lk_agents_core::usage::{Ledger, Measurement, ModelKind};
use lk_agents_net::owned::{Background, Owned};

use crate::telemetry;

#[cfg(test)]
#[path = "call_tests.rs"]
mod tests;

/// Classify the proposed tool call with the separately configured routing model. Provider
/// retries use its existing connection policy; the native owner validates the final verdict.
pub async fn classify(
    llm: Arc<dyn Llm>,
    background: &Background,
    cx: &telemetry::Cx,
    input: CallRoutingRequest,
    options: Option<ApiConnectOptions>,
) -> (Result<CallRoute, ProviderError>, Usage) {
    let request = ChatRequest {
        chat_ctx: ChatContext::new(vec![
            ChatMessage::text(
                "lk.call_routing.system",
                Role::System,
                routing::INSTRUCTIONS,
                UNIX_EPOCH,
            )
            .into(),
            ChatMessage::text(
                "lk.call_routing.input",
                Role::User,
                routing::prompt(&input),
                UNIX_EPOCH,
            )
            .into(),
        ]),
        tools: vec![routing::tool()],
        tool_choice: Some(ToolChoice::Named(routing::TOOL.into())),
        parallel_tool_calls: Some(false),
        conn_options: options,
        extra: Some(crate::evals::prompts::request_extra(&llm.model())),
        ..Default::default()
    };
    let mut ledger = Ledger::default();
    ledger.start(0, ModelKind::Llm, &llm.label(), &llm.model());
    let mut trace = telemetry::LlmTrace::start(cx, llm.as_ref(), &request);
    let attempt = trace.attempt();
    let result = match crate::llm::chat(llm, trace.cx(), &request, background.clock.clone(), None)
        .await
    {
        Ok(stream) => {
            let mut stream = Owned::stream(background, stream);
            let mut arguments = None;
            let read = async {
                while let Some(chunk) = stream.next().await? {
                    trace.observe(&chunk);
                    if let Some(usage) = &chunk.usage {
                        ledger.report(0, Measurement::from(usage.as_ref()));
                    }
                    for call in chunk.delta.into_iter().flat_map(|delta| delta.tool_calls) {
                        if call.name != routing::TOOL || arguments.is_some() {
                            return Err(ApiError::protocol(
                                "call routing requires exactly one routing verdict",
                                call.name,
                            )
                            .into());
                        }
                        arguments = Some(call.arguments);
                    }
                }
                Ok::<_, ProviderError>(())
            }
            .await;
            ledger.finish(0, read.is_ok());
            if stream.close().await == lk_agents_abi::Closed::TimedOut {
                log::error!(target: lk_agents_abi::LOG_TARGET, "call routing model stream cleanup incomplete");
            }
            read.and_then(|()| {
                let arguments = arguments
                    .ok_or_else(|| ApiError::protocol("call routing returned no verdict", ""))?;
                routing::parse(&arguments, &input).map_err(|error| {
                    let error = ApiError::protocol(error.to_string(), arguments);
                    error.log_detail();
                    error.into()
                })
            })
        }
        Err(error) => {
            ledger.finish(0, false);
            Err(error)
        }
    };
    trace.end_attempt(attempt, result.as_ref().err());
    if let Err(error) = &result {
        trace.fail(error);
    }
    trace.end(Default::default());
    log_answer(&input, &result);
    (result, ledger.snapshot())
}

/// Task ids, states and held-answer counts only: the words of the conversation stay out of logs.
fn log_answer(input: &CallRoutingRequest, answer: &Result<CallRoute, ProviderError>) {
    let selected = input.selected_task.as_ref().map(|task| task.task_id.as_str());
    let tasks: Vec<_> = input
        .candidates
        .iter()
        .map(|task| (task.task.task_id.as_str(), &task.state, task.responses.len()))
        .collect();
    match answer {
        // Neither sends the call: its tool fails instead.
        Err(error) => {
            log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error;
            "call routing failed; selected task {selected:?} of {tasks:?}")
        }
        Ok(CallRoute::Unclear) => log::warn!(target: lk_agents_abi::LOG_TARGET,
            "call routing: unclear; selected task {selected:?} of {tasks:?}"),
        Ok(route) => log::debug!(target: lk_agents_abi::LOG_TARGET,
            "call routing: {route:?}; selected task {selected:?} of {tasks:?}"),
    }
}
