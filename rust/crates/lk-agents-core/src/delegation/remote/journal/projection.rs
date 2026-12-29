use super::{RemoteError, conflict, invalid};
use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::delegation::remote::*;
use lk_agents_abi::session::InputRequestState;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn response(
    state: &mut RemoteAgentState,
    request_id: &str,
    request: &RemoteRequestState,
    response: A2AResponse,
) -> Result<Option<RemoteTaskRef>, RemoteError> {
    use a2a::jsonrpc::methods;
    let event = match (request.method.as_str(), response) {
        (methods::SEND_MESSAGE, A2AResponse::Send(a2a::SendMessageResponse::Task(task))) => {
            a2a::StreamResponse::Task(task)
        }
        (methods::SEND_MESSAGE, A2AResponse::Send(a2a::SendMessageResponse::Message(message))) => {
            a2a::StreamResponse::Message(message)
        }
        (
            methods::SEND_STREAMING_MESSAGE | methods::SUBSCRIBE_TO_TASK,
            A2AResponse::Stream(event),
        ) => event,
        (methods::GET_TASK | methods::CANCEL_TASK, A2AResponse::Task(task)) => {
            a2a::StreamResponse::Task(task)
        }
        (methods::LIST_TASKS, A2AResponse::List(list)) => {
            for observed in list.tasks {
                task(state, observed, true, Some(request_id))?;
            }
            return Ok(None);
        }
        _ => return Err(invalid("the response shape does not match its SDK operation")),
    };
    let reference = match &event {
        a2a::StreamResponse::Message(message) => message.task_id.as_ref().and_then(|id| {
            let context_id = message
                .context_id
                .clone()
                .or_else(|| state.tasks.get(id).map(|task| task.task.context_id.clone()))
                .or_else(|| {
                    request
                        .task
                        .as_ref()
                        .filter(|task| &task.task_id == id)
                        .map(|task| task.context_id.clone())
                })?;
            Some(RemoteTaskRef { task_id: id.clone(), context_id })
        }),
        a2a::StreamResponse::Task(task) => {
            Some(RemoteTaskRef { task_id: task.id.clone(), context_id: task.context_id.clone() })
        }
        a2a::StreamResponse::StatusUpdate(update) => Some(RemoteTaskRef {
            task_id: update.task_id.clone(),
            context_id: update.context_id.clone(),
        }),
        a2a::StreamResponse::ArtifactUpdate(update) => Some(RemoteTaskRef {
            task_id: update.task_id.clone(),
            context_id: update.context_id.clone(),
        }),
    };
    let entry =
        state.event(request.request_event).ok_or_else(|| invalid("missing request content"))?;
    if let A2AJournalPayload::Request(A2ARequest::Send(body)) = &entry.payload
        && let Some(expected) = &body.message.context_id
    {
        let observed = reference.as_ref().map(|task| &task.context_id).or(match &event {
            a2a::StreamResponse::Message(message) => message.context_id.as_ref(),
            _ => None,
        });
        if observed != Some(expected) {
            return Err(invalid("the response belongs to another conversation context"));
        }
    }
    if let Some(reference) = &reference {
        if reference.task_id.is_empty() || reference.context_id.is_empty() {
            return Err(invalid("an observed task requires nonempty task and context IDs"));
        }
        if let Some(expected) = &request.task
            && expected != reference
        {
            return Err(conflict(&reference.task_id));
        }
        // A direct task lookup still has addressing before its context is known locally.
        let entry =
            state.event(request.request_event).ok_or_else(|| invalid("missing request content"))?;
        if let A2AJournalPayload::Request(body) = &entry.payload {
            let id = match body {
                A2ARequest::Get(body) => Some(&body.id),
                A2ARequest::Cancel(body) => Some(&body.id),
                A2ARequest::Subscribe(body) => Some(&body.id),
                A2ARequest::Send(body) => body.message.task_id.as_ref(),
                A2ARequest::List(_) => None,
            };
            if id.is_some_and(|id| id != &reference.task_id) {
                return Err(conflict(&reference.task_id));
            }
        }
    }
    match event {
        a2a::StreamResponse::Message(mut observed) => {
            if observed.context_id.is_none() {
                observed.context_id = reference.as_ref().map(|task| task.context_id.clone());
            }
            message(&mut state.messages, observed)?;
        }
        a2a::StreamResponse::Task(observed) => task(state, observed, true, Some(request_id))?,
        a2a::StreamResponse::StatusUpdate(update) => {
            let mut observed = current_task(state, &update.task_id, &update.context_id)?;
            observed.status = update.status;
            task(state, observed, true, None)?;
        }
        a2a::StreamResponse::ArtifactUpdate(update) => {
            let mut observed = current_task(state, &update.task_id, &update.context_id)?;
            let artifact_id = update.artifact.artifact_id.clone();
            let foreign = update.append == Some(true)
                && state.tasks.get(&update.task_id).is_some_and(|saved| {
                    saved
                        .artifact_sources
                        .get(&artifact_id)
                        .is_some_and(|source| source != request_id)
                });
            let artifacts = observed.artifacts.get_or_insert_default();
            match artifacts.iter().position(|artifact| artifact.artifact_id == artifact_id) {
                Some(position) if foreign => {
                    // Another observation (a poll, resubscription or overlapping stream)
                    // replaced this artifact and may already contain the chunk. Continue only
                    // when this request's own content extends that snapshot; otherwise the
                    // chunk stays journal evidence and is never appended twice.
                    let target = RemoteTaskRef {
                        task_id: update.task_id.clone(),
                        context_id: update.context_id.clone(),
                    };
                    let current = state.events.last().expect("projection follows its response");
                    let Some(mut own) =
                        super::terminal::assembled(state, request_id, current.sequence, &target)
                            .and_then(|own| {
                                own.into_iter().find(|artifact| artifact.artifact_id == artifact_id)
                            })
                    else {
                        return Ok(reference);
                    };
                    crate::a2a::client::append_artifact(&mut own, update.artifact);
                    let projected = &artifacts[position].parts;
                    if projected.starts_with(&own.parts) || !own.parts.starts_with(projected) {
                        return Ok(reference);
                    }
                    artifacts[position] = own;
                }
                Some(position) if update.append == Some(true) => {
                    crate::a2a::client::append_artifact(&mut artifacts[position], update.artifact);
                }
                Some(position) => artifacts[position] = update.artifact,
                None => artifacts.push(update.artifact),
            }
            task(state, observed, false, None)?;
            if let Some(saved) = state.tasks.get_mut(&update.task_id) {
                saved.artifact_sources.insert(artifact_id, request_id.into());
            }
        }
    }
    if state.default_context_id.is_none() {
        let context = reference
            .as_ref()
            .map(|task| task.context_id.clone())
            .or_else(|| state.messages.values().find_map(|message| message.context_id.clone()));
        state.default_context_id = context;
    }
    Ok(reference)
}

fn current_task(
    state: &RemoteAgentState,
    id: &str,
    context: &str,
) -> Result<a2a::Task, RemoteError> {
    if let Some(task) = state.tasks.get(id) {
        if task.task.context_id != context {
            return Err(conflict(id));
        }
        return Ok(task.task.clone());
    }
    // The stream may start with an artifact or status delta. Unspecified is the SDK's state
    // for a task whose status has not been observed; never manufacture a completed outcome.
    Ok(a2a::Task {
        id: id.into(),
        context_id: context.into(),
        status: a2a::TaskStatus {
            state: a2a::TaskState::Unspecified,
            message: None,
            timestamp: None,
        },
        artifacts: None,
        history: None,
        metadata: None,
    })
}

fn dispatched_send(state: &RemoteAgentState, message_id: &str) -> bool {
    state.events.iter().rev().any(|event| {
        matches!(&event.payload, A2AJournalPayload::Request(A2ARequest::Send(send))
            if send.message.message_id == message_id)
            && state.requests.get(&event.request_id).is_some_and(|request| request.dispatch_started)
    })
}

/// `source` names the request whose observation is a full task snapshot; its artifacts
/// replace the projected ones and become that request's content.
fn task(
    state: &mut RemoteAgentState,
    observed: a2a::Task,
    status_event: bool,
    source: Option<&str>,
) -> Result<(), RemoteError> {
    if observed.id.is_empty() || observed.context_id.is_empty() {
        return Err(invalid("a task needs its task and context IDs"));
    }
    let stale = if let Some(saved) = state.tasks.get(&observed.id) {
        if saved.task.context_id != observed.context_id {
            return Err(conflict(&observed.id));
        }
        let terminal = saved.task.status.state.is_terminal();
        if terminal
            && observed.status.state.is_terminal()
            && saved.task.status.state != observed.status.state
        {
            return Err(invalid("a terminal task reported a conflicting terminal state"));
        }
        terminal && !observed.status.state.is_terminal()
    } else {
        false
    };
    for item in observed.history.iter().flatten() {
        let mut item = item.clone();
        // Public history can omit our private context. The message index also contains
        // peer messages and prepared requests, so check that we dispatched this send.
        if item.role == a2a::Role::User
            && let Some(known) = state.messages.get(&item.message_id)
            && known.parts.len() > item.parts.len()
            && known.parts.iter().filter(|part| !crate::a2a::is_chat_ctx_part(part)).eq(&item.parts)
            && dispatched_send(state, &item.message_id)
        {
            item.parts.clone_from(&known.parts);
        }
        enrich(&mut item.context_id, Some(observed.context_id.clone()), &item.message_id)?;
        // the task that answers a merged one repeats the merged one's messages under its own id
        let known = state.messages.get(&item.message_id).and_then(|known| known.task_id.clone());
        if known.is_none() || item.task_id != known {
            enrich(&mut item.task_id, Some(observed.id.clone()), &item.message_id)?;
        }
        item.task_id = known.or(item.task_id);
        message(&mut state.messages, item)?;
    }
    if let Some(mut item) = observed.status.message.clone() {
        enrich(&mut item.context_id, Some(observed.context_id.clone()), &item.message_id)?;
        enrich(&mut item.task_id, Some(observed.id.clone()), &item.message_id)?;
        message(&mut state.messages, item)?;
    }
    if stale {
        // A late nonterminal snapshot remains raw journal evidence and can add canonical
        // messages, but cannot reopen the task or replace its accepted terminal content.
        return Ok(());
    }
    let dispatched: BTreeSet<_> = state
        .requests
        .values()
        .filter(|request| request.dispatch_started)
        .filter_map(|request| request.input_request.as_ref())
        .filter_map(InputRequestRef::remote)
        .filter(|(_, task, _)| task.task_id == observed.id)
        .map(|(_, _, occurrence)| occurrence)
        .collect();
    let terminal_event = (status_event && observed.status.state.is_terminal())
        .then(|| state.events.last().expect("projection follows its recorded response").sequence);
    let saved = state.tasks.entry(observed.id.clone()).or_insert_with(|| RemoteTaskState {
        task: observed.clone(),
        input_requests: BTreeMap::new(),
        cancel_requested: false,
        next_input: 0,
        terminal_event: None,
        artifact_sources: BTreeMap::new(),
    });
    if saved.terminal_event.is_none() {
        saved.terminal_event = terminal_event;
    }
    if saved.task.context_id != observed.context_id {
        return Err(conflict(&observed.id));
    }
    for input in saved.input_requests.values_mut() {
        if input.state == InputRequestState::Responding
            && input.response_message_id.as_ref().is_some_and(|id| {
                observed.history.iter().flatten().any(|message| &message.message_id == id)
            })
        {
            input.state = InputRequestState::Responded;
        }
    }
    let source_id = observed.status.message.as_ref().map(|message| message.message_id.clone());
    if observed.status.state == a2a::TaskState::InputRequired {
        // Older uncertain responses can remain in the map. Only the latest occurrence can
        // keep this question open; a newly admitted response can lead to the same question.
        let latest_id = saved
            .next_input
            .checked_sub(1)
            .map(|sequence| format!("{}/input_{sequence}", observed.id));
        let latest = latest_id.as_ref().and_then(|id| saved.input_requests.get(id));
        let same_occurrence = saved.task.status.state == a2a::TaskState::InputRequired
            && latest.is_some_and(|input| {
                matches!(input.state, InputRequestState::Open | InputRequestState::Responding)
                    && source_id.as_ref().is_none_or(|id| {
                        input.source_message_id.as_ref().is_none_or(|known| known == id)
                    })
            });
        if same_occurrence {
            // A limited snapshot omitting the optional message is not another question.
            // Its later first message enriches the occurrence without changing its identity.
            let latest = latest_id
                .and_then(|id| saved.input_requests.get_mut(&id))
                .expect("same_occurrence checked the latest input");
            if latest.source_message_id.is_none() {
                latest.source_message_id = source_id;
            }
        } else {
            retire_inputs(&mut saved.input_requests, InputRequestState::Superseded, &dispatched);
            let occurrence_id = format!("{}/input_{}", observed.id, saved.next_input);
            saved.next_input = saved
                .next_input
                .checked_add(1)
                .ok_or_else(|| invalid("input occurrence identity exhausted"))?;
            saved.input_requests.insert(
                occurrence_id,
                InputRequest {
                    state: InputRequestState::Open,
                    source_message_id: source_id,
                    response_message_id: None,
                    presented_message_id: None,
                    human_response_id: None,
                },
            );
        }
    } else {
        retire_inputs(&mut saved.input_requests, InputRequestState::Closed, &dispatched);
    }
    // A limited getTask response may omit optional history/artifacts. Omission does not erase
    // earlier observations; original response appearances remain unchanged in the journal.
    if let (Some(source), Some(artifacts)) = (source, &observed.artifacts) {
        saved.artifact_sources = artifacts
            .iter()
            .map(|artifact| (artifact.artifact_id.clone(), source.to_owned()))
            .collect();
    }
    let mut observed = observed;
    if observed.history.is_none() {
        observed.history = saved.task.history.clone();
    }
    if observed.artifacts.is_none() {
        observed.artifacts = saved.task.artifacts.clone();
    }
    if observed.metadata.is_none() {
        observed.metadata = saved.task.metadata.clone();
    }
    saved.task = observed;
    Ok(())
}

/// A new question or status retires unsent selections. Once dispatch may have started, keep
/// the original response correlation until remote evidence resolves its admission.
fn retire_inputs(
    inputs: &mut BTreeMap<String, InputRequest>,
    disposition: InputRequestState,
    dispatched: &BTreeSet<&str>,
) {
    for (id, input) in inputs {
        if input.state == InputRequestState::Open
            || input.state == InputRequestState::Responding && !dispatched.contains(id.as_str())
        {
            input.state = disposition;
        }
    }
}

pub(super) fn message(
    messages: &mut BTreeMap<String, a2a::Message>,
    observed: a2a::Message,
) -> Result<(), RemoteError> {
    if observed.message_id.is_empty() {
        return Err(invalid("an observed message needs its messageId"));
    }
    let Some(existing) = messages.get_mut(&observed.message_id) else {
        messages.insert(observed.message_id.clone(), observed);
        return Ok(());
    };
    if existing.role != observed.role
        || existing.parts != observed.parts
        || existing.extensions != observed.extensions
        || existing.reference_task_ids != observed.reference_task_ids
    {
        return Err(conflict(&observed.message_id));
    }
    enrich(&mut existing.context_id, observed.context_id, &observed.message_id)?;
    enrich(&mut existing.task_id, observed.task_id, &observed.message_id)?;
    if let Some(metadata) = observed.metadata {
        let current = existing.metadata.get_or_insert_default();
        for (key, value) in metadata {
            if current.get(&key).is_some_and(|known| known != &value) {
                return Err(conflict(&observed.message_id));
            }
            current.insert(key, value);
        }
    }
    Ok(())
}

fn enrich(
    current: &mut Option<String>,
    observed: Option<String>,
    id: &str,
) -> Result<(), RemoteError> {
    if let Some(observed) = observed {
        if current.as_ref().is_some_and(|known| known != &observed) {
            return Err(conflict(id));
        }
        *current = Some(observed);
    }
    Ok(())
}
