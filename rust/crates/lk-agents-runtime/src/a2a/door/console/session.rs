use super::shortuuid;
use crate::voice::remote_session::framing::MAX_MESSAGE_SIZE;
use a2a::TaskState;
use lk_agents_abi::a2a::client::TaskUpdate;
use lk_agents_abi::llm::chat_context::{ChatMessage, Role};
use lk_agents_abi::{ChatItem, Clock};
use lk_agents_core::a2a::rpc::TaskRef;
use lk_agents_voice::remote_session::proto::{
    self, AgentSessionMessage as Frame,
    agent_session_event::{self as events, Event},
    agent_session_message::Message,
    chat_context::{ChatItem as Item, chat_item::Item as Kind},
    session_request::Request,
    session_response::Response,
};
use lk_agents_voice::remote_session::{
    AgentInfo, SessionReply, encode_chat_item, encode_session_reply, encode_timestamp,
};
use prost::Message as _;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// A group is one message or an inseparable pair of tool call and result.
#[derive(Default)]
struct History {
    groups: VecDeque<(usize, Arc<[Item]>)>,
    bytes: usize,
    omitted: bool,
}

fn fitting(frame: Frame) -> Option<Frame> {
    (frame.encoded_len() <= MAX_MESSAGE_SIZE).then_some(frame)
}

impl History {
    fn push(&mut self, items: Arc<[Item]>) {
        let bytes =
            items.iter().map(|item| prost::encoding::message::encoded_len(1, item)).sum::<usize>();
        self.bytes += bytes;
        self.groups.push_back((bytes, items));
        while self.bytes > MAX_MESSAGE_SIZE
            && let Some((size, _)) = self.groups.pop_front()
        {
            self.bytes -= size;
            self.omitted = true;
        }
    }

    fn recent(&self, num_groups: usize, mut budget: usize) -> Vec<Item> {
        let mut keep = 0;
        for (size, _) in self.groups.iter().rev().take(num_groups) {
            if *size > budget {
                break;
            }
            budget -= size;
            keep += 1;
        }
        self.groups
            .range(self.groups.len() - keep..)
            .flat_map(|(_, items)| items.iter().cloned())
            .collect()
    }

    fn complete_response(
        &self,
        num_groups: usize,
        reply: impl FnOnce(Vec<Item>) -> Frame,
    ) -> Option<Frame> {
        if num_groups > self.groups.len() {
            return None;
        }
        fitting(reply(self.recent(num_groups, MAX_MESSAGE_SIZE)))
    }

    fn recent_response(
        &self,
        reply: impl Fn(Vec<Item>) -> Frame,
        preview: Option<impl Fn(Vec<Item>) -> Frame>,
    ) -> Option<Frame> {
        // Each of the two enclosing protobuf lengths can grow by two bytes.
        let budget = MAX_MESSAGE_SIZE.saturating_sub(reply(vec![]).encoded_len() + 4);
        let items = self.recent(usize::MAX, budget);
        if items.is_empty()
            && !self.groups.is_empty()
            && let Some(preview) = preview
        {
            return self.latest_preview(preview);
        }
        fitting(reply(items))
    }

    // An event can fit on its own but exceed a response with its request ID or warning.
    // Shorten only the returned copy, keeping IDs and tool pairs intact.
    fn latest_preview(&self, reply: impl Fn(Vec<Item>) -> Frame) -> Option<Frame> {
        let mut latest = self.recent(1, MAX_MESSAGE_SIZE);
        let excess = reply(latest.clone()).encoded_len().saturating_sub(MAX_MESSAGE_SIZE);
        if excess > 0 {
            use proto::chat_message::chat_content::Payload;
            let mut remaining = excess;
            for item in latest.iter_mut().rev() {
                let text = match item.item.as_mut() {
                    Some(Kind::Message(message)) => {
                        let Some(Payload::Text(text)) =
                            message.content.first_mut().and_then(|part| part.payload.as_mut())
                        else {
                            continue;
                        };
                        text
                    }
                    Some(Kind::FunctionCallOutput(output)) => &mut output.output,
                    Some(Kind::FunctionCall(call)) => &mut call.arguments,
                    _ => continue,
                };
                let original = text.len();
                text.truncate(
                    text.floor_char_boundary(original.saturating_sub(remaining + '…'.len_utf8())),
                );
                text.push('…');
                remaining = remaining.saturating_sub(original.saturating_sub(text.len()));
                if remaining == 0 {
                    break;
                }
            }
        }
        fitting(reply(latest))
    }
}

#[derive(Default)]
struct Turn {
    request_id: String,
    // The full response takes this many groups from the end of session history.
    num_groups: usize,
    // Large tool pairs may evict this turn's messages from session history.
    // Keep a bounded, message-only fallback that shares their storage.
    messages: History,
}

pub(super) enum Outcome {
    Done(Result<String, String>),
    Cancel { task: TaskRef, error: String },
}

pub(super) struct Input {
    pub message_id: String,
    pub text: String,
    pub task_id: Option<String>,
}

pub(super) struct Session {
    agent: String,
    clock: Arc<dyn Clock>,
    history: History,
    turn: Option<Turn>,
    pending_task: Option<String>,
    pub(super) outbox: Vec<Frame>,
}

fn response(request_id: String, response: Option<Response>, error: Option<String>) -> Frame {
    Frame {
        message: Some(Message::Response(proto::SessionResponse { request_id, response, error })),
    }
}

impl Session {
    pub(super) fn new(agent: String, clock: Arc<dyn Clock>) -> Self {
        let mut session = Self {
            agent,
            clock,
            history: History::default(),
            turn: None,
            pending_task: None,
            outbox: Vec::new(),
        };
        session.state(proto::AgentState::AsInitializing, proto::AgentState::AsListening);
        session
    }

    fn event(&self, event: Event) -> Frame {
        Frame {
            message: Some(Message::Event(proto::AgentSessionEvent {
                created_at: Some(encode_timestamp(self.clock.wall())),
                event: Some(event),
            })),
        }
    }

    fn state(&mut self, old: proto::AgentState, new: proto::AgentState) {
        self.outbox.push(self.event(Event::AgentStateChanged(events::AgentStateChanged {
            old_state: old as i32,
            new_state: new as i32,
        })));
    }

    fn message(&mut self, role: Role, text: String) -> Result<String, String> {
        let id = shortuuid("msg_");
        let item = encode_chat_item(&ChatItem::Message(ChatMessage::text(
            &id,
            role,
            text,
            self.clock.wall(),
        )));
        let event = self.event(Event::ConversationItemAdded(events::ConversationItemAdded {
            item: Some(item.clone()),
        }));
        if event.encoded_len() > MAX_MESSAGE_SIZE {
            return Err("console message exceeds 1 MiB".into());
        }
        self.outbox.push(event);
        self.record(Arc::from([item]));
        Ok(id)
    }

    fn record(&mut self, group: Arc<[Item]>) {
        if let Some(turn) = &mut self.turn {
            turn.num_groups += 1;
            if matches!(group.as_ref(), [Item { item: Some(Kind::Message(_)) }]) {
                turn.messages.push(group.clone());
            }
        }
        self.history.push(group);
    }

    pub(super) fn request(&mut self, req: proto::SessionRequest) -> Option<Input> {
        let id = req.request_id;
        let reply = match req.request {
            Some(Request::Ping(_)) => encode_session_reply(id, SessionReply::Pong, 0.0),
            Some(Request::UpdateIo(_)) => encode_session_reply(id, SessionReply::UpdateIo, 0.0),
            Some(Request::GetAgentInfo(_)) => encode_session_reply(
                id,
                SessionReply::AgentInfo(AgentInfo {
                    id: self.agent.clone(),
                    instructions: None,
                    tools: vec![],
                    chat_ctx: vec![],
                }),
                0.0,
            ),
            Some(Request::GetChatHistory(_)) => self.history_response(id),
            Some(Request::RunInput(input)) if self.turn.is_none() => {
                self.turn = Some(Turn { request_id: id, ..Default::default() });
                self.state(proto::AgentState::AsListening, proto::AgentState::AsThinking);
                match self.message(Role::User, input.text.clone()) {
                    // A lost reply can leave this task terminal. Only INPUT_REQUIRED
                    // can authorize addressing it again.
                    Ok(message_id) => {
                        return Some(Input {
                            message_id,
                            text: input.text,
                            task_id: self.pending_task.take(),
                        });
                    }
                    Err(e) => {
                        self.finish(vec![], Err(e));
                        return None;
                    }
                }
            }
            Some(Request::RunInput(_)) => response(
                id,
                Some(Response::RunInput(Default::default())),
                Some("an endpoint turn is already running".into()),
            ),
            _ => response(id, None, Some("unsupported request for a text endpoint".into())),
        };
        self.outbox.push(reply);
        None
    }

    fn history_response(&self, id: String) -> Frame {
        let reply = |items, error| {
            response(
                id.clone(),
                Some(Response::GetChatHistory(proto::session_response::GetChatHistoryResponse {
                    items,
                })),
                error,
            )
        };
        if !self.history.omitted
            && let Some(frame) = self
                .history
                .complete_response(self.history.groups.len(), |items| reply(items, None))
        {
            return frame;
        }
        self.history
            .recent_response(
                |items| reply(items, Some("Earlier history omitted.".into())),
                Some(|items| reply(items, Some("History truncated.".into()))),
            )
            .unwrap_or_else(|| reply(vec![], Some("History omitted.".into())))
    }

    pub(super) fn update(&mut self, update: TaskUpdate) -> Option<Outcome> {
        match update.state {
            TaskState::Working if update.progress => {
                if let Some(text) = update
                    .metadata
                    .get("livekit/verbatim")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    && let Err(e) = self.message(Role::Assistant, text.into())
                {
                    return Some(Outcome::Cancel {
                        task: TaskRef { id: update.task_id, context_id: update.context_id },
                        error: e,
                    });
                }
                None
            }
            TaskState::InputRequired => {
                self.pending_task = Some(update.task_id);
                Some(Outcome::Done(Ok(update.text)))
            }
            TaskState::Completed => Some(Outcome::Done(Ok(update.text))),
            TaskState::Failed
            | TaskState::Canceled
            | TaskState::Rejected
            | TaskState::AuthRequired => {
                let name = serde_json::json!(update.state);
                Some(Outcome::Done(Err(format!(
                    "{}: {}",
                    name.as_str().unwrap_or("task failed"),
                    update.text
                ))))
            }
            _ => None,
        }
    }

    fn tools(&mut self, items: Vec<ChatItem>) {
        let mut pending = BTreeMap::new();
        for item in items {
            match encode_chat_item(&item).item {
                Some(Kind::FunctionCall(call)) => {
                    pending.insert(call.call_id.clone(), call);
                }
                Some(Kind::FunctionCallOutput(mut output)) => {
                    let Some(mut call) = pending.remove(&output.call_id) else { continue };
                    let event = |call, output: proto::FunctionCallOutput| Frame {
                        message: Some(Message::Event(proto::AgentSessionEvent {
                            created_at: output.created_at,
                            event: Some(Event::FunctionToolsExecuted(
                                events::FunctionToolsExecuted {
                                    function_calls: vec![call],
                                    function_call_outputs: vec![output],
                                },
                            )),
                        })),
                    };
                    if event(call.clone(), output.clone()).encoded_len() > MAX_MESSAGE_SIZE {
                        output.output = "[tool output omitted: console frame exceeds 1 MiB]".into();
                        if event(call.clone(), output.clone()).encoded_len() > MAX_MESSAGE_SIZE {
                            call.arguments =
                                "[arguments omitted: console frame exceeds 1 MiB]".into();
                        }
                    }
                    let frame = event(call.clone(), output.clone());
                    if frame.encoded_len() > MAX_MESSAGE_SIZE {
                        continue;
                    }
                    self.outbox.push(frame);
                    self.record(Arc::from([
                        Item { item: Some(Kind::FunctionCall(call)) },
                        Item { item: Some(Kind::FunctionCallOutput(output)) },
                    ]));
                }
                _ => {}
            }
        }
    }

    pub(super) fn finish(&mut self, items: Vec<ChatItem>, outcome: Result<String, String>) {
        self.tools(items);
        let has_answer = outcome.as_ref().is_ok_and(|text| !text.is_empty());
        let error = match outcome {
            Ok(text) if !text.is_empty() => self.message(Role::Assistant, text).err(),
            Ok(_) => None,
            Err(e) => Some(e),
        };
        let Some(turn) = self.turn.take() else { return };
        self.state(proto::AgentState::AsThinking, proto::AgentState::AsListening);
        let reply = |items| {
            response(
                turn.request_id.clone(),
                Some(Response::RunInput(proto::session_response::RunInputResponse { items })),
                error.clone(),
            )
        };
        let preview = (has_answer && error.is_none()).then_some(reply);
        let frame = self
            .history
            .complete_response(turn.num_groups, reply)
            .or_else(|| turn.messages.recent_response(reply, preview))
            .or_else(|| fitting(reply(vec![])))
            .unwrap_or_else(|| {
                response(
                    turn.request_id,
                    Some(Response::RunInput(Default::default())),
                    Some("console response exceeds 1 MiB".into()),
                )
            });
        self.outbox.push(frame);
    }
}

#[cfg(test)]
#[path = "session_tests.rs"]
mod tests;
