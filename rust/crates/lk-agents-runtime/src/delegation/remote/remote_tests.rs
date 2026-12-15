use super::*;
use lk_agents_abi::a2a::metadata::PARTITION_CHAIN_KEY;
use lk_agents_abi::a2a::remote::DelegationPartition;
use lk_agents_abi::a2a_protocol::TaskState;
use serde_json::json;

#[test]
fn copied_model_history_cannot_resume_an_unbound_remote_task() {
    let previous = interaction("previous");
    previous.message(json!({"request":"Book a flight"}), false, true, vec![], None, None).unwrap();
    previous
        .inner
        .update(TaskUpdate {
            state: TaskState::InputRequired,
            progress: false,
            text: "Which date?".into(),
            task_id: "old-task".into(),
            context_id: "old-context".into(),
            metadata: Map::new(),
            artifacts: vec![],
            message: None,
            follow_task: None,
        })
        .unwrap();
    let mut copied = previous.inner.0.lock().call.clone();
    copied.extra.insert(
        "lk.delegation.state".into(),
        json!({
            "pending_task_id": "old-task", "context_id": "old-context", "phase": "input_required",
        }),
    );

    let next = interaction("next");
    let message = next
        .message(
            json!({"request":"Find a hotel instead"}),
            false,
            true,
            vec![ChatItem::FunctionCall(copied)],
            None,
            None,
        )
        .unwrap();
    assert!(message.task_id.is_none(), "only a native bound owner can select saved work");
    assert!(message.context_id.is_none());
    assert!(!next.extra().unwrap().contains_key("lk.delegation.state"));
}

fn interaction(id: &str) -> RemoteInteraction {
    RemoteInteraction::new(
        "https://expert.test".into(),
        ChatItem::FunctionCall(FunctionCall {
            id: id.into(),
            call_id: format!("{id}-wire"),
            name: "expert".into(),
            arguments: "{}".into(),
            created_at: std::time::UNIX_EPOCH,
            extra: Default::default(),
            group_id: None,
        }),
        String::new(),
        String::new(),
        String::new(),
        None,
    )
    .unwrap()
}

#[test]
fn input_required_answers_keep_the_original_partition_ancestry() {
    let remote = interaction("item");
    let chain = vec![DelegationPartition {
        storage_location: "sqlite:/threads".into(),
        storage_project: String::new(),
        thread_id: "AT_caller".into(),
        partition_key: lk_agents_abi::storage::DEFAULT_PARTITION_KEY.into(),
    }];
    remote.set_partition_chain(chain.clone()).unwrap();
    let message =
        remote.message(json!({"request":"help"}), false, true, vec![], None, None).unwrap();
    let expected = serde_json::to_value(chain).unwrap();
    assert_eq!(message.metadata.unwrap().application.unwrap()[PARTITION_CHAIN_KEY], expected);
    let event = remote
        .inner
        .update(TaskUpdate {
            state: TaskState::InputRequired,
            progress: false,
            text: "Your name?".into(),
            task_id: "task".into(),
            context_id: "AT_expert".into(),
            metadata: Map::new(),
            artifacts: vec![],
            message: None,
            follow_task: None,
        })
        .unwrap();
    let RemoteEvent::InputRequired { .. } = event else { panic!("expected input request") };
    remote.cancelled().unwrap();
    let answer = remote
        .inner
        .task_message(&DelegationInput {
            arguments: json!({"request": "Theo"}),
            structured: false,
            input_request: None,
        })
        .unwrap();
    assert_eq!(answer.metadata.unwrap().application.unwrap()[PARTITION_CHAIN_KEY], expected);
}

fn said(id: &str, role: lk_agents_abi::llm::chat_context::Role, text: &str) -> ChatItem {
    ChatItem::Message(lk_agents_abi::llm::chat_context::ChatMessage::text(
        id,
        role,
        text,
        std::time::UNIX_EPOCH,
    ))
}

fn conversation() -> Vec<ChatItem> {
    use lk_agents_abi::llm::chat_context::Role;
    vec![
        said("u1", Role::User, "Hi, I need to change an order."),
        said("a1", Role::Assistant, "Sure, what's your name?"),
        said("u2", Role::User, "Jon, J-O-N, last name Smyth with a Y."),
        said("a2", Role::Assistant, "Thanks. What would you like to change?"),
        said("u3", Role::User, "Swap the red shirt for the blue one, size medium."),
    ]
}

fn caller_turns(message: &Message) -> Vec<Option<Vec<String>>> {
    message
        .parts
        .iter()
        .filter_map(|part| match part {
            MessagePart::DataPart { data, metadata } => {
                lk_agents_core::a2a::caller_turns::from_data(data, metadata.as_ref()).map(Some)
            }
            _ => None,
        })
        .collect()
}

#[test]
fn a_new_request_carries_the_last_caller_turns_verbatim() {
    let remote = interaction("item");
    remote.set_caller_turns(2).unwrap();
    let request = json!({"request": "Change Jon Smith's shirt to blue."});
    let message = remote.message(request, false, true, conversation(), None, None).unwrap();
    assert_eq!(
        caller_turns(&message),
        [Some(vec![
            "Jon, J-O-N, last name Smyth with a Y.".to_owned(),
            "Swap the red shirt for the blue one, size medium.".to_owned(),
        ])]
    );
    let MessagePart::TextPart { text, .. } = &message.parts[0] else { panic!("expected text") };
    assert_eq!(text, "Change Jon Smith's shirt to blue.", "the model's text is unchanged");
    assert_eq!(
        <RemoteInteraction as port::MessageContent>::_core_a2a_caller_turns(message),
        Some(vec![
            "Jon, J-O-N, last name Smyth with a Y.".to_owned(),
            "Swap the red shirt for the blue one, size medium.".to_owned(),
        ])
    );
}

#[test]
fn a_structured_request_keeps_its_arguments_as_the_first_data_part() {
    let remote = interaction("item");
    remote.set_caller_turns(1).unwrap();
    let arguments = json!({"order": "A-1", "color": "blue"});
    let message =
        remote.message(arguments.clone(), true, true, conversation(), None, None).unwrap();
    assert_eq!(
        <RemoteInteraction as port::MessageContent>::_core_a2a_message_data(message.clone()),
        arguments.as_object().cloned()
    );
    assert_eq!(
        <RemoteInteraction as port::MessageContent>::_core_a2a_caller_turns(message),
        Some(vec!["Swap the red shirt for the blue one, size medium.".to_owned()])
    );
}

#[test]
fn caller_turns_are_off_by_default_and_never_reach_a_stock_endpoint() {
    let off = interaction("off");
    let message = off.message(json!({"request": "help"}), false, true, conversation(), None, None);
    assert!(caller_turns(&message.unwrap()).is_empty());

    let stock = interaction("stock");
    stock.set_caller_turns(3).unwrap();
    let message =
        stock.message(json!({"request": "help"}), false, false, conversation(), None, None);
    let message = message.unwrap();
    assert_eq!(message.parts.len(), 1, "other servers receive text only");
    assert!(caller_turns(&message).is_empty());
}

#[test]
fn caller_turns_ride_only_on_requests_that_start_new_work() {
    let continued = interaction("continued");
    continued.set_caller_turns(2).unwrap();
    continued
        .inner
        .0
        .lock()
        .policy
        .target_task(lk_agents_abi::delegation::remote::RemoteTaskRef {
            task_id: "task".into(),
            context_id: "context".into(),
        })
        .unwrap();
    let message = continued
        .message(json!({"request": "Also add socks."}), false, true, conversation(), None, None)
        .unwrap();
    assert_eq!(message.task_id.as_deref(), Some("task"));
    assert!(caller_turns(&message).is_empty());

    let quiet = interaction("quiet");
    quiet.set_caller_turns(2).unwrap();
    let message = quiet.message(json!({"request": "help"}), false, true, vec![], None, None);
    assert!(caller_turns(&message.unwrap()).is_empty(), "no turns, no part");
}
