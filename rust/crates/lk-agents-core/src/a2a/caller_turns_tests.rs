use super::*;
use lk_agents_abi::llm::chat_context::{ChatContent, ChatMessage};
use serde_json::json;
use std::time::UNIX_EPOCH;

fn message(id: &str, role: Role, content: Vec<ChatContent>) -> ChatItem {
    ChatItem::Message(ChatMessage::new(id, role, content, UNIX_EPOCH))
}

fn user(id: &str, text: &str) -> ChatItem {
    message(id, Role::User, vec![ChatContent::Text(text.into())])
}

#[test]
fn select_keeps_the_last_user_turns_in_order_and_skips_empty_ones() {
    let items = vec![
        user("1", "Hi"),
        user("2", "My name is Jon, J-O-N."),
        message("3", Role::Assistant, vec![ChatContent::Text("Thanks, Jon.".into())]),
        user("4", "The blue one, size 9."),
        user("5", "   "),
        message("6", Role::User, vec![]),
    ];
    assert_eq!(select(&items, 2), ["My name is Jon, J-O-N.", "The blue one, size 9."]);
    assert_eq!(select(&items, 10), ["Hi", "My name is Jon, J-O-N.", "The blue one, size 9."]);
    assert!(select(&items, 0).is_empty());
}

#[test]
fn select_skips_a_local_childs_task() {
    let task = crate::delegation::local::task("task".into(), &json!({"name": "John"}), UNIX_EPOCH);
    let items = vec![user("1", "Jon, J-O-N."), ChatItem::Message(task)];
    assert_eq!(select(&items, 1), ["Jon, J-O-N."]);
}

#[test]
fn a_part_reads_back_only_under_its_kind() {
    let turns = vec!["one".to_owned(), "two".to_owned()];
    let part = to_part(&turns);
    let a2a::PartContent::Data(data) = &part.content else { panic!("expected a data part") };
    assert_eq!(data, &json!({"caller_turns": ["one", "two"]}));
    let tagged = Map::from_iter(part.metadata.clone().unwrap());
    let tagged = Some(&tagged);
    assert_eq!(from_data(data, tagged), Some(turns));
    assert_eq!(from_data(data, None), None);
    let chat_ctx = Map::from_iter([(KIND_KEY.to_owned(), json!("chat_ctx"))]);
    assert_eq!(from_data(data, Some(&chat_ctx)), None);
    assert_eq!(from_data(&json!({"caller_turns": [1]}), tagged), None);
    assert_eq!(from_data(&json!({}), tagged), None);
}
