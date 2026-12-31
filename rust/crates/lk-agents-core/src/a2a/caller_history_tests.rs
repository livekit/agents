use super::*;
use lk_agents_abi::a2a_protocol as a2a;
use serde_json::json;
use std::time::{Duration, UNIX_EPOCH};

fn wire() -> Value {
    json!({"items": [
        {"type": "message", "id": "m", "role": "user", "content": ["Check coverage"],
         "created_at": 12.5},
        {"type": "function_call", "id": "c", "call_id": "lookup-1", "name": "lookup",
         "arguments": "{\"payer\":\"acme\"}", "created_at": 13},
        {"type": "function_call_output", "id": "o", "call_id": "lookup-1", "name": "lookup",
         "output": "covered", "is_error": false, "created_at": 14}
    ]})
}

#[test]
fn caller_history_schema_rejects_missing_fields_bad_variants_and_unpaired_calls() {
    let history = CallerHistory::decode(wire()).unwrap();
    assert_eq!(history.to_chat_items().len(), 3);
    let mut malformed = Vec::new();
    let mut missing_id = wire();
    missing_id["items"][0].as_object_mut().unwrap().remove("id");
    malformed.push(missing_id);
    let mut missing_time = wire();
    missing_time["items"][1].as_object_mut().unwrap().remove("created_at");
    malformed.push(missing_time);
    let mut wrong_time = wire();
    wrong_time["items"][0]["created_at"] = json!("today");
    malformed.push(wrong_time);
    let mut bad_type = wire();
    bad_type["items"][0]["type"] = json!("agent_handoff");
    malformed.push(bad_type);
    let mut media = wire();
    media["items"][0]["content"] = json!([{"type": "image", "image": "private"}]);
    malformed.push(media);
    let mut wrong_order = wire();
    wrong_order["items"].as_array_mut().unwrap().swap(1, 2);
    malformed.push(wrong_order);
    let mut missing_output = wire();
    missing_output["items"].as_array_mut().unwrap().pop();
    malformed.push(missing_output);
    let mut mismatched_name = wire();
    mismatched_name["items"][2]["name"] = json!("other");
    malformed.push(mismatched_name);
    let mut bad_arguments = wire();
    bad_arguments["items"][1]["arguments"] = json!("[]");
    malformed.push(bad_arguments);
    let mut extra_field = wire();
    extra_field["items"][0]["metrics"] = json!({});
    malformed.push(extra_field);
    let mut duplicate = wire();
    duplicate["items"][2]["id"] = json!("m");
    malformed.push(duplicate);
    for payload in malformed {
        assert!(CallerHistory::decode(payload.clone()).is_err(), "accepted {payload}");
    }
}

#[test]
fn caller_history_ingress_rejects_malformed_and_duplicate_parts_before_handler_use() {
    let make_message = |parts: Value| -> a2a::Message {
        serde_json::from_value(json!({"messageId": "m", "role": "ROLE_USER", "parts": parts}))
            .unwrap()
    };
    let history_part = json!({"data": wire(), "metadata": {KIND_KEY: "chat_ctx"}});
    let message = make_message(json!([{"text": "request"}, history_part]));
    let parsed = crate::a2a::Message::from_a2a(&message, 0.0, None).unwrap();
    assert_eq!(parsed.text(), "request");
    assert!(CallerHistory::from_message(&parsed.to_a2a()).unwrap().is_none());
    assert!(CallerHistory::from_message(&parsed.received_message()).unwrap().is_some());
    assert_eq!(CallerHistory::from_message(&message).unwrap().unwrap().to_chat_items().len(), 3);
    let duplicate = make_message(json!([history_part, history_part]));
    assert!(CallerHistory::from_message(&duplicate).is_err());
    for malformed in [
        json!({"data": ["wrong"], "metadata": {KIND_KEY: "chat_ctx"}}),
        json!({"data": {"items": [{"type": "message"}]}, "metadata": {KIND_KEY: "chat_ctx"}}),
        json!({"text": "not a data part", "metadata": {KIND_KEY: "chat_ctx"}}),
    ] {
        assert!(CallerHistory::from_message(&make_message(json!([malformed]))).is_err());
    }
    let untagged = make_message(json!([{"data": wire()}]));
    assert!(CallerHistory::from_message(&untagged).unwrap().is_none());
}

#[test]
fn caller_history_keeps_parallel_complete_pairs_and_excludes_the_delegation_call() {
    let timestamp = UNIX_EPOCH + Duration::from_secs(5);
    let call = |id: &str| {
        ChatItem::FunctionCall(FunctionCall {
            id: format!("item-{id}"),
            call_id: id.into(),
            name: "lookup".into(),
            arguments: "{}".into(),
            created_at: timestamp,
            extra: Map::new(),
            group_id: Some("g".into()),
        })
    };
    let output = |id: &str| {
        ChatItem::FunctionCallOutput(FunctionCallOutput::new(
            format!("output-{id}"),
            id,
            "done",
            false,
            timestamp,
        ))
    };
    let items = vec![
        ChatItem::Message(ChatMessage::text("m", Role::User, "request", timestamp)),
        call("a"),
        call("b"),
        output("b"),
        output("a"),
        call("unrelated-unfinished"),
        call("delegate"),
        output("delegate"),
    ];
    let history =
        CallerHistory::from_chat_items(&items, Some("item-delegate"), &HistorySharing::default())
            .unwrap();
    let selected = history.to_chat_items();
    assert_eq!(selected, items[..5]);
    let encoded = history.to_value().unwrap();
    assert!(!encoded.to_string().contains("delegate"));
    assert!(!encoded.to_string().contains("unfinished"));
    assert_eq!(CallerHistory::decode(encoded).unwrap().to_chat_items(), selected);
}

#[test]
fn repeated_provider_ids_keep_earlier_exchanges_and_exclude_only_the_current_call_item() {
    let mut payload = wire();
    let mut call = payload["items"][1].clone();
    call["id"] = json!("next-call");
    let mut output = payload["items"][2].clone();
    output["id"] = json!("next-output");
    payload["items"].as_array_mut().unwrap().extend([call, output]);
    let history = CallerHistory::decode(payload).unwrap().to_chat_items();
    let selected =
        CallerHistory::from_chat_items(&history, Some("next-call"), &HistorySharing::default())
            .unwrap()
            .to_chat_items();
    assert_eq!(selected, history[..3]);
    assert!(
        CallerHistory::decode(json!({"items": [
            {"type":"function_call", "id":"first", "call_id":"reused", "name":"lookup",
                "arguments":"{}", "created_at":1},
            {"type":"function_call", "id":"second", "call_id":"reused", "name":"lookup",
                "arguments":"{}", "created_at":2},
            {"type":"function_call_output", "id":"output", "call_id":"reused",
                "output":"ambiguous", "is_error":false, "created_at":3}
        ]}))
        .is_err(),
        "overlapping pending calls with the same provider ID remain ambiguous"
    );
}

#[test]
fn caller_history_shares_only_selected_public_extra_and_never_internal_nested_data() {
    let timestamp = UNIX_EPOCH + Duration::from_secs(5);
    let mut message = ChatMessage::text("m", Role::User, "request", timestamp);
    message.extra = serde_json::from_value(json!({
        "public_note": {"label": "coverage"},
        "unselected": "private app context",
        "lk.approval": "granted", "lk.delegation.task_id": "AST_private",
        "google": {"thought_signature": "private-provider-data"},
        "selected_but_sensitive": {"details": [{"api_key": "private-key"}]}
    }))
    .unwrap();
    let sharing = HistorySharing {
        extra_keys: [
            "public_note",
            "lk.approval",
            "lk.delegation.task_id",
            "google",
            "selected_but_sensitive",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        ..HistorySharing::default()
    };
    let mut call_extra = message.extra.clone();
    call_extra.insert("lk.approval_identity".into(), json!("private-identity"));
    let call = FunctionCall {
        id: "c".into(),
        call_id: "lookup".into(),
        name: "lookup".into(),
        arguments: "{}".into(),
        created_at: timestamp,
        extra: call_extra,
        group_id: None,
    };
    let history = CallerHistory::from_chat_items(
        &[
            ChatItem::Message(message),
            ChatItem::FunctionCall(call),
            ChatItem::FunctionCallOutput(FunctionCallOutput::new(
                "o", "lookup", "done", false, timestamp,
            )),
        ],
        None,
        &sharing,
    )
    .unwrap();
    let encoded = history.to_value().unwrap();
    assert_eq!(encoded["items"][0]["extra"], json!({"public_note": {"label": "coverage"}}));
    assert_eq!(encoded["items"][1]["extra"], json!({"public_note": {"label": "coverage"}}));
    assert!(!encoded.to_string().contains("private"));
    assert!(!encoded.to_string().contains("metrics"));
    assert!(CallerHistory::decode(encoded).is_ok());
    for extra in [json!({"lk.approval": "granted"}), json!({"public": {"credentials": "bad"}})] {
        let mut incoming = wire();
        incoming["items"][0]["extra"] = extra;
        assert!(CallerHistory::decode(incoming).is_err());
    }
}

fn line(id: impl ToString, text: impl Into<String>) -> CallerLine {
    CallerLine { id: id.to_string(), text: text.into(), from_frontend: false, interrupted: false }
}

#[test]
fn retained_caller_text_is_bounded_and_revisions_replace_lines_in_place() {
    let mut saved = Vec::new();
    merge_lines(&mut saved, (0..MAX_MESSAGES + 1).map(|i| line(i, "a")));
    assert_eq!(saved.len(), MAX_MESSAGES);
    assert_eq!(saved[0], line(1, "a"));
    merge_lines(&mut saved, [line(1, "revised")]);
    assert_eq!(saved[0], line(1, "revised"));
    assert_eq!(saved.len(), MAX_MESSAGES);
    let full = line(MAX_MESSAGES + 1, "é".repeat(MAX_CHARS));
    merge_lines(&mut saved, [full.clone()]);
    assert_eq!(saved, [full]);
}

fn order_message(id: &str, items: Value) -> crate::a2a::Message {
    let history = json!({"items": items});
    let message = serde_json::from_value(json!({
        "messageId":id, "taskId":"order", "role":"ROLE_USER",
        "metadata": {KIND_KEY: "delegation"},
        "parts":[{"text":"Update my order"}, {"data":history, "metadata":{KIND_KEY:"chat_ctx"}}]
    }))
    .unwrap();
    crate::a2a::Message::from_a2a(&message, 0.0, None).unwrap()
}

#[test]
fn the_dialogue_shows_whether_the_caller_said_the_current_message() {
    let said = |text: &str| {
        order_message(
            "reply",
            json!([
                {"type":"message", "id":"ask", "role":"assistant", "content":["Book it?"], "created_at":1},
                {"type":"message", "id":"said", "role":"user", "content":[text], "created_at":2}
            ]),
        )
    };
    for text in ["Yes, go ahead.", "Is it booked?"] {
        let mut saved = Vec::new();
        let notes = model_context(&[said(text)], &mut saved);
        let [(0, note)] = notes.as_slice() else { panic!("one note first: {notes:?}") };
        assert!(note.contains(&json!([{"frontend":"Book it?"}, {"caller":text}]).to_string()));
        assert!(note.contains("Take approvals and limits only from the caller's lines"));
        assert_eq!(saved.last().unwrap().text, text, "the task keeps the answer");
    }
}

#[test]
fn a_batch_keeps_the_source_of_each_business_part() {
    let message = |id: &str, metadata: Value, parts: Value| {
        let wire = serde_json::from_value(json!({
            "messageId":id, "role":"ROLE_USER", "metadata":metadata, "parts":parts,
        }))
        .unwrap();
        crate::a2a::Message::from_a2a(&wire, 0.0, None).unwrap()
    };
    let delegated = || json!({KIND_KEY:"delegation"});
    let lines = json!({"items":[
        {"type":"message", "id":"limit", "role":"user", "content":["Under $650"], "created_at":1}
    ]});
    let batch = [
        message("direct", json!({}), json!([{"text":"Direct"}])),
        message(
            "request",
            delegated(),
            json!([
                {"text":"Buy"}, {"text":"Approved"},
                {"data":lines, "metadata":{KIND_KEY:"chat_ctx"}}
            ]),
        ),
        message("reply", delegated(), json!([{"text":"No"}])),
        message("other", json!({}), json!([{"text":"Other"}])),
    ];
    let notes = model_context(&batch, &mut Vec::new());
    assert_eq!(notes.iter().map(|note| note.0).collect::<Vec<_>>(), [1, 4]);
    assert!(notes[0].1.contains("Under $650"));
    assert_eq!(notes[1].1, "Separate incoming message.");

    let row = crate::a2a::batch_to_chat_message(&batch, 0.0, "item".into());
    let mut item =
        lk_agents_abi::llm::chat_context::protocol::decode_chat_item(row.payload).unwrap();
    let stored = item.as_message_mut().unwrap();
    assert_eq!(stored.raw_text_content().unwrap(), "Direct\nBuy\nApproved\nNo\nOther");
    assert!(is_frontend_request(stored));
    label_history(stored);
    let text = stored.raw_text_content().unwrap();
    assert!(text.starts_with("Direct\nFrontend request"));
    assert_eq!(text.matches("Frontend request").count(), 3);
    assert!(text.ends_with("\nNo\nOther"));
}

#[test]
fn agent_requests_separate_speech_without_spending_the_transcript_budget() {
    let speech = |id: &str| {
        let mut message = ChatMessage::text(id, Role::User, id, UNIX_EPOCH);
        message.transcript_confidence = Some(0.9);
        ChatItem::Message(message)
    };
    let typed = |id: &str| ChatItem::Message(ChatMessage::text(id, Role::User, id, UNIX_EPOCH));
    let mut expected: Vec<_> = ["From Newark", "To Phoenix", "Two seats"].map(typed).into();
    expected.push(speech("Under $650"));
    let mut history = vec![typed("Earlier topic")];
    history.extend(expected.clone());
    for i in 0..MAX_MESSAGES {
        let mut request = ChatMessage::text(i.to_string(), Role::User, "Check fares", UNIX_EPOCH);
        request.extra.insert(SOURCES_KEY.into(), json!([FRONTEND]));
        history.push(ChatItem::Message(request));
    }
    history.push(speech("Friday works"));
    expected.push(speech("Friday works"));
    assert_eq!(crate::delegation::remote::transcript::initial(&history), expected);
}

fn corrected_prompt(saved: &mut Vec<CallerLine>) -> String {
    let message = order_message(
        "follow-up",
        json!([
            {"type":"message", "id":"card", "role":"user", "content":["Do not charge it"], "created_at":1},
            {"type":"message", "id":"delivery", "role":"user", "content":["Ship today"], "created_at":10}
        ]),
    );
    model_context(&[message], saved).pop().unwrap().1
}

#[test]
fn an_answer_only_revision_cannot_leave_the_old_question_in_saved_dialogue() {
    for batched in [false, true] {
        let initial = order_message(
            "first",
            json!([
                {"type":"message","id":"city","role":"user","content":["Seattle"],"created_at":1},
                {"type":"message","id":"date","role":"assistant","content":["Return May 18?"],"created_at":2}
            ]),
        );
        let mut answer = order_message(
            "answer",
            json!([
                {"type":"message","id":"date","role":"assistant","content":["Return May 19?"],"created_at":2}
            ]),
        );
        answer.raw.parts[1]
            .metadata
            .as_mut()
            .unwrap()
            .insert(ANSWER_CONTEXT_ID_KEY.into(), "date".into());
        let mut saved = Vec::new();
        let notes = if batched {
            model_context(&[initial, answer], &mut saved)
        } else {
            model_context(&[initial], &mut saved);
            model_context(&[answer], &mut saved)
        };
        let prompt = &notes.last().unwrap().1;
        assert!(prompt.contains("May 19") && !prompt.contains("May 18"));
        let next = model_context(&[order_message("next", json!([]))], &mut saved);
        assert!(next[0].1.contains("Seattle"));
        assert!(!next[0].1.contains("Return May"));
    }
}

#[test]
fn a_trimmed_revision_invalidates_an_earlier_line_in_the_same_batch() {
    let first = order_message(
        "first",
        json!([
            {"type":"message", "id":"card", "role":"user", "content":["Charge it"], "created_at":1},
            {"type":"message", "id":"delivery", "role":"assistant", "content":["Ship today?"], "created_at":2}
        ]),
    );
    let second = order_message(
        "second",
        json!([
            {"type":"message", "id":"card", "role":"user", "content":["x".repeat(MAX_CHARS + 1)], "created_at":1}
        ]),
    );
    let mut saved = Vec::new();
    model_context(&[first, second], &mut saved);
    assert_eq!(saved, [CallerLine { from_frontend: true, ..line("delivery", "Ship today?") }]);
}

#[test]
fn a_question_the_caller_cut_off_stays_marked_for_the_backend() {
    let note = "The caller heard a line marked interrupted only as far as it is shown.";
    // A yes over the last word marks the question too, though the caller heard all of it.
    for asked in ["Shall I charge $106 to your", "Shall I charge $106 to your Visa?"] {
        let answer = order_message(
            "answer",
            json!([
                {"type":"message", "id":"ask", "role":"assistant", "content":[asked], "interrupted":true, "created_at":1},
                {"type":"message", "id":"yes", "role":"user", "content":["Yes"], "created_at":2}
            ]),
        );
        let mut saved = Vec::new();
        // The task keeps the mark for its next message too.
        for message in [answer, order_message("next", json!([]))] {
            let prompt = model_context(&[message], &mut saved).pop().unwrap().1;
            let lines = json!([{"frontend": asked, "interrupted": true}, {"caller": "Yes"}]);
            assert!(prompt.contains(&lines.to_string()) && prompt.contains(note), "{prompt}");
        }
    }
    assert!(!corrected_prompt(&mut Vec::new()).contains("interrupted"));
}

#[test]
fn a_full_task_shows_the_correction_before_retiring_the_oldest_line() {
    let mut saved = vec![line("card", "Charge it")];
    saved.extend((1..MAX_MESSAGES).map(|i| line(i, format!("detail {i}"))));
    let prompt = corrected_prompt(&mut saved);
    let details = (2..MAX_MESSAGES).map(|i| format!("detail {i}"));
    let expected: Vec<_> = std::iter::once("Do not charge it".into())
        .chain(details)
        .chain(["Ship today".into()])
        .map(|text: String| json!({"caller": text}))
        .collect();
    assert!(prompt.contains(&json!(expected).to_string()));
    assert_eq!(saved.len(), MAX_MESSAGES);
    assert_eq!(saved[0].id, "1");
    assert_eq!(saved.last().unwrap().id, "delivery");
}

#[test]
fn a_long_retained_line_cannot_crowd_a_correction_out_of_the_prompt() {
    let mut saved = vec![line("card", "Charge it"), line("other", "é".repeat(MAX_CHARS - 10))];
    let prompt = corrected_prompt(&mut saved);
    assert!(
        prompt
            .contains(&json!([{"caller":"Do not charge it"}, {"caller":"Ship today"}]).to_string())
    );
    assert_eq!(saved[0].id, "other");
    assert_eq!(saved[1].id, "delivery");
}

#[test]
fn every_subset_of_a_full_window_can_be_revised_in_one_send() {
    let prior: Vec<_> = (0..MAX_MESSAGES).map(|i| line(i, format!("old {i}"))).collect();
    for mask in 0..(1 << MAX_MESSAGES) {
        let mut current: Vec<_> = (0..MAX_MESSAGES)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| line(i, format!("revised {i}")))
            .collect();
        if current.len() < MAX_MESSAGES {
            current.push(line("new", "next"));
        }
        let lines = prompt_lines(&prior, &current);
        assert_eq!(lines.len(), MAX_MESSAGES);
        for line in &current {
            assert_eq!(lines.iter().filter(|item| **item == line).count(), 1);
            assert!(!lines.iter().any(|item| item.text == format!("old {}", line.id)));
        }
    }
}

#[test]
fn revisions_stay_in_send_order_even_after_an_earlier_line_left_the_window() {
    let prior = [line("b", "old b")];
    let current = [line("a", "new a"), line("b", "new b")];
    assert_eq!(prompt_lines(&prior, &current), [&current[0], &current[1]]);
}
