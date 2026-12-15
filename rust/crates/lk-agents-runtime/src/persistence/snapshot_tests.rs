use serde_json::json;

use super::*;
use lk_agents_storage::testing::Backend;
use lk_agents_storage::{CommitOptions, Holder, RunOptions};

#[tokio::test]
async fn remote_communication_payloads_are_append_only_journal_content_not_routing_copies() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("remote-journal");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("first", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let request = json!({"sequence":0,"request_id":"send","kind":"request_recorded",
        "payload":{"content":"x".repeat(80_000)}});
    let response = json!({"sequence":1,"request_id":"send","kind":"response_received",
        "payload":{"messageId":"receipt","text":"Booked"}});
    let message = json!({"messageId":"outgoing","role":"ROLE_USER",
        "parts":[{"text":"request ".repeat(10_000)}]});
    let task = json!({"id":"task","contextId":"trip",
        "status":{"state":"TASK_STATE_WORKING"},
        "artifacts":[{"artifactId":"report","parts":[{"text":"result ".repeat(10_000)}]}]});
    let mut state = json!({"version":1,"kind":"conversation","state":{
        "frames":{},"chat_history":[],"remote_agents":{"booking":{
            "endpoint":"https://booking.test","events":[request.clone()],
            "requests":{"send":{"dispatch_started":true}},
            "messages":{"outgoing":message.clone()},
            "tasks":{"task":{"task":task.clone(),"input_requests":{},"cancel_requested":false,"next_input":0}}
        }}
    }});
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    state["state"]["remote_agents"]["booking"]["events"]
        .as_array_mut()
        .unwrap()
        .push(response.clone());
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    let raw = partition.info().await.unwrap().unwrap().state;
    assert!(serde_json::to_string(&raw).unwrap().len() < 1000);
    let journal = thread.journal(0, 100).await.unwrap();
    assert_eq!(journal.iter().filter(|entry| entry.payload == request).count(), 1);
    assert_eq!(journal.iter().filter(|entry| entry.payload == response).count(), 1);
    assert_eq!(journal.iter().filter(|entry| entry.payload == message).count(), 1);
    assert_eq!(journal.iter().filter(|entry| entry.payload == task).count(), 1);
    run.commit(CommitOptions::default()).await.unwrap();
    let mut reopened =
        SessionRun::new(partition.open(RunOptions::new("second", ""), &holder).await.unwrap())
            .await
            .unwrap();
    assert_eq!(reopened.state(), Some(&state));
    reopened.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

#[tokio::test]
async fn compact_checkpoints_reuse_values_and_preserve_private_revisions() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("snapshot-test");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("first", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let original = json!({"id": "shared", "text": "x".repeat(80_000)});
    let mut state = json!({"version": 1, "kind": "conversation", "state": {"frames": {
        "root": {"history": [original.clone()], "visible_dialogue": [original.clone()]},
        "child": {"history": [original.clone()], "visible_dialogue": []}
    }}});
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    let journal = thread.journal(0, 100).await.unwrap();
    assert_eq!(journal.iter().filter(|row| row.r#type == "value").count(), 3);
    let raw = partition.info().await.unwrap().unwrap().state;
    assert!(serde_json::to_string(&raw).unwrap().len() < 1000);
    let restored = hydrate(&partition, raw, &[]).await.unwrap();
    assert_eq!(restored, Some(state.clone()));

    // One fork edits the shared item; the other must keep the exact old revision.
    state["state"]["frames"]["root"]["history"][0]["text"] = json!("edited");
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    run.commit(CommitOptions::default()).await.unwrap();
    let mut reopened =
        SessionRun::new(partition.open(RunOptions::new("second", ""), &holder).await.unwrap())
            .await
            .unwrap();
    assert_eq!(reopened.state(), Some(&state));
    reopened.checkpoint(state.clone(), vec![]).await.unwrap();
    let journal = thread.journal(0, 100).await.unwrap();
    assert_eq!(journal.iter().filter(|row| row.r#type == "value").count(), 5);
    reopened.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

#[tokio::test]
async fn compaction_keeps_every_reference_unfinished_remote_work_and_inputs_pin() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("unfinished-remote");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("first", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let question = json!({"messageId":"which-day","role":"ROLE_AGENT",
        "parts":[{"text":"Which day? ".repeat(5_000)}]});
    let held = json!({"messageId":"friday","role":"ROLE_USER","taskId":"booking",
        "contextId":"trip","parts":[{"text":"Friday"}]});
    let working = json!({"id":"booking","contextId":"trip",
        "status":{"state":"TASK_STATE_INPUT_REQUIRED","message":question.clone()},
        "artifacts":[{"artifactId":"draft","parts":[{"text":"draft ".repeat(5_000)}]}]});
    let human = json!({"id":"human-friday","type":"message","role":"user",
        "content":["Friday"]});
    let mut state = json!({"version":1,"kind":"conversation","state":{
        "chat_history":[human.clone()],
        "frames":{"root":{"history":[human.clone()],"visible_dialogue":[human.clone()],
            "input_requests":{"booking/0":{"source_message":question.clone(),
                "response_message":held.clone(),"state":"responding"}}}},
        "remote_agents":{"booking":{
            "endpoint":"https://booking.test",
            "events":[{"sequence":0,"request_id":"send","kind":"request_recorded",
                "payload":{"message":question.clone()}}],
            "requests":{
                "send":{"method":"SendStreamingMessage","request_event":0,
                    "dispatch_started":true,"ended":true,
                    "task":{"task_id":"booking","context_id":"trip"},
                    "origin":{"call_id":"call-1"},"input_request":null},
                "answer":{"method":"SendStreamingMessage","request_event":1,
                    "dispatch_started":true,"ended":false,
                    "task":{"task_id":"booking","context_id":"trip"},
                    "origin":null,"input_request":{"remote_id":"booking","task_id":"booking",
                        "context_id":"trip","occurrence":"0"}}},
            "messages":{"which-day":question.clone(),"friday":held.clone()},
            "tasks":{"booking":{"task":working.clone(),"cancel_requested":true,
                "next_input":1,"input_requests":{"0":{"state":"responding",
                    "source_message_id":"which-day","response_message_id":"friday",
                    "presented_message_id":"human-friday","human_response_id":"human-friday"}}}},
            "default_context_id":"trip"
        }}
    }});
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    // A later checkpoint adds communication; the unfinished task, its input occurrence and the
    // uncertain response keep pointing at revisions written by the earlier checkpoint.
    state["state"]["remote_agents"]["booking"]["events"]
        .as_array_mut()
        .unwrap()
        .push(json!({"sequence":1,"request_id":"answer","kind":"request_recorded",
            "payload":{"message":held.clone()}}));
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    let raw = partition.info().await.unwrap().unwrap().state;
    assert!(serde_json::to_string(&raw).unwrap().len() < 4000, "content stays out of routing");
    let packed = &raw.as_ref().unwrap()["state"]["remote_agents"]["booking"];
    assert_eq!(packed["requests"], state["state"]["remote_agents"]["booking"]["requests"]);
    assert_eq!(
        packed["tasks"]["booking"]["input_requests"],
        state["state"]["remote_agents"]["booking"]["tasks"]["booking"]["input_requests"]
    );
    let journal = thread.journal(0, 100).await.unwrap();
    for pinned in [&question, &held, &working] {
        assert_eq!(journal.iter().filter(|entry| &entry.payload == pinned).count(), 1);
    }
    run.commit(CommitOptions::default()).await.unwrap();

    // A fresh owner reuses the hydrated references; a further compact checkpoint and another
    // restart still resolve every revision unfinished work depends on.
    let mut second =
        SessionRun::new(partition.open(RunOptions::new("second", ""), &holder).await.unwrap())
            .await
            .unwrap();
    assert_eq!(second.state(), Some(&state));
    state["state"]["remote_agents"]["booking"]["requests"]["answer"]["ended"] = json!(true);
    second.checkpoint(state.clone(), vec![]).await.unwrap();
    second.commit(CommitOptions::default()).await.unwrap();
    let journal = thread.journal(0, 100).await.unwrap();
    for pinned in [&question, &held, &working] {
        assert_eq!(journal.iter().filter(|entry| &entry.payload == pinned).count(), 1);
    }
    let mut third =
        SessionRun::new(partition.open(RunOptions::new("third", ""), &holder).await.unwrap())
            .await
            .unwrap();
    assert_eq!(third.state(), Some(&state));
    third.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

#[tokio::test]
async fn a_missing_immutable_revision_is_an_error() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    thread.ensure_schema().await.unwrap();
    let packed = json!({"version": 1, "kind": "conversation", "storage_version": STORAGE_VERSION,
        "state": {"frames": {"root": {"history": "missing", "visible_dialogue": "missing"}}}});
    assert!(matches!(
        hydrate(&thread.partition("default"), Some(packed), &[]).await,
        Err(StorageError::Invalid(_))
    ));
    fixture.cleanup(&[&thread]).await;
}

#[tokio::test]
async fn long_histories_do_not_grow_the_routing_snapshot() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("long-history");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("long", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let items: Vec<_> = (0..2500).map(|index| json!({"id":index,"text":"saved"})).collect();
    let state = json!({"version":1,"kind":"conversation","state":{"frames":{"root":{
        "history":items,"visible_dialogue":[]
    }}}});
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    let raw = partition.info().await.unwrap().unwrap().state;
    assert!(serde_json::to_string(&raw).unwrap().len() < 1000);
    let hydrated = hydrate(&partition, raw, &[]).await.unwrap();
    assert_eq!(hydrated, Some(state));
    run.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

/// Encoding microbenchmark only: excludes transport, fencing and whole-task JSON rewrites.
/// Local debug-build measurement through the real fenced SQLite checkpoint path.
#[tokio::test]
#[ignore = "manual long-history checkpoint and reader latency measurement"]
#[allow(clippy::print_stdout, reason = "an explicitly invoked benchmark reports its measurements")]
async fn long_history_checkpoint_latency_benchmark() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("latency-benchmark");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("stream", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let history: Vec<_> = (0..2000)
        .map(|index| {
            json!({"id":format!("message-{index}"),"type":"message",
            "role":"assistant","content":["word ".repeat(100)],"created_at":1700000000})
        })
        .collect();
    let mut state = json!({"version":1,"kind":"conversation","state":{"frames":{"root":{
        "history":history,"visible_dialogue":[]
    }}}});
    let started = std::time::Instant::now();
    run.checkpoint(state.clone(), vec![]).await.unwrap();
    let initial = started.elapsed();
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    let started = std::time::Instant::now();
    for index in 0..100 {
        state["state"]["frames"]["root"]["history"][1999]["content"] =
            json!(["token ".repeat(index + 1)]);
        let checkpoint_started = std::time::Instant::now();
        run.checkpoint(state.clone(), vec![]).await.unwrap();
        writes.push(checkpoint_started.elapsed());
        let read_started = std::time::Instant::now();
        let raw = partition.info().await.unwrap().unwrap().state;
        let restored = hydrate(&partition, raw, &[]).await.unwrap();
        reads.push(read_started.elapsed());
        assert_eq!(restored.as_ref(), Some(&state));
    }
    let elapsed = started.elapsed();
    writes.sort();
    reads.sort();
    let packed = partition.info().await.unwrap().unwrap().state.unwrap();
    println!(
        "SQLite fenced checkpoints: 2000 messages, 100 partial revisions; initial={initial:?}, \
         write_p50={:?}, write_p95={:?}, write_max={:?}, read_p50={:?}, read_p95={:?}, \
         combined_iterations_per_second={:.1}, routing_bytes={}",
        writes[50],
        writes[95],
        writes[99],
        reads[50],
        reads[95],
        100.0 / elapsed.as_secs_f64(),
        serde_json::to_vec(&packed).unwrap().len()
    );
    run.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

/// A voice conversation's routing state refers to the partition's rows instead of copying them:
/// it stays the same as the conversation grows, no `value` entry is written for it, and a
/// fresh owner reads the whole history back.
#[tokio::test]
async fn the_voice_history_refers_to_the_partition_rows() {
    use lk_agents_abi::llm::chat_context::protocol::encode_chat_item;
    use lk_agents_abi::{ChatItem, ChatMessage, Role};

    let fixture = Backend::Sqlite.fixture(None).await;
    let thread = fixture.thread().await;
    let partition = thread.partition("default");
    let holder = Holder::new("voice-rows");
    let mut run =
        SessionRun::new(partition.open(RunOptions::new("voice", ""), &holder).await.unwrap())
            .await
            .unwrap();
    let said = |id: &str, role, text: &str| {
        ChatItem::Message(ChatMessage::text(id, role, text, std::time::UNIX_EPOCH))
    };
    let mut history =
        vec![said("ask", Role::User, "Book a table."), said("ok", Role::Assistant, "Done.")];
    let state =
        crate::persistence::session_state::voice_value("desk".into(), history.clone(), None)
            .unwrap();
    run.checkpoint(state.clone(), history.iter().map(encode_chat_item).collect()).await.unwrap();
    let first = partition.info().await.unwrap().unwrap().state;

    history.push(said("thanks", Role::User, "Thanks."));
    let grown = crate::persistence::session_state::voice_value(
        "desk".into(),
        history.clone(),
        Some(&state),
    )
    .unwrap();
    run.checkpoint(grown.clone(), history.iter().map(encode_chat_item).collect()).await.unwrap();
    assert_eq!(
        partition.info().await.unwrap().unwrap().state,
        first,
        "the routing row is unchanged"
    );
    let journal = thread.journal(0, 100).await.unwrap();
    assert_eq!(journal.iter().filter(|row| row.r#type == "value").count(), 0);
    run.commit(CommitOptions::default()).await.unwrap();

    let mut reopened =
        SessionRun::new(partition.open(RunOptions::new("next", ""), &holder).await.unwrap())
            .await
            .unwrap();
    assert_eq!(reopened.state(), Some(&grown));
    reopened.commit(CommitOptions::default()).await.unwrap();
    fixture.cleanup(&[&thread]).await;
}

/// Equal content is one value whatever order its keys were built in: the key is the hash of its
/// canonical JSON, not of the order `serde_json` preserves.
#[test]
fn a_value_key_does_not_depend_on_key_order() {
    let state = |remote: Value| {
        json!({"version": 1, "kind": "conversation", "state": {"frames": {}, "remote_agents": {
            "booking": {"messages": {"m": remote}}
        }}})
    };
    let (first, _) = pack(&state(json!({"role": "ROLE_USER", "parts": []})), &[]).unwrap();
    let (second, _) = pack(&state(json!({"parts": [], "role": "ROLE_USER"})), &[]).unwrap();
    assert_eq!(first, second);
}
