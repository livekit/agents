use super::*;

static AFTER_QUESTION: tokio::sync::Notify = tokio::sync::Notify::const_new();
static ASK: tokio::sync::Notify = tokio::sync::Notify::const_new();
static COMPLETE: tokio::sync::Notify = tokio::sync::Notify::const_new();

host!(Overlapping, |ctx, turn| {
    use lk_agents_abi::agent::run::RunQuestion;
    use lk_agents_abi::agent::run::{RunOutcome, RunResult, SayOutcome};
    use lk_agents_abi::text_session::{LiveTurnReport, TextSessionTurn};
    let report = |number, working, outcome| {
        let origin = turn.live_origin().unwrap();
        let state = lk_agents_abi::session::snapshot::SessionSnapshot::new(
            "session".into(),
            ctx.task_id.clone(),
            "desk".into(),
        );
        LiveTurnReport {
            turn: number,
            origin,
            working,
            result: Box::new(Ok(TextSessionTurn {
                result: RunResult {
                    outcome,
                    interrupted: false,
                    new_messages: vec![],
                    all_messages: vec![],
                    usage: Default::default(),
                    verbatim: None,
                    pending_call: None,
                    input_requirements: vec![],
                },
                state,
            })),
        }
    };
    match ctx.batch.last().unwrap().message_id.as_deref().unwrap() {
        "start" => HandlerOutput { input_required: Some("Where?".into()), ..Default::default() },
        "answer" => {
            turn.live_turn(report(1, true, RunOutcome::NoOutput)).await.unwrap().await.unwrap();
            let text = lk_agents_abi::ChatMessage::text(
                "still-running",
                lk_agents_abi::Role::Assistant,
                "Checking.",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(text).await, SayOutcome::Delivered));
            turn.progress("checking".into()).await;
            ASK.notified().await;
            let question = RunOutcome::InputRequired(RunQuestion {
                question: "Which room?".into(),
                verbatim: false,
            });
            turn.live_turn(report(2, true, question)).await.unwrap().await.unwrap();
            let late = lk_agents_abi::ChatMessage::text(
                "after-question",
                lk_agents_abi::Role::Assistant,
                "Late output",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(late).await, SayOutcome::Failed));
            turn.progress("late progress".into()).await;
            AFTER_QUESTION.notify_one();

            drop(
                turn.live_turn(report(
                    3,
                    false,
                    RunOutcome::InputRequired(RunQuestion {
                        question: "When?".into(),
                        verbatim: false,
                    }),
                ))
                .await
                .unwrap(),
            );
            HandlerOutput::default()
        }
        "date" | "peer-date" => {
            HandlerOutput { output: Some(json!("confirmed")), ..Default::default() }
        }
        _ => {
            turn.progress("searching".into()).await;
            let exact = lk_agents_abi::ChatMessage::text(
                "ref",
                lk_agents_abi::Role::Assistant,
                "Room 12",
                std::time::UNIX_EPOCH,
            );
            assert!(matches!(turn.say(exact).await, SayOutcome::Delivered));
            let question = RunOutcome::InputRequired(RunQuestion {
                question: "Which hotel?".into(),
                verbatim: false,
            });
            turn.live_turn(report(4, true, question)).await.unwrap().await.unwrap();
            COMPLETE.notified().await;
            drop(
                turn.live_turn(report(
                    5,
                    false,
                    RunOutcome::InputRequired(RunQuestion {
                        question: "Check-in?".into(),
                        verbatim: false,
                    }),
                ))
                .await
                .unwrap(),
            );
            HandlerOutput::default()
        }
    }
});

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn live_continuation_can_ask_while_a_peer_streams_on_the_same_door() {
    let store = Backend::streaming_store().await;
    let mut live = config();
    live.options.policy = PolicySpec::All(Policy::Live);
    let env = lk_agents_net::env::ProcessEnv::current_runtime();
    let door = Door::new(&env, store.namespace.clone(), live, Arc::new(Overlapping), None).unwrap();
    let send = |message| {
        door.dispatch(
            body("SendStreamingMessage", json!({"message":message})),
            principal(true),
            None,
            None,
            None,
            None,
            None,
        )
    };
    let run = async {
        let start =
            send(json!({"messageId":"start","role":"ROLE_USER","parts":[{"text":"book"}]})).await;
        let task = frame_of(&start.next().await.unwrap().unwrap()).1["task"].clone();
        while start.next().await.unwrap().is_some() {}
        let owner = send(json!({"messageId":"answer","taskId":task["id"],"contextId":task["contextId"],"role":"ROLE_USER","parts":[{"text":"Dublin"}]})).await;
        assert_eq!(frame_of(&owner.next().await.unwrap().unwrap()).1["task"]["id"], task["id"]);
        let exact = frame_of(&owner.next().await.unwrap().unwrap()).1;
        assert_eq!(exact["statusUpdate"]["status"]["message"]["messageId"], "still-running");
        assert_eq!(
            frame_of(&owner.next().await.unwrap().unwrap()).1["statusUpdate"]["taskId"],
            task["id"]
        );
        let peer = send(json!({"messageId":"peer","contextId":task["contextId"],"role":"ROLE_USER","parts":[{"text":"room"}]})).await;
        let id = frame_of(&peer.next().await.unwrap().unwrap()).1["task"]["id"].clone();
        assert_ne!(id, task["id"]);
        let progress = frame_of(&peer.next().await.unwrap().unwrap()).1;
        assert_eq!(progress["statusUpdate"]["taskId"], id);
        let exact = frame_of(&peer.next().await.unwrap().unwrap()).1;
        assert_eq!(exact["statusUpdate"]["taskId"], id);
        assert_eq!(exact["statusUpdate"]["status"]["message"]["messageId"], "ref");
        ASK.notify_one();
        let (cursor, question) = frame_of(&owner.next().await.unwrap().unwrap());
        assert_eq!(state(&question), Some("TASK_STATE_INPUT_REQUIRED"));
        assert_eq!(
            question["statusUpdate"]["status"]["message"]["parts"][0]["text"],
            "Which room?"
        );
        assert!(owner.next().await.unwrap().is_none());
        AFTER_QUESTION.notified().await;
        let (peer_cursor, question) = frame_of(&peer.next().await.unwrap().unwrap());
        assert_eq!(
            question["statusUpdate"]["status"]["message"]["parts"][0]["text"],
            "Which hotel?"
        );
        assert!(peer.next().await.unwrap().is_none());
        COMPLETE.notify_one();

        // Each sibling's next question belongs to its task stream, not the closed response.
        let streams = store.namespace.task_streams().await.unwrap().unwrap();
        let mut questions = Vec::new();
        for (task_id, cursor, expected, message_id) in [
            (task["id"].as_str().unwrap(), cursor, "When?", "date"),
            (id.as_str().unwrap(), peer_cursor, "Check-in?", "peer-date"),
        ] {
            let tail = streams.read(task_id, &cursor.unwrap(), true).await.unwrap();
            assert!(!tail.closed);
            let [(when, event)] = tail.records.as_slice() else {
                panic!("expected only the next question: {tail:?}")
            };
            assert_eq!(event["statusUpdate"]["status"]["message"]["parts"][0]["text"], expected);
            questions.push((task_id, message_id, when.clone(), event.clone()));
        }
        for (task_id, message_id, when, event) in questions {
            let answered = frames(
                &door,
                "SendStreamingMessage",
                json!({"message":{
                    "messageId":message_id, "taskId":task_id, "contextId":task["contextId"],
                    "role":"ROLE_USER", "parts":[{"text":"Friday"}]
                }}),
            )
            .await;
            assert!(
                answered.iter().all(|(cursor, _)| cursor.is_some()),
                "{message_id}: {answered:?}"
            );
            assert_eq!(state(&answered.last().unwrap().1), Some("TASK_STATE_COMPLETED"));
            let replay = frames(
                &door,
                "SubscribeToTask",
                json!({"id":task_id, "contextId":task["contextId"], "offset":"-1"}),
            )
            .await;
            assert!(replay.ends_with(&answered));
            assert_eq!(replay[replay.len() - answered.len() - 1], (Some(when), event));
        }
    };
    tokio::time::timeout(Duration::from_secs(10), run)
        .await
        .expect("both responses finish independently");
    door.aclose().await;
    store.close().await;
}
