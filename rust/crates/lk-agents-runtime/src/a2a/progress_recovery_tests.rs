//! Lose the worker process after its progress commit, without running lease cleanup.
use super::*;
use lk_agents_abi::agent::run::{RunOutcome as AgentOutcome, RunResult};
use lk_agents_abi::session::snapshot::SessionSnapshot;
use lk_agents_abi::text_session::{LiveTurnReport, TextSessionTurn};
use lk_agents_storage::{
    Storage, backends::sqlite::SqliteStorage, testing::threads, thread::LeaseTiming,
};

const TTL: Duration = Duration::from_secs(2);
const RENEW: Duration = Duration::from_millis(400);
const CRASHED: i32 = 42;

struct Booking;

impl TurnHost for Booking {
    fn handle<'a>(
        &'a self,
        _: &lk_agents_abi::telemetry::Cx,
        ctx: &'a TurnContext,
        turn: Arc<dyn HandlerPort>,
        _: Arc<dyn lk_agents_abi::invoke::Cancellation>,
    ) -> lk_agents_abi::BoxFuture<'a, Result<lk_agents_abi::a2a::turn::HandlerOutput, ProviderError>>
    {
        Box::pin(async move {
            turn.progress("Checking availability".into()).await;
            let report = LiveTurnReport {
                turn: 1,
                origin: turn.live_origin().unwrap(),
                working: true,
                result: Box::new(Ok(TextSessionTurn {
                    result: RunResult {
                        outcome: AgentOutcome::NoOutput,
                        interrupted: false,
                        new_messages: vec![],
                        all_messages: vec![],
                        usage: Default::default(),
                        verbatim: None,
                        pending_call: None,
                        input_requirements: vec![],
                    },
                    state: SessionSnapshot::new(
                        "session".into(),
                        ctx.task_id.clone(),
                        "desk".into(),
                    ),
                })),
            };
            turn.live_turn(report).await.unwrap().await.unwrap();
            std::process::exit(CRASHED);
        })
    }
}

#[tokio::test]
async fn a_crash_after_progress_never_replays_the_booking() {
    let message = a2a("Book a room", "booking", None, None);
    if let Some(dir) = std::env::var_os("LK_A2A_CRASH_DIR") {
        let storage = SqliteStorage::open(
            std::path::Path::new(&dir),
            LeaseTiming::new(TTL, RENEW).unwrap(),
            threads(),
        )
        .await
        .unwrap();
        let db = storage.open(&std::env::var("LK_A2A_CRASH_THREAD").unwrap()).await.unwrap();
        let worker = Turn::new(
            db,
            "owner",
            PARTITION_KEY,
            Arc::new(Booking),
            clock(),
            spawner(),
            options(Some(Policy::Live)),
        );
        let result = tokio::time::timeout(Duration::from_secs(10), worker.run(message, None)).await;
        panic!("worker did not commit progress: {result:?}");
    }

    let fx = Backend::Sqlite.fixture(Some((TTL, RENEW))).await;
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a2a::tests::progress_recovery::a_crash_after_progress_never_replays_the_booking",
            "--nocapture",
        ])
        .env("LK_A2A_CRASH_DIR", fx.dir.as_ref().unwrap())
        .env("LK_A2A_CRASH_THREAD", &fx.thread_id)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(CRASHED));

    let db = fx.thread().await;
    let partition = db.partition(PARTITION_KEY);
    let task = partition.task_for_message("booking").await.unwrap().unwrap();
    assert_eq!(task.status, TaskState::Working);
    assert!(partition.inbox(true).await.unwrap().is_empty());
    let host = Fake::new(Behavior::Echo);
    let result = tokio::time::timeout(
        Duration::from_secs(10),
        run_turn(&db, message, Some(Policy::Live), host.clone()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result.task.task_id, task.task_id);
    assert_eq!(result.task.status, TaskState::Failed);
    assert_eq!(
        json_of(&result.task.data.status_message)["metadata"]
            [lk_agents_abi::a2a::metadata::REASON_KEY],
        "worker-lost"
    );
    assert!(host.calls().is_empty());
    fx.cleanup(&[&db]).await;
}
