use super::*;

/// A turn that ends holding its lease releases it before it waits on a managed execution, and
/// stops waiting at the teardown deadline: the lease never lapses unrenewed under a live worker.
#[tokio::test(start_paused = true)]
async fn a_failed_turn_releases_its_lease_before_its_execution_settles() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread_on(lk_agents_storage::testing::tasks()).await;
    faults.fail_next_commit(lk_agents_storage::testing::WriteFault::RefuseTooLarge);
    let host = Fake::new(Behavior::Lingering("done"));
    let desk = turn(&s, host, Some(Policy::Live));
    let run = desk.run(a2a("hello", "m1", None, None), Some("AST_1".into()));

    let r = tokio::time::timeout(Duration::from_secs(15), run).await.expect("the turn returns");

    assert_eq!(r.unwrap().task.status, TaskState::Failed);
    let partition = s.partition(PARTITION_KEY).info().await.unwrap().unwrap();
    assert_eq!(partition.lease_expires_at_ms, 0, "released, not left to lapse");
    assert!(history_texts(&s).await.is_empty(), "nothing written after the refusal");
    fx.cleanup(&[&s]).await;
}

/// A failed turn's tasks read `failed`: its managed execution is cancelled, not left to act.
#[tokio::test(start_paused = true)]
async fn a_failed_turns_managed_execution_is_cancelled() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread_on(lk_agents_storage::testing::tasks()).await;
    faults.fail_next_commit(lk_agents_storage::testing::WriteFault::RefuseTooLarge);
    let outcome = Arc::new(Mutex::new(None));
    let host = Fake::new(Behavior::Settling { output: "done", outcome: outcome.clone() });
    let desk = turn(&s, host, Some(Policy::Live));
    let run = desk.run(a2a("hello", "m1", None, None), Some("AST_1".into()));

    let r = tokio::time::timeout(Duration::from_secs(15), run).await.expect("the turn returns");
    tokio::time::sleep(Duration::from_secs(60)).await;

    assert_eq!(r.unwrap().task.status, TaskState::Failed);
    assert_eq!(*outcome.lock(), Some("cancelled"));
    fx.cleanup(&[&s]).await;
}

/// A turn that ended well leaves its managed execution, still settling at the teardown
/// deadline, to finish.
#[tokio::test(start_paused = true)]
async fn a_managed_execution_still_settling_at_the_deadline_is_left_to_finish() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, _) = fx.faulty_thread_on(lk_agents_storage::testing::tasks()).await;
    let outcome = Arc::new(Mutex::new(None));
    let host = Fake::new(Behavior::Settling { output: "done", outcome: outcome.clone() });
    let desk = turn(&s, host, Some(Policy::Live));
    let run = desk.run(a2a("hello", "m1", None, None), Some("AST_1".into()));

    let r = tokio::time::timeout(Duration::from_secs(15), run).await.expect("the turn returns");
    tokio::time::sleep(Duration::from_secs(60)).await;

    assert_eq!(r.unwrap().task.status, TaskState::Completed);
    assert_eq!(*outcome.lock(), Some("ended"));
    fx.cleanup(&[&s]).await;
}

/// A queue turn on `s` whose handler blocks: the turn's result, once its handler has entered.
async fn blocked_turn(s: &Thread) -> tokio::task::JoinHandle<Result<TurnResult, StorageError>> {
    let (entered, gate) = (Gate::new(), Gate::new());
    let host = Fake::new(Behavior::Slow { entered: entered.clone(), gate, output: "slow" });
    let desk = turn(s, host, Some(Policy::Queue));
    let run = tokio::spawn(async move {
        desk.run(a2a("Book a flight", "m1", None, None), Some("AST_1".into())).await
    });
    entered.wait().await;
    run
}

/// A turn whose lease lapsed with nobody taking the partition fails its task: no other holder
/// would.
#[tokio::test(start_paused = true)]
async fn a_turn_that_lost_its_lease_fails_its_task() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread_on(lk_agents_storage::testing::tasks()).await;
    let run = blocked_turn(&s).await;

    faults.unreachable_for(Duration::from_secs(12));

    let r = tokio::time::timeout(Duration::from_secs(30), run).await.expect("the turn returns");
    assert_eq!(r.unwrap().unwrap().task.status, TaskState::Failed);
    fx.cleanup(&[&s]).await;
}

/// The holder that took the partition owns its rows: the turn that lost it fails none of them
/// and answers its task as that holder left it.
#[tokio::test(start_paused = true)]
async fn a_turn_whose_partition_was_taken_leaves_the_new_holders_row() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, _) = fx.faulty_thread_on(lk_agents_storage::testing::tasks()).await;
    let run = blocked_turn(&s).await;

    fx.orphan_lease(PARTITION_KEY, "other").await;

    let r = tokio::time::timeout(Duration::from_secs(30), run).await.expect("the turn returns");
    assert_eq!(r.unwrap().unwrap().task.status, TaskState::Working);
    let row = s.partition(PARTITION_KEY).task("AST_1").await.unwrap().unwrap();
    assert_eq!(row.status, TaskState::Working);
    fx.cleanup(&[&s]).await;
}
