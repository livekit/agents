//! How a turn hears its client's cancel, over a database that is slow or refuses.
use super::*;

/// A handler goes on and answers while the read of its task's status is slow.
#[tokio::test]
async fn a_slow_status_read_does_not_hold_the_handler() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread().await;
    let (entered, gate) = (Gate::new(), Gate::new());
    let host = Fake::new(Behavior::Slow {
        entered: entered.clone(),
        gate: gate.clone(),
        output: "booked",
    });
    let running = turn(&s, host, Some(Policy::Queue));
    let running = tokio::spawn(async move {
        running.run(a2a("book", "m1", None, None), Some("AST_1".into())).await
    });
    entered.wait().await;
    faults.stall_next_read("SELECT status FROM tasks").wait().await.unwrap();
    gate.set();
    let answered = tokio::time::timeout(Duration::from_secs(5), running)
        .await
        .expect("the read holds the handler");
    assert_eq!(answered.unwrap().unwrap().task.status, TaskState::Completed);
    fx.cleanup(&[&s]).await;
}

/// The status read goes on while a report of the handler is saved, so neither waits for the other.
#[tokio::test]
async fn a_status_read_goes_on_while_a_report_is_saved() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread().await;
    let (saved, release) = faults.hold_next_receipt("UPDATE partitions SET state =");
    let asked = faults.stall_next_read("SELECT status FROM tasks");
    let host = Fake::new(Behavior::Saver { entered: Gate::new() });
    let running = turn(&s, host, Some(Policy::Queue));
    let running = tokio::spawn(async move {
        running.run(a2a("book", "m1", None, None), Some("AST_1".into())).await
    });
    saved.wait().await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), asked.wait())
        .await
        .expect("the save holds the read")
        .unwrap();
    release.resolve(());
    running.abort();
    let _ = running.await;
    fx.cleanup(&[&s]).await;
}

/// A message whose first open was refused runs like any other: a client's cancel only asks its
/// handler to stop.
#[tokio::test]
async fn a_cancel_after_a_refused_open_does_not_say_the_turn_closes() {
    let fx = Backend::Sqlite.fixture(None).await;
    let (s, faults) = fx.faulty_thread().await;
    let other = fx.thread().await;
    let holder = lk_agents_storage::Holder::new("other");
    let peek = RunOptions::new("peek", "AST_peek");
    let mut held = other.partition(PARTITION_KEY).open(peek, &holder).await.unwrap();
    let open = "SELECT 1 FROM tasks older";
    let (refused, release) = faults.hold_next_receipt(open);
    let entered = Gate::new();
    let host = Fake::new(Behavior::Saver { entered: entered.clone() });
    let running = turn(&s, host.clone(), Some(Policy::Batch));
    let running = tokio::spawn(async move {
        running.run(a2a("book", "m1", None, None), Some("AST_1".into())).await
    });
    refused.wait().await.unwrap();
    // the turn opens again only once it has heard the refusal
    let (again, release_again) = faults.hold_next_receipt(open);
    release.resolve(());
    again.wait().await.unwrap();
    held.abandon(RunOutcome::Canceled, "done").await.unwrap();
    release_again.resolve(());
    tokio::time::timeout(Duration::from_secs(10), entered.wait()).await.expect("the turn runs");
    s.partition(PARTITION_KEY).cancel_task("AST_1", Default::default()).await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), running)
        .await
        .expect("the turn ends")
        .unwrap()
        .unwrap();
    assert_eq!(*host.updates.lock(), [("AST_1".to_owned(), "closing: false".to_owned())]);
    fx.cleanup(&[&s, &other]).await;
}
