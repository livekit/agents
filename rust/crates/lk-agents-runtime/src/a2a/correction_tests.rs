//! The order and the answers of a task's message and the follow-ups that wait for it.

use super::*;
use lk_agents_core::a2a::artifact_text;
use lk_agents_net::clock::SimClock;
use lk_agents_net::owned::Background;
use lk_agents_storage::backends::sqlite::{FileConnection, Workers};
use lk_agents_storage::testing::TempDir;
use lk_agents_storage::thread::LeaseTiming;
use lk_agents_storage::thread::run::{LEASE_WAIT_TIMEOUT, TaskPatch};
use lk_agents_storage::{Holder, TaskPickup};

/// A thread whose database reads the paused clock, and what sends it a `queue` message: its id,
/// the task it names, its debounce and what its handler does.
async fn ordered_thread() -> (
    TempDir,
    Thread,
    impl Fn(&str, Option<&str>, Duration, Behavior) -> tokio::task::JoinHandle<TurnResult>,
) {
    let (dir, clock) = (TempDir::new("lk-agents-order-"), Arc::new(SimClock::new()));
    let spawner = spawner()().unwrap();
    let background = Background::new(Arc::default(), spawner.clone(), clock.clone());
    let workers = Workers { spawner, background: background.clone() };
    let conn = FileConnection::open(dir.0.join("thread.sqlite"), true, workers).await.unwrap();
    let timing = LeaseTiming::default();
    let s = Thread::new(Arc::new(conn), "AT_1", timing, Default::default(), background);
    let s = s.await.unwrap();
    let thread = s.clone();
    let send = move |id: &str, target: Option<&str>, debounce: Duration, behavior: Behavior| {
        let debounce = DebounceSpec::All(debounce);
        let options = TurnOptions { debounce, ..options(Some(Policy::Queue)) };
        let (host, clock) = (Fake::new(behavior), clock.clone());
        let turn =
            Turn::new(thread.clone(), id, PARTITION_KEY, host, clock, super::spawner(), options);
        let (message, task_id) = (a2a(id, id, None, target), Some(format!("AST_{id}")));
        tokio::spawn(async move { turn.run(message, task_id).await.unwrap() })
    };
    (dir, s, send)
}

/// Corrections that wait longer than the lease timeout still run in the order they arrived,
/// whichever polls first once the partition is free. The database reads the paused clock too.
#[tokio::test(start_paused = true)]
async fn corrections_keep_their_order_after_a_wait_past_the_lease_timeout() {
    for release_ms in (0..1000).step_by(100) {
        let (_dir, _s, send) = ordered_thread().await;
        let (entered, gate) = (Gate::new(), Gate::new());
        let slow =
            Behavior::Slow { entered: entered.clone(), gate: gate.clone(), output: "booked" };
        let first = send("friday", None, Duration::ZERO, slow);
        entered.wait().await;
        let saturday = send("saturday", Some("AST_friday"), Duration::ZERO, Behavior::Echo);
        tokio::time::sleep(Duration::from_millis(300)).await;
        let sunday = send("sunday", Some("AST_friday"), Duration::ZERO, Behavior::Echo);
        tokio::time::sleep(LEASE_WAIT_TIMEOUT * 3 / 2 + Duration::from_millis(release_ms)).await;
        gate.set();
        for reply in [first, saturday, sunday] {
            let answer = artifact_text(&reply.await.unwrap().task);
            assert_eq!(answer, Some(json!("reply to: sunday")), "released at {release_ms} ms");
        }
    }
}

/// A message that a correction waits for keeps its place when its own wait runs out behind other
/// work: both have their turn, and both requests end on the corrected answer.
#[tokio::test(start_paused = true)]
async fn a_message_whose_wait_ran_out_still_runs_before_its_correction() {
    let (_dir, s, send) = ordered_thread().await;
    let (entered, gate) = (Gate::new(), Gate::new());
    let slow = Behavior::Slow { entered: entered.clone(), gate: gate.clone(), output: "parked" };
    let parking = send("parking", None, Duration::ZERO, slow);
    entered.wait().await;
    let friday = send("friday", None, Duration::ZERO, Behavior::Echo);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let saturday = send("saturday", Some("AST_friday"), Duration::ZERO, Behavior::Echo);
    tokio::time::sleep(LEASE_WAIT_TIMEOUT * 3 / 2).await;
    gate.set();
    parking.await.unwrap();
    let replies = [friday.await.unwrap(), saturday.await.unwrap()];
    let said = history_texts(&s).await;
    assert!(said.contains(&"friday".to_owned()), "{said:?}");
    for reply in replies {
        assert_eq!(artifact_text(&reply.task), Some(json!("reply to: saturday")));
    }
}

/// The row of a message whose sender is another worker.
fn submitted(id: &str, target: Option<&str>) -> TaskWrite {
    TaskWrite {
        task_id: format!("AST_{id}"),
        status: TaskState::Submitted,
        message_id: Some(id.into()),
        name: None,
        data: TaskData { history: vec![user_message(id, id, None, target)], ..Default::default() },
        internal: None,
    }
}

/// A turn that took a waiting message along and saved midway keeps that message's task: the
/// message's own wait running out does not fail it.
#[tokio::test(start_paused = true)]
async fn a_wait_that_runs_out_leaves_the_task_of_a_running_turn() {
    let (_dir, s, send) = ordered_thread().await;
    let partition = s.partition(PARTITION_KEY);
    let friday = send("friday", None, LEASE_WAIT_TIMEOUT * 3 / 2, Behavior::Echo);
    tokio::time::sleep(LEASE_WAIT_TIMEOUT + Duration::from_secs(1)).await;
    let saturday = submitted("saturday", Some("AST_friday"));
    partition.submit(&saturday).await.unwrap();
    let options =
        RunOptions { pickup: TaskPickup::Claim, ..RunOptions::new("AST_saturday", "AST_saturday") };
    let mut run = partition.open(options, &Holder::new("other")).await.unwrap();
    let merged = [(MERGED_INTO_KEY.to_owned(), json!("AST_friday"))].into_iter().collect();
    let receipt = TaskPatch { metadata: Some(merged), ..Default::default() };
    run.tasks().write("AST_saturday", TaskState::Completed, receipt).await.unwrap();
    let history = [submitted("friday", None).data.history, saturday.data.history].concat();
    let taken = TaskPatch { history: Some(history), ..Default::default() };
    run.tasks().write("AST_friday", TaskState::Working, taken).await.unwrap();
    run.checkpoint(json!({}), Vec::new()).await.unwrap();
    tokio::time::sleep(LEASE_WAIT_TIMEOUT * 3).await;
    run.tasks().write("AST_friday", TaskState::Completed, TaskPatch::default()).await.unwrap();
    run.commit(Default::default()).await.unwrap();
    assert_eq!(friday.await.unwrap().task.status, TaskState::Completed);
}

/// A resend that finds its task's waiter dead leaves the message to the correction that waits.
#[tokio::test(start_paused = true)]
async fn a_resend_of_a_dead_waiters_message_is_answered_by_the_correction() {
    let (_dir, s, send) = ordered_thread().await;
    let (entered, gate) = (Gate::new(), Gate::new());
    let slow = Behavior::Slow { entered: entered.clone(), gate: gate.clone(), output: "parked" };
    let parking = send("parking", None, Duration::ZERO, slow);
    entered.wait().await;
    s.partition(PARTITION_KEY).submit(&submitted("friday", None)).await.unwrap();
    let saturday = send("saturday", Some("AST_friday"), Duration::ZERO, Behavior::Echo);
    let resend = send("friday", None, Duration::ZERO, Behavior::Echo);
    tokio::time::sleep(LEASE_WAIT_TIMEOUT * 3 / 2).await;
    gate.set();
    for reply in [parking, saturday, resend] {
        reply.await.unwrap();
    }
    assert_eq!(
        history_texts(&s).await,
        ["parking", "parked", "friday\nsaturday", "reply to: saturday"]
    );
}

/// A correction that has its turn before the task it names takes that task's message along: with a
/// debounce past the lease timeout the task holds back no newer message. Its own waiter then runs
/// nothing, also while a second correction holds the task open.
#[tokio::test(start_paused = true)]
async fn a_correction_ahead_of_its_task_answers_both_messages_once() {
    for corrections in [1, 2] {
        let (_dir, s, send) = ordered_thread().await;
        let wait = LEASE_WAIT_TIMEOUT * 3 / 2;
        let mut replies = vec![send("friday", None, wait, Behavior::Echo)];
        for (id, debounce) in [("saturday", Duration::ZERO), ("sunday", wait * 2)] {
            tokio::time::sleep(Duration::from_millis(300)).await;
            if replies.len() <= corrections {
                replies.push(send(id, Some("AST_friday"), debounce, Behavior::Echo));
            }
        }
        let last = ["reply to: saturday", "reply to: sunday"][corrections - 1];
        for reply in replies {
            let task = reply.await.unwrap().task;
            assert_eq!(task.task_id, "AST_friday");
            assert_eq!(artifact_text(&task), Some(json!(last)));
        }
        let mut said = history_texts(&s).await;
        said.retain(|text| !text.starts_with("reply"));
        assert_eq!(said, ["friday\nsaturday", "sunday"][..corrections]);
    }
}

/// A message without a task ID answers the open question, also when a correction of it has the turn
/// first and takes it along.
#[tokio::test(start_paused = true)]
async fn a_message_a_correction_takes_along_still_answers_the_open_question() {
    let (_dir, s, send) = ordered_thread().await;
    send("trip", None, Duration::ZERO, Behavior::Ask).await.unwrap();
    let friday = send("friday", None, LEASE_WAIT_TIMEOUT * 3 / 2, Behavior::Echo);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let saturday = send("saturday", Some("AST_friday"), Duration::ZERO, Behavior::Echo);
    for reply in [friday, saturday] {
        assert_eq!(reply.await.unwrap().task.task_id, "AST_friday");
    }
    let trip = s.partition(PARTITION_KEY).task("AST_trip").await.unwrap().unwrap();
    assert_eq!(trip.status, TaskState::Completed);
    assert_eq!(trip.data.metadata.get(MERGED_INTO_KEY), Some(&json!("AST_friday")));
}

/// A reply to that question, sent while the correction's turn runs, is the next turn of the task
/// the question was merged into.
#[tokio::test(start_paused = true)]
async fn a_reply_to_a_question_a_correction_answered_runs_next() {
    let (_dir, _s, send) = ordered_thread().await;
    let (entered, gate) = (Gate::new(), Gate::new());
    let slow = Behavior::Slow { entered: entered.clone(), gate: gate.clone(), output: "booked" };
    send("trip", None, Duration::ZERO, Behavior::Ask).await.unwrap();
    let friday = send("friday", None, LEASE_WAIT_TIMEOUT * 3 / 2, Behavior::Echo);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let saturday = send("saturday", Some("AST_friday"), Duration::ZERO, slow);
    entered.wait().await;
    let yes = send("yes", Some("AST_trip"), Duration::ZERO, Behavior::Echo);
    tokio::time::sleep(Duration::from_millis(300)).await;
    gate.set();
    for reply in [friday, saturday] {
        let answer = artifact_text(&reply.await.unwrap().task);
        assert_eq!(answer, Some(json!("reply to: yes")));
    }
    assert_eq!(yes.await.unwrap().task.task_id, "AST_trip");
}
