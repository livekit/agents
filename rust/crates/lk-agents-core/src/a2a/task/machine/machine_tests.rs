#![cfg(test)]

use super::*;
use crate::a2a::{DebounceSpec, PolicySpec};
use lk_agents_abi::storage::Unapplied;
use lk_agents_abi::storage::{TaskInternal, TaskReply};

fn machine(policy: Policy) -> TaskMachine {
    continuing(policy, None)
}

/// A machine for message `m`, continuing `target` when given.
fn continuing(policy: Policy, target: Option<&str>) -> TaskMachine {
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("answer")]);
    wire.message_id = "m".into();
    wire.task_id = target.map(str::to_owned);
    TaskMachine::new(
        "partition_key".into(),
        Message::from_a2a(&wire, 0.0, None).unwrap(),
        "receipt".into(),
        &TurnOptions {
            policy: PolicySpec::All(policy),
            debounce: DebounceSpec::All(Duration::ZERO),
            wait_timeout: Some(Duration::from_secs(2)),
        },
        0.0,
    )
}

fn opened(closed: bool, picked_up: bool) -> Completion {
    Completion::Opened { closed, picked_up, history_end: 0.0, scopes: Vec::new() }
}

/// Drives `m`, its orphans just recovered, through a turn whose pending question is `pending` and
/// whose handler answers `output` at once: the operation after the settlement.
fn turn(m: &mut TaskMachine, pending: Option<TaskRow>, output: HandlerOutput) -> Operation {
    settlement(m, pending, output);
    step(m, Completion::Done)
}

/// [`turn`], up to the settlement itself.
fn settlement(m: &mut TaskMachine, pending: Option<TaskRow>, output: HandlerOutput) -> Stage {
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    let mut op = step(m, Completion::Done);
    loop {
        op = match op {
            Operation::ReadPending(_) => step(m, Completion::Task(pending.clone())),
            Operation::Stage(staged) if staged.end.is_some() => return *staged,
            Operation::Stage(_) | Operation::Handle(_) => step(m, Completion::Done),
            Operation::Next(_) => {
                step(m, Completion::Event(HandlerEvent::Output(Box::new(output.clone()))))
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}

fn answered(text: &str) -> HandlerOutput {
    HandlerOutput { output: Some(text.into()), ..HandlerOutput::default() }
}

/// `waiting`, asking a question of a conversation tool's call.
fn question() -> TaskRow {
    let mut row = TaskWrite { task_id: "waiting".into(), ..row(TaskState::InputRequired).into() }
        .row("partition_key");
    row.message_id = Some("asked".into());
    row.internal = Some(TaskInternal {
        ask: Some(lk_agents_abi::storage::Ask {
            question: "which day?".into(),
            call_id: Some("call_1".into()),
            ..Default::default()
        }),
        ..Default::default()
    });
    row
}

fn at(
    m: &mut TaskMachine,
    now: Duration,
    result: Result<Completion, StorageError>,
) -> Vec<A2aTaskEffect> {
    let id = m.pending.unwrap();
    m.handle(A2aTaskEvent::Completed { id, result: Box::new(result) }, now)
}

fn operation(effects: Vec<A2aTaskEffect>) -> Operation {
    match effects.into_iter().next() {
        Some(A2aTaskEffect::Execute { operation, .. }) => operation,
        other => panic!("expected an operation, got {other:?}"),
    }
}

fn step(m: &mut TaskMachine, result: Completion) -> Operation {
    operation(at(m, Duration::ZERO, Ok(result)))
}

fn row(status: TaskState) -> TaskRow {
    TaskWrite { status, ..machine(Policy::Queue).submitted() }.row("partition_key")
}

#[test]
fn reject_resend_observes_the_original_task_after_a_lost_submit_race() {
    let mut m = machine(Policy::Reject);
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    assert!(matches!(
        step(&mut m, Completion::Task(None)),
        Operation::Open { access: Access::Exclusive(WhenHeld::Reject), .. }
    ));
    assert!(matches!(step(&mut m, opened(false, false)), Operation::Submit(_)));
    assert!(matches!(step(&mut m, Completion::Submitted(false)), Operation::CloseRun));
    assert!(matches!(step(&mut m, Completion::Done), Operation::FindReceipt(id) if id == "m"));
}

#[test]
fn concurrent_handler_waits_for_a_conditional_task_claim() {
    let mut m = machine(Policy::Concurrent);
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    step(&mut m, Completion::Task(None));
    step(&mut m, Completion::Submitted(true));
    assert!(matches!(
        step(&mut m, Completion::Done),
        Operation::Open { access: Access::Concurrent, pickup: TaskPickup::Claim, .. }
    ));
    assert!(matches!(step(&mut m, opened(false, false)), Operation::CloseRun));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
}

/// The database can keep a task open though its turn completed it, for a follow-up that waits.
#[test]
fn a_completed_answer_still_hands_over_the_callers_lines() {
    let lines = vec![lk_agents_abi::storage::CallerLine {
        id: "u1".into(),
        text: "Do not charge the card".into(),
        from_frontend: false,
        interrupted: false,
    }];
    let mut pending = question();
    pending.internal.as_mut().unwrap().caller_transcript = lines.clone();
    let mut m = continuing(Policy::Queue, Some("waiting"));
    let settled = settlement(&mut m, Some(pending), answered("Friday"));
    let answer = settled.transitions.iter().find(|t| t.task_id == "waiting").unwrap();
    assert_eq!(answer.status, TaskState::Completed);
    assert_eq!(answer.patch.caller_transcript, Some(lines));
}

/// A correction whose turn comes first takes the task's own message along, with its lines.
#[test]
fn a_message_taken_along_keeps_its_callers_lines() {
    use crate::a2a::caller_history::{CallerHistory, HistorySharing};
    use lk_agents_abi::{ChatMessage, Role, a2a::metadata::KIND_KEY};
    let said = ChatMessage::text("u1", Role::User, "From Newark", std::time::UNIX_EPOCH);
    let said = [lk_agents_abi::ChatItem::Message(said)];
    let history = CallerHistory::from_chat_items(&said, None, &HistorySharing::default()).unwrap();
    let mut sender = machine(Policy::Queue);
    let mut first = sender.message.to_a2a();
    first.parts.push(history.to_part().unwrap());
    first.metadata = Some([(KIND_KEY.to_owned(), "delegation".into())].into());
    sender.message = Message::from_a2a(&first, 0.0, None).unwrap();
    let waiting = TaskRow { task_id: "waiting".into(), ..sender.submitted().row("partition_key") };
    let mut m = continuing(Policy::Queue, Some("waiting"));
    let settled = settlement(&mut m, Some(waiting), answered("Friday"));
    let answer = settled.transitions.iter().find(|t| t.task_id == "waiting").unwrap();
    let kept = answer.patch.caller_transcript.as_ref().unwrap();
    assert_eq!(kept.iter().map(|line| line.text.as_str()).collect::<Vec<_>>(), ["From Newark"]);
}

#[test]
fn batch_preserves_the_callers_continuation_target() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Run { path: Path::Drain, step: RunStep::Pickup };
    m.pending = Some(1);
    let mut wire = m.message.to_a2a();
    wire.task_id = Some("waiting".into());
    m.rows = vec![InboxRow {
        id: 1,
        task_id: "receipt".into(),
        message: wire,
        received_at_ms: 10000,
        message_id: "m".into(),
        partition_key: "partition_key".into(),
    }];
    assert!(matches!(
        step(&mut m, Completion::Picked(Some(TaskState::Submitted))),
        Operation::ReadWorking
    ));
    let pending = step(&mut m, Completion::Tasks(Vec::new()));
    assert_eq!(pending, Operation::ReadPending("waiting".into()));
}

/// A2A_SEED=310 (worker_lost_only_when_it_died, Task): a turn that lost the database abandoned
/// its run, releasing the partition, before failing its task; a waiting holder took the partition, found the
/// task `working` and failed it `worker-lost`. The task fails first, under the lease.
#[test]
fn storage_failure_in_the_turn_fails_the_receipt_before_releasing_the_lane() {
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(4);
    assert!(matches!(step(&mut m, Completion::Done), Operation::Handle(_)));
    let offline = StorageError::Unavailable(Unapplied::local("offline"));
    assert!(matches!(
        operation(at(&mut m, Duration::ZERO, Err(offline))),
        Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }
            if failed.len() == 1 && failed[0].0 == "receipt"
    ));
    let abandon = step(&mut m, Completion::Done);
    assert!(matches!(abandon, Operation::Abandon { outcome: RunOutcome::Failed, .. }));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(t) if t == "receipt"));
}

/// A handler whose `save_context` raised (a stale save, a field that is not JSON, a state too
/// large) answered the client the raw error as `Invalid`, its task left `working` until a later
/// holder failed it `worker-lost`. The run writes nothing and the task fails
/// `storage-unavailable`: the turn's save could not be written.
#[test]
fn a_refused_save_in_the_handler_fails_the_receipt() {
    use lk_agents_abi::errors::{HostError, HostErrorKind};
    for (kind, class) in [
        (HostErrorKind::VersionConflict, "VersionConflict"),
        (HostErrorKind::NotSerializable, "NotSerializable"),
        (HostErrorKind::TooLarge, "TooLarge"),
    ] {
        let mut m = machine(Policy::Queue);
        m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
        m.pending = Some(4);
        step(&mut m, Completion::Done);
        let error =
            HostError { kind, class: class.into(), ..HostError::new("save_context refused") };
        let raised = StorageError::Refused(error);
        assert!(matches!(
            operation(at(&mut m, Duration::ZERO, Err(raised))),
            Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }
                if failed.len() == 1 && failed[0].0 == "receipt"
        ));
        let abandon = step(&mut m, Completion::Done);
        assert!(
            matches!(&abandon, Operation::Abandon { outcome: RunOutcome::Failed, reason }
                if *reason == format!("{class}: save_context refused")),
            "{abandon:?}"
        );
    }
}

/// A2A_SEED=1164 (received_message_is_drained, Inbox): a turn that lost the database was answered
/// failed storage-unavailable while the database, still unreachable, never stored the failure:
/// its receipt stayed `working` and undrained. A failure that could not be stored answers the
/// database's error.
#[test]
fn a_task_failure_the_database_could_not_store_answers_its_error() {
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(4);
    step(&mut m, Completion::Done);
    let unavailable = || Err(StorageError::Unavailable(Unapplied::local("unreachable")));
    let fail = operation(at(&mut m, Duration::ZERO, unavailable()));
    assert!(matches!(fail, Operation::FailOrphans { .. }), "{fail:?}");
    let effects = at(&mut m, Duration::ZERO, unavailable());
    assert!(
        matches!(&effects[..], [A2aTaskEffect::Finished(Err(StorageError::Unavailable(_)))]),
        "{effects:?}"
    );
}

/// A dead holder's `working` rows fail worker-lost, except the message's own task and a task a
/// handler answered `Working`, which no run holds.
#[test]
fn recovery_fails_exactly_the_orphans() {
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(step(&mut m, opened(false, true)), Operation::ReadWorking));
    let working = |id: &str| TaskRow { task_id: id.into(), ..row(TaskState::Working) };
    let answered = TaskRow {
        internal: Some(TaskInternal { answered: true, ..Default::default() }),
        ..working("answered")
    };
    let rows = vec![working("receipt"), working("dead"), answered];
    let fail = step(&mut m, Completion::Tasks(rows));
    assert!(
        matches!(&fail, Operation::FailOrphans { reason: TaskReason::WorkerLost, failed }
            if failed.iter().map(|f| f.0.as_str()).eq(["dead"])),
        "{fail:?}"
    );
    assert!(matches!(step(&mut m, Completion::Done), Operation::Handle(_)));
}

#[test]
fn a_follow_up_waits_again_while_its_task_is_open() {
    let rejected = || Err(StorageError::Rejected { running_task_id: None });
    let mut m = continuing(Policy::Queue, Some("first"));
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    for (target, then_fails) in [(TaskState::Working, false), (TaskState::Completed, true)] {
        let read = operation(at(&mut m, Duration::ZERO, rejected()));
        assert!(matches!(&read, Operation::ReadTask(t) if t == "first"), "{read:?}");
        let next = step(&mut m, Completion::Task(Some(row(target))));
        assert_eq!(matches!(next, Operation::FailOrphans { .. }), then_fails);
    }
}

#[test]
fn a_follow_up_pauses_before_it_opens_again_after_no_wait_or_a_failed_read() {
    let unavailable = || Err(StorageError::Unavailable(Unapplied::local("down")));
    for (wait, read) in [
        (Duration::ZERO, Ok(Completion::Task(Some(row(TaskState::Working))))),
        (Duration::from_secs(2), unavailable()),
    ] {
        let mut m = continuing(Policy::Queue, Some("first"));
        m.wait_timeout = wait;
        m.phase = Phase::Run { path: Path::Main, step: RunStep::Target };
        m.pending = Some(1);
        assert!(at(&mut m, Duration::ZERO, read).is_empty(), "{wait:?}");
        assert_eq!(m.wake_at(), Some(PARTITION_POLL_PAUSE));
        let open = operation(m.handle(A2aTaskEvent::Wake, PARTITION_POLL_PAUSE));
        assert!(matches!(open, Operation::Open { confirm_every: Some(_), .. }), "{open:?}");
    }
}

#[test]
fn a_commit_uncertain_at_its_deadline_is_dropped_and_never_answered_failed() {
    let mut m = machine(Policy::Queue);
    let commit = turn(&mut m, None, answered("hi"));
    assert!(matches!(commit, Operation::Commit { answer_task: Some(_), .. }));
    let resolve = operation(at(
        &mut m,
        Duration::ZERO,
        Err(StorageError::Uncertain(lk_agents_abi::storage::Unacknowledged::sent("lost"))),
    ));
    assert_eq!(resolve, Operation::DropUncertain);
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
    // the database is still unreachable: the task as this worker left it, still working
    let effects =
        at(&mut m, Duration::ZERO, Err(StorageError::Unavailable(Unapplied::local("down"))));
    let [A2aTaskEffect::Finished(Ok(answer))] = effects.as_slice() else { panic!("{effects:?}") };
    assert_eq!((answer.task.as_ref(), answer.reason), (None, None), "never a failure");
}

#[test]
fn every_typed_storage_error_on_the_partition_claim_has_its_outcome() {
    // reject: the holder's task is named
    let mut m = machine(Policy::Reject);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    let rejected = StorageError::Rejected { running_task_id: None };
    assert!(matches!(
        operation(at(&mut m, Duration::ZERO, Err(rejected.clone()))),
        Operation::ReadRuns(_)
    ));
    let runs = vec![
        PartitionRun { task_id: Some("AST_ended".into()), interrupted: false },
        PartitionRun { task_id: Some("AST_r".into()), interrupted: true },
    ];
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Runs(runs)));
    assert!(matches!(&effects[..], [A2aTaskEffect::Finished(Err(StorageError::Rejected {
        running_task_id: Some(id) }))] if id == "AST_r"));
    // a waiter whose wait ran out fails its task lease-timeout
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(
        operation(at(&mut m, Duration::ZERO, Err(rejected))),
        Operation::FailOrphans { reason: TaskReason::LeaseTimeout, .. }
    ));
    // anything else ends the request with its typed error
    for error in [
        StorageError::Unavailable(Unapplied::local("down")),
        StorageError::NotFound("AT_x".into()),
        StorageError::LeaseLost("taken".into()),
        StorageError::VersionConflict { partition_key: "partition_key".into(), expected: 1 },
        StorageError::Uncertain(lk_agents_abi::storage::Unacknowledged::sent("lost")),
    ] {
        let mut m = machine(Policy::Queue);
        m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
        m.pending = Some(1);
        let effects = at(&mut m, Duration::ZERO, Err(error.clone()));
        assert!(
            matches!(&effects[..], [A2aTaskEffect::Finished(Err(e))] if *e == error),
            "{error}"
        );
    }
}

/// Review of cf6a3c721: a resend that finds its task `submitted` must not watch it forever when
/// the waiter that wrote it died before taking the partition.
#[test]
fn a_submitted_task_whose_waiter_died_is_failed_once_the_wait_ran_out() {
    let mut m = machine(Policy::Queue);
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    assert!(matches!(
        step(&mut m, Completion::Task(Some(row(TaskState::Submitted)))),
        Operation::ReadTask(_)
    ));
    let mut now = Duration::ZERO;
    let mut effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Submitted)))));
    let mut reopened = false;
    for _ in 0..64 {
        assert!(effects.is_empty(), "{effects:?}");
        now = m.wake_at().expect("polling");
        let next = operation(m.handle(A2aTaskEvent::Wake, now));
        if let Operation::Open { access: Access::Exclusive(WhenHeld::Reject), .. } = next {
            reopened = true;
            break;
        }
        assert!(matches!(next, Operation::ReadTask(_)));
        effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Submitted)))));
    }
    assert!(reopened, "the stale submitted task was watched forever");
    assert!(now >= Duration::from_secs(2), "not before the wait ran out");
    assert!(matches!(
        step(&mut m, opened(false, false)),
        Operation::FailOrphans { reason: TaskReason::WorkerLost, .. }
    ));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadWorking));
    assert!(matches!(step(&mut m, Completion::Tasks(Vec::new())), Operation::CloseRun));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
    let effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Failed)))));
    assert!(matches!(&effects[..], [A2aTaskEffect::Finished(Ok(Answer { task: Some(_), .. }))]));
}

/// A recovery spares a `working` task that a waiting message holds open: its watcher looks again
/// after a pause, not at once.
#[test]
fn a_watcher_pauses_after_a_recovery_that_left_its_task_open() {
    let mut m = machine(Policy::Queue);
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    let working = || Completion::Task(Some(row(TaskState::Working)));
    assert!(matches!(step(&mut m, working()), Operation::ReadTask(_)));
    for now in [Duration::ZERO, Duration::from_millis(100)] {
        let open = operation(at(&mut m, now, Ok(working())));
        assert!(matches!(open, Operation::Open { .. }), "{open:?}");
        assert!(matches!(step(&mut m, opened(false, false)), Operation::ReadWorking));
        assert!(matches!(step(&mut m, Completion::Tasks(Vec::new())), Operation::CloseRun));
        assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
        assert!(at(&mut m, now, Ok(working())).is_empty(), "recovered again at once");
        let wake = m.wake_at().expect("polling");
        assert!(wake > now);
        assert!(matches!(operation(m.handle(A2aTaskEvent::Wake, wake)), Operation::ReadTask(_)));
    }
}

/// A2A_SEED=794 (worker_lost_only_when_it_died, Task): a resend's watcher, its own wait run out,
/// took the free partition and failed the first send's `submitted` row `worker-lost` while that send,
/// debounced, still waited for the partition within its wait. The row is a dead waiter's only once a
/// debounce, the wait and one partition-poll pause passed since the watcher first saw it.
#[test]
fn a_waiter_still_within_its_wait_is_not_failed_worker_lost() {
    let mut m = TaskMachine { debounce: Duration::from_secs(1), ..machine(Policy::Queue) };
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    step(&mut m, Completion::Task(Some(row(TaskState::Submitted))));
    let mut now = Duration::ZERO;
    let mut effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Submitted)))));
    loop {
        assert!(effects.is_empty(), "{effects:?}");
        now = m.wake_at().expect("polling");
        if let Operation::Open { .. } = operation(m.handle(A2aTaskEvent::Wake, now)) {
            break;
        }
        effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Submitted)))));
    }
    assert!(now >= Duration::from_secs(4), "reopened at {now:?}, its waiter still waiting");
}

#[test]
fn batch_waits_past_the_polling_budget_without_answering_submitted() {
    let mut m = machine(Policy::Batch);
    m.poll(Duration::ZERO);
    m.poll(Duration::from_secs(120));
    assert_eq!(m.wake_at(), Some(Duration::from_secs(121)));
    assert!(matches!(m.phase, Phase::Poll { wake: PollWake::Observe, .. }));
}

#[test]
fn stale_operation_completion_cannot_admit_replacement_work() {
    let mut m = machine(Policy::Queue);
    let issued = m.handle(A2aTaskEvent::Start, Duration::ZERO);
    assert_eq!(issued.len(), 1);
    assert!(
        m.handle(
            A2aTaskEvent::Completed { id: 0, result: Box::new(Ok(Completion::Task(None))) },
            Duration::ZERO
        )
        .is_empty()
    );
    assert!(matches!(step(&mut m, Completion::Task(None)), Operation::Submit(_)));
}

/// A2A_SEED=1337: a batch receipt whose every request gave up on a transient read failure while
/// watching was never drained.
#[test]
fn a_watcher_keeps_watching_through_a_transient_read_failure() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Observe;
    m.pending = Some(1);
    let effects =
        at(&mut m, Duration::ZERO, Err(StorageError::Unavailable(Unapplied::local("down"))));
    assert!(effects.is_empty(), "{effects:?}");
    let at_ = m.wake_at().expect("polls again");
    assert!(matches!(operation(m.handle(A2aTaskEvent::Wake, at_)), Operation::ReadTask(_)));
}

/// The runtime door's known finding (answer_is_an_outcome/received_message_is_drained, Inbox): a
/// drain whose partition another holder took is not answered `Rejected` and does not give up its
/// pending receipt; it waits and drains it once the partition frees.
#[test]
fn a_refused_drain_waits_and_drains_later() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Inbox;
    m.pending = Some(1);
    let row = InboxRow {
        id: 1,
        partition_key: "partition_key".into(),
        task_id: "receipt".into(),
        message_id: "m".into(),
        message: m.message.to_a2a(),
        received_at_ms: 0,
    };
    assert!(matches!(
        step(&mut m, Completion::Inbox(vec![row.clone().into()])),
        Operation::Open { .. }
    ));
    let refused = at(&mut m, Duration::ZERO, Err(StorageError::Rejected { running_task_id: None }));
    assert!(refused.is_empty(), "never answered Rejected: {refused:?}");
    let wake = m.wake_at().expect("waits");
    assert!(matches!(operation(m.handle(A2aTaskEvent::Wake, wake)), Operation::ReadTask(_)));
    assert!(matches!(
        step(&mut m, Completion::Task(Some(row_of(TaskState::Submitted)))),
        Operation::ReadInbox
    ));
    assert!(matches!(step(&mut m, Completion::Inbox(vec![row.into()])), Operation::Open { .. }));
}

/// The runtime door's known finding (message_executes_once, Concurrent): a concurrent message
/// whose task a client canceled before its turn does not run.
#[test]
fn a_concurrent_message_canceled_before_its_turn_does_not_run() {
    let mut m = machine(Policy::Concurrent);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(step(&mut m, opened(false, false)), Operation::CloseRun));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
}

/// A2A_SEED=752 (request_answered_once, Inbox): a batch receipt's kept lease lapsed while it
/// debounced and another worker drained its message; its release then found no lease and the
/// request looped reading an empty inbox forever. A taken lease ends the drain: the task is
/// watched.
#[test]
fn a_kept_lease_another_holder_took_ends_the_drain() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Release;
    m.leased = true;
    m.pending = Some(1);
    let taken = StorageError::LeaseLost("taken".into());
    let next = operation(at(&mut m, Duration::ZERO, Err(taken)));
    assert!(matches!(&next, Operation::ReadTask(t) if t == "receipt"), "{next:?}");
    assert!(!m.leased);
}

fn row_of(status: TaskState) -> TaskRow {
    row(status)
}

/// A2A_SEED=154 239 (message_executes_once, Continuation): a continuation whose commit was
/// rejected was answered by the task it continued while its own receipt stayed `working`, later
/// failing worker-lost on its own. The rejected save fails the message's own task, the answer
/// names it, and the question it tried to answer stays pending. Any refusal does: a commit
/// refused `TooLarge`, `Invalid` or `Unauthorized` left the run open, the task `working` and the
/// client with the raw error.
#[test]
fn a_rejected_continuation_fails_its_own_task_and_leaves_the_question_pending() {
    for error in [
        StorageError::VersionConflict { partition_key: "partition_key".into(), expected: 1 },
        StorageError::Unavailable(Unapplied::local("sqlite: disk I/O error")),
        StorageError::TooLarge { what: "the partition_key state".into(), limit: 1 },
        StorageError::Invalid("sqlite: constraint failed".into()),
        StorageError::Unauthorized("token expired".into()),
    ] {
        let mut m = continuing(Policy::Queue, Some("waiting"));
        let commit = turn(&mut m, Some(question()), answered("Tuesday"));
        assert!(matches!(commit, Operation::Commit { answer_task: Some(t), .. } if t == "waiting"));
        let fail = operation(at(&mut m, Duration::ZERO, Err(error)));
        assert!(
            matches!(&fail, Operation::FailOrphans { reason: TaskReason::StorageUnavailable, .. }),
            "{fail:?}"
        );
        assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(t) if t == "receipt"));
        let effects =
            at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(row(TaskState::Failed)))));
        let [A2aTaskEffect::Finished(Ok(answer))] = effects.as_slice() else {
            panic!("{effects:?}")
        };
        assert_eq!(answer.task_id, "receipt");
    }
}

/// A2A_SEED=0 (worker_lost_only_when_it_died, Task): a drain whose commit was refused failed only
/// its own message's task; the inbox rows it had picked up stayed `working`, and the next holder
/// failed them `worker-lost` though no worker died. They fail `storage-unavailable` with it.
#[test]
fn a_refused_drain_commit_fails_the_rows_it_picked_up() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Run { path: Path::Drain, step: RunStep::Commit };
    m.pending = Some(1);
    m.task_ids = vec!["drained".into(), "receipt".into()];
    let refused = StorageError::Unavailable(Unapplied::local("sqlite: disk I/O error"));
    let fail = operation(at(&mut m, Duration::ZERO, Err(refused)));
    assert!(
        matches!(&fail, Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }
            if failed.len() == 1 && failed[0].0 == "drained"),
        "{fail:?}"
    );
    assert!(matches!(step(&mut m, Completion::Done), Operation::FailOrphans { failed, .. }
            if failed[0].0 == "receipt"));
}

/// A2A_SEED=1 8 9 (answer_is_an_outcome, Queue): a run closed with nothing of its own whose
/// commit the database refused reached the client as the raw storage error. A refused close
/// settles like a refused turn commit: the message's task fails `storage-unavailable`.
#[test]
fn a_refused_close_fails_the_task_storage_unavailable() {
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(step(&mut m, opened(true, false)), Operation::CloseRun));
    let refused = StorageError::Unavailable(Unapplied::local("sqlite: disk I/O error"));
    assert!(matches!(
        operation(at(&mut m, Duration::ZERO, Err(refused))),
        Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }
            if failed.len() == 1 && failed[0].0 == "receipt"
    ));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(t) if t == "receipt"));
}

/// A2A_SEED=14313 (one_task_per_message, Refusable): on a `reject` partition the message's row is
/// written with `Submit` under the lease, before the turn; a run closed before it whose commit was
/// refused was answered `failed storage-unavailable` with a task no row holds, and the resend
/// created another. A failure that writes no row answers the database's
/// error, so the resend runs the message as the first send.
#[test]
fn a_refused_commit_of_an_unwritten_receipt_answers_the_error() {
    let mut m = machine(Policy::Reject);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(step(&mut m, opened(true, false)), Operation::CloseRun));
    let refused = StorageError::Unavailable(Unapplied::local("sqlite: disk I/O error"));
    let fail = operation(at(&mut m, Duration::ZERO, Err(refused)));
    assert!(matches!(fail, Operation::FailOrphans { .. }), "{fail:?}");
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(t) if t == "receipt"));
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(None)));
    assert!(
        matches!(&effects[..], [A2aTaskEffect::Finished(Err(StorageError::Unavailable(_)))]),
        "{effects:?}"
    );
}

/// A2A_SEED=68 88 130 (one_question_pending, Partition): a reply naming a question that a turn ahead
/// already merged continues the task that answers it, and never asks beside a waiting question.
#[test]
fn a_reply_to_a_merged_question_continues_the_task_that_answers_it() {
    let mut m = continuing(Policy::Queue, Some("merged"));
    let answer = turn(&mut m, Some(question()), answered("Saturday"));
    assert!(matches!(answer, Operation::Commit { answer_task: Some(t), .. } if t == "waiting"));
    let row = TaskRow { task_id: "waiting".into(), ..row(TaskState::Completed) };
    let committed = Completion::Committed { task: Some(row), run_id: "receipt".into() };
    // the request ends under the task it named, which says who answered
    assert_eq!(step(&mut m, committed), Operation::ReadTask("receipt".into()));
}

/// An overtaken correction of a merged task waits for the owner's answer, then ends on the task it
/// named: a caller sent to a working owner would find no answer there.
#[test]
fn an_overtaken_correction_of_a_merged_task_ends_on_the_task_it_named() {
    let mut m = continuing(Policy::Queue, Some("merged"));
    turn(&mut m, Some(question()), answered("Saturday"));
    let owner = |status| {
        let message_id = Some("asked".into());
        TaskRow { task_id: "waiting".into(), message_id, ..row(status) }
    };
    let held = Some(owner(TaskState::Working));
    let committed = Completion::Committed { task: held, run_id: "receipt".into() };
    assert!(at(&mut m, Duration::ZERO, Ok(committed)).is_empty());
    let read = operation(m.handle(A2aTaskEvent::Wake, Duration::from_secs(1)));
    assert_eq!(read, Operation::ReadTask("waiting".into()));
    let done = Completion::Task(Some(owner(TaskState::Completed)));
    assert_eq!(step(&mut m, done), Operation::ReadTask("merged".into()));
}

/// A message without a task id is new work, and the waiting question is not read.
#[test]
fn an_unaddressed_message_leaves_the_waiting_task_waiting() {
    for channel in [crate::a2a::A2A_CHANNEL, crate::a2a::DELEGATION_CHANNEL] {
        let mut m = machine(Policy::Queue);
        m.message.channel = channel.into();
        m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
        m.pending = Some(1);
        let Operation::Handle(handle) = step(&mut m, Completion::Done) else {
            panic!("the message opens its own handler")
        };
        assert_eq!(handle.task_id, "receipt", "{channel}");
    }
}

/// A message whose named task ended while it waited runs nothing and answers no other question:
/// its row points at that task.
#[test]
fn a_message_to_a_task_that_ended_meanwhile_does_not_run() {
    use crate::a2a::{A2A_CHANNEL, DELEGATION_CHANNEL};
    for (policy, channel) in [
        (Policy::Queue, A2A_CHANNEL),
        (Policy::Queue, DELEGATION_CHANNEL),
        (Policy::Reject, A2A_CHANNEL),
        (Policy::Live, A2A_CHANNEL),
    ] {
        let mut m = continuing(policy, Some("ended"));
        m.message.channel = channel.into();
        m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
        m.pending = Some(1);
        assert_eq!(step(&mut m, Completion::Done), Operation::ReadPending("ended".into()));
        let Operation::Stage(staged) = step(&mut m, Completion::Task(None)) else {
            panic!("the message's row is settled without a handler")
        };
        let [row] = &staged.transitions[..] else { panic!("{staged:?}") };
        assert_eq!((row.task_id.as_str(), row.status), ("receipt", TaskState::Completed));
        assert_eq!(row.patch.metadata, Some(crate::a2a::merged_into("ended")));
        assert!(matches!(step(&mut m, Completion::Done), Operation::Commit { .. }));
    }
}

/// A2A_SEED=181 350 616 (commit_is_what_the_run_staged, Concurrent): overlapping concurrent turns
/// both claimed one pending question with no lease to make the claim exclusive; the second's
/// terminal write was dropped and its client answered the first's outcome. A concurrent turn
/// answers on its own task and leaves the question to the partition's exclusive turns.
#[test]
fn a_concurrent_turn_leaves_a_pending_question_alone() {
    let mut m = continuing(Policy::Concurrent, Some("waiting"));
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    let Operation::Handle(handle) = step(&mut m, Completion::Done) else {
        panic!("a concurrent turn reads no pending question")
    };
    assert_eq!(handle.task_id, "receipt");
}

/// A2A_SEED=2 (request_answered_once, Inbox): a batch message whose drained turn asked a question
/// was watched forever: only a terminal row answered the request. A question is the turn's answer.
#[test]
fn a_watched_task_that_asks_a_question_is_answered() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Observe;
    m.pending = Some(1);
    let effects =
        at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(row(TaskState::InputRequired)))));
    let [A2aTaskEffect::Finished(Ok(answer))] = effects.as_slice() else { panic!("{effects:?}") };
    assert_eq!(answer.task.as_ref().map(|t| t.status), Some(TaskState::InputRequired));
}

/// A follow-up's stream carries the reply to its own message, once, also when the task ended first.
#[test]
fn a_follow_up_publishes_the_reply_to_its_message_once() {
    let mut m = continuing(Policy::Live, Some("waiting"));
    m.phase = Phase::Observe;
    m.pending = Some(1);
    let replied = |message: &str| {
        let mut working = row(TaskState::Working);
        let reply = TaskReply { message_id: message.into(), text: "Noted.".into() };
        working.internal = Some(TaskInternal { replies: vec![reply], ..Default::default() });
        working
    };

    assert_eq!(step(&mut m, Completion::Task(Some(replied("older")))), Operation::ReadInbox);
    m.phase = Phase::Observe;
    let ended = TaskRow { status: TaskState::Completed, ..replied("m") };
    let published = step(&mut m, Completion::Task(Some(ended.clone())));
    assert!(matches!(published, Operation::Reply { text, .. } if text == "Noted."));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(ended))));
    assert!(matches!(effects.as_slice(), [A2aTaskEffect::Finished(Ok(_))]), "{effects:?}");
}

/// A reply that the owner of a merged task stores is sent under the task the request named, also
/// when the owner is answered first.
#[test]
fn a_reply_on_the_owner_of_a_merged_task_is_sent_under_the_named_task() {
    let mut m = continuing(Policy::Live, Some("merged"));
    m.phase = Phase::Observe;
    m.pending = Some(1);
    let reply = TaskReply { message_id: "m".into(), text: "Noted.".into() };
    let owner = TaskRow {
        task_id: "owner".into(),
        message_id: Some("asked".into()),
        internal: Some(TaskInternal { replies: vec![reply], ..Default::default() }),
        ..row(TaskState::Completed)
    };
    let sent = step(&mut m, Completion::Task(Some(owner.clone())));
    assert_eq!(sent, Operation::Reply { task_id: "merged".into(), text: "Noted.".into() });
    step(&mut m, Completion::Done);
    let next = step(&mut m, Completion::Task(Some(owner)));
    assert_eq!(next, Operation::ReadTask("merged".into()));
}

/// A run that raises writes only its `run_ended`;
/// the context it saved and its managed transactions roll back with the turn.
#[test]
fn a_raised_handler_commits_none_of_its_staged_writes() {
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    let raised = HandlerOutput {
        error: Some("RuntimeError: boom".into()),
        scope_writes: vec![ContextScopeWrite {
            expected_revision: 0,
            scope: lk_agents_abi::storage::context::ContextScope::default(),
        }],
        app_writes: vec![AppStatement {
            sql: "INSERT INTO notes VALUES (1)".into(),
            params: vec![],
        }],
        ..HandlerOutput::default()
    };
    let mut op = step(&mut m, Completion::Done);
    let end = loop {
        op = match op {
            Operation::ReadPending(_) => step(&mut m, Completion::Task(None)),
            Operation::Stage(staged) if staged.end.is_some() => break staged.end.unwrap(),
            Operation::Stage(_) | Operation::Handle(_) => step(&mut m, Completion::Done),
            Operation::Next(_) => {
                step(&mut m, Completion::Event(HandlerEvent::Output(Box::new(raised.clone()))))
            }
            other => panic!("unexpected {other:?}"),
        }
    };
    assert_eq!(end.outcome, RunOutcome::Failed);
    assert!(end.scope_writes.is_empty(), "the saved context rolls back");
    assert!(end.app_writes.is_empty(), "the managed transaction rolls back");
}

/// A batch receipt whose drain the handler answered `Working` must not be watched forever: the
/// request answers the task as it stands.
#[test]
fn a_receipt_answered_working_is_answered() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Observe;
    m.pending = Some(1);
    let row = TaskRow {
        internal: Some(TaskInternal { answered: true, ..Default::default() }),
        ..row(TaskState::Working)
    };
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(row))));
    let [A2aTaskEffect::Finished(Ok(answer))] = effects.as_slice() else { panic!("{effects:?}") };
    assert_eq!(answer.task.as_ref().map(|t| t.status), Some(TaskState::Working));
}

/// An answer naming a task and the next request without one drain as two turns: the first
/// continues the named task.
#[test]
fn an_answer_drains_apart_from_the_next_request() {
    use lk_agents_abi::storage::thread::RoutedInbox;
    for kind in [None, Some(crate::a2a::DELEGATION_CHANNEL)] {
        let mut m = machine(Policy::Batch);
        m.phase = Phase::Inbox;
        m.pending = Some(1);
        let row = |id: i64, target: Option<&str>| {
            let mut message = m.message.to_a2a();
            message.task_id = target.map(str::to_owned);
            message.metadata = kind.map(|kind| {
                [(lk_agents_abi::a2a::metadata::KIND_KEY.to_owned(), kind.into())].into()
            });
            let row = InboxRow {
                id,
                partition_key: "partition_key".into(),
                task_id: format!("task-{id}"),
                message_id: format!("message-{id}"),
                message,
                received_at_ms: 0,
            };
            RoutedInbox { row, endpoint: None }
        };
        let rows = vec![row(1, Some("asked")), row(2, None)];
        assert!(matches!(step(&mut m, Completion::Inbox(rows)), Operation::Open { .. }));
        let mut op = step(&mut m, opened(false, false));
        while let Operation::Pickup(_) = op {
            op = step(&mut m, Completion::Picked(Some(TaskState::Submitted)));
        }
        assert_eq!(step(&mut m, Completion::Done), Operation::ReadPending("asked".into()));
    }
}

#[test]
fn batch_preserves_endpoint_order_and_selects_the_oldest_destination_for_recovery() {
    use lk_agents_abi::storage::thread::RoutedInbox;
    let mut machine = machine(Policy::Batch).with_endpoint(Some("alpha".into()));
    machine.phase = Phase::Inbox;
    machine.pending = Some(1);
    let row = |id: i64, endpoint: &str| RoutedInbox {
        row: InboxRow {
            id,
            partition_key: "partition_key".into(),
            task_id: format!("task-{id}"),
            message_id: format!("message-{id}"),
            message: machine.message.to_a2a(),
            received_at_ms: 0,
        },
        endpoint: Some(endpoint.into()),
    };
    let rows = vec![row(1, "alpha"), row(2, "beta"), row(3, "alpha")];
    assert!(matches!(step(&mut machine, Completion::Inbox(rows)), Operation::Open { .. }));
    assert_eq!(machine.rows.len(), 1, "batch must stop at the first different destination");
    machine.phase = Phase::Inbox;
    machine.pending = Some(1);
    let foreign = RoutedInbox { row: machine.rows[0].clone(), endpoint: Some("beta".into()) };
    assert!(matches!(step(&mut machine, Completion::Inbox(vec![foreign])), Operation::Open { .. }));
    assert_eq!(machine.drain_endpoint.as_deref(), Some("beta"));
}

fn watching_working(policy: Policy) -> TaskMachine {
    let mut m = machine(policy);
    m.handle(A2aTaskEvent::Start, Duration::ZERO);
    assert!(matches!(
        step(&mut m, Completion::Task(Some(row(TaskState::Working)))),
        Operation::ReadTask(_)
    ));
    m
}

fn wake_watcher(m: &mut TaskMachine) {
    let wake = m.wake_at().expect("the watcher must retry");
    assert!(matches!(operation(m.handle(A2aTaskEvent::Wake, wake)), Operation::ReadTask(_)));
}

fn open_recovery(m: &mut TaskMachine) {
    assert_eq!(step(m, Completion::Task(Some(row(TaskState::Working)))), Operation::ReadInbox);
    assert!(matches!(
        step(m, Completion::Inbox(vec![])),
        Operation::Open { access: Access::Exclusive(WhenHeld::Reject), .. }
    ));
}

#[test]
fn a_resent_answer_watches_the_task_its_receipt_continues() {
    let mut receipt = row(TaskState::Completed);
    receipt.data.metadata.insert(MERGED_INTO_KEY.into(), serde_json::json!("booking"));
    for (policy, target) in [
        (Policy::Live, "booking"),
        (Policy::Batch, "booking"),
        // A named task can itself be merged into the task that answers it.
        (Policy::Live, "other"),
    ] {
        let mut m = continuing(policy, Some(target));
        m.handle(A2aTaskEvent::Start, Duration::ZERO);
        assert_eq!(
            step(&mut m, Completion::Task(Some(receipt.clone()))),
            Operation::ReadTask("booking".into())
        );
        let booking = TaskRow { task_id: "booking".into(), ..row(TaskState::Working) };
        assert_eq!(step(&mut m, Completion::Task(Some(booking))), Operation::ReadInbox);
        assert!(matches!(
            step(&mut m, Completion::Inbox(vec![])),
            Operation::Open { access: Access::Exclusive(WhenHeld::Reject), .. }
        ));
    }

    for policy in [Policy::Live, Policy::Batch] {
        let mut m = continuing(policy, None);
        m.handle(A2aTaskEvent::Start, Duration::ZERO);
        let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(receipt.clone()))));
        assert!(
            matches!(effects.as_slice(), [A2aTaskEffect::Finished(Ok(answer))] if answer.task_id == "receipt")
        );
    }
}

#[test]
fn a_live_watcher_checks_the_lease_after_the_inbox_advanced() {
    let mut m = watching_working(Policy::Live);
    for error in [
        StorageError::Rejected { running_task_id: None },
        StorageError::Unavailable(Unapplied::local("offline")),
    ] {
        open_recovery(&mut m);
        assert!(at(&mut m, Duration::ZERO, Err(error)).is_empty());
        wake_watcher(&mut m);
    }
    open_recovery(&mut m);
    assert_eq!(step(&mut m, opened(false, false)), Operation::ReadWorking);
    let Operation::FailOrphans { reason, failed } =
        step(&mut m, Completion::Tasks(vec![row(TaskState::Working)]))
    else {
        panic!("recover the orphan")
    };
    assert_eq!(reason, TaskReason::WorkerLost);
    assert_eq!(failed.len(), 1);
}

#[test]
fn a_live_watcher_drains_new_work_before_checking_for_orphans() {
    let mut m = watching_working(Policy::Live);
    let queued = InboxRow {
        id: 2,
        partition_key: "partition_key".into(),
        task_id: "peer".into(),
        message_id: "peer".into(),
        message: m.message.to_a2a(),
        received_at_ms: 0,
    };
    for _ in 0..2 {
        assert_eq!(
            step(&mut m, Completion::Task(Some(row(TaskState::Working)))),
            Operation::ReadInbox
        );
        assert!(
            matches!(step(&mut m, Completion::Inbox(vec![queued.clone().into()])), Operation::Open { task_id, .. } if task_id == "peer")
        );
        assert!(
            at(&mut m, Duration::ZERO, Err(StorageError::Unavailable(Unapplied::local("offline"))))
                .is_empty()
        );
        wake_watcher(&mut m);
    }
}

#[test]
fn unavailable_recovery_releases_its_run_before_polling_again() {
    for policy in [Policy::Live, Policy::Batch] {
        let mut m = watching_working(policy);
        for rows in [None, Some(vec![row(TaskState::Working)]), Some(vec![])] {
            open_recovery(&mut m);
            let mut pending = step(&mut m, opened(false, false));
            assert_eq!(pending, Operation::ReadWorking);
            if let Some(rows) = rows {
                pending = step(&mut m, Completion::Tasks(rows));
            }
            let error = StorageError::Unavailable(Unapplied::local("offline"));
            let cleanup = operation(at(&mut m, Duration::ZERO, Err(error)));
            match pending {
                Operation::ReadWorking | Operation::FailOrphans { .. } => assert!(matches!(
                    cleanup,
                    Operation::Abandon { outcome: RunOutcome::Failed, .. }
                )),
                Operation::CloseRun => assert_eq!(cleanup, Operation::DropUncertain),
                other => panic!("unexpected recovery operation {other:?}"),
            }
            assert!(at(&mut m, Duration::ZERO, Ok(Completion::Done)).is_empty());
            wake_watcher(&mut m);
        }
    }
}
