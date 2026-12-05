#![cfg(test)]

use super::*;
use crate::a2a::{DebounceSpec, PolicySpec};
use lk_agents_abi::storage::TaskInternal;
use lk_agents_abi::storage::Unapplied;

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
    Completion::Opened { closed, picked_up, history_end: 0.0 }
}

/// Drives `m`, its orphans just recovered, through a turn whose pending question is `pending` and
/// whose handler answers `output` at once: the operation after the settlement.
fn turn(m: &mut TaskMachine, pending: Option<TaskRow>, output: HandlerOutput) -> Operation {
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    let mut op = step(m, Completion::Done);
    loop {
        op = match op {
            Operation::ReadTarget(_) => step(m, Completion::Task(pending.clone())),
            Operation::Stage(staged) if staged.end.is_some() => return step(m, Completion::Done),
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
    assert_eq!(pending, Operation::ReadTarget("waiting".into()));
}

#[test]
fn a_drain_commit_reads_its_turns_task_back() {
    let mut m = machine(Policy::Batch);
    m.phase = Phase::Run { path: Path::Drain, step: RunStep::Pickup };
    m.pending = Some(1);
    m.rows = vec![InboxRow {
        id: 1,
        task_id: "receipt".into(),
        message: m.message.to_a2a(),
        received_at_ms: 10000,
        message_id: "m".into(),
        partition_key: "partition_key".into(),
    }];
    step(&mut m, Completion::Picked(Some(TaskState::Submitted)));
    step(&mut m, Completion::Tasks(Vec::new()));
    step(&mut m, Completion::Done);
    step(&mut m, Completion::Event(HandlerEvent::Output(Box::new(answered("done")))));

    let Operation::Commit { answer_task, .. } = step(&mut m, Completion::Done) else {
        panic!("a settled drain commits")
    };

    assert_eq!(answer_task.as_deref(), Some("receipt"));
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
    let pickup = operation(at(
        &mut m,
        Duration::ZERO,
        Err(StorageError::Unavailable(Unapplied::local("offline"))),
    ));
    assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{pickup:?}");
    assert!(matches!(
        step(&mut m, Completion::Picked(Some(TaskState::Working))),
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
        let pickup = operation(at(&mut m, Duration::ZERO, Err(raised)));
        assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{class}: {pickup:?}");
        assert!(matches!(
            step(&mut m, Completion::Picked(Some(TaskState::Working))),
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
    let pickup = operation(at(&mut m, Duration::ZERO, unavailable()));
    assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{pickup:?}");
    let effects = at(&mut m, Duration::ZERO, unavailable());
    assert!(
        matches!(
            &effects[..],
            [A2aTaskEffect::Finished(Err(TurnError::Storage(StorageError::Unavailable(_))))]
        ),
        "{effects:?}"
    );
}

/// A dead holder's `working` rows fail worker-lost, except the message's own task and a task a
/// handler answered `Working`, which no run holds; a named task that already ended is not failed.
#[test]
fn recovery_fails_exactly_the_orphans_and_never_an_ended_task() {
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
    // the lease ran out: the receipt fails lease-timeout, unless a client already ended it
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    let rejected = StorageError::Rejected { running_task_id: None };
    assert!(matches!(operation(at(&mut m, Duration::ZERO, Err(rejected))), Operation::Pickup(_)));
    assert!(
        matches!(step(&mut m, Completion::Picked(None)), Operation::ReadTask(t) if t == "receipt")
    );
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
    assert!(
        matches!(&effects[..], [A2aTaskEffect::Finished(Err(TurnError::Storage(StorageError::Rejected {
        running_task_id: Some(id) })))] if id == "AST_r")
    );
    // a waiter whose wait ran out fails its task lease-timeout
    let mut m = machine(Policy::Queue);
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Open };
    m.pending = Some(1);
    assert!(matches!(operation(at(&mut m, Duration::ZERO, Err(rejected))), Operation::Pickup(_)));
    assert!(matches!(
        step(&mut m, Completion::Picked(Some(TaskState::Submitted))),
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
            matches!(&effects[..], [A2aTaskEffect::Finished(Err(TurnError::Storage(e)))] if *e == error),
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
    assert!(matches!(step(&mut m, opened(false, false)), Operation::Pickup(_)));
    assert!(matches!(
        step(&mut m, Completion::Picked(Some(TaskState::Submitted))),
        Operation::FailOrphans { reason: TaskReason::WorkerLost, .. }
    ));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadWorking));
    assert!(matches!(step(&mut m, Completion::Tasks(Vec::new())), Operation::CloseRun));
    assert!(matches!(step(&mut m, Completion::Done), Operation::ReadTask(_)));
    let effects = at(&mut m, now, Ok(Completion::Task(Some(row(TaskState::Failed)))));
    assert!(matches!(&effects[..], [A2aTaskEffect::Finished(Ok(Answer { task: Some(_), .. }))]));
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
        let pickup = operation(at(&mut m, Duration::ZERO, Err(error)));
        assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{pickup:?}");
        let fail = step(&mut m, Completion::Picked(Some(TaskState::Working)));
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
    assert!(matches!(step(&mut m, Completion::Done), Operation::Pickup(t) if t == "receipt"));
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
    let pickup = operation(at(&mut m, Duration::ZERO, Err(refused)));
    assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{pickup:?}");
    assert!(matches!(
        step(&mut m, Completion::Picked(Some(TaskState::Submitted))),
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
    let pickup = operation(at(&mut m, Duration::ZERO, Err(refused)));
    assert!(matches!(&pickup, Operation::Pickup(t) if t == "receipt"), "{pickup:?}");
    assert!(
        matches!(step(&mut m, Completion::Picked(None)), Operation::ReadTask(t) if t == "receipt")
    );
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(None)));
    assert!(
        matches!(
            &effects[..],
            [A2aTaskEffect::Finished(Err(TurnError::Storage(StorageError::Unavailable(_))))]
        ),
        "{effects:?}"
    );
}

/// An unaddressed message reads no waiting question: it runs under its own task and leaves the
/// waiting one as it is.
#[test]
fn an_unaddressed_message_opens_its_own_task_on_every_lane() {
    for policy in [Policy::Queue, Policy::Batch, Policy::Live, Policy::Concurrent] {
        let mut m = machine(policy);
        let first = m.start_turn(
            vec![m.message.clone()],
            vec!["receipt".into()],
            Path::Main,
            Duration::ZERO,
        );
        let Operation::Handle(handle) = first else {
            panic!("{policy:?}: the message opens its own handler, got {first:?}")
        };
        assert_eq!(handle.task_id, "receipt", "{policy:?}");
    }
}

/// A message naming the waiting task continues it: the task works again and the receipt points
/// at it.
#[test]
fn a_message_naming_the_waiting_task_continues_it() {
    let mut m = continuing(Policy::Queue, Some("waiting"));
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    assert_eq!(step(&mut m, Completion::Done), Operation::ReadTarget("waiting".into()));
    let Operation::Stage(staged) = step(&mut m, Completion::Task(Some(question()))) else {
        panic!("the continuation is staged before the handler")
    };
    let status = |id: &str| staged.transitions.iter().find(|t| t.task_id == id).map(|t| t.status);
    assert_eq!(status("waiting"), Some(TaskState::Working));
    assert_eq!(status("receipt"), Some(TaskState::Completed));
    let Operation::Handle(handle) = step(&mut m, Completion::Done) else {
        panic!("the handler runs the continued task")
    };
    assert_eq!(handle.task_id, "waiting");
}

/// A2A_SEED=68 88 130 (one_question_pending, Partition): a message naming a task that ended
/// before its turn read it is refused without a handler, and touches no other row.
#[test]
fn a_message_naming_an_ended_task_is_refused_without_a_handler() {
    for policy in [Policy::Queue, Policy::Batch, Policy::Live] {
        let mut m = continuing(policy, Some("ended"));
        let first = m.start_turn(
            vec![m.message.clone()],
            vec!["receipt".into()],
            Path::Main,
            Duration::ZERO,
        );
        assert_eq!(first, Operation::ReadTarget("ended".into()), "{policy:?}");
        let next = m.turn_step(Step::Target, Completion::Task(None), Duration::ZERO).unwrap();
        let Some(Operation::Stage(stage)) = next else {
            panic!("{policy:?}: the refusal is staged, no handler opens, got {next:?}")
        };
        let rows: Vec<_> =
            stage.transitions.iter().map(|t| (t.task_id.as_str(), t.status)).collect();
        assert_eq!(rows, [("receipt", TaskState::Rejected)], "{policy:?}");
        assert!(stage.edits.is_empty(), "{policy:?}");
        assert_eq!(stage.end.map(|end| end.outcome), Some(RunOutcome::Rejected), "{policy:?}");
    }
}

/// Off `live`, a message admitted while its task waited and picked up once that task runs again
/// is refused for that reason, not as a follow-up to an ended task.
#[test]
fn a_message_whose_task_runs_again_is_refused_as_running() {
    let mut m = continuing(Policy::Queue, Some("waiting"));
    m.start_turn(vec![m.message.clone()], vec!["receipt".into()], Path::Main, Duration::ZERO);
    let running = TaskRow { status: TaskState::Working, internal: None, ..question() };

    let next = m.turn_step(Step::Target, Completion::Task(Some(running)), Duration::ZERO).unwrap();

    let Some(Operation::Stage(stage)) = next else { panic!("the refusal is staged: {next:?}") };
    let reason = stage.end.and_then(|end| end.reason);
    assert_eq!(reason.as_deref(), Some("the task is running; send to it when it asks or ends"));
}

/// Without a door, a queued message naming a task that runs is refused before its receipt.
#[test]
fn a_message_naming_a_running_task_is_refused_at_admission() {
    let mut m = continuing(Policy::Queue, Some("waiting"));
    m.phase = Phase::Target;
    let running = TaskRow { status: TaskState::Working, internal: None, ..question() };

    let admitted = m.complete(Completion::Task(Some(running)), Duration::ZERO);

    assert!(matches!(admitted, Err(Finish::Refused(Refusal::Running))), "{admitted:?}");
}

/// A merged batch whose last message names an ended task runs without that message; an earlier
/// row naming a task is open point 2, not covered here.
#[test]
fn a_refused_message_leaves_the_rest_of_its_batch_to_run() {
    let mut m = continuing(Policy::Batch, Some("ended"));
    let mut earlier = m.message.clone();
    earlier.task_id = None;
    let batch = vec![earlier, m.message.clone()];
    let tasks = vec!["earlier".into(), "receipt".into()];
    m.start_turn(batch, tasks, Path::Drain, Duration::ZERO);

    let next = m.turn_step(Step::Target, Completion::Task(None), Duration::ZERO).unwrap();

    let Some(Operation::Stage(stage)) = next else { panic!("the refusal is staged: {next:?}") };
    let rows: Vec<_> = stage.transitions.iter().map(|t| (t.task_id.as_str(), t.status)).collect();
    assert_eq!(
        (rows.as_slice(), stage.end.is_none()),
        ([("receipt", TaskState::Rejected)].as_slice(), true)
    );
    let next = m.turn_step(Step::Prepare, Completion::Done, Duration::ZERO).unwrap();
    let Some(Operation::Handle(handle)) = next else { panic!("the earlier message still runs") };
    assert_eq!((handle.task_id.as_str(), handle.batch.len()), ("earlier", 1));
}

/// A2A_SEED=181 350 616 (commit_is_what_the_run_staged, Concurrent): overlapping concurrent turns
/// both claimed one pending question with no lease to make the claim exclusive; the second's
/// terminal write was dropped and its client answered the first's outcome. A concurrent turn
/// takes no question: it reads the named task like any turn, then refuses the message and leaves
/// the question to the partition's exclusive turns.
#[test]
fn a_concurrent_turn_leaves_a_pending_question_alone() {
    let mut m = continuing(Policy::Concurrent, Some("waiting"));
    m.phase = Phase::Run { path: Path::Main, step: RunStep::Recover };
    m.pending = Some(1);
    assert_eq!(step(&mut m, Completion::Done), Operation::ReadTarget("waiting".into()));
    let Operation::Stage(stage) = step(&mut m, Completion::Task(Some(question()))) else {
        panic!("the refusal is staged")
    };
    let rows: Vec<_> = stage.transitions.iter().map(|t| (t.task_id.as_str(), t.status)).collect();
    assert_eq!(rows, [("receipt", TaskState::Rejected)]);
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
            Operation::ReadTarget(_) => step(&mut m, Completion::Task(None)),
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

/// A reader's row that a dead holder left `working` fails `worker-lost` under the partition, then
/// is answered as it now stands.
#[test]
fn a_read_of_an_orphaned_working_task_fails_it() {
    let mut m = machine(Policy::Queue);
    let working = row(TaskState::Working);

    let open = operation(m.handle(A2aTaskEvent::Read(Box::new(working.clone())), Duration::ZERO));
    assert!(matches!(open, Operation::Open { access: Access::Exclusive(WhenHeld::Reject), .. }));
    assert_eq!(step(&mut m, opened(false, false)), Operation::ReadWorking);
    let Operation::FailOrphans { reason, failed } = step(&mut m, Completion::Tasks(vec![working]))
    else {
        panic!("the orphan fails")
    };
    let failed: Vec<_> = failed.into_iter().map(|(task_id, _)| task_id).collect();
    assert_eq!((reason, failed), (TaskReason::WorkerLost, vec!["receipt".to_owned()]));
    assert_eq!(step(&mut m, Completion::Done), Operation::CloseRun);
    assert_eq!(step(&mut m, Completion::Done), Operation::ReadTask("receipt".into()));
    let ended = row(TaskState::Failed);
    let effects = at(&mut m, Duration::ZERO, Ok(Completion::Task(Some(ended.clone()))));
    assert!(
        matches!(&effects[..], [A2aTaskEffect::Finished(Ok(Answer { task: Some(t), .. }))] if *t == ended)
    );
}

/// A live holder refuses a reader's take: the row is read again and answered, never polled.
#[test]
fn a_read_refused_by_a_live_holder_answers_the_row() {
    let mut m = machine(Policy::Queue);
    m.handle(A2aTaskEvent::Read(Box::new(row(TaskState::Working))), Duration::ZERO);

    let refused = Err(StorageError::Rejected { running_task_id: None });

    assert_eq!(
        operation(at(&mut m, Duration::ZERO, refused)),
        Operation::ReadTask("receipt".into())
    );
}

/// A reader's take that fails any other way answers the row it read, as a read did before.
#[test]
fn a_read_whose_take_fails_answers_the_row_it_read() {
    let lost = lk_agents_abi::storage::Unacknowledged::sent("lost");
    let failures = [
        StorageError::Unavailable(lk_agents_abi::storage::Unapplied::local("down")),
        StorageError::Uncertain(lost),
    ];
    for failure in failures {
        let mut m = machine(Policy::Queue);
        let working = row(TaskState::Working);
        m.handle(A2aTaskEvent::Read(Box::new(working.clone())), Duration::ZERO);

        let effects = at(&mut m, Duration::ZERO, Err(failure));

        let answer = matches!(&effects[..], [A2aTaskEffect::Finished(Ok(Answer { task: Some(t), .. }))] if *t == working);
        assert!(answer, "{effects:?}");
    }
}

/// A thread that is gone or a cancelled read is not a failed take: the reader hears the error.
#[test]
fn a_read_whose_thread_is_gone_or_cancelled_keeps_its_error() {
    for error in [StorageError::NotFound("gone".into()), StorageError::Cancelled("off".into())] {
        let mut m = machine(Policy::Queue);
        m.handle(A2aTaskEvent::Read(Box::new(row(TaskState::Working))), Duration::ZERO);

        let effects = at(&mut m, Duration::ZERO, Err(error));

        assert!(matches!(&effects[..], [A2aTaskEffect::Finished(Err(_))]), "{effects:?}");
    }
}

/// A row no turn owes an answer, or another partition's, is answered without a run.
#[test]
fn a_read_of_a_row_nobody_owes_opens_nothing() {
    let answered = TaskInternal { answered: true, ..Default::default() };
    let answered = TaskRow { internal: Some(answered), ..row(TaskState::Working) };
    let other = TaskRow { partition_key: "other".into(), ..row(TaskState::Working) };
    for read in [row(TaskState::Completed), question(), answered, other] {
        let mut m = machine(Policy::Queue);

        let effects = m.handle(A2aTaskEvent::Read(Box::new(read.clone())), Duration::ZERO);

        let answer = matches!(&effects[..], [A2aTaskEffect::Finished(Ok(Answer { task: Some(t), .. }))] if *t == read);
        assert!(answer, "{read:?}: {effects:?}");
    }
}
