use super::*;
use crate::a2a::{PolicySpec, TurnOptions};
use lk_agents_abi::agent::run::{Output, RunOutcome, RunResult};
use lk_agents_abi::session::snapshot::SessionSnapshot;
use lk_agents_abi::text_session::{LiveTurnOrigin, TextSessionTurn};

fn machine() -> TaskMachine {
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("start")]);
    wire.message_id = "initial".into();
    TaskMachine::new(
        "desk".into(),
        Message::from_a2a(&wire, 0.0, None).unwrap(),
        "task_A".into(),
        &TurnOptions { policy: PolicySpec::All(Policy::Live), ..Default::default() },
        0.0,
    )
}

fn admit(machine: &mut TaskMachine, task: &str) -> String {
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text(task)]);
    wire.message_id = format!("wire_{task}");
    let Operation::Handle(handle) = machine.start_turn(
        vec![Message::from_a2a(&wire, 0.0, None).unwrap()],
        vec![task.into()],
        Path::Main,
        Duration::ZERO,
    ) else {
        panic!("a source opens its own handler")
    };
    assert_eq!(
        machine.turn_step(Step::Handle, Completion::Done, Duration::ZERO).unwrap(),
        Some(Operation::NextAll { should_yield: None, pause: PARTITION_POLL_PAUSE })
    );
    handle.message.id
}

fn report(source: &str) -> LiveTurnReport {
    let state = SessionSnapshot::new("session".into(), "task_A".into(), "desk".into());
    LiveTurnReport {
        turn: 1,
        origin: LiveTurnOrigin {
            request_id: source.into(),
            execution_id: "task_A".into(),
            task_ids: vec!["task_A".into()],
        },
        result: Box::new(Ok(TextSessionTurn {
            result: RunResult {
                outcome: RunOutcome::Completed { output: Output::Text("accepted A".into()) },
                interrupted: false,
                new_messages: Vec::new(),
                all_messages: Vec::new(),
                usage: Default::default(),
                verbatim: None,
                pending_call: None,
                input_requirements: Vec::new(),
            },
            state,
        })),
        working: false,
    }
}

#[test]
fn an_original_checkpoint_is_answered_for_its_task_while_a_side_handler_has_the_floor() {
    let mut machine = machine();
    let original = admit(&mut machine, "task_A");
    admit(&mut machine, "task_B");
    let next = machine
        .turn_step(
            Step::Next,
            Completion::Event(HandlerEvent::LiveCheckpoint { request_id: original.clone() }),
            Duration::ZERO,
        )
        .unwrap();
    assert_eq!(next, Some(Operation::Checkpoint(vec!["task_A".into()])));
    assert_eq!(machine.live.checkpoint_source.as_deref(), Some(original.as_str()));
    assert_eq!(machine.turn.as_ref().unwrap().answer_task, "task_B");
}

#[test]
fn another_sources_return_waits_for_the_exact_native_finalization_without_replacing_it() {
    let mut machine = machine();
    let original = admit(&mut machine, "task_A");
    let side = admit(&mut machine, "task_B");
    assert!(matches!(machine.managed_turn(report(&original), Duration::ZERO).unwrap(),
        Some(Operation::NextSource {request_id, ..}) if request_id == original));
    let stale = |text: &str| {
        Box::new(HandlerOutput {
            output: Some(text.into()),
            state: Some(serde_json::json!({"stale":true})),
            ..Default::default()
        })
    };
    assert!(matches!(machine.live_output(side.clone(), stale("side B"), Duration::ZERO).unwrap(),
        Some(Operation::NextSource {request_id, ..}) if request_id == original));
    assert_eq!(machine.turn.as_ref().unwrap().answer_task, "task_A");
    assert_eq!(machine.live.outputs.len(), 1);
    let Some(Operation::Stage(original_stage)) =
        machine.live_output(original.clone(), stale("stale A"), Duration::ZERO).unwrap()
    else {
        panic!("the original result is staged for its exact task")
    };
    assert_eq!(machine.answer, Some(("task_A".into(), Some(Value::String("accepted A".into())))));
    assert!(original_stage.end.as_ref().unwrap().state.is_none());
    assert!(original_stage.transitions.iter().any(|transition| {
        transition.task_id == "task_A" && transition.status == TaskState::Completed
    }));
    assert!(original_stage.transitions.iter().all(|transition| transition.task_id != "task_B"));

    machine.commit_live_turn();
    machine
        .live_step(
            LiveStep::Commit,
            Completion::Committed { task: None, run_id: "first".into() },
            Duration::ZERO,
        )
        .unwrap();
    machine.live_step(LiveStep::Acknowledged, Completion::Done, Duration::ZERO).unwrap();
    let Some(Operation::PrepareDialogue { source, messages }) = machine
        .live_step(
            LiveStep::Open,
            Completion::Opened { closed: false, picked_up: false, history_end: 0.0 },
            Duration::ZERO,
        )
        .unwrap()
    else {
        panic!("the deferred opaque result prepares its context through the existing owner")
    };
    assert_eq!(source, side);
    assert!(messages.iter().any(|message| message.raw_text_content().as_deref() == Some("side B")));
    let canonical = serde_json::json!({"native_owner_snapshot":true});
    let Some(Operation::Stage(side_stage)) = machine
        .live_step(
            LiveStep::DialoguePrepared,
            Completion::DialoguePrepared(canonical.clone()),
            Duration::ZERO,
        )
        .unwrap()
    else {
        panic!("the side result is staged with its native owner's state")
    };
    assert_eq!(machine.turn.as_ref().unwrap().answer_task, "task_B");
    assert_eq!(machine.answer, Some(("task_B".into(), Some(Value::String("side B".into())))));
    assert_eq!(side_stage.end.as_ref().unwrap().state, Some(canonical));
    assert!(side_stage.transitions.iter().any(|transition| {
        transition.task_id == "task_B" && transition.status == TaskState::Completed
    }));
    assert!(side_stage.transitions.iter().all(|transition| transition.task_id != "task_A"));
    assert!(machine.live.outputs.is_empty());
}

#[test]
fn a_live_continuation_is_announced_only_once_its_turn_takes_it() {
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("High.")]);
    wire.message_id = "answer".into();
    wire.task_id = Some("task_asked".into());
    let mut machine = TaskMachine::new(
        "desk".into(),
        Message::from_a2a(&wire, 0.0, None).unwrap(),
        "task_receipt".into(),
        &TurnOptions { policy: PolicySpec::All(Policy::Live), ..Default::default() },
        0.0,
    );

    let accepted = machine
        .on_received(Completion::Received { duplicate: None, leased: false }, Duration::ZERO)
        .unwrap();

    assert_eq!(accepted, Some(Operation::ReadTask("task_receipt".into())));
}

fn step(machine: &mut TaskMachine, completion: Completion) -> Operation {
    machine.complete(completion, Duration::ZERO).unwrap().expect("a next operation")
}

fn row(id: i64, task: &str) -> lk_agents_abi::storage::thread::InboxRow {
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text(task)]);
    wire.message_id = format!("wire_{task}");
    lk_agents_abi::storage::thread::InboxRow {
        id,
        partition_key: "desk".into(),
        task_id: task.into(),
        message_id: wire.message_id.clone(),
        message: wire,
        received_at_ms: 0,
    }
}

/// The inbox as the owner reads it: `(row id, task)` in arrival order.
fn inbox(rows: &[(i64, &str)]) -> Completion {
    Completion::Inbox(rows.iter().map(|&(id, task)| row(id, task).into()).collect())
}

fn opened() -> Completion {
    Completion::Opened { closed: false, picked_up: false, history_end: 0.0 }
}

/// Picks up a submitted row and opens its turn's handler: the handler's source.
fn open_turn(machine: &mut TaskMachine, task: &str) -> String {
    assert_eq!(
        step(machine, Completion::Picked(Some(TaskState::Submitted))),
        Operation::ReadWorking
    );
    let Operation::Handle(handle) = step(machine, Completion::Tasks(Vec::new())) else {
        panic!("the row opens its own handler")
    };
    assert_eq!(handle.task_id, task);
    step(machine, Completion::Done);
    handle.message.id
}

/// The handler checkpoints before its model request; the owner then waits on its sources.
fn checkpoint(machine: &mut TaskMachine, source: &str) {
    let event = HandlerEvent::LiveCheckpoint { request_id: source.into() };
    assert!(matches!(step(machine, Completion::Event(event)), Operation::Checkpoint(_)));
    let statuses = vec![Some(TaskState::Working)];
    assert!(matches!(
        step(machine, Completion::Checkpoint { statuses }),
        Operation::NextSource { .. }
    ));
}

/// What the owner does with `rows` read while it waits on `sources` open handlers.
fn poll(machine: &mut TaskMachine, rows: &[(i64, &str)], sources: usize) -> Operation {
    assert!(matches!(step(machine, inbox(rows)), Operation::Checkpoint(_)));
    let statuses = vec![Some(TaskState::Working); sources];
    step(machine, Completion::Checkpoint { statuses })
}

/// A live owner whose first turn, on its own row 1, checkpointed and has committed nothing.
fn owner() -> (TaskMachine, String) {
    let mut machine = machine();
    machine.leased = true;
    machine.phase = Phase::Inbox;
    assert!(matches!(step(&mut machine, inbox(&[(1, "task_A")])), Operation::Open { .. }));
    assert_eq!(step(&mut machine, opened()), Operation::Pickup("task_A".into()));
    let source = open_turn(&mut machine, "task_A");
    checkpoint(&mut machine, &source);
    (machine, source)
}

#[test]
fn a_slow_turn_does_not_pick_up_its_own_row_again() {
    let (mut machine, _) = owner();

    let next = poll(&mut machine, &[(1, "task_A")], 1);

    assert_eq!(next, Operation::LiveWait { pause: PARTITION_POLL_PAUSE });
}

#[test]
fn a_row_arriving_after_a_release_is_picked_up_alone_and_once() {
    let (mut machine, source) = owner();
    let release = LiveTurnReport { working: true, ..report(&source) };
    step(&mut machine, Completion::Event(HandlerEvent::Managed(Box::new(release))));
    step(&mut machine, Completion::Done);
    let committed = Completion::Committed { task: None, run_id: "release".into() };
    assert!(matches!(step(&mut machine, committed), Operation::AcknowledgeLive { .. }));
    step(&mut machine, Completion::Done);
    assert_eq!(step(&mut machine, opened()), Operation::ReadInbox);

    assert_eq!(
        poll(&mut machine, &[(1, "task_A"), (2, "task_B")], 1),
        Operation::Pickup("task_B".into())
    );
    let later = open_turn(&mut machine, "task_B");
    checkpoint(&mut machine, &later);

    let next = poll(&mut machine, &[(1, "task_A"), (2, "task_B")], 2);
    assert_eq!(next, Operation::LiveWait { pause: PARTITION_POLL_PAUSE });
}

/// Its source still owns the task: a watcher waits for its question or its end.
#[test]
fn a_release_leaves_its_task_unanswered() {
    let (mut machine, source) = owner();
    let release = LiveTurnReport { working: true, ..report(&source) };

    let Operation::Stage(stage) =
        step(&mut machine, Completion::Event(HandlerEvent::Managed(Box::new(release))))
    else {
        panic!("a release stages its turn")
    };

    let task = stage.transitions.iter().find(|t| t.task_id == "task_A").expect("its task row");
    assert_eq!(task.status, TaskState::Working);
    assert!(!task.patch.answered);
}

#[test]
fn a_settled_live_turn_reads_its_task_back_with_its_commit() {
    let (mut machine, source) = owner();
    let release = LiveTurnReport { working: true, ..report(&source) };
    step(&mut machine, Completion::Event(HandlerEvent::Managed(Box::new(release))));

    let Operation::Commit { answer_task, .. } = step(&mut machine, Completion::Done) else {
        panic!("a settled live turn commits")
    };

    assert_eq!(answer_task.as_deref(), Some("task_A"));
}

/// Its handler opens at once; the native conversation owner holds its model turn until the
/// first turn releases (`session::live`).
#[test]
fn a_row_arriving_before_any_release_gets_its_own_handler_without_failing_the_first() {
    let (mut machine, _) = owner();

    assert_eq!(
        poll(&mut machine, &[(1, "task_A"), (2, "task_B")], 1),
        Operation::Pickup("task_B".into())
    );
    open_turn(&mut machine, "task_B");

    let both = Operation::Checkpoint(vec!["task_A".into(), "task_B".into()]);
    assert_eq!(step(&mut machine, inbox(&[])), both);
}

#[test]
fn a_commit_drains_the_inbox_only_once_no_handler_is_open() {
    let mut machine = machine();
    let mut open = |id: i64, task: &str| {
        machine.rows = vec![row(id, task)];
        machine.picked = id;
        let message = Message::from_a2a(&machine.rows[0].message, 0.0, None).unwrap();
        let next =
            machine.start_turn(vec![message], vec![task.into()], Path::Drain, Duration::ZERO);
        let Operation::Handle(handle) = next else { panic!("the row opens its own handler") };
        handle.message.id
    };
    let first = open(1, "task_A");
    let second = open(2, "task_B");
    let drained = |machine: &mut TaskMachine, source: &str| {
        let output = Box::new(HandlerOutput { output: Some("done".into()), ..Default::default() });
        machine.live_output(source.into(), output, Duration::ZERO).unwrap();
        let Some(Operation::Commit { drained_id, .. }) =
            machine.turn_step(Step::Settle, Completion::Done, Duration::ZERO).unwrap()
        else {
            panic!("a settled live turn commits")
        };
        drained_id
    };

    assert_eq!(drained(&mut machine, &first), None, "the second turn has not committed");
    assert_eq!(drained(&mut machine, &second), Some(2));
}

#[test]
fn a_fresh_owner_fails_a_working_row_worker_lost() {
    let mut machine = machine();
    machine.leased = true;
    machine.phase = Phase::Inbox;
    step(&mut machine, inbox(&[(1, "task_dead")]));
    assert_eq!(step(&mut machine, opened()), Operation::Pickup("task_dead".into()));

    let next = step(&mut machine, Completion::Picked(Some(TaskState::Working)));

    assert!(matches!(next, Operation::FailOrphans { reason: TaskReason::WorkerLost, failed }
        if failed.len() == 1 && failed[0].0 == "task_dead"));
}

/// `source` releases a body and its turn's commit is sent.
fn at_commit(machine: &mut TaskMachine, source: &str) {
    let release = LiveTurnReport { working: true, ..report(source) };
    step(machine, Completion::Event(HandlerEvent::Managed(Box::new(release))));
    assert!(matches!(step(machine, Completion::Done), Operation::Commit { .. }));
}

fn failed_storage_unavailable(next: &Operation, task: &str) -> bool {
    matches!(next, Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }
        if failed.len() == 1 && failed[0].0 == task)
}

/// The owner still holds the partition: it fails its task and answers it, as a run does.
#[test]
fn a_live_commit_that_did_not_apply_fails_its_task() {
    let (mut machine, source) = owner();
    at_commit(&mut machine, &source);

    let next = machine.fail(StorageError::Invalid("refused".into()), Duration::ZERO).unwrap();

    assert_eq!(next, Some(Operation::Pickup("task_A".into())));
    let next = step(&mut machine, Completion::Picked(Some(TaskState::Working)));
    assert!(failed_storage_unavailable(&next, "task_A"));
    assert_eq!(step(&mut machine, Completion::Done), Operation::ReadTask("task_A".into()));
}

#[test]
fn an_uncertain_live_commit_drops_the_run() {
    let (mut machine, source) = owner();
    at_commit(&mut machine, &source);
    let lost = StorageError::Uncertain(lk_agents_abi::storage::Unacknowledged::sent("lost"));

    let next = machine.fail(lost, Duration::ZERO).unwrap();

    assert_eq!(next, Some(Operation::DropUncertain));
}

/// Another open source's task fails with it: nobody else would answer it but a takeover.
#[test]
fn a_live_commit_that_did_not_apply_fails_every_open_sources_task() {
    let (mut machine, source) = owner();
    assert_eq!(
        poll(&mut machine, &[(1, "task_A"), (2, "task_B")], 1),
        Operation::Pickup("task_B".into())
    );
    open_turn(&mut machine, "task_B");
    at_commit(&mut machine, &source);

    let next = machine.fail(StorageError::Invalid("refused".into()), Duration::ZERO).unwrap();

    assert!(failed_storage_unavailable(&next.expect("an operation"), "task_B"));
    assert_eq!(step(&mut machine, Completion::Done), Operation::Pickup("task_A".into()));
}

/// The owner of `owner()` with `task_B`'s handler open and checkpointed, and `task_C`'s just
/// opened: `task_B`'s source.
fn three_sources(machine: &mut TaskMachine) -> String {
    assert_eq!(
        poll(machine, &[(1, "task_A"), (2, "task_B")], 1),
        Operation::Pickup("task_B".into())
    );
    let b = open_turn(machine, "task_B");
    checkpoint(machine, &b);
    let rows = [(1, "task_A"), (2, "task_B"), (3, "task_C")];
    assert_eq!(poll(machine, &rows, 2), Operation::Pickup("task_C".into()));
    open_turn(machine, "task_C");
    b
}

/// The tasks a failing run fails first, before the message's own.
fn failed_tasks(next: Option<Operation>) -> Vec<String> {
    let Some(Operation::FailOrphans { reason: TaskReason::StorageUnavailable, failed }) = next
    else {
        panic!("the owed tasks fail storage-unavailable: {next:?}")
    };
    let mut tasks: Vec<String> = failed.into_iter().map(|(task, _)| task).collect();
    tasks.sort();
    tasks
}

fn unavailable() -> StorageError {
    StorageError::Unavailable(lk_agents_abi::storage::Unapplied::local("down"))
}

#[test]
fn a_handler_error_while_the_owner_waits_fails_every_open_sources_task() {
    let (mut machine, _) = owner();
    three_sources(&mut machine);

    let next = machine.fail(unavailable(), Duration::ZERO).expect("the owed tasks fail");

    assert_eq!(failed_tasks(next), ["task_B", "task_C"]);
    assert_eq!(step(&mut machine, Completion::Done), Operation::Pickup("task_A".into()));
}

#[test]
fn a_handler_error_while_a_source_finalizes_fails_every_open_sources_task() {
    let (mut machine, original) = owner();
    three_sources(&mut machine);
    let finalizing = machine.managed_turn(report(&original), Duration::ZERO).unwrap();
    assert!(matches!(finalizing, Some(Operation::NextSource { .. })));

    let next = machine.fail(unavailable(), Duration::ZERO).expect("the owed tasks fail");

    assert_eq!(failed_tasks(next), ["task_B", "task_C"]);
}

/// The holder that took the partition owns its rows: the run fails nothing more and reads its
/// own task as that holder left it.
#[test]
fn a_lost_run_whose_failure_is_refused_answers_its_task_as_it_stands() {
    let (mut machine, _) = owner();
    three_sources(&mut machine);
    let next = machine.fail(StorageError::LeaseLost("lapsed".into()), Duration::ZERO).unwrap();
    assert_eq!(failed_tasks(next), ["task_B", "task_C"]);
    let taken = StorageError::VersionConflict { partition_key: "desk".into(), expected: 0 };

    let next = machine.fail(taken, Duration::ZERO).unwrap();

    assert!(matches!(next, Some(Operation::Abandon { .. })), "{next:?}");
    assert_eq!(step(&mut machine, Completion::Done), Operation::ReadTask("task_A".into()));
}

/// The tasks the run failed would read `failed` while their handlers still act.
#[test]
fn a_failed_run_cancels_its_managed_execution() {
    let (mut machine, source) = owner();
    at_commit(&mut machine, &source);
    assert!(!machine.cancels_execution());

    machine.fail(StorageError::Invalid("refused".into()), Duration::ZERO).unwrap();

    assert!(machine.cancels_execution());
}

/// The committing source left the open sources when it returned, and a later pickup replaced
/// its row's: its task still fails with the commit.
#[test]
fn a_failed_commit_fails_the_committing_source_that_was_not_the_last_pickup() {
    let (mut machine, _) = owner();
    let b = three_sources(&mut machine);
    let output = Box::new(HandlerOutput { output: Some("done".into()), ..Default::default() });
    let returned = HandlerEvent::LiveOutput { request_id: b, output };
    assert!(matches!(step(&mut machine, Completion::Event(returned)), Operation::Stage(_)));
    assert!(matches!(step(&mut machine, Completion::Done), Operation::Commit { .. }));

    let next = machine.fail(StorageError::Invalid("refused".into()), Duration::ZERO).unwrap();

    assert_eq!(failed_tasks(next), ["task_B", "task_C"]);
}

/// The owner of `owner()` picks up row 2, a change naming `task_A` while it works, and opens
/// the change's handler: its source and the task it runs on.
fn join(machine: &mut TaskMachine) -> Handle {
    let mut change = row(2, "task_R");
    change.message.task_id = Some("task_A".into());
    let rows = Completion::Inbox(vec![row(1, "task_A").into(), change.into()]);
    assert!(matches!(step(machine, rows), Operation::Checkpoint(_)));
    let statuses = vec![Some(TaskState::Working)];
    assert_eq!(
        step(machine, Completion::Checkpoint { statuses }),
        Operation::Pickup("task_R".into())
    );
    assert_eq!(
        step(machine, Completion::Picked(Some(TaskState::Submitted))),
        Operation::ReadWorking
    );
    assert_eq!(
        step(machine, Completion::Tasks(Vec::new())),
        Operation::ReadTarget("task_A".into())
    );
    let running = lk_agents_abi::storage::thread::TaskWrite {
        task_id: "task_A".into(),
        status: TaskState::Working,
        message_id: Some("wire_task_A".into()),
        name: None,
        data: Default::default(),
        internal: None,
    }
    .row("desk");
    let mut next = step(machine, Completion::Task(Some(running)));
    if matches!(next, Operation::Stage(_)) {
        next = step(machine, Completion::Done);
    }
    let Operation::Handle(handle) = next else { panic!("the change opens its handler") };
    step(machine, Completion::Done);
    *handle
}

/// What `source` returning `output` stages for `task_A`.
fn returned(machine: &mut TaskMachine, source: &str, output: &str) -> TaskTransition {
    let output = Box::new(HandlerOutput { output: Some(output.into()), ..Default::default() });
    let returned = HandlerEvent::LiveOutput { request_id: source.into(), output };
    let Operation::Stage(stage) = step(machine, Completion::Event(returned)) else {
        panic!("a returned source stages its turn")
    };
    stage.transitions.into_iter().find(|t| t.task_id == "task_A").expect("its task row")
}

#[test]
fn a_change_to_a_running_live_task_opens_its_handler_on_that_task() {
    let (mut machine, _) = owner();

    let handle = join(&mut machine);

    assert_eq!(handle.task_id, "task_A");
    assert!(handle.held);
}

/// A change that names a working task no other source runs is that task's only turn.
#[test]
fn a_join_of_a_task_no_source_runs_is_not_held() {
    let mut machine = machine();
    machine.leased = true;
    machine.phase = Phase::Inbox;
    let mut change = row(1, "task_R");
    change.message.task_id = Some("task_A".into());
    assert!(matches!(
        step(&mut machine, Completion::Inbox(vec![change.into()])),
        Operation::Open { .. }
    ));
    assert_eq!(step(&mut machine, opened()), Operation::Pickup("task_R".into()));
    step(&mut machine, Completion::Picked(Some(TaskState::Submitted)));
    step(&mut machine, Completion::Tasks(Vec::new()));
    let working = lk_agents_abi::storage::thread::TaskWrite {
        task_id: "task_A".into(),
        status: TaskState::Working,
        message_id: Some("wire_task_A".into()),
        name: None,
        data: Default::default(),
        internal: None,
    }
    .row("desk");
    assert!(matches!(step(&mut machine, Completion::Task(Some(working))), Operation::Stage(_)));

    let Operation::Handle(handle) = step(&mut machine, Completion::Done) else {
        panic!("the change opens its handler")
    };

    assert_eq!(handle.task_id, "task_A");
    assert!(!handle.held);
}

/// The original source still runs `task_A`: the change's answer is its working status.
#[test]
fn a_joined_turn_cannot_end_the_task_another_source_runs() {
    let (mut machine, _) = owner();
    let change = join(&mut machine).message.id;

    let task = returned(&mut machine, &change, "Saturday noted.");

    assert_eq!(task.status, TaskState::Working);
    assert!(!task.patch.answered);
}

/// A joined turn that raised says its error on the task another source runs, nothing older.
#[test]
fn a_held_joined_turn_that_raises_relays_its_error() {
    let (mut machine, _) = owner();
    let change = join(&mut machine).message.id;
    let output = Box::new(HandlerOutput { error: Some("boom".into()), ..Default::default() });
    let raised = HandlerEvent::LiveOutput { request_id: change, output };
    assert!(matches!(step(&mut machine, Completion::Event(raised)), Operation::Stage(_)));

    let Operation::Commit { relay, .. } = step(&mut machine, Completion::Done) else {
        panic!("the settled turn commits")
    };

    assert_eq!(relay.as_deref(), Some("boom"));
}

/// The original returns while a change still runs its task: its answer is the task's working
/// status, relayed, and the change, settling last, ends the task.
#[test]
fn an_original_outlived_by_a_joined_turn_keeps_its_task_working() {
    let (mut machine, original) = owner();
    join(&mut machine);

    let task = returned(&mut machine, &original, "Booked for Friday.");
    let Operation::Commit { relay, .. } = step(&mut machine, Completion::Done) else {
        panic!("the settled turn commits")
    };

    assert_eq!(task.status, TaskState::Working);
    assert_eq!(task.patch.artifacts, None);
    assert_eq!(relay.as_deref(), Some("Booked for Friday."));
}

/// What a joined source's native turn that releases a body commits: its handler's tokens were
/// dropped, so its words reach the task's followers only as the relay.
fn joined_release(machine: &mut TaskMachine, change: &str) -> Option<String> {
    let release = LiveTurnReport { working: true, ..report(change) };
    assert!(matches!(
        machine.managed_turn(release, Duration::ZERO).unwrap(),
        Some(Operation::Stage(_))
    ));
    let Operation::Commit { relay, .. } = step(machine, Completion::Done) else {
        panic!("the settled turn commits")
    };
    relay
}

/// A joined turn that releases a body while the original still runs relays its words.
#[test]
fn a_joined_release_beside_its_original_is_relayed() {
    let (mut machine, _) = owner();
    let change = join(&mut machine).message.id;

    assert_eq!(joined_release(&mut machine, &change).as_deref(), Some("accepted A"));
}

/// A joined turn left alone on the task, once the original settled, still relays a release.
#[test]
fn a_joined_release_after_its_original_settled_is_relayed() {
    let (mut machine, original) = owner();
    let change = join(&mut machine).message.id;
    returned(&mut machine, &original, "Booked for Friday.");
    assert!(matches!(step(&mut machine, Completion::Done), Operation::Commit { .. }));

    assert_eq!(joined_release(&mut machine, &change).as_deref(), Some("accepted A"));
}

/// A native report that its own source is done does not end a task a joined turn still runs.
#[test]
fn a_final_managed_report_with_a_joined_turn_open_keeps_its_task_working() {
    let (mut machine, original) = owner();
    join(&mut machine);
    let finalizing = machine.managed_turn(report(&original), Duration::ZERO).unwrap();
    assert!(matches!(finalizing, Some(Operation::NextSource { .. })));

    let returned = machine.live_output(original, Box::default(), Duration::ZERO).unwrap();

    let Some(Operation::Stage(stage)) = returned else { panic!("the original stages its turn") };
    let task = stage.transitions.iter().find(|t| t.task_id == "task_A").expect("its task row");
    assert_eq!(task.status, TaskState::Working);
}
