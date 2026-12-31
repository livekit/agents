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
            Completion::Opened {
                closed: false,
                picked_up: false,
                history_end: 0.0,
                scopes: Vec::new(),
            },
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
fn an_unaddressed_message_opens_its_own_task_without_answering_a_waiting_question() {
    let mut machine = machine();
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("When is check-in?")]);
    wire.message_id = "unaddressed".into();

    let first = machine.start_turn(
        vec![Message::from_a2a(&wire, 0.0, None).unwrap()],
        vec!["task_new".into()],
        Path::Main,
        Duration::ZERO,
    );

    // under live only an explicit taskId continues a task
    let Operation::Handle(handle) = first else {
        panic!("the unaddressed message opens its own handler, got {first:?}")
    };
    assert_eq!(handle.task_id, "task_new");
}

#[test]
fn an_explicit_task_id_still_reads_the_question_it_continues() {
    let mut machine = machine();
    let mut wire = a2a::Message::new(a2a::Role::User, vec![a2a::Part::text("The double.")]);
    wire.message_id = "answer".into();
    wire.task_id = Some("task_asked".into());

    let first = machine.start_turn(
        vec![Message::from_a2a(&wire, 0.0, None).unwrap()],
        vec!["task_received".into()],
        Path::Main,
        Duration::ZERO,
    );

    assert_eq!(first, Operation::ReadPending("task_asked".into()));
}

#[test]
fn a_live_continuation_is_announced_as_the_task_it_names() {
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

    let accepted =
        machine.on_received(Completion::Received { duplicate: None, leased: false }).unwrap();

    assert_eq!(accepted, Some(Operation::Accepted("task_asked".into())));
}

#[test]
fn managed_progress_leaves_the_task_open_for_its_live_handler() {
    let mut machine = machine();
    let source = admit(&mut machine, "task_A");
    let mut progress = report(&source);
    progress.working = true;
    let Some(Operation::Stage(stage)) = machine.managed_turn(progress, Duration::ZERO).unwrap()
    else {
        panic!("managed progress should be staged")
    };
    let update = stage.transitions.iter().find(|t| t.task_id == "task_A").unwrap();
    assert_eq!(update.status, TaskState::Working);
    assert!(!update.patch.answered);
}

fn inbox_row(
    machine: &TaskMachine,
    id: i64,
    task: &str,
) -> lk_agents_abi::storage::thread::RoutedInbox {
    let mut message = machine.message.to_a2a();
    message.message_id = format!("message_{id}");
    lk_agents_abi::storage::thread::RoutedInbox {
        row: InboxRow {
            id,
            partition_key: "desk".into(),
            task_id: task.into(),
            message_id: message.message_id.clone(),
            message,
            received_at_ms: 0,
        },
        endpoint: None,
    }
}

#[test]
fn live_poll_skips_rows_already_picked_up_before_the_first_commit() {
    let mut machine = machine();
    admit(&mut machine, "task_A");
    let (row, next) = (inbox_row(&machine, 1, "task_A"), inbox_row(&machine, 2, "task_B"));
    machine.rows = vec![row.row.clone()];
    assert!(matches!(
        machine.accept_live_inbox(vec![row.clone()]).unwrap(),
        Some(Operation::LiveWait { .. })
    ));
    assert_eq!(
        machine.accept_live_inbox(vec![row, next]).unwrap(),
        Some(Operation::Pickup("task_B".into()))
    );
}

#[test]
fn a_drain_with_nothing_to_run_keeps_the_open_live_turn() {
    let mut machine = machine();
    admit(&mut machine, "task_A");
    machine.turn = None;
    let (row, canceled) = (inbox_row(&machine, 1, "task_A"), inbox_row(&machine, 2, "task_B"));
    machine.rows = vec![row.row.clone()];
    let rows = vec![row, canceled];
    assert_eq!(
        machine.accept_live_inbox(rows.clone()).unwrap(),
        Some(Operation::Pickup("task_B".into()))
    );
    assert_eq!(
        machine.complete(Completion::Picked(None), Duration::ZERO).unwrap(),
        Some(Operation::Commit {
            answer_task: None,
            lease: LeaseAfterCommit::Keep,
            drained_id: Some(2),
            changing: Vec::new(),
        })
    );

    let committed = Completion::Committed { task: None, run_id: "drain".into() };
    assert!(matches!(
        machine.complete(committed, Duration::ZERO).unwrap(),
        Some(Operation::Open { .. })
    ));
    let opened = Completion::Opened {
        closed: false,
        picked_up: false,
        history_end: 0.0,
        scopes: Vec::new(),
    };
    assert_eq!(machine.complete(opened, Duration::ZERO).unwrap(), Some(Operation::ReadInbox));
    let Some(Operation::Checkpoint(open)) =
        machine.complete(Completion::Inbox(rows), Duration::ZERO).unwrap()
    else {
        panic!("the poll checks the open turns' tasks")
    };
    let statuses = Completion::Checkpoint { statuses: vec![Some(TaskState::Working); open.len()] };
    assert!(matches!(
        machine.complete(statuses, Duration::ZERO).unwrap(),
        Some(Operation::LiveWait { .. })
    ));
}

#[test]
fn a_turn_that_leaves_its_tool_running_does_not_answer_the_task() {
    let mut machine = machine();
    let source = admit(&mut machine, "task_A");
    let working = LiveTurnReport { working: true, ..report(&source) };

    let Some(Operation::Stage(stage)) = machine.managed_turn(working, Duration::ZERO).unwrap()
    else {
        panic!("the reply is staged as the task's progress")
    };

    let [progress] = stage.transitions.as_slice() else { panic!("{:?}", stage.transitions) };
    assert_eq!(progress.status, TaskState::Working);
    assert!(progress.patch.status_message.is_some());
    assert!(progress.patch.history.is_none(), "the receive stored the task's messages");
    assert!(!progress.patch.answered, "a request that watches the task keeps waiting");
}

#[test]
fn a_save_names_a_task_only_while_a_picked_up_change_has_had_no_turn_end() {
    let mut machine = machine();
    let first = admit(&mut machine, "task_A");
    let change = admit(&mut machine, "task_receipt");
    machine.live.turns.get_mut(&change).unwrap().answer_task = "task_A".into();
    let mut changing = |ending: Option<(&str, bool)>| {
        machine.live.report =
            ending.map(|(source, working)| LiveTurnReport { working, ..report(source) });
        let Operation::Commit { changing, .. } = machine.commit_live_turn() else {
            panic!("a live turn's save is a commit")
        };
        if ending.is_some() {
            machine.live_step(LiveStep::Acknowledged, Completion::Done, Duration::ZERO).unwrap();
        }
        changing
    };

    assert_eq!(changing(Some((&first, true))), ["task_A"], "the change waits for its turn");
    assert!(changing(Some((&change, true))).is_empty(), "this save ends the change's turn");
    assert!(changing(None).is_empty(), "a tool that still runs is no change");
}

#[test]
fn a_first_turn_that_still_runs_does_not_hold_a_changes_answer() {
    let mut machine = machine();
    admit(&mut machine, "task_A");
    let change = admit(&mut machine, "task_receipt");
    machine.live.turns.get_mut(&change).unwrap().answer_task = "task_A".into();
    machine.live.report = Some(report(&change));

    let commit = machine.commit_live_turn();

    assert!(matches!(commit, Operation::Commit { changing, .. } if changing.is_empty()));
}

#[test]
fn a_return_after_the_tasks_outcome_stages_only_its_saves_and_sql() {
    let mut machine = machine();
    let first = admit(&mut machine, "task_A");
    machine.live.turns.get_mut(&first).unwrap().settles = Settles::Writes;

    let write = lk_agents_abi::storage::context::AppStatement {
        sql: "UPDATE bookings SET nights = 2".into(),
        params: Vec::new(),
    };
    let returned = HandlerOutput {
        output: Some("accepted A".into()),
        app_writes: vec![write.clone()],
        ..Default::default()
    };
    let Some(Operation::Stage(stage)) =
        machine.live_output(first.clone(), Box::new(returned), Duration::ZERO).unwrap()
    else {
        panic!("the stored outcome is not recorded again")
    };

    assert!(stage.edits.is_empty() && stage.transitions.is_empty());
    assert_eq!(stage.end.unwrap().app_writes, [write]);
    assert!(!machine.live.turns.contains_key(&first));
}

/// A handler keeps all of its writes or, when another one changed the context it saved, none.
#[test]
fn a_live_return_is_kept_or_dropped_as_a_whole() {
    let save = |nights: i64, expected_revision: i64| ContextScopeWrite {
        expected_revision,
        scope: ContextScope {
            scope_id: "root".into(),
            revision: expected_revision + 1,
            fields: [("nights".to_owned(), nights.into())].into_iter().collect(),
            ..Default::default()
        },
    };
    let mut declared = save(1, 0);
    declared.scope.contracts.insert("nights".into(), "integer".into());
    for (name, write, saves, conflict) in [
        ("equal", save(1, 0), 0, false),
        ("stale", save(2, 0), 1, true),
        ("stale contract", declared, 1, true),
        ("fresh", save(2, 1), 1, false),
    ] {
        let mut machine = machine();
        machine.scopes = vec![save(1, 0).scope];
        let mut output = HandlerOutput { scope_writes: vec![write], ..Default::default() };
        machine.check_saves(&mut output);
        let error = conflict.then_some("context-version-conflict");
        assert_eq!((output.scope_writes.len(), output.error.as_deref()), (saves, error), "{name}");
    }
}

#[test]
fn a_handler_that_raises_after_the_tasks_outcome_ends_its_run_failed() {
    let mut machine = machine();
    let source = admit(&mut machine, "task_A");
    machine.live.turns.get_mut(&source).unwrap().settles = Settles::Writes;
    let raised = HandlerOutput { error: Some("ValueError: late".into()), ..Default::default() };

    let Some(Operation::Stage(stage)) =
        machine.live_output(source, Box::new(raised), Duration::ZERO).unwrap()
    else {
        panic!("the handler's end is journaled")
    };

    assert!(stage.transitions.is_empty());
    assert_eq!(stage.events, [JournalEvent::Error { error: "ValueError: late".into() }]);
    let end = stage.end.unwrap();
    assert_eq!(
        (end.outcome, end.reason.as_deref()),
        (lk_agents_abi::storage::thread::RunOutcome::Failed, Some("ValueError: late"))
    );
}

/// Two reports of one turn are one turn; a later message's turn on the task overtakes it.
#[test]
fn only_another_messages_turn_overtakes_a_tasks_turn() {
    let mut machine = machine();
    let source = admit(&mut machine, "task_A");
    let turn = machine.live.turns[&source].clone();
    let mut later = turn.clone();
    later.task_ids = vec!["task_C".into()];
    for (turn, overtaken) in [(turn.clone(), false), (turn, false), (later, true)] {
        machine.turn = Some(turn);
        machine.turn_step(Step::Settle, Completion::Done, Duration::ZERO).unwrap();
        assert_eq!(machine.overtaken, overtaken);
    }
}

fn saved_row(status: TaskState) -> TaskRow {
    TaskRow {
        task_id: "task_A".into(),
        partition_key: "desk".into(),
        pos: 1,
        name: None,
        message_id: None,
        status,
        updated_at_ms: 0,
        data: Default::default(),
        internal: None,
    }
}

#[test]
fn a_failed_turn_that_its_handler_answers_ends_as_its_row() {
    let mut machine = machine();
    let error = TextSessionError::Run(RunError::Host("refused".into()));
    machine.live.report = Some(LiveTurnReport { result: Box::new(Err(error)), ..report("m") });

    let caught = machine.task_ending(&saved_row(TaskState::Completed)).unwrap();
    let raised = machine.task_ending(&saved_row(TaskState::Failed)).unwrap();

    assert_eq!(caught.result, Some(Ok(RunOutcome::NoOutput)));
    assert_eq!(raised.result, None, "the turn's own error keeps its provider's details");
}

#[test]
fn a_cancel_during_the_final_release_raises_in_waiting_handlers() {
    let mut machine = machine();
    let mut released = report("m");
    released.result.as_mut().as_mut().unwrap().result.interrupted = true;
    machine.live.report = Some(released);

    let ending = machine.task_ending(&saved_row(TaskState::Canceled)).unwrap();

    assert_eq!(ending.result, Some(Err(RunError::Cancelled)));
}

#[test]
fn waiting_handlers_get_a_saved_ending_before_its_turn_is_acknowledged() {
    for held in [true, false] {
        let mut machine = machine();
        let waiting = admit(&mut machine, "task_A");
        machine.live.turns.get_mut(&waiting).unwrap().settles = Settles::Awaiting;
        let change = admit(&mut machine, "task_A");
        machine.live.report = Some(report(&change));
        let commit = machine.commit_live_turn();
        assert!(
            matches!(commit, Operation::Commit { answer_task: Some(task), .. } if task == "task_A")
        );
        let status = if held { TaskState::Working } else { TaskState::Completed };
        let saved = Completion::Committed { task: Some(saved_row(status)), run_id: "saved".into() };
        let mut next = machine.live_step(LiveStep::Commit, saved, Duration::ZERO).unwrap();
        if !held {
            assert!(matches!(next, Some(Operation::Open { .. })));
            let opened = Completion::Opened {
                closed: false,
                picked_up: false,
                history_end: 0.0,
                scopes: Vec::new(),
            };
            next = machine.live_step(LiveStep::Open, opened, Duration::ZERO).unwrap();
            let ending = TaskEnding { task_id: "task_A".into(), open: false, result: None };
            assert_eq!(next, Some(Operation::EndTask(ending)));
            let ended = Completion::EndedTask(vec![waiting.clone()]);
            next = machine.live_step(LiveStep::EndTask, ended, Duration::ZERO).unwrap();
        }
        assert!(matches!(next, Some(Operation::AcknowledgeLive { .. })));
        let expected = if held { Settles::Awaiting } else { Settles::Writes };
        assert_eq!(machine.live.turns[&waiting].settles, expected);
    }
}
