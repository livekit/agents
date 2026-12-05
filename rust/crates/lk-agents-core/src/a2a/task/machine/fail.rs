use std::time::Duration;

use lk_agents_abi::storage::StorageError;
use lk_agents_abi::storage::thread::{RunOutcome, TaskReason};

use super::live::LiveStep;
use super::{
    AfterAbandon, Answer, Completion, Finish, Operation, Path, Phase, RUNS_FOR_REJECT, Recovery,
    RunStep, TaskMachine, answered,
};
use crate::a2a::{Policy, failed_message, python_reason};

/// Tasks being failed: a named one, which a pickup first takes to `working` unless it already
/// ended, or a dead holder's `working` rows but `skip`. `then` takes the `Done` that ends it.
#[derive(Debug)]
pub(super) struct Failing {
    reason: TaskReason,
    then: Phase,
    target: FailTarget,
}

#[derive(Debug)]
enum FailTarget {
    Named(String),
    Orphans { skip: Vec<String> },
}

impl TaskMachine {
    /// Fails `task_id` `reason` unless it already ended; `then` follows.
    pub(super) fn fail_task(
        &mut self,
        task_id: String,
        reason: TaskReason,
        then: Phase,
    ) -> Operation {
        self.phase = Phase::Failing;
        let target = FailTarget::Named(task_id.clone());
        self.failing = Some(Failing { reason, then, target });
        Operation::Pickup(task_id)
    }

    /// A run whose save could not be written: the tasks it owes fail, then the message's own,
    /// `storage-unavailable`; nobody else would fail them but `worker-lost`. It owes the inbox rows
    /// its drain picked up and, live, every open source's task and the one settling or committing.
    /// They fail while the run still holds the partition: a holder taking it would find them `working`.
    pub(super) fn fail_run(&mut self) -> Operation {
        self.cancels_execution = true;
        self.answer = None;
        let own = self.task_id.clone();
        let mut owed = std::mem::take(&mut self.task_ids);
        if self.policy == Policy::Live {
            let sources = std::mem::take(&mut self.live.turns).into_values();
            owed.extend(sources.chain(self.turn.take()).map(|turn| turn.answer_task));
        }
        let mut picked: Vec<String> = Vec::new();
        for task in owed {
            if task != own && !picked.contains(&task) {
                picked.push(task);
            }
        }
        if picked.is_empty() {
            return self.fail_task(own, TaskReason::StorageUnavailable, Phase::RunFailed);
        }
        self.phase = Phase::Failing;
        self.failing = Some(Failing {
            reason: TaskReason::StorageUnavailable,
            then: Phase::FailRun,
            target: FailTarget::Orphans { skip: Vec::new() },
        });
        self.failed(TaskReason::StorageUnavailable, picked)
    }

    /// Fails a dead holder's `working` rows `worker-lost`, but `skip`; `then` follows.
    pub(super) fn fail_orphans(&mut self, mut skip: Vec<String>, then: Phase) -> Operation {
        if self.policy == Policy::Live {
            skip.extend(self.live.turns.values().map(|turn| turn.answer_task.clone()));
        }
        self.phase = Phase::Failing;
        let target = FailTarget::Orphans { skip };
        self.failing = Some(Failing { reason: TaskReason::WorkerLost, then, target });
        Operation::ReadWorking
    }

    /// Fails each of `task_ids`, each with its status message.
    pub(super) fn failed(&mut self, reason: TaskReason, task_ids: Vec<String>) -> Operation {
        let failed = task_ids
            .into_iter()
            .map(|task_id| {
                let message = failed_message(&task_id, reason, self.mint("msg"));
                (task_id, message)
            })
            .collect();
        Operation::FailOrphans { reason, failed }
    }

    pub(super) fn failing_step(
        &mut self,
        completion: Completion,
        now: Duration,
    ) -> Result<Option<Operation>, Finish> {
        let failing = self.failing.as_ref().expect("tasks are failing");
        let task_ids: Vec<String> = match (&failing.target, completion) {
            (FailTarget::Named(task_id), Completion::Picked(was)) => {
                was.map(|_| task_id.clone()).into_iter().collect()
            }
            (FailTarget::Orphans { skip }, Completion::Tasks(rows)) => rows
                .into_iter()
                .filter(|r| !answered(r))
                .map(|r| r.task_id)
                .filter(|t| !skip.contains(t))
                .collect(),
            (_, Completion::Done) => Vec::new(),
            (_, completion) => {
                return Err(Finish::Error(StorageError::Invalid(format!(
                    "unexpected A2A operation outcome {completion:?} while failing tasks"
                ))));
            }
        };
        if task_ids.is_empty() {
            self.phase = self.failing.take().expect("tasks are failing").then;
            return self.complete(Completion::Done, now);
        }
        let reason = failing.reason;
        Ok(Some(self.failed(reason, task_ids)))
    }

    pub(super) fn fail(
        &mut self,
        error: StorageError,
        now: Duration,
    ) -> Result<Option<Operation>, Finish> {
        if self.phase == Phase::Failing {
            let then = self.failing.take().expect("tasks are failing").then;
            if let Phase::Answer { .. } = then {
                // the failure was not stored: the client hears the database's error, never a
                // failure its task does not show
                return Err(Finish::Error(error));
            }
            // any other failure while failing tasks is the failure of the phase that started it
            self.phase = then;
        }
        let operation = match (self.phase, &error) {
            (
                Phase::Run { path: Path::Main, step: RunStep::Open },
                StorageError::Rejected { .. },
            ) if self.policy == Policy::Reject => {
                self.phase = Phase::Refused;
                Operation::ReadRuns(RUNS_FOR_REJECT)
            }
            (
                Phase::Run { path: Path::Main, step: RunStep::Open },
                StorageError::Rejected { .. },
            ) => {
                // the partition was not released within the wait
                let then = Phase::Answer { reason: Some(TaskReason::LeaseTimeout) };
                self.fail_task(self.task_id.clone(), TaskReason::LeaseTimeout, then)
            }
            (Phase::Release, StorageError::LeaseLost(_)) => {
                // the kept lease lapsed and another holder took the partition: it drains what is
                // pending, and this message's task is watched
                self.leased = false;
                self.observe()
            }
            (Phase::Observe | Phase::Inbox, StorageError::Unavailable(_)) => {
                // a durable task is watched through a transient failure, not given up on
                return Ok(self.poll(now));
            }
            // a live holder: the reader gets the task as it stands
            (
                Phase::Run { path: Path::Recovery(Recovery::Read), step: RunStep::Open },
                StorageError::Rejected { .. },
            ) => self.answer_task(None),
            (
                Phase::Run { path: Path::Recovery(Recovery::Read), step: RunStep::Open },
                StorageError::Unavailable(_) | StorageError::Uncertain(_),
            ) => {
                // the take failed: the reader gets the row it read
                let row = self.read.take().map(|row| *row);
                return Err(Finish::Answer(Box::new(Answer::row(self.task_id.clone(), row, None))));
            }
            (Phase::Run { step: RunStep::Open, .. }, StorageError::Rejected { .. }) => {
                return Ok(self.poll(now));
            }
            (Phase::Answer { reason }, _) => {
                // the answer's row is unreadable: the task as this worker left it
                let answer = Answer::row(self.answering(), None, reason);
                return Err(Finish::Answer(Box::new(Answer {
                    run_id: self.run_id.take(),
                    ..answer
                })));
            }
            // a commit: the turn's, a drain's, a live lane's, or the close of a run with nothing
            // of its own
            (
                Phase::Run { step: RunStep::Commit, .. }
                | Phase::Closing(_)
                | Phase::Live(LiveStep::Commit | LiveStep::Close),
                _,
            ) => {
                self.answer = None;
                match error {
                    // an outcome unknown at the deadline is not a failure: the message's task
                    // stays as it is; applied, the commit names its answer, and a holder that
                    // takes the partition fails it `worker-lost` if it never applied
                    StorageError::Uncertain(_) => self.drop_uncertain(),
                    // the save was refused, whatever the reason: the tasks the run owes fail;
                    // its staged changes are absent, so a question it answered still waits
                    _ => {
                        self.error = Some(error);
                        self.fail_run()
                    }
                }
            }
            (Phase::Turn(_) | Phase::Live(_), _) => {
                // the turn's or the live owner's step cannot go on: the database is lost, or the
                // handler's own save was refused (a stale save, a field that is not JSON, a state
                // too large). The host passes only storage errors and cancellation through (its
                // handler's other exceptions are the output's `error`): a cancellation ends the
                // run `canceled`, and a thread that is gone has no task to fail.
                let fail_task = !matches!(
                    error,
                    StorageError::Cancelled(_)
                        | StorageError::NotFound(_)
                        | StorageError::LeaseLost(_)
                        | StorageError::VersionConflict { .. }
                );
                let outcome = match error {
                    StorageError::Cancelled(_) => RunOutcome::Canceled,
                    _ => RunOutcome::Failed,
                };
                let reason = python_reason(&error);
                self.error = Some(error);
                if fail_task {
                    self.ended = Some((outcome, reason));
                    let operation = self.fail_run();
                    self.turn = None;
                    operation
                } else {
                    self.turn = None;
                    self.phase = Phase::Abandon(AfterAbandon::RaiseError);
                    Operation::Abandon { outcome, reason }
                }
            }
            _ => return Err(Finish::Error(error)),
        };
        Ok(Some(operation))
    }
}
