use super::PARTITION_POLL_PAUSE;
use std::time::Duration;

use lk_agents_abi::storage::thread::{ItemRow, RunOutcome, TaskPatch, TaskRow};
use lk_agents_abi::storage::{Ask, StorageError, TaskState};

use super::{
    Completion, Finish, Handle, HandlerEvent, LeaseAfterCommit, Operation, Path, Phase, RunEnd,
    RunStep, Stage, TASKS_IN_CONTEXT, TaskMachine,
};
use crate::a2a::{
    HandlerOutput, Message, Policy, Settle, Stop, TaskTransition, TurnIds, agent_text,
    batch_to_chat_message, correlate, resolve_policy, settle,
};

// Every storage read and the handler's stream are separate steps, so other requests and clients
// interleave with each of them.

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Step {
    /// Reading the task the message names.
    Target,
    Prepare,
    Handle,
    Next,
    Checkpoint,
    /// Reading the answer row after the turn stopped.
    AnswerRow,
    Settle,
}

/// One turn's inputs and what it learned so far.
#[derive(Debug, Clone)]
pub(super) struct Turning {
    batch: Vec<Message>,
    /// One received task per message, in order.
    task_ids: Vec<String>,
    /// A batch inbox's drain, under the runner's kept lease.
    pub(super) drain: bool,
    /// Unix seconds: after everything the run loaded.
    at: f64,
    pub(super) answer_task: String,
    /// The question of the task the message continues.
    continued: Option<Ask>,
    /// The message's correlation, staged before the handler runs.
    staged: Stage,
    /// The words this turn wrote on a task another source still runs.
    pub(super) relay: Option<String>,
    /// Its handler was opened while another source ran its task: its tokens reach no follower.
    held: bool,
    pub(super) user_message: Option<ItemRow>,
    pub(super) stop: Option<Stop>,
    pub(super) output: Option<HandlerOutput>,
}

impl TaskMachine {
    /// Starts the turn over `batch`, reading the task its last message names first. Only that
    /// `taskId` puts a message on another task; any other message is its own.
    pub(super) fn start_turn(
        &mut self,
        batch: Vec<Message>,
        task_ids: Vec<String>,
        path: Path,
        now: Duration,
    ) -> Operation {
        let drain = path == Path::Drain;
        let wall = self.epoch + now.as_secs_f64();
        // two steps past the loaded history, so an item placed one step before `at` follows it
        let after_history = self.history_end + 2.0 * crate::a2a::outcome::ITEM_ORDER_STEP;
        let at = if self.history_end >= wall { after_history } else { wall };
        let named = batch.last().and_then(|m| m.task_id.clone());
        let answer_task = task_ids.last().cloned().unwrap_or_default();
        self.turn = Some(Turning {
            batch,
            task_ids,
            drain,
            at,
            answer_task,
            continued: None,
            staged: Stage::default(),
            relay: None,
            held: false,
            user_message: None,
            stop: None,
            output: None,
        });
        match named {
            Some(named) => {
                self.phase = Phase::Turn(Step::Target);
                Operation::ReadTarget(named)
            }
            None => self.prepare(None),
        }
    }

    /// Whether a live source other than `turn`'s own runs its task.
    pub(super) fn shares_task(&self, turn: &Turning) -> bool {
        let own = turn.user_message.as_ref().map(|message| message.id.as_str());
        self.live.turns.iter().any(|(source, other)| {
            Some(source.as_str()) != own && other.answer_task == turn.answer_task
        })
    }

    fn turning(&mut self) -> &mut Turning {
        self.turn.as_mut().expect("a turn is running")
    }

    pub(super) fn turn_step(
        &mut self,
        step: Step,
        completion: Completion,
        now: Duration,
    ) -> Result<Option<Operation>, Finish> {
        let operation = match (step, completion) {
            (Step::Next, Completion::Event(HandlerEvent::Managed(report)))
                if self.policy == Policy::Live =>
            {
                return self.managed_turn(*report, now);
            }
            (Step::Target, Completion::Task(target)) => self.prepare(target.as_ref()),
            (Step::Prepare, Completion::Done) => self.open_handler(),
            (Step::Handle, Completion::Done) => {
                self.phase = Phase::Turn(Step::Next);
                if self.policy == Policy::Live {
                    Operation::NextAll { should_yield: None, pause: PARTITION_POLL_PAUSE }
                } else {
                    Operation::Next(None)
                }
            }
            (Step::Next, Completion::Inbox(rows)) if self.policy == Policy::Live => {
                return self.poll_live_tasks(rows, true);
            }
            (Step::Next, Completion::Event(HandlerEvent::LiveCheckpoint { request_id })) => {
                return self.live_checkpoint(request_id, false);
            }
            (Step::Next, Completion::Event(HandlerEvent::LiveOutput { request_id, output })) => {
                return self.live_output(request_id, output, now);
            }
            (Step::Next, Completion::Event(HandlerEvent::Checkpoint)) => {
                if self.turning().stop.is_some() {
                    Operation::Next(Some(true))
                } else {
                    let turn = self.turning();
                    let answer = turn.answer_task.clone();
                    let receipt = turn.task_ids.last().filter(|t| **t != answer).cloned();
                    let tasks = std::iter::once(answer).chain(receipt).collect();
                    self.phase = Phase::Turn(Step::Checkpoint);
                    Operation::Checkpoint(tasks)
                }
            }
            (Step::Checkpoint, Completion::Checkpoint { statuses }) => {
                let canceled = statuses.contains(&Some(TaskState::Canceled));
                let turn = self.turning();
                turn.stop = canceled.then_some(Stop::ClientCanceled);
                let should_yield = turn.stop.is_some();
                self.phase = Phase::Turn(Step::Next);
                if self.policy == Policy::Live {
                    Operation::NextAll {
                        should_yield: Some(should_yield),
                        pause: PARTITION_POLL_PAUSE,
                    }
                } else {
                    Operation::Next(Some(should_yield))
                }
            }
            (Step::Next, Completion::Event(HandlerEvent::Output(mut output))) => {
                if self.policy == Policy::Live && self.live.managed {
                    // Once attached, only the serialized native Session can replace this
                    // state. An opaque handler still owns its explicit scope/app writes.
                    output.state = None;
                }
                if self.policy == Policy::Live
                    && let Some(id) = self
                        .turn
                        .as_ref()
                        .and_then(|turn| turn.user_message.as_ref())
                        .map(|item| item.id.clone())
                {
                    self.live.turns.remove(&id);
                }
                let turn = self.turning();
                let stopped = turn.stop.is_some() || output.interrupted;
                turn.output = Some(*output);
                if stopped {
                    self.phase = Phase::Turn(Step::AnswerRow);
                    Operation::ReadTask(self.turning().answer_task.clone())
                } else {
                    return self.settle_turn(false, now);
                }
            }
            (Step::AnswerRow, Completion::Task(row)) => {
                let canceled = row.is_some_and(|r| r.status == TaskState::Canceled);
                return self.settle_turn(canceled, now);
            }
            (Step::Settle, Completion::Done) => {
                if self.policy == Policy::Live {
                    return Ok(Some(self.commit_live_turn()));
                }
                let turn = self.turn.take().expect("a turn is running");
                if turn.drain {
                    self.drain_commit(Some(turn.answer_task))
                } else {
                    self.phase = Phase::Run { path: Path::Main, step: RunStep::Commit };
                    Operation::Commit {
                        answer_task: Some(turn.answer_task),
                        lease: LeaseAfterCommit::Release,
                        drained_id: None,
                        relay: None,
                    }
                }
            }
            (step, completion) => {
                return Err(Finish::Error(StorageError::Invalid(format!(
                    "unexpected A2A turn outcome {completion:?} in {step:?}"
                ))));
            }
        };
        Ok(Some(operation))
    }

    /// Stages the message's correlation, or its refusal, which leaves a merged batch to run on
    /// and ends a lone message's turn rejected with no handler.
    fn prepare(&mut self, target: Option<&TaskRow>) -> Operation {
        let turn = self.turn.as_mut().expect("a turn is running");
        let last = turn.batch.last().expect("a turn has a message");
        let received = turn.task_ids.last().expect("a turn has a task").clone();
        let policy = resolve_policy(&self.policies, &last.channel);
        let answer = correlate(target, last, &received, policy);
        if let Some(refusal) = answer.refused {
            let status_message = self.mint("msg");
            let turn = self.turning();
            let message = turn.batch.pop().expect("a turn has a message");
            turn.task_ids.pop();
            let refused = TaskTransition {
                task_id: received.clone(),
                status: TaskState::Rejected,
                patch: TaskPatch {
                    message_id: Some(message.message_id.clone()),
                    history: Some(vec![message.to_a2a()]),
                    status_message: Some(agent_text(&received, refusal.reason(), status_message)),
                    ..TaskPatch::default()
                },
            };
            if let Some(answer_task) = turn.task_ids.last().cloned() {
                // the rest of a merged batch runs without it
                turn.answer_task = answer_task;
                self.phase = Phase::Turn(Step::Prepare);
                return Operation::Stage(Box::new(Stage {
                    transitions: vec![refused],
                    ..Stage::default()
                }));
            }
            turn.answer_task.clone_from(&received);
            if !turn.drain {
                self.answer = Some((received, None));
            }
            self.phase = Phase::Turn(Step::Settle);
            return Operation::Stage(Box::new(Stage {
                transitions: vec![refused],
                end: Some(RunEnd {
                    outcome: RunOutcome::Rejected,
                    reason: Some(refusal.reason().into()),
                    state: None,
                    scope_writes: Vec::new(),
                    app_writes: Vec::new(),
                    usage: Default::default(),
                }),
                ..Stage::default()
            }));
        }
        turn.answer_task = answer.answer_task.clone();
        turn.continued = answer.continued;
        turn.staged = Stage { transitions: answer.transitions, ..Stage::default() };
        if turn.staged == Stage::default() {
            return self.open_handler();
        }
        let staged = std::mem::take(&mut turn.staged);
        self.phase = Phase::Turn(Step::Prepare);
        Operation::Stage(Box::new(staged))
    }

    fn open_handler(&mut self) -> Operation {
        let held = self.turn.as_ref().is_some_and(|turn| self.shares_task(turn));
        let id = self.mint("item");
        let partition_key = self.partition_key.clone();
        let read_only = self.policy == Policy::Concurrent;
        let endpoint = if self.turn.as_ref().is_some_and(|turn| turn.drain) {
            self.drain_endpoint.clone()
        } else {
            self.endpoint.clone()
        };
        let live = self.policy == Policy::Live;
        let turn = self.turning();
        let message = batch_to_chat_message(&turn.batch, turn.at, id);
        turn.user_message = Some(message.clone());
        turn.held = held;
        let saved = live.then(|| (message.id.clone(), turn.clone()));
        let handle = Handle {
            endpoint,
            context_scope_id: format!("root:{partition_key}"),
            partition_key,
            read_only,
            recent_tasks: TASKS_IN_CONTEXT,
            message,
            batch: turn.batch.clone(),
            task_id: turn.answer_task.clone(),
            receipt: turn.task_ids.last().cloned().unwrap_or_default(),
            held,
            policy: self.policy,
        };
        if let Some((id, turn)) = saved {
            self.live.turns.insert(id, turn);
        }
        self.phase = Phase::Turn(Step::Handle);
        Operation::Handle(Box::new(handle))
    }

    /// What the handler's output makes of the rows and the history, staged with the run's end.
    pub(super) fn settle_turn(
        &mut self,
        answer_canceled: bool,
        now: Duration,
    ) -> Result<Option<Operation>, Finish> {
        let ids = TurnIds {
            assistant_item: self.mint("item"),
            status_message: self.mint("msg"),
            artifact: self.mint("art"),
        };
        let partition_question = self.policy != Policy::Concurrent;
        let live = self.policy == Policy::Live;
        // a released tool body, or another source of its task, runs on under this owner
        let own_working = self.live.report.as_ref().is_some_and(|report| report.working);
        let shared = self.turn.as_ref().is_some_and(|turn| self.shares_task(turn));
        let held = live && (own_working || shared);
        let own_task = self.task_id.clone();
        let turn = self.turning();
        let out = turn.output.take().unwrap_or_default();
        let settled = settle(Settle {
            batch: &turn.batch,
            task_ids: &turn.task_ids,
            answer_task: &turn.answer_task,
            user_message: if live {
                turn.user_message.clone().expect("the live handler was opened")
            } else {
                turn.user_message.take().expect("the handler was opened")
            },
            out: &out,
            stop: turn.stop,
            answer_canceled,
            continued: turn.continued.as_ref(),
            partition_question,
            held,
            now: turn.at,
            ids,
        });
        let settled = match settled {
            Ok(settled) => settled,
            Err(error) => return self.fail(error, now),
        };
        let wrote = settled.transitions.iter().find(|t| t.task_id == turn.answer_task);
        let status = wrote.and_then(|t| t.patch.status_message.as_ref());
        // a held settle's words, unless they streamed as tokens: an unheld handler's release
        let unstreamed = turn.held || (shared && !own_working);
        turn.relay = status.filter(|_| held && unstreamed).map(|message| {
            message
                .parts
                .iter()
                .filter_map(lk_agents_abi::a2a_protocol::Part::as_text)
                .collect::<Vec<_>>()
                .join("\n")
        });
        // A live continuation answers with the task it continues, even when this request
        // drained its own message: the receipt only points there.
        let own_continuation =
            live && turn.continued.is_some() && turn.task_ids.contains(&own_task);
        if !turn.drain || own_continuation {
            self.answer = Some((turn.answer_task.clone(), settled.output));
        }
        let HandlerOutput { state, mut scope_writes, mut app_writes, usage, error, .. } = out;
        if error.is_some() {
            // a raised handler's saved context and managed transactions roll back with its turn
            scope_writes.clear();
            app_writes.clear();
        }
        let stage = Box::new(Stage {
            edits: settled.edits,
            transitions: settled.transitions,
            events: settled.events,
            end: Some(RunEnd {
                outcome: settled.outcome,
                reason: settled.reason,
                state,
                scope_writes,
                app_writes,
                usage,
            }),
        });
        if live && self.live.managed && self.live.report.is_none() {
            return self.prepare_opaque_dialogue(stage);
        }
        self.phase = Phase::Turn(Step::Settle);
        Ok(Some(Operation::Stage(stage)))
    }
}
