use super::PARTITION_POLL_PAUSE;
use std::time::Duration;

use lk_agents_abi::a2a_protocol as a2a;
use lk_agents_abi::storage::thread::{ItemRow, TaskPatch, TaskRow};
use lk_agents_abi::storage::{Ask, StorageError, TaskReply, TaskState};

use super::{
    Completion, Finish, Handle, HandlerEvent, LeaseAfterCommit, Operation, Path, Phase, RunEnd,
    RunStep, Stage, TASKS_IN_CONTEXT, TaskMachine,
};
use crate::a2a::{
    HandlerOutput, Message, Policy, Settle, Stop, TaskTransition, TurnIds, answer_pending,
    batch_to_chat_message, merged_into, settle,
};

// Every storage read and the handler's stream are separate steps, so other requests and clients
// interleave with each of them.

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Step {
    /// Reading the pending question; `named` while it is the one the message continues.
    Pending {
        named: bool,
    },
    /// Reading the pending question of the partition, which the message taken along answers.
    Question,
    Prepare,
    Handle,
    Next,
    Checkpoint,
    /// Reading the answer row after the turn stopped.
    AnswerRow,
    Settle,
}

/// What a live handler's return still settles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Settles {
    /// Its own result: no managed turn of its message ended yet.
    Result,
    /// The same, after its managed turn ended with other work of the task open.
    Awaiting,
    /// Only its application writes: the task's outcome is stored.
    Writes,
}

/// One turn's inputs and what it learned so far.
#[derive(Debug, Clone)]
pub(super) struct Turning {
    /// The message of the task this turn continues, when that task did not have its turn yet.
    waiting: Option<Message>,
    batch: Vec<Message>,
    /// One received task per message, in order.
    pub(super) task_ids: Vec<String>,
    /// A batch inbox's drain, under the runner's kept lease.
    pub(super) drain: bool,
    /// Unix seconds: after everything the run loaded.
    at: f64,
    pub(super) answer_task: String,
    /// The question of the task the message continues.
    continued: Option<Ask>,
    caller_transcript: Vec<lk_agents_abi::storage::CallerLine>,
    /// The pending question's settlement, staged before the handler runs.
    staged: Stage,
    pub(super) user_message: Option<ItemRow>,
    pub(super) stop: Option<Stop>,
    pub(super) output: Option<HandlerOutput>,
    pub(super) settles: Settles,
}

impl TaskMachine {
    /// Starts the turn over `batch`. A `concurrent` run answers no pending question: it holds no
    /// lease to claim one and may only append to the history. Under `live` only an explicit
    /// `taskId` continues a task: an unaddressed message is new work with its own task, and a
    /// waiting question stays pending.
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
            waiting: None,
            batch,
            task_ids,
            drain,
            at,
            answer_task,
            continued: None,
            caller_transcript: Vec::new(),
            staged: Stage::default(),
            user_message: None,
            stop: None,
            output: None,
            settles: Settles::Result,
        });
        if self.policy == Policy::Concurrent || (self.policy == Policy::Live && named.is_none()) {
            return self.prepare(None);
        }
        self.phase = Phase::Turn(Step::Pending { named: named.is_some() });
        Operation::ReadPending(named)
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
            // the named task ended after the message was admitted: its requests end with it
            (Step::Pending { named: true }, Completion::Task(None)) => {
                let turn = self.turning();
                let named = turn.batch.last().and_then(|m| m.task_id.as_deref());
                let metadata = Some(merged_into(named.expect("a named continuation")));
                let ended = |task_id: &String| TaskTransition {
                    task_id: task_id.clone(),
                    status: TaskState::Completed,
                    patch: TaskPatch { metadata: metadata.clone(), ..TaskPatch::default() },
                };
                let transitions = turn.task_ids.iter().map(ended).collect();
                self.phase = Phase::Turn(Step::Settle);
                Operation::Stage(Box::new(Stage { transitions, ..Stage::default() }))
            }
            (Step::Pending { .. }, Completion::Task(pending)) => {
                let waiting = pending.as_ref().filter(|row| row.status == TaskState::Submitted);
                if let Some(message) = waiting.and_then(|row| row.data.history.first()) {
                    let turn = self.turning();
                    let message = Message::from_a2a(message, turn.at, None);
                    turn.waiting = Some(message.map_err(Finish::Error)?);
                }
                self.prepare(pending.as_ref())
            }
            (Step::Question, Completion::Task(question)) => {
                let turn = self.turning();
                let waiting = turn.waiting.as_ref().expect("a message taken along");
                let answer = answer_pending(question.as_ref(), waiting, &turn.answer_task);
                // merged before the named task is written, so a waiting reply to it holds that task
                let named = std::mem::replace(&mut turn.staged.transitions, answer.transitions);
                turn.staged.transitions.extend(named);
                self.prepared()
            }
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
                // a live handler that returned after its task's outcome commits without a turn
                if let Some(turn) = &self.turn
                    && turn.answer_task == self.accepted_task()
                {
                    let message = turn.task_ids.last().cloned();
                    // a managed turn that reports twice is still one turn
                    self.overtaken |= self.last_turn.is_some() && self.last_turn != message;
                    self.last_turn = message;
                }
                if self.policy == Policy::Live {
                    return Ok(Some(self.commit_live_turn()));
                }
                let turn = self.turn.take().expect("a turn is running");
                if turn.drain {
                    self.drain_commit()
                } else {
                    self.phase = Phase::Run { path: Path::Main, step: RunStep::Commit };
                    Operation::Commit {
                        answer_task: Some(turn.answer_task),
                        lease: LeaseAfterCommit::Release,
                        drained_id: None,
                        changing: Vec::new(),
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

    /// Stage transport task correlation. Human response admission belongs to the owner.
    fn prepare(&mut self, pending: Option<&TaskRow>) -> Operation {
        let turn = self.turning();
        let last = turn.batch.last().expect("a turn has a message");
        let received = turn.task_ids.last().expect("a turn has a task").clone();
        let answer = answer_pending(pending, last, &received);
        turn.answer_task = answer.answer_task.clone();
        turn.continued = answer.continued;
        if let Some(internal) = pending
            .filter(|task| task.task_id == turn.answer_task)
            .and_then(|task| task.internal.as_ref())
        {
            turn.caller_transcript.clone_from(&internal.caller_transcript);
        }
        turn.staged = Stage { transitions: answer.transitions, ..Stage::default() };
        let unaddressed = turn.waiting.as_ref().is_some_and(|message| message.task_id.is_none());
        if unaddressed && self.policy != Policy::Live {
            self.phase = Phase::Turn(Step::Question);
            return Operation::ReadPending(None);
        }
        self.prepared()
    }

    fn prepared(&mut self) -> Operation {
        let turn = self.turning();
        if turn.staged == Stage::default() {
            return self.open_handler();
        }
        let staged = std::mem::take(&mut turn.staged);
        self.phase = Phase::Turn(Step::Prepare);
        Operation::Stage(Box::new(staged))
    }

    fn open_handler(&mut self) -> Operation {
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
        let batch: Vec<_> = turn.waiting.iter().chain(&turn.batch).cloned().collect();
        let message = batch_to_chat_message(&batch, turn.at, id);
        turn.user_message = Some(message.clone());
        let mut spoken = batch.clone();
        if turn.waiting.is_some() {
            // the message taken along made the task, so its lines are the task's own
            spoken[0].task_id = Some(turn.answer_task.clone());
        }
        let caller_transcript =
            crate::a2a::caller_history::model_context(&spoken, &mut turn.caller_transcript);
        let saved = live.then(|| (message.id.clone(), turn.clone()));
        let handle = Handle {
            endpoint,
            context_scope_id: format!("root:{partition_key}"),
            partition_key,
            read_only,
            recent_tasks: TASKS_IN_CONTEXT,
            message,
            batch,
            caller_transcript,
            task_id: turn.answer_task.clone(),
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
        let own_task = self.task_id.clone();
        let announced = self.accepted_task();
        let working = self.live.report.as_ref().is_some_and(|report| report.working);
        let mut out = self.turning().output.take().unwrap_or_default();
        if live {
            self.check_saves(&mut out);
        }
        let turn = self.turning();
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
            now: turn.at,
            ids,
        });
        let mut settled = match settled {
            Ok(settled) => settled,
            Err(error) => return self.fail(error, now),
        };
        if working {
            // the live owner still holds the task, so its requests keep waiting
            for transition in &mut settled.transitions {
                transition.patch.answered = false;
                // a question or a failure is the task's state, which its requests read by itself
                if transition.status == TaskState::Working
                    && let Some(reply) = &transition.patch.status_message
                    && turn.task_ids != [turn.answer_task.clone()]
                {
                    // the status message is the task's; each follow-up's request reads its own
                    let text: String = reply.parts.iter().filter_map(a2a::Part::as_text).collect();
                    transition.patch.replies = turn
                        .batch
                        .iter()
                        .map(|sent| TaskReply {
                            message_id: sent.message_id.clone(),
                            text: text.clone(),
                        })
                        .collect();
                }
            }
        }
        if !settled.interrupted
            && let Some(answer) =
                settled.transitions.iter_mut().find(|t| t.task_id == turn.answer_task)
        {
            answer.patch.caller_transcript = Some(std::mem::take(&mut turn.caller_transcript));
        }
        // A live continuation answers with the task it continues, even when this request
        // drained its own message: the receipt only points there.
        let own_continuation =
            live && turn.answer_task != own_task && turn.task_ids.contains(&own_task);
        // this request ran the turn under the task it announced: its stream carried the reply
        let streamed = own_continuation
            && turn.answer_task == announced
            && settled.transitions.iter().any(|t| !t.patch.replies.is_empty());
        if !turn.drain || own_continuation {
            self.answer = Some((turn.answer_task.clone(), settled.output));
        }
        self.replied += usize::from(streamed);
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
