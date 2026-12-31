use super::ReplyExecution;
use super::forward::{Voice, voice_leg};
use super::llm::produce_segments;
use super::realtime_generation::RealtimePlayer;
use super::tools::{answer_tools, run_tools};
use crate::voice::SpeechTasks;
use crate::voice::generation::realtime_generation::realtime_generation_task;
use crate::voice::session::SessionShared;
use crate::voice::speech_handle::SpeechHandle;
use lk_agents_voice::agent_session::DriverError;
use lk_agents_voice::generation::SpeechSegmentEvent;
use lk_agents_voice::generation::effects::ReplyStartupEffect;
pub(crate) use lk_agents_voice::generation::machine::pipeline::Finished;
use lk_agents_voice::generation::machine::pipeline::{
    CompletionObservation, Execution, ReplyStartupEvent,
};
use lk_agents_voice::generation::{FinishInputs, TurnAccumulator, TurnOutcome, TurnStats};
use lk_agents_voice::generation::{GenEvent, ReplySource, fatal};
use lk_agents_voice::tool_executor::{NextReply, StepNext, ToolFollowUp};
use std::sync::Arc;
use tokio::sync::mpsc;

/// `_pipeline_reply_task`, and **the one task every speech runs** (`say` and realtime generations
/// too). Spawned through the injected [`Spawner`](lk_agents_abi::Spawner), never `tokio::spawn`.
/// `player`: a realtime speech's events, which the runtime routes to it from the socket.
pub(crate) async fn pipeline_reply_task(
    shared: Arc<SessionShared>,
    handle: Arc<SpeechHandle>,
    ctx: ReplyExecution,
    player: Option<RealtimePlayer>,
    speeches: SpeechTasks,
) {
    let speech = handle.id();
    let error = match run(&shared, &handle, ctx, player, &speeches).await {
        Ok(Finished { outcome, interrupted }) => {
            shared.report(GenEvent::Done { speech, outcome: Box::new(outcome), interrupted });
            return;
        }
        Err(DriverError::Provider(error)) => error,
        Err(DriverError::TranscriptionOutput(lk_agents_abi::voice::io::IoError::Host(error))) => {
            error.into()
        }
        // Reachable from the host: `generate_reply()` on an agent with no LLM.
        Err(DriverError::Missing(what)) => {
            fatal(format!("cannot generate a reply: the session has no {what}"))
        }
        Err(other) => fatal(other.to_string()),
    };
    // Moved, never formatted: only the binding can release a `ProviderError::Host`'s side-table
    // entry.
    shared.report(GenEvent::Failed { speech, error: Box::new(error) });
}

fn step_spoken(
    shared: &SessionShared,
    handle: &SpeechHandle,
    step: u32,
    (interrupted, cut_at): (bool, Option<std::time::Duration>),
    has_tool_output: bool,
    tools_running: bool,
    (heard, cut_short): (String, bool),
) {
    shared.report(GenEvent::StepSpoken {
        speech: handle.id(),
        step,
        interrupted,
        has_tool_output,
        tools_running,
        item: None,
        cut_at: cut_at.filter(|_| interrupted),
        heard,
        cut_short,
    });
}

/// A tool reply is the same turn on the same handle, so a interruption during a tool call stops what is
/// still talking.
async fn run(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    mut ctx: ReplyExecution,
    mut player: Option<RealtimePlayer>,
    speeches: &SpeechTasks,
) -> Result<Finished, DriverError> {
    let mut startup =
        ctx.plan.startup(ReplyStartupEvent::Begin { speech: handle.id() }, shared.time.read());
    let unchecked = loop {
        match startup {
            ReplyStartupEffect::RequestPlan(plan) => {
                let planned = request_plan(shared, plan).await;
                startup = ctx.plan.startup(ReplyStartupEvent::Planned(planned), shared.time.read());
            }
            ReplyStartupEffect::Run(check) => break check,
            ReplyStartupEffect::Finished(finished) => return Ok(finished),
        }
    };
    if let (Some(guardrail), Some((message, prior))) = (&ctx.resources.guardrail, unchecked) {
        let request = super::llm::base_request(shared, &ctx, ctx.plan.request.chat_ctx.clone());
        let check = guardrail.check_input(&ctx.turn_cx(shared), &request, message);
        let Some(result) = super::llm::until_interrupted(handle, check).await else {
            return Ok(Finished { outcome: empty_outcome(shared, &ctx, true), interrupted: true });
        };
        ctx.plan.guardrail =
            result.map_err(lk_agents_abi::errors::ProviderError::from)?.map(Box::new);
        if let Some(action) = ctx.plan.guardrail.as_deref_mut()
            && prior.reconcile(action, &ctx.plan.request.chat_ctx.items)
        {
            ctx.plan.source = ReplySource::Text(String::new());
        }
    }
    if let Some(action) = &ctx.plan.guardrail {
        if action.block {
            ctx.plan.source = ReplySource::Text(action.say.clone().unwrap_or_default());
        } else if !action.tool_calls.is_empty() {
            // The guardrail runs these calls itself. A forced choice applies on the next step.
            ctx.plan.tool_choice = None;
        } else if action.tool_choice.is_some() {
            ctx.plan.tool_choice = action.tool_choice.clone();
        }
        if matches!(ctx.plan.source, ReplySource::Text(_)) {
            shared.report(GenEvent::ModelSkipped { speech: handle.id() });
        }
    }
    // The last step spoken on the realtime path, kept in case its follow-up never arrives.
    let mut last: Option<Finished> = None;
    loop {
        let outcome = match ctx.plan.source.execution() {
            // Borrowed: the follow-up arrives on the same channel.
            Execution::Realtime => {
                let events =
                    player.as_mut().expect("the runtime gives a realtime speech its player");
                let wake = &shared.queue;
                realtime_generation_task(shared, handle, &ctx, events, wake, speeches).await?
            }
            _ => pipeline_reply_task_impl(shared, handle, &ctx, speeches).await?,
        };
        match outcome {
            StepOutcome::Done(finished) => return Ok(finished),
            StepOutcome::Again(next) => {
                ctx = follow_up(&ctx, *next);
                shared.report(GenEvent::ToolStep { speech: handle.id(), step: ctx.plan.step });
            }
            // The realtime step asked the server for its follow-up and reported the back edge.
            StepOutcome::Next(finished) => {
                ctx.plan.step += 1;
                last = Some(finished);
            }
            StepOutcome::Released => {
                let outcome = || empty_outcome(shared, &ctx, true);
                return Ok(
                    last.unwrap_or_else(|| Finished { outcome: outcome(), interrupted: true })
                );
            }
        }
    }
}

/// What one step decided. A going-again step's `TurnOutcome` is dropped: one completion per turn.
pub(crate) enum StepOutcome {
    Done(Finished),
    /// The reply's run planned its next step.
    Again(Box<NextReply>),
    Next(Finished),
    /// Nothing more will be spoken (interrupted while parked, or an empty follow-up).
    Released,
}

/// One step's words folded into its outcome, the generation marked done, and the step reported
/// spoken **before its tools run**: `wait_for_playout` from a tool waits for the words before it.
#[allow(clippy::too_many_arguments, reason = "the step's outcome parts, each consumed once")]
fn finish_step(
    shared: &SessionShared,
    handle: &SpeechHandle,
    ctx: &ReplyExecution,
    acc: TurnAccumulator,
    interrupted: bool,
    stats: TurnStats,
    has_tool_output: bool,
    tools_running: bool,
) -> Finished {
    finish_step_with(
        shared,
        handle,
        ctx.plan.step,
        ctx.plan.message_id.clone(),
        acc,
        interrupted,
        stats,
        has_tool_output,
        tools_running,
        None,
    )
}

/// [`finish_step`], with the provider's ids for the assistant message's metrics.
#[allow(clippy::too_many_arguments, reason = "the step's outcome parts, each consumed once")]
pub(crate) fn finish_step_with(
    shared: &SessionShared,
    handle: &SpeechHandle,
    step: u32,
    message_id: String,
    acc: TurnAccumulator,
    interrupted: bool,
    stats: TurnStats,
    has_tool_output: bool,
    tools_running: bool,
    provider_request_ids: Option<Vec<String>>,
) -> Finished {
    let inputs = FinishInputs {
        stopped_speaking_at: shared.time.wall_secs(),
        interrupted,
        stats,
        message_id,
    };
    let observed = CompletionObservation {
        speech: handle.id(),
        step,
        adopted_user_metrics: handle.user_metrics(),
        provider_request_ids,
        has_tool_output,
        tools_running,
    };
    let (finished, spoken) =
        lk_agents_voice::generation::machine::pipeline::finish_step(acc, inputs, observed);
    shared.report(spoken);
    finished
}

/// One step of `_pipeline_reply_task_impl` (or `_tts_task`): the words and the voice, two futures
/// on one task.
async fn pipeline_reply_task_impl(
    shared: &Arc<SessionShared>,
    handle: &Arc<SpeechHandle>,
    ctx: &ReplyExecution,
    speeches: &SpeechTasks,
) -> Result<StepOutcome, DriverError> {
    // Taken, not borrowed: no lock across an await, and a second read finds `None`.
    let voice = match &ctx.plan.source {
        ReplySource::Audio { .. } => handle.take_audio().map_or(Voice::Silent, Voice::Frames),
        _ => ctx.resources.tts.clone().map_or(Voice::Silent, Voice::Tts),
    };
    // `join!`, not `try_join!`: the voice's host TTS stream must reach its `close`.
    let (tx, rx) = mpsc::unbounded_channel::<SpeechSegmentEvent>();
    let ((words, mut tools), spoken) = tokio::join!(
        produce_segments(shared, handle, ctx, tx, speeches),
        voice_leg(shared, handle, ctx, voice, rx)
    );
    // Every call the model made is answered, whatever became of the step, or the next request
    // would make it again.
    let mut llm_gen_data = match words {
        Ok(data) => data,
        Err(e) => {
            // Give back the floor before awaiting tools: a tool waiting for idle would otherwise
            // wait on its own speech.
            let has_tools = !tools.is_empty();
            let played = match &spoken {
                Ok(Some(spoken)) => Some((spoken.acc.played_at(), spoken.acc.heard())),
                _ => None,
            };
            if played.is_some() || has_tools && handle.step_authorized(ctx.plan.step) {
                let interrupted = handle.interrupted();
                // the model's failure is no cut: what played counts as the whole reply
                let (played_at, heard) = played.unwrap_or_default();
                step_spoken(
                    shared,
                    handle,
                    ctx.plan.step,
                    (interrupted, played_at),
                    has_tools,
                    has_tools && !interrupted,
                    heard,
                );
            }
            answer_tools(shared, handle, ctx, tools).await;
            return Err(e);
        }
    };
    let Some(spoken) = spoken? else {
        // Interrupted before authorization. A grant in that instant marks the step spoken first,
        // so a tool awaiting its own playout does not deadlock.
        if handle.step_authorized(ctx.plan.step) {
            step_spoken(
                shared,
                handle,
                ctx.plan.step,
                (true, None),
                !tools.is_empty(),
                false,
                Default::default(),
            );
        }
        answer_tools(shared, handle, ctx, tools).await;
        let outcome = empty_outcome(shared, ctx, true);
        return Ok(StepOutcome::Done(Finished { outcome, interrupted: true }));
    };
    let block = llm_gen_data.sentence_block.take();
    // A step whose audio was cut still has tools running.
    let stats = ctx.plan.source.turn_stats(
        llm_gen_data,
        ctx.resources.llm.as_ref().map(|llm| llm.id().metrics_metadata()),
        ctx.resources.tts.as_ref().map(|tts| tts.id().metrics_metadata()),
    );
    let has_tools = !tools.is_empty();
    let tools_running = has_tools && !handle.interrupted();
    let finished = finish_step(
        shared,
        handle,
        ctx,
        spoken.acc,
        spoken.interrupted,
        stats,
        has_tools,
        tools_running,
    );
    if let Some(block) = block {
        // Dispatched calls still owe their results to history.
        tools.reply = ToolFollowUp::Blocked;
        if !finished.interrupted
            && let Some(text) = block.say.filter(|s| !s.is_empty())
        {
            shared.report(GenEvent::GuardrailReplacement { speech: handle.id(), text });
        }
    }
    let forwarded_text_empty = finished.outcome.forwarded_text.trim().is_empty();
    let next = run_tools(shared, handle, ctx, tools, forwarded_text_empty).await;
    if matches!(next, Some(StepNext::Done))
        && let Some(action) = &ctx.plan.guardrail
        && !action.tool_calls.is_empty()
        && (action.instructions.is_some() || action.tool_choice.is_some())
    {
        let names: Vec<_> = action.tool_calls.iter().map(|call| call.name.as_str()).collect();
        log::warn!(
            target: lk_agents_abi::LOG_TARGET,
            speech_id = handle.speech_id(), tools = names.join(", ").as_str();
            "no reply was generated after the direct tool calls, so the instructions or tool choice given with them were not used"
        );
    }
    Ok(match next {
        None | Some(StepNext::Done) => StepOutcome::Done(finished),
        Some(StepNext::Interrupted) => {
            StepOutcome::Done(Finished { outcome: finished.outcome, interrupted: true })
        }
        Some(StepNext::Reply(next)) => StepOutcome::Again(next),
    })
}

/// The follow-up step's context, as the reply's run planned it over the loop's published frame
/// (inline-task merges and `update_instructions` included). A pinned toolset is kept.
fn follow_up(prev: &ReplyExecution, next: NextReply) -> ReplyExecution {
    let NextReply { planned, message_id, previous_user_metrics } = next;
    let mut guardrail = prev.plan.guardrail.clone();
    let mut tool_choice = planned.tool_choice;
    if let Some(action) = &mut guardrail {
        if !action.tool_calls.is_empty()
            && action.tool_choice.is_some()
            && tool_choice != Some(lk_agents_abi::ToolChoice::Forbidden)
        {
            tool_choice = action.tool_choice.take();
        }
        action.tool_calls.clear();
    }
    let plan = lk_agents_voice::generation::ReplyContext {
        guardrail,
        preemptive_tts: prev.plan.preemptive_tts,
        request: planned.request,
        replan: None,
        source: ReplySource::Llm,
        tool_choice,
        toolset: prev.plan.toolset.clone(),
        providers: prev.plan.providers.clone(),
        // Carried over when this turn forwarded no text, for `e2e_latency`.
        user_metrics: previous_user_metrics.or_else(|| prev.plan.user_metrics.clone()),
        message_id,
        speech: prev.plan.speech,
        completion: prev.plan.completion,
        step: prev.plan.step + 1,
    };
    ReplyExecution { plan, resources: prev.resources.clone(), span: prev.span }
}

/// The runtime owns the waiter; the core owns when the accepted record is ready.
async fn request_plan(
    shared: &SessionShared,
    plan: lk_agents_voice::generation::ReplyPlan,
) -> Option<Box<lk_agents_voice::generation::PlannedReply>> {
    let (call, result) = shared.open_call(lk_agents_voice::agent_session::Answer::reply_plan);
    shared.report_awaited(GenEvent::Plan { call: call.id, plan: Box::new(plan) }, call);
    result.await.ok().flatten()
}

pub(super) fn empty_outcome(
    shared: &Arc<SessionShared>,
    ctx: &ReplyExecution,
    interrupted: bool,
) -> TurnOutcome {
    ctx.plan.empty_outcome(shared.time.wall(), shared.time.wall_secs(), interrupted)
}
