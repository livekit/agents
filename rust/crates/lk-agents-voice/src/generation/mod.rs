use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::tool_executor::Toolset;
use lk_agents_abi::errors::ProviderError;
use lk_agents_abi::{
    ChatContext, ChatItem, ChatMessage, CopyOptions, Extra, FunctionCall, FunctionCallOutput,
    MetricsReport, Role, ToolSpec,
};
use lk_agents_core::agent_run::planning;
use lk_agents_core::llm::history::ChatContextExt;
use lk_agents_core::markup::MarkupExt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::SystemTime;

pub mod effects;
pub mod events;
pub use events::{GenEvent, SpeechSegmentEvent};
pub mod machine;

pub use lk_agents_abi::voice::session_options::Instructions;

/// The output of an injected in-progress tool call, so the model waits instead of re-issuing it.
pub const RUNNING_TOOL_PLACEHOLDER: &str = "The tool call is still in progress.";

/// `extra` flag marking an injected pair. Must not change: it travels in a chat item's `extra`.
pub const RUNNING_PLACEHOLDER_KEY: &str = "__lk_running_placeholder__";

/// The id of the rendered prompt in every request. Must not change (persisted contexts carry it).
pub const INSTRUCTIONS_MESSAGE_ID: &str = planning::INSTRUCTIONS_MESSAGE_ID;

/// Python truthiness for an `f64`: zero is "absent".
fn truthy(v: f64) -> bool {
    v != 0.0
}

/// The first segment's synthesis, as the metrics block reads it (`_TTSGenerationData`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TtsStats {
    /// Time to first audio byte.
    pub ttfb: Option<f64>,
    /// `perf_counter` when this segment's first text reached the TTS; `None` when a custom
    /// `tts_node` publishes no stamp (so `llm_node_ttfs` is optional).
    pub synthesis_started_at: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnStats {
    pub llm_ttft: Option<f64>,
    pub llm_tps: Option<f64>,
    /// `llm_gen_data.started_at`, the anchor for `_time_to_first_sentence`.
    pub llm_started_at: Option<f64>,
    /// `self.llm.metrics_metadata` / `self.tts.metrics_metadata`: a pipeline reply's providers.
    pub llm_metadata: Option<lk_agents_abi::MetricsMetadata>,
    pub tts_metadata: Option<lk_agents_abi::MetricsMetadata>,
    /// `llm_gen_data.generated_extra`, the assistant message's `extra`.
    pub llm_extra: Extra,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FinishInputs {
    /// `time.time()` at `._pipeline_reply_task_impl`, taken the moment the forwarding loop exits.
    pub stopped_speaking_at: f64,
    /// `speech_handle.interrupted`, which lands on the assistant message.
    pub interrupted: bool,
    pub stats: TurnStats,
    /// `llm_gen_data.id`, minted host-side.
    pub message_id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TurnOutcome {
    /// `"".join(out.forwarded_text for out in segment_outputs)`.
    pub forwarded_text: String,
    /// The message to commit, carrying `assistant_metrics`; `None` when `forwarded_text` is empty
    /// (a tool-only turn, which also lets `_previous_user_metrics` carry over).
    pub assistant_message: Option<ChatMessage>,
    /// Where the interrupted segment's playout stopped (`lk.playout.position`).
    pub cut_at: Option<std::time::Duration>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TurnAccumulator {
    reply_started_at: SystemTime,
    user_metrics: Option<MetricsReport>,
    started_speaking_at: Option<f64>,
    first_tts_segment: Option<usize>,
    first_tts: TtsStats,
    forwarded_text: String,
    recorded_prefix: usize,
    /// A segment's synthesis failed for good, or the output cut one under it: the item reads as
    /// cut short.
    cut_short: bool,
    /// A segment played cut short since the last words recorded: the last word heard is whole, and
    /// the next segment's words do not continue it.
    after_cut: bool,
    /// Where the last segment that played its own audio stopped: the step's
    /// `lk.playout.position` when it is interrupted.
    cut_at: Option<std::time::Duration>,
}

impl TurnAccumulator {
    /// `reply_started_at` (after authorization) is only the assistant message's `created_at`; the
    /// user metrics' `stopped_speaking_at` anchors `e2e_latency`.
    pub fn new(reply_started_at: SystemTime, user_metrics: Option<MetricsReport>) -> Self {
        TurnAccumulator {
            reply_started_at,
            user_metrics,
            started_speaking_at: None,
            first_tts_segment: None,
            first_tts: TtsStats::default(),
            forwarded_text: String::new(),
            recorded_prefix: 0,
            cut_short: false,
            after_cut: false,
            cut_at: None,
        }
    }

    /// Synthesis may start early; message chronology starts when playback is authorized.
    pub fn set_reply_started_at(&mut self, at: SystemTime) {
        self.reply_started_at = at;
    }

    /// `if first_tts_gen_data is None: first_tts_gen_data = segment.tts`: only the first segment
    /// with a synthesis feeds the turn's TTS metrics; later segments' calls are dropped.
    pub fn record_tts(&mut self, segment: usize, stats: TtsStats) {
        match self.first_tts_segment {
            None => {
                self.first_tts_segment = Some(segment);
                self.first_tts = stats;
            }
            Some(first) if first == segment => self.first_tts = stats,
            Some(_) => {}
        }
    }

    /// Adoption supplies the completed user turn's metrics to a preemptive reply.
    pub fn set_user_metrics(&mut self, metrics: MetricsReport) {
        self.user_metrics = Some(metrics);
    }

    /// `_on_first_frame`: stamps the turn's first audible instant, `at` (the capture instant for
    /// audio, nothing for text) or `now` (`fut.result() or time.time()`). `false` if not the turn's
    /// first frame (it fires per segment and from both outputs).
    pub fn on_first_frame(&mut self, at: Option<f64>, now: impl FnOnce() -> f64) -> bool {
        if self.started_speaking_at.is_some() {
            return false;
        }
        // Truthiness, not presence.
        self.started_speaking_at = Some(at.filter(|at| truthy(*at)).unwrap_or_else(now));
        true
    }

    /// `out.tts_failed`: a reply cut short by a failed TTS (or by its output) reads as
    /// interrupted to the LLM.
    pub fn cut_short(&mut self) {
        self.cut_short = true;
    }

    /// The last segment that played its own audio stopped at `position`.
    pub fn played_to(&mut self, position: std::time::Duration) {
        self.cut_at = Some(position);
    }

    /// Where the last segment that played its own audio stopped, if one did.
    pub fn played_at(&self) -> Option<std::time::Duration> {
        self.cut_at
    }

    /// One forwarded segment's text (`segment_outputs.append(out)`).
    pub fn record(&mut self, forwarded_text: &str) {
        if forwarded_text.is_empty() {
            return;
        }
        if std::mem::take(&mut self.after_cut)
            && crate::transcription::continues_word(&self.forwarded_text, forwarded_text)
        {
            self.forwarded_text.push(' ');
        }
        self.forwarded_text.push_str(forwarded_text);
    }

    /// A stable-id recovery item containing only segments whose delivery has settled.
    pub fn take_progress(&mut self, message_id: &str) -> Option<ChatMessage> {
        if self.forwarded_text.len() == self.recorded_prefix {
            return None;
        }
        self.recorded_prefix = self.forwarded_text.len();
        self.progress_text(message_id, &self.forwarded_text)
    }

    pub(super) fn progress_text(&self, message_id: &str, text: &str) -> Option<ChatMessage> {
        if text.is_empty() {
            return None;
        }
        let created_at = self
            .started_speaking_at
            .and_then(lk_agents_abi::wall_from_secs)
            .unwrap_or(self.reply_started_at);
        let mut item = ChatMessage::text(message_id, Role::Assistant, text, created_at);
        item.interrupted = true;
        Some(item)
    }

    /// The metrics block and the assistant message (`._pipeline_reply_task_impl`).
    pub fn finish(self, inputs: FinishInputs) -> TurnOutcome {
        let FinishInputs { stopped_speaking_at, interrupted, stats, message_id } = inputs;

        let mut metrics = MetricsReport {
            llm_node_ttft: stats.llm_ttft,
            llm_node_tps: stats.llm_tps,
            // `_time_to_first_sentence`; `None` unless both anchors exist.
            llm_node_ttfs: match (stats.llm_started_at, self.first_tts.synthesis_started_at) {
                (Some(llm_started), Some(synth_started)) => Some(synth_started - llm_started),
                (Some(_), None) | (None, Some(_)) | (None, None) => None,
            },
            tts_node_ttfb: self.first_tts.ttfb,
            llm_metadata: stats.llm_metadata,
            tts_metadata: stats.tts_metadata,
            ..Default::default()
        };

        // `if stopped_speaking_at and started_speaking_at:` guards the whole speaking block.
        if let Some(started_speaking_at) = self.started_speaking_at.filter(|v| truthy(*v))
            && truthy(stopped_speaking_at)
        {
            metrics.started_speaking_at = Some(started_speaking_at);
            metrics.stopped_speaking_at = Some(stopped_speaking_at);
            // Forwarding starts at the speaking instant: no sink reports it apart.
            metrics.playback_latency = Some(0.0);
            metrics.e2e_latency = self
                .user_metrics
                .as_ref()
                .and_then(|m| m.stopped_speaking_at)
                .map(|stopped| started_speaking_at - stopped);
        }

        // Acoustic stamp: an interrupted item sorts before the user turn that cut it; a turn never
        // audible keeps the authorization instant.
        let created_at = self
            .started_speaking_at
            .filter(|v| truthy(*v))
            .map(|secs| lk_agents_abi::wall_from_secs(secs).unwrap_or(SystemTime::UNIX_EPOCH))
            .unwrap_or(self.reply_started_at);
        let assistant_message = (!self.forwarded_text.is_empty()).then(|| {
            let mut msg =
                ChatMessage::text(message_id, Role::Assistant, &self.forwarded_text, created_at);
            msg.interrupted = interrupted || self.cut_short;
            msg.metrics = metrics;
            msg.extra = stats.llm_extra;
            msg
        });

        TurnOutcome { forwarded_text: self.forwarded_text, assistant_message, cut_at: self.cut_at }
    }
}

/// A tool call still running from a previous turn, with the caller-minted id for its placeholder output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningToolCall {
    pub call: FunctionCall,
    /// `id` for the `FunctionCallOutput` carrying [`RUNNING_TOOL_PLACEHOLDER`].
    pub output_id: String,
}

/// One request, ready to send. Its trace step `ChatRequested` is derived from it.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub chat_ctx: ChatContext,
    /// After the on-enter exclusion.
    pub tools: Vec<ToolSpec>,
    pub instructions_hash: u64,
    /// The expressive layers whose guide fills the request's placeholder; `None` is off.
    pub expressive: Option<Box<ExpressiveLayers>>,
}

/// Assemble one request: pending and new items by `created_at`, the expressive guide and the
/// running placeholders, then the core's plan (prompt first, per-turn instructions last).
impl PlanSpec {
    pub fn plan(&self, record: &ChatContext, instructions: &str, now: SystemTime) -> Request {
        self.plan_pending(record, instructions, &[], None, None, now)
    }

    pub(crate) fn plan_pending(
        &self,
        record: &ChatContext,
        instructions: &str,
        pending: &[ChatItem],
        task_status: Option<&str>,
        unsent: Option<&str>,
        now: SystemTime,
    ) -> Request {
        let instructions = self.instructions.as_deref().unwrap_or(instructions);

        let mut ctx = self.record.as_ref().unwrap_or(record).copy(&CopyOptions::default());

        let known: std::collections::BTreeSet<String> =
            ctx.items.iter().map(|it| it.id().to_owned()).collect();
        // A hook's history snapshot predates the original reply's direct tools. Carry their
        // results into the corrected request without restoring history the hook removed.
        if self.record.is_some()
            && let Some(check) = &self.input_check
        {
            ctx.insert_all(
                record
                    .items
                    .iter()
                    .filter(|item| {
                        let id = match item {
                            ChatItem::FunctionCall(call) => &call.call_id,
                            ChatItem::FunctionCallOutput(output) => &output.call_id,
                            _ => return false,
                        };
                        check.direct_call_ids.contains(id) && !known.contains(item.id())
                    })
                    .cloned(),
            );
        }
        ctx.insert_all(pending.iter().filter(|it| !known.contains(it.id())).cloned());
        if let Some(msg) = &self.new_message
            && !known.contains(msg.id.as_str())
        {
            ctx.insert(msg.clone());
        }
        // On, the guide's place replaces last turn's instead of stacking, filled per request by
        // [`render_expressive`] with the dialect the TTS speaks then; off, it goes. History is
        // never rewritten: what the voice recorded is already plain.
        match &self.expressive {
            Some(_) => upsert_expressive_instructions(&mut ctx, "", now),
            None => {
                lk_agents_core::markup::remove_expressive_instructions(&mut ctx);
            }
        }

        inject_running_tool_calls(&mut ctx, &self.running_tool_calls);

        let turn = self.turn_instructions.as_deref();
        let last: Vec<_> = task_status.into_iter().chain(turn).chain(unsent).collect();
        let last = last.join("\n");
        let planned = planning::plan_request(planning::RequestSnapshot {
            history: &ctx.items,
            instructions,
            tools: &self.tools,
            on_enter: self.on_enter,
            turn_instructions: (!last.is_empty()).then_some(last.as_str()),
            created_at: now,
        });
        Request {
            chat_ctx: planned.chat_ctx,
            tools: planned.tools,
            instructions_hash: stable_hash(instructions),
            expressive: self.expressive.clone(),
        }
    }
}

/// `update_expressive_instructions`: the keyed system message, replaced in place (its stamp kept)
/// or appended.
fn upsert_expressive_instructions(ctx: &mut ChatContext, text: &str, now: SystemTime) {
    use lk_agents_core::markup::EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID as ID;
    match ctx.items.iter().position(|it| it.id() == ID) {
        Some(idx) => {
            let created_at = ctx.items[idx].created_at();
            ctx.items[idx] = ChatMessage::text(ID, Role::System, text, created_at).into();
        }
        None => ctx.push(ChatMessage::text(ID, Role::System, text, now)),
    }
}

/// Fill the request's expressive guide with the dialect its TTS speaks now (`markup`, `None`
/// without a TTS); a guide that renders empty, or none, leaves the request without one.
pub fn render_expressive(
    ctx: &mut ChatContext,
    layers: Option<&ExpressiveLayers>,
    markup: Option<lk_agents_core::markup::Markup>,
) {
    use lk_agents_core::markup::EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID as ID;
    let Some(layers) = layers else { return };
    match layers.guide(markup, lk_agents_abi::Modality::Audio) {
        Some(guide) if !guide.trim().is_empty() => {
            if let Some(ChatItem::Message(msg)) = ctx.items.iter_mut().find(|it| it.id() == ID) {
                msg.content = vec![lk_agents_abi::ChatContent::Text(guide)];
            }
        }
        _ => {
            lk_agents_core::markup::remove_expressive_instructions(ctx);
        }
    }
}

/// `"You can control how you speak..."`: `DEFAULT_EXPRESSIVE_OPTIONS`' template.
pub const DEFAULT_TTS_INSTRUCTIONS_TEMPLATE: &str = "You can control how you speak using the \
following formatting tags. Use them when appropriate to make your speech more expressive and \
natural:\n\n{tts.markup.llm_instructions}";

/// The session's `expressive=` and the active agent's; the agent's wins when it said one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpressiveLayers {
    pub session: lk_agents_abi::voice::session_options::Expressive,
    /// `None`: the agent left it unsaid (`NOT_GIVEN`).
    pub agent: Option<lk_agents_abi::voice::session_options::Expressive>,
}

impl ExpressiveLayers {
    /// Whether the setting in force (the agent's, else the session's) is on.
    pub fn on(&self) -> bool {
        self.agent.as_ref().unwrap_or(&self.session).0.is_some()
    }

    /// `_resolve_expressive_options` and `_inject_expressive_instructions`: this turn's markup
    /// guide, `None` when expressive is off. Off without a TTS or without a markup dialect;
    /// `Some("")` is on with nothing to inject.
    pub fn guide(
        &self,
        markup: Option<lk_agents_core::markup::Markup>,
        modality: lk_agents_abi::Modality,
    ) -> Option<String> {
        use lk_agents_abi::voice::session_options::Instructions;
        use lk_agents_core::markup::SpeechSteering;
        let markup = markup?;
        markup.llm_instructions(None)?;
        let cfg = self.agent.as_ref().unwrap_or(&self.session).0.as_ref()?;
        // `resolve_expressive_options`: the user's steering over `DEFAULT_SPEECH_STEERING_OPTIONS`.
        let user = cfg.speech_steering.clone().unwrap_or_default();
        let steering = SpeechSteering { disfluencies: user.disfluencies.or(Some(true)), ..user };
        let mut template = cfg
            .tts_instructions_template
            .clone()
            .unwrap_or_else(|| Instructions::plain(DEFAULT_TTS_INSTRUCTIONS_TEMPLATE));
        // `_append_instructions`: onto the raw common text, so placeholders survive to the render.
        let fragment = markup.steering_instructions(&steering);
        for extra in [Some(fragment.as_str()), cfg.tts_instructions_append.as_deref()] {
            if let Some(extra) = extra.filter(|e| !e.is_empty()) {
                template.common = format!("{}\n\n{extra}", template.common);
            }
        }
        let llm_instructions = markup.llm_instructions(Some(&steering)).unwrap_or_default();
        if llm_instructions.is_empty() {
            return Some(String::new());
        }
        let data =
            serde_json::json!({ "tts": { "markup": { "llm_instructions": llm_instructions } } });
        Some(safe_render(&template.render(Some(modality)), &data).text)
    }
}

/// A stable hash of a rendered prompt, for `ChatRequested{instructions_hash}`.
pub fn stable_hash(text: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}

/// Inject a flagged in-progress pair for each tool still running, so the model doesn't re-issue it.
fn inject_running_tool_calls(ctx: &mut ChatContext, running: &[RunningToolCall]) {
    // Owned, since the loop inserts into `ctx`.
    let mut existing: std::collections::BTreeSet<String> = ctx
        .items
        .iter()
        .filter_map(|it| match it {
            ChatItem::FunctionCall(c) => Some(c.call_id.clone()),
            ChatItem::FunctionCallOutput(o) => Some(o.call_id.clone()),
            ChatItem::Message(_) | ChatItem::AgentHandoff(_) | ChatItem::AgentConfigUpdate(_) => {
                None
            }
        })
        .collect();

    for entry in running {
        let call_id = entry.call.call_id.clone();
        if !existing.insert(call_id.clone()) {
            continue;
        }

        let mut call = entry.call.clone();
        let mut extra: Extra = call.extra.clone();
        extra.insert(RUNNING_PLACEHOLDER_KEY.to_string(), serde_json::Value::Bool(true));
        call.extra = extra;

        let mut out = FunctionCallOutput::new(
            &entry.output_id,
            &call_id,
            RUNNING_TOOL_PLACEHOLDER,
            false,
            // The call's time, so the pair sits next to the call.
            entry.call.created_at,
        );
        out.name = entry.call.name.clone();

        ctx.insert_all([ChatItem::from(call), ChatItem::from(out)]);
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// Placeholder paths, in the order they appear, that `data` had no value for.
    pub missing: Vec<String>,
}

/// Fill `{placeholder}` and `{dotted.path}` holes from `data`, with `{{`/`}}` escapes. Unsupported
/// forms and missing values are reported in [`Rendered::missing`].
pub fn safe_render(template: &str, data: &serde_json::Value) -> Rendered {
    let mut out = String::with_capacity(template.len());
    let mut missing = Vec::new();
    let mut chars = template.char_indices().peekable();

    while let Some((_, c)) = chars.next() {
        match c {
            '{' if chars.peek().map(|(_, c)| *c) == Some('{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek().map(|(_, c)| *c) == Some('}') => {
                chars.next();
                out.push('}');
            }
            '{' => match read_field(&mut chars) {
                Field::Closed(field) => match lookup(data, &field) {
                    Some(v) => out.push_str(&v),
                    None => missing.push(field),
                },
                // An unterminated hole is left verbatim and reported missing.
                Field::Unterminated(field) => {
                    out.push('{');
                    out.push_str(&field);
                    missing.push(field);
                }
            },
            other => out.push(other),
        }
    }

    Rendered { text: out, missing }
}

/// A hole's name up to its `}`, or what was read when the template ends first.
enum Field {
    Closed(String),
    Unterminated(String),
}

fn read_field(chars: &mut impl Iterator<Item = (usize, char)>) -> Field {
    let mut field = String::new();
    for (_, c) in chars {
        if c == '}' {
            return Field::Closed(field);
        }
        field.push(c);
    }
    Field::Unterminated(field)
}

/// Resolve `a.b.c` against `data`. `None` is "no value"; a JSON `null` resolves to `""`.
fn lookup(data: &serde_json::Value, field: &str) -> Option<String> {
    let mut cur = data;
    for part in field.split('.') {
        cur = cur.as_object()?.get(part)?;
    }
    Some(match cur {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    })
}

/// `say()` and `generate_reply()` share one pipeline, which keeps `say()` interruptible, scheduled
/// and metered like every speech.
#[derive(Debug)]
pub enum ReplySource {
    Llm,
    /// Not re-segmented.
    Text(String),
    /// **One segment per chunk**, so the caller's chunk boundaries set the prosody. The chunks are
    /// the host handle's, taken once (`say` has no follow-up step).
    TextStream,
    /// **Pre-synthesised** audio, played instead of asking the TTS; `text` is still committed.
    /// The frames are the host handle's.
    Audio {
        text: String,
    },
    /// Runtime installs this speech's player after admission.
    Realtime,
}

pub struct ReplyContext {
    pub guardrail: Option<Box<lk_agents_abi::voice::session_effects::GuardrailAction>>,
    /// Resolved from the active agent at creation.
    pub preemptive_tts: bool,
    /// Built by `plan_request`, the only planner.
    pub request: crate::generation::Request,
    /// Replan after storage reload or once an interrupted predecessor is on the record.
    pub replan: Option<Replan>,
    pub source: ReplySource,
    /// Fixed before the first frame; the anchor for `e2e_latency`.
    pub user_metrics: Option<lk_agents_abi::MetricsReport>,
    /// Minted by the driver: the pure tier has no RNG.
    pub message_id: String,
    /// `None` on a first step (`NOT_GIVEN`, not `"none"`); follow-ups use the shared run's
    /// tool choice after voice's step-budget and floor constraints.
    pub tool_choice: Option<lk_agents_abi::ToolChoice>,
    /// `None` reads the frame's live toolset per step, so `update_tools` mid-reply applies next
    /// step.
    pub toolset: Option<Arc<Toolset>>,
    pub providers: Providers,
    /// The speech options as of the reply's creation: a later `update_options` reaches the next
    /// reply, not this one.
    pub speech: crate::agent_session::options::SpeechOptions,
    /// The step this context plays, as `num_steps` counts it: the reply counts its own steps and
    /// reports each back edge to the core.
    pub step: u32,
    pub completion: crate::tool_executor::ToolCompletion,
}

impl std::fmt::Debug for ReplyContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReplyContext").field("message_id", &self.message_id).finish_non_exhaustive()
    }
}

pub use lk_agents_abi::agent::HostInstructions;

/// The agent's instructions functions, rendered for a request, appended to its static prompt.
/// A failed render fails the speech, as it aborts a text run: a reply never goes out on the
/// static instructions alone.
pub fn append_instructions(
    ctx: &mut ChatContext,
    rendered: Result<String, lk_agents_abi::errors::HostError>,
) -> Result<(), ProviderError> {
    let dynamic = rendered?;
    if dynamic.is_empty() {
        return Ok(());
    }
    let Some(ChatItem::Message(prompt)) =
        ctx.items.iter_mut().find(|item| item.id() == INSTRUCTIONS_MESSAGE_ID)
    else {
        return Ok(());
    };
    let text = match prompt.raw_text_content() {
        Some(base) if !base.is_empty() => format!("{base}\n\n{dynamic}"),
        _ => dynamic,
    };
    prompt.content = vec![lk_agents_abi::ChatContent::Text(text)];
    Ok(())
}

/// Snapshotted at creation: a reply in flight keeps the providers it started with.
#[derive(Clone)]
pub struct Providers {
    /// The frame's instructions functions, rendered before each model request; `None` when the
    /// agent has none.
    pub dynamic_instructions: Option<lk_agents_abi::resources::ResourceId>,
    /// A provider with no duplex path arrives adapted by the executor's `TtsAdapter`.
    /// A per-turn override rides on [`ReplyContext::toolset`] instead.
    pub toolset: Arc<Toolset>,
    /// The `transcription_node` of the agent the reply was
    /// created under.
    pub output_nodes: crate::agent_session::OutputNodes,
}

/// Rebuild the model request after storage reload and any interrupted predecessor. Only the
/// model request waits; admission and the floor stay with the session.
#[derive(Debug, Clone)]
pub struct Replan {
    /// Wait for this predecessor's accepted history, when one is being interrupted.
    pub after: Option<SpeechId>,
    pub spec: PlanSpec,
}

/// How long a reply's `turn_instructions` last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurnInstructionsScope {
    /// The first step only: the reply's tool follow-ups go without them.
    #[default]
    Once,
    /// Every step of the reply, its tool follow-ups included (AMD's stage instructions).
    Sticky,
}

/// A typed input or late correction has no verdict from the turn hook.
#[derive(Debug, Clone, Default)]
pub struct InputCheck {
    /// Wait for the superseded reply to publish the results of its direct calls.
    pub(crate) previous: Option<SpeechId>,
    pub(crate) direct_call_ids: Vec<String>,
    pub(crate) silent_calls: Vec<String>,
}

impl InputCheck {
    /// Reuse only calls dispatched for this turn. Return true if all requested calls were
    /// reused and none wanted a model step. A new forced choice still gets its step.
    pub fn reconcile(
        &self,
        action: &mut lk_agents_abi::voice::session_effects::GuardrailAction,
        history: &[ChatItem],
    ) -> bool {
        if action.tool_calls.is_empty() || self.direct_call_ids.is_empty() {
            return false;
        }
        let mut silent = action.tool_choice.is_none();
        action.tool_calls.retain(|next| {
            let previous = history.iter().find_map(|item| {
                let ChatItem::FunctionCall(call) = item else { return None };
                (self.direct_call_ids.contains(&call.call_id)
                    && call.name == next.name
                    && (call.arguments == next.arguments
                        || matches!(
                            (serde_json::from_str::<serde_json::Value>(&call.arguments),
                             serde_json::from_str::<serde_json::Value>(&next.arguments)),
                            (Ok(a), Ok(b)) if a == b
                        )))
                .then_some(&call.call_id)
            });
            let Some(id) = previous else { return true };
            silent &= self.silent_calls.contains(id);
            false
        });
        silent && action.tool_calls.is_empty()
    }
}

#[derive(Debug, Clone, Default)]
pub struct PlanSpec {
    pub input_check: Option<InputCheck>,
    /// `None` plans against the frame's record.
    pub record: Option<lk_agents_abi::ChatContext>,
    pub new_message: Option<lk_agents_abi::ChatMessage>,
    /// `None` renders the frame's instructions.
    pub instructions: Option<String>,
    pub turn_instructions: Option<String>,
    pub turn_instructions_scope: TurnInstructionsScope,
    pub tools: Vec<lk_agents_abi::ToolSpec>,
    pub on_enter: bool,
    pub running_tool_calls: Vec<crate::generation::RunningToolCall>,
    /// This turn's expressive layers, its guide rendered per request; `None` is off.
    pub expressive: Option<Box<ExpressiveLayers>>,
}

/// A reply's first request, planned against the reconciled record and current instructions.
#[derive(Debug)]
pub struct ReplyPlan {
    pub speech: SpeechId,
    /// No predecessor is needed for a storage-only reload.
    pub after: Option<SpeechId>,
    pub spec: PlanSpec,
    pub tool_choice: Option<lk_agents_abi::ToolChoice>,
}

/// A planned model step: the core's answer to a [`ReplyPlan`], or a reply's next step.
#[derive(Debug)]
pub struct PlannedReply {
    pub(crate) input_check: Option<(ChatMessage, InputCheck)>,
    pub request: Request,
    pub tool_choice: Option<lk_agents_abi::ToolChoice>,
}

/// A local generation failure that cannot be retried.
pub fn fatal(message: impl Into<String>) -> ProviderError {
    ProviderError::Local(lk_agents_abi::errors::ApiError::new(
        lk_agents_abi::errors::ErrorKind::InvalidRequest,
        message,
    ))
}

#[cfg(test)]
mod input_check_tests {
    use super::*;
    use lk_agents_abi::FunctionToolCall;
    use lk_agents_abi::voice::session_effects::GuardrailAction;

    #[test]
    fn only_a_direct_call_from_the_corrected_turn_counts_as_dispatched() {
        let history = [ChatItem::FunctionCall(FunctionCall {
            id: "item".into(),
            call_id: "original".into(),
            name: "book".into(),
            arguments: r#"{"order":42,"quantity":2}"#.into(),
            created_at: SystemTime::UNIX_EPOCH,
            extra: Extra::default(),
            group_id: None,
        })];
        let mut action = GuardrailAction {
            tool_calls: vec![FunctionToolCall {
                call_id: "new".into(),
                name: "book".into(),
                arguments: r#"{"quantity": 2, "order": 42}"#.into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut check = InputCheck { direct_call_ids: vec!["other".into()], ..Default::default() };
        assert!(!check.reconcile(&mut action, &history));
        assert_eq!(action.tool_calls.len(), 1);

        check.direct_call_ids = vec!["original".into()];
        assert!(!check.reconcile(&mut action, &history));
        assert!(action.tool_calls.is_empty());
    }
}

#[cfg(test)]
mod instructions_tests {
    use super::*;

    // Catches: a raising `@agent.instructions` function leaving the reply on the static prompt.
    #[test]
    fn a_failed_instructions_render_fails_the_request() {
        let mut ctx = ChatContext::default();
        let raised = lk_agents_abi::errors::HostError::new("boom");
        assert!(append_instructions(&mut ctx, Err(raised)).is_err());
        assert!(append_instructions(&mut ctx, Ok(String::new())).is_ok());
    }
}

#[cfg(test)]
mod expressive_tests {
    use super::*;
    use lk_agents_abi::ChatContext;
    use lk_agents_abi::Modality;
    use lk_agents_abi::voice::session_options::{Expressive, ExpressiveConfig};
    use lk_agents_core::markup::{EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID, Markup, SpeechSteering};
    use std::time::Duration;

    fn tts(provider: &str) -> Option<Markup> {
        Some(Markup::from_provider_key(provider))
    }

    fn on(cfg: ExpressiveConfig) -> Expressive {
        Expressive(Some(cfg))
    }

    /// A custom localized expressive template is the whole guide, with no English filler added.
    /// https://github.com/livekit/agents/issues/6407 https://github.com/livekit/agents/issues/7554
    #[test]
    #[ignore = "https://github.com/livekit/agents/issues/7554 reproduces: custom guide always gains English filler guidance"]
    fn a_custom_localized_guide_does_not_gain_english_filler_instructions() {
        let template = "日本語で話してください。言いよどみには、えっと、あの、を使います。";
        let layers = ExpressiveLayers {
            session: on(ExpressiveConfig {
                tts_instructions_template: Some(
                    lk_agents_abi::voice::session_options::Instructions::plain(template),
                ),
                ..Default::default()
            }),
            agent: None,
        };
        for modality in [Modality::Audio, Modality::Text] {
            let guide = layers.guide(tts("cartesia"), modality).unwrap();
            assert_eq!(guide, template);
        }
    }

    // Catches: the agent's `expressive` not winning over the session's, in either direction.
    #[test]
    fn the_agents_setting_overrides_the_sessions() {
        let t = tts("cartesia");
        let mut layers = ExpressiveLayers { session: on(Default::default()), agent: None };
        assert!(layers.guide(t, Modality::Audio).is_some());
        layers.agent = Some(Expressive(None));
        assert_eq!(layers.guide(t, Modality::Audio), None, "Agent(expressive=False)");
        layers.session = Expressive(None);
        layers.agent = Some(on(Default::default()));
        assert!(layers.guide(t, Modality::Audio).is_some(), "Agent(expressive=True)");
    }

    // Catches: markup taught to the LLM when no TTS can speak it (no dialect, no TTS).
    #[test]
    fn it_is_off_only_without_a_dialect() {
        let layers = ExpressiveLayers { session: on(Default::default()), agent: None };
        assert_eq!(layers.guide(None, Modality::Audio), None);
        assert_eq!(layers.guide(tts(""), Modality::Audio), None);
        assert!(layers.guide(tts("cartesia"), Modality::Audio).is_some());
    }

    // Catches: `{}` read as off (the reference's `not expr and not isinstance(expr, dict)`), the
    // template's placeholder left unfilled, the default disfluencies line missing, and the user's
    // append not landing last.
    #[test]
    fn an_empty_dict_is_on_and_the_guide_is_rendered_from_the_template() {
        let t = tts("cartesia");
        let layers = ExpressiveLayers {
            session: on(ExpressiveConfig {
                tts_instructions_append: Some("Be brief.".into()),
                ..Default::default()
            }),
            agent: None,
        };
        let guide = layers.guide(t, Modality::Audio).unwrap();
        assert!(guide.starts_with("You can control how you speak"), "{guide}");
        assert!(!guide.contains("{tts.markup.llm_instructions}"), "{guide}");
        let steering = SpeechSteering { disfluencies: Some(true), ..Default::default() };
        let taught = Markup::from_provider_key("cartesia").llm_instructions(Some(&steering));
        assert!(guide.contains(&taught.unwrap()), "{guide}");
        assert!(guide.contains("natural fillers"), "{guide}");
        assert!(guide.ends_with("Be brief."), "{guide}");
    }

    fn request(record: &ChatContext, dialect: Option<&str>, now: SystemTime) -> Request {
        let layers = ExpressiveLayers {
            session: on(ExpressiveConfig {
                tts_instructions_template: Some(
                    lk_agents_abi::voice::session_options::Instructions::plain("new guide"),
                ),
                ..Default::default()
            }),
            agent: None,
        };
        let mut planned = PlanSpec {
            input_check: None,
            record: None,
            new_message: None,
            instructions: None,
            turn_instructions: None,
            turn_instructions_scope: TurnInstructionsScope::Once,
            tools: vec![],
            on_enter: false,
            running_tool_calls: vec![],
            expressive: dialect.map(|_| Box::new(layers.clone())),
        }
        .plan(record, "be nice", now);
        render_expressive(
            &mut planned.chat_ctx,
            planned.expressive.as_deref(),
            dialect.map(Markup::from_provider_key),
        );
        planned
    }

    fn texts(ctx: &ChatContext) -> String {
        format!("{ctx:?}")
    }

    // Catches: the guide stacking a copy per turn instead of replacing the last one in place, and
    // an expressive-off turn keeping the guide or the past markup.
    #[test]
    fn the_guide_is_upserted_when_on_and_removed_when_off_leaving_history_alone() {
        let t0 = SystemTime::UNIX_EPOCH;
        let t1 = t0 + Duration::from_secs(5);
        let mut record = ChatContext::new(Vec::new());
        record.push(ChatMessage::text(EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID, Role::System, "old", t0));
        let said = "hi <expr type=\"emotion\" label=\"happy\"/>there";
        record.push(ChatMessage::text("a", Role::Assistant, said, t0));

        let on = request(&record, Some("cartesia"), t1);
        let guides: Vec<_> = on
            .chat_ctx
            .items
            .iter()
            .filter(|it| it.id() == EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID)
            .collect();
        assert_eq!(guides.len(), 1);
        assert_eq!(guides[0].created_at(), t0, "replaced in place, stamp kept");
        assert!(on.expressive.is_some());
        assert!(texts(&on.chat_ctx).contains("new guide"));
        assert!(texts(&on.chat_ctx).contains("<expr"), "markup kept while on");

        let off = request(&record, None, t1);
        assert!(off.chat_ctx.items.iter().all(|it| it.id() != EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID));
        // history is never rewritten: the voice records it plain, and a developer's text is theirs
        assert!(texts(&off.chat_ctx).contains("<expr"), "history left as it was");

        // the dialect is the TTS's at the request: one without markup gets no guide
        let plain = request(&record, Some(""), t1);
        assert!(
            plain.chat_ctx.items.iter().all(|it| it.id() != EXPRESSIVE_INSTRUCTIONS_MESSAGE_ID)
        );
    }
}
