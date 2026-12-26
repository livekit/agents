//! Execute a session's checks on the same clock and spawner as its replies.
use crate::telemetry::log_keys;
use futures_util::future::join_all;
use lk_agents_abi::errors::{HostError, Invalid, ProviderError};
use lk_agents_abi::llm::decisions::{
    DecisionBatch, DecisionCapabilities, DecisionModel, DecisionResponse,
};
use lk_agents_abi::llm::fallback::HostTools;
use lk_agents_abi::llm::realtime::RealtimeCapabilities;
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::voice::guardrail::{
    self as abi, GuardrailCheck, GuardrailHandler, GuardrailHook as Hook, GuardrailResult,
    GuardrailUpdate,
};
use lk_agents_abi::voice::session_effects::{Guardrail, GuardrailAction};
use lk_agents_abi::{
    BoxFuture, ChatItem, ChatMessage, ChatRequest, Clock, OwnedTask, Role, SpawnerExt, before,
};
use lk_agents_core::llm::decisions::transcript;
use lk_agents_core::markup::ChatMessageExt;
use lk_agents_inference::decisions::DecisionRequest;
use lk_agents_net::env::ProcessEnv;
use lk_agents_voice::guardrail::{Check, SentenceBlock, combine};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::{CancellationToken, DropGuard};

type Answer = Result<DecisionResponse, ProviderError>;
type Verdict = Option<GuardrailAction>;
type Pending = HashMap<usize, Eager>;

struct Eager {
    revision: u64,
    input: String,
    // Invalidate a queued provider call synchronously, before the spawned task next runs.
    _stop: DropGuard,
    task: OwnedTask<Answer>,
}

#[derive(Clone)]
struct Registration {
    check: Check,
    handler: Arc<dyn GuardrailHandler>,
}

#[derive(Default)]
struct State {
    checks: Vec<Registration>,
    text: String,
    eager: Pending,
    // A hook may still be editing a completed turn when the next transcript arrives.
    completed: HashMap<u64, Pending>,
    observers: Vec<OwnedTask>,
    warned_server: bool,
    warned_empty: bool,
}

impl State {
    fn active(&self, hook: Hook) -> impl Iterator<Item = (usize, &Registration)> {
        self.checks
            .iter()
            .enumerate()
            .filter(move |(_, r)| r.check.config.enabled && r.check.config.hook == hook)
    }
}

pub struct DecisionGuardrail {
    env: ProcessEnv,
    model: Arc<dyn DecisionModel>,
    capabilities: DecisionCapabilities,
    state: Mutex<State>,
}

struct Evaluation {
    clock: Arc<dyn Clock>,
    model: Arc<dyn DecisionModel>,
    cx: Cx,
    text: String,
    speech_id: Option<String>,
    item_id: Option<String>,
    request: ChatRequest,
    realtime: Option<RealtimeCapabilities>,
}

impl Evaluation {
    async fn run(
        &self,
        registration: Registration,
        batch: DecisionBatch,
        prior: Option<Eager>,
    ) -> Verdict {
        let check = registration.check;
        let config = &check.config;
        let evaluate = async {
            if let Some(eager) =
                prior.filter(|e| check.can_reuse(e.revision, &e.input, &batch.input))
                // A failed speculative call does not decide the turn. Retry on the final input.
                && let Ok(Ok(response)) = eager.task.await
                    && response.errors.is_empty()
            {
                return Ok(response);
            }
            DecisionRequest::prepared(self.clock.clone(), batch)
                .execute(&self.cx, self.model.as_ref(), Default::default(), Default::default())
                .await
        };
        let deadline = self.clock.now().saturating_add(Duration::from_secs_f64(config.timeout));
        let hook = config.hook.as_str();
        let handler = config.handler.as_str();
        let response = match before(self.clock.as_ref(), Some(deadline), evaluate).await {
            Ok(Ok(response)) if response.errors.is_empty() => response,
            Ok(Ok(response)) => {
                let mut names: Vec<_> = response.errors.keys().map(String::as_str).collect();
                names.sort_unstable();
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler, failed_decisions = names.join(", ").as_str(); "guardrail check failed");
                return check.failed();
            }
            Ok(Err(error)) => {
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler,
                    error_type = error.host_kind(), (log_keys::ERROR) = error.to_string().as_str();
                    "guardrail check failed");
                return check.failed();
            }
            Err(_) => {
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler, timeout = config.timeout; "guardrail check timed out");
                return check.failed();
            }
        };
        let event = GuardrailResult {
            hook: config.hook,
            response,
            input_text: self.text.clone(),
            speech_id: self.speech_id.clone(),
            item_id: self.item_id.clone(),
        };
        let direct = self.realtime.is_none() && config.hook == Hook::UserTurn;
        match registration.handler.decide(&self.cx, event, &self.request, direct).await {
            Ok(None) => None,
            Ok(Some(action))
                if config.hook == Hook::UserTurn
                    && action.tool_choice.is_some()
                    && self.realtime.is_some_and(|caps| !caps.per_response_tool_choice) =>
            {
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler;
                    "realtime model cannot enforce guardrail tool_choice for this reply");
                check.failed()
            }
            Ok(Some(action))
                if config.hook == Hook::UserTurn
                    || (config.hook == Hook::AgentSentence && action.block) =>
            {
                Some(action)
            }
            Ok(Some(action)) => {
                let verdict = if action.block { "BlockResponse" } else { "SteerResponse" };
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler, result_type = verdict;
                    "guardrail handler returned {verdict}, which {hook} does not support");
                check.failed()
            }
            Err(error) => {
                log::warn!(target: lk_agents_abi::LOG_TARGET, hook, handler,
                    error_type = error.host_kind(), (log_keys::ERROR) = error.to_string().as_str();
                    "guardrail handler failed");
                check.failed()
            }
        }
    }
}

impl DecisionGuardrail {
    fn start_eager(
        &self,
        cx: &Cx,
        transcript_text: String,
        history: &[ChatItem],
        server_turns: bool,
    ) -> Result<(), Invalid> {
        let mut state = self.state.lock();
        let checks: Vec<_> = state
            .active(Hook::UserTurn)
            .filter(|(_, r)| r.check.config.eager)
            .map(|(id, r)| (id, r.check.clone()))
            .collect();
        if checks.is_empty() || transcript_text.is_empty() {
            return Ok(());
        }
        if server_turns {
            if !std::mem::replace(&mut state.warned_server, true) {
                log::warn!(target: lk_agents_abi::LOG_TARGET, "on_user_turn guardrail checks don't run with a realtime model's server-side turn detection");
            }
            return Ok(());
        }
        let spawner = (self.env.spawner)().map_err(|e| Invalid(e.to_string()))?;
        state.text = format!("{} {transcript_text}", state.text).trim().to_owned();
        let history = transcript(history, false);
        for (index, check) in checks {
            state.eager.remove(&index);
            let batch = check.batch(&history, &state.text);
            let input = batch.input.clone();
            let model = self.model.clone();
            let cx = cx.clone();
            let request = DecisionRequest::prepared(self.env.clock.clone(), batch);
            let stop = CancellationToken::new();
            let guard = stop.clone().drop_guard();
            let task = spawner.spawn(async move {
                request.execute(&cx, model.as_ref(), Default::default(), stop).await
            });
            state
                .eager
                .insert(index, Eager { revision: check.revision, input, _stop: guard, task });
        }
        Ok(())
    }

    fn evaluation(&self, cx: &Cx, text: String) -> Evaluation {
        Evaluation {
            clock: self.env.clock.clone(),
            model: self.model.clone(),
            cx: cx.clone(),
            text,
            speech_id: None,
            item_id: None,
            request: ChatRequest::default(),
            realtime: None,
        }
    }

    fn run(
        &self,
        hook: Hook,
        history: &[ChatItem],
        run: Evaluation,
        mut eager: Pending,
    ) -> BoxFuture<'static, Verdict> {
        let mut state = self.state.lock();
        let checks: Vec<_> = state.active(hook).map(|(id, r)| (id, r.clone())).collect();
        if hook == Hook::UserTurn && !checks.is_empty() && run.text.trim().is_empty() {
            if !std::mem::replace(&mut state.warned_empty, true) {
                log::warn!(target: lk_agents_abi::LOG_TARGET, "on_user_turn guardrail checks got a turn without text, applying on_error; a realtime model's turns need an STT in the session to be checked");
            }
            let failed = combine(checks.iter().map(|(_, r)| r.check.failed()));
            return Box::pin(std::future::ready(failed));
        }
        drop(state);
        let history = if checks.iter().any(|(_, r)| r.check.config.history) {
            transcript(history, false)
        } else {
            String::new()
        };
        Box::pin(async move {
            let pending = checks.into_iter().map(|(index, r)| {
                let batch = r.check.batch(&history, &run.text);
                run.run(r, batch, eager.remove(&index))
            });
            combine(join_all(pending).await)
        })
    }
}

impl abi::DecisionGuardrail for DecisionGuardrail {
    type Env = ProcessEnv;

    fn new(env: &Self::Env, model: Arc<dyn DecisionModel>) -> Self {
        let capabilities = model.capabilities();
        Self { env: env.clone(), model, capabilities, state: Mutex::default() }
    }

    fn register(
        &self,
        handler: Arc<dyn GuardrailHandler>,
        check: GuardrailCheck,
    ) -> Result<(), Invalid> {
        if !self.capabilities.input_modalities.iter().any(|mode| mode == "text") {
            return Err(Invalid(
                "guardrail checks require a decision model with text input".into(),
            ));
        }
        let check = Check::new(check, &self.capabilities.decision_kinds)?;
        self.state.lock().checks.push(Registration { check, handler });
        Ok(())
    }

    fn update(&self, indices: Vec<usize>, update: GuardrailUpdate) -> Result<(), Invalid> {
        let mut state = self.state.lock();
        for index in indices {
            let Some(entry) = state.checks.get_mut(index) else {
                return Err(Invalid("unknown guardrail handler".into()));
            };
            let previous = entry.check.revision;
            entry.check = entry.check.update(&update, &self.capabilities.decision_kinds)?;
            if entry.check.revision != previous {
                state.eager.remove(&index);
                for pending in state.completed.values_mut() {
                    pending.remove(&index);
                }
            }
        }
        if state.active(Hook::UserTurn).next().is_none() {
            state.text.clear();
        }
        Ok(())
    }

    fn enabled(&self, hook: Hook) -> bool {
        self.state.lock().active(hook).next().is_some()
    }

    fn transcribed(
        &self,
        cx: Cx,
        transcript_text: String,
        history: Vec<ChatItem>,
        server_turns: bool,
    ) -> Result<(), Invalid> {
        self.start_eager(&cx, transcript_text, &history, server_turns)
    }

    fn end_turn(&self, turn: Option<u64>) {
        let mut state = self.state.lock();
        state.text.clear();
        let eager = std::mem::take(&mut state.eager);
        if let Some(turn) = turn
            && !eager.is_empty()
        {
            state.completed.insert(turn, eager);
        }
    }

    fn discard(&self, turn: u64) {
        self.state.lock().completed.remove(&turn);
    }

    fn observe(
        &self,
        cx: Cx,
        message: ChatMessage,
        history: Vec<ChatItem>,
        speech_id: Option<String>,
    ) -> Result<(), Invalid> {
        if message.role != Role::Assistant || !self.enabled(Hook::AgentTurn) {
            return Ok(());
        }
        let Some(text) = message.text_content().filter(|s| !s.is_empty()) else { return Ok(()) };
        let spawner = (self.env.spawner)().map_err(|e| Invalid(e.to_string()))?;
        let mut run = self.evaluation(&cx, text);
        run.speech_id = speech_id;
        run.item_id = Some(message.id);
        let observe = self.run(Hook::AgentTurn, &history, run, Pending::new());
        let mut state = self.state.lock();
        state.observers.retain(|task| !task.is_finished());
        state.observers.push(spawner.spawn(async move {
            observe.await;
        }));
        Ok(())
    }

    async fn check(
        &self,
        cx: Cx,
        turn: Option<u64>,
        history: Vec<ChatItem>,
        message: ChatMessage,
        tools: HostTools,
        realtime: Option<RealtimeCapabilities>,
    ) -> Verdict {
        let eager = turn.and_then(|id| self.state.lock().completed.remove(&id)).unwrap_or_default();
        let mut run = self.evaluation(&cx, message.text_content().unwrap_or_default());
        run.request.tools = tools.specs;
        run.request.tools_host = Some(tools.host);
        run.realtime = realtime;
        self.run(Hook::UserTurn, &history, run, eager).await
    }

    async fn aclose(&self) {
        let state = std::mem::take(&mut *self.state.lock());
        let eager = state
            .eager
            .into_values()
            .chain(state.completed.into_values().flat_map(HashMap::into_values));
        join_all(eager.map(|e| {
            e.task.cancel();
            e.task
        }))
        .await;
        join_all(state.observers.into_iter().map(OwnedTask::settled)).await;
    }
}

impl Guardrail for DecisionGuardrail {
    fn checks_user_turn(&self) -> bool {
        abi::DecisionGuardrail::enabled(self, Hook::UserTurn)
    }

    fn on_transcript(&self, cx: &Cx, text: String, history: &[ChatItem], server_turns: bool) {
        if let Err(error) = self.start_eager(cx, text, history, server_turns) {
            log::warn!(target: lk_agents_abi::LOG_TARGET,
                error_type = error.host_kind(), (log_keys::ERROR) = error.to_string().as_str();
                "could not start eager guardrail check");
        }
    }

    fn on_turn_end(&self, turn: Option<u64>) {
        abi::DecisionGuardrail::end_turn(self, turn);
    }

    fn on_turn_dropped(&self, turn: u64) {
        abi::DecisionGuardrail::discard(self, turn);
    }

    fn check_input<'a>(
        &'a self,
        cx: &Cx,
        request: &'a ChatRequest,
        message: ChatMessage,
    ) -> BoxFuture<'a, Result<Verdict, HostError>> {
        let mut run = self.evaluation(cx, message.text_content().unwrap_or_default());
        run.request = request.clone();
        let mut history = std::mem::take(&mut run.request.chat_ctx.items);
        history.retain(|item| item.id() != message.id);
        let check = self.run(Hook::UserTurn, &history, run, Pending::new());
        Box::pin(async move { Ok(check.await) })
    }

    fn checks_sentences(&self) -> bool {
        self.state.lock().active(Hook::AgentSentence).next().is_some()
    }

    fn check_sentence(
        &self,
        cx: &Cx,
        history: &[ChatItem],
        prefix: String,
        speech_id: &str,
    ) -> BoxFuture<'static, Verdict> {
        let mut run = self.evaluation(cx, prefix);
        run.speech_id = Some(speech_id.to_owned());
        self.run(Hook::AgentSentence, history, run, Pending::new())
    }
}

enum Checked {
    Text(String),
    End,
    Block(SentenceBlock),
}

/// Keep provider reads and checks concurrent while releasing only the approved prefix.
/// Dropping the queue on a block or interruption cancels every later check.
pub(super) async fn gate(
    guardrail: &dyn Guardrail,
    mut input: super::nodes::ChannelSource<String>,
    ctx: &super::generation::ReplyExecution,
    shared: &super::session::SessionShared,
    speech_id: &str,
    tx: &tokio::sync::mpsc::UnboundedSender<lk_agents_voice::generation::SpeechSegmentEvent>,
) -> Result<Option<SentenceBlock>, ProviderError> {
    use futures_util::stream::{FuturesOrdered, StreamExt};
    use lk_agents_abi::utils::stream::StreamOutput;
    use lk_agents_voice::generation::SpeechSegmentEvent;
    use lk_agents_voice::guardrail::{Sentence, Sentences};
    use lk_agents_voice::transcription::SegmentText;

    const MAX_PENDING_SENTENCES: usize = 16;

    let mut text = SegmentText::new(ctx.vocab(shared));
    let mut sentences = Sentences::default();
    let mut pending = FuturesOrdered::new();
    let cx = ctx.turn_cx(shared);
    let mut ended = false;
    while !ended || !pending.is_empty() {
        tokio::select! {
            biased;
            Some(part) = pending.next(), if !pending.is_empty() => {
                if let Checked::Text(delta) = part {
                    if tx.send(SpeechSegmentEvent::Chunk(text.push(&delta))).is_err() {
                        break;
                    }
                } else {
                    let tail = text.finish();
                    if !tail.is_blank() {
                        let _ = tx.send(SpeechSegmentEvent::Chunk(tail));
                    }
                    let _ = tx.send(SpeechSegmentEvent::End);
                    if let Checked::Block(block) = part {
                        return Ok(Some(block));
                    }
                    text = SegmentText::new(ctx.vocab(shared));
                }
            }
            next = input.next(), if !ended && pending.len() < MAX_PENDING_SENTENCES => {
                let next = next?;
                ended = next.is_none();
                let delta = next.unwrap_or_default();
                let mut parts = sentences.push(&delta);
                if delta.is_empty() && !ended {
                    parts.push(Sentence { text: String::new(), check: None });
                }
                for sentence in parts {
                    let check = sentence.check.map(|prefix| {
                        guardrail.check_sentence(&cx, &ctx.plan.request.chat_ctx.items, prefix, speech_id)
                    });
                    pending.push_back(async move {
                        if let Some(check) = check && let Some(block) = check.await {
                            return Checked::Block(SentenceBlock { say: block.say });
                        }
                        if sentence.text.is_empty() {
                            Checked::End
                        } else {
                            Checked::Text(sentence.text)
                        }
                    });
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::voice::guardrail::DecisionGuardrail as _;
    use lk_agents_abi::{HostRef, RefRegistry, VirtualClock};
    use lk_agents_inference::testkit::decisions::{batch, model};
    use lk_agents_inference::testkit::fallback::within;
    use std::time::SystemTime;

    #[derive(Default)]
    struct Handler(Mutex<Vec<GuardrailResult>>);

    impl GuardrailHandler for Handler {
        fn decide<'a>(
            &'a self,
            _: &Cx,
            event: GuardrailResult,
            _: &'a ChatRequest,
            _: bool,
        ) -> BoxFuture<'a, Result<Verdict, HostError>> {
            self.0.lock().push(event);
            Box::pin(std::future::ready(Ok(None)))
        }
    }

    fn check(hook: Hook) -> GuardrailCheck {
        GuardrailCheck {
            handler: "check".into(),
            hook,
            decisions: batch("").decisions,
            history: false,
            timeout: 5.0,
            block_on_error: true,
            eager: true,
            enabled: true,
        }
    }

    fn tools() -> HostTools {
        struct Registry;
        impl RefRegistry for Registry {
            fn release(&self, _: u64) {}
        }
        let registry: Arc<dyn RefRegistry> = Arc::new(Registry);
        HostTools { host: HostRef::new(1, &registry), specs: vec![] }
    }

    #[tokio::test]
    async fn the_final_check_reuses_only_the_matching_turn() {
        let (model, mut calls) = model("test");
        let guard = DecisionGuardrail::new(&ProcessEnv::current_runtime(), model);
        let handler = Arc::new(Handler::default());
        guard.register(handler.clone(), check(Hook::UserTurn)).unwrap();
        within("adopting the completed turn", async {
            guard.transcribed(Cx::NONE, "one".into(), vec![], false).unwrap();
            let old = calls.recv().await.unwrap();
            guard.transcribed(Cx::NONE, "two".into(), vec![], false).unwrap();
            // An already queued host callback can run before the executor gets another poll.
            assert!(old.cancel.is_cancelled());
            let current = calls.recv().await.unwrap();
            assert_eq!(current.batch.input, "one two");
            let turn = Some(7);
            guard.end_turn(turn);
            guard.transcribed(Cx::NONE, "three".into(), vec![], false).unwrap();
            let next = calls.recv().await.unwrap();
            assert_eq!(next.batch.input, "three");
            current.answer(0.9);
            let message = ChatMessage::text("id", Role::User, "one two", SystemTime::UNIX_EPOCH);
            assert!(guard.check(Cx::NONE, turn, vec![], message, tools(), None).await.is_none());
            assert_eq!(handler.0.lock().len(), 1);
            assert_eq!(handler.0.lock()[0].input_text, "one two");
            assert!(!next.cancel.is_cancelled());
            guard.end_turn(None);
            assert!(next.cancel.is_cancelled());
            guard.aclose().await;
        })
        .await;
    }

    #[tokio::test]
    async fn disabling_a_check_cancels_its_pending_evaluation() {
        let (model, mut calls) = model("test");
        let guard = DecisionGuardrail::new(&ProcessEnv::current_runtime(), model);
        guard.register(Arc::new(Handler::default()), check(Hook::UserTurn)).unwrap();
        guard.transcribed(Cx::NONE, "first".into(), vec![], false).unwrap();
        let pending = within("initial check", calls.recv()).await.unwrap();
        guard
            .update(
                vec![0],
                GuardrailUpdate {
                    enabled: Some(false),
                    decisions: None,
                    history: None,
                    timeout: None,
                    block_on_error: None,
                },
            )
            .unwrap();
        assert!(pending.cancel.is_cancelled());
        assert!(!guard.enabled(Hook::UserTurn));
        guard.aclose().await;
    }

    #[tokio::test]
    async fn close_cancels_eager_work_but_drains_agent_observers() {
        let (model, mut calls) = model("test");
        let guard = DecisionGuardrail::new(&ProcessEnv::current_runtime(), model);
        let handler = Arc::new(Handler::default());
        guard.register(handler.clone(), check(Hook::UserTurn)).unwrap();
        guard.register(handler.clone(), check(Hook::AgentTurn)).unwrap();
        within("closing the guardrail", async {
            guard.transcribed(Cx::NONE, "question".into(), vec![], false).unwrap();
            let eager = calls.recv().await.unwrap();
            let message =
                ChatMessage::text("id", Role::Assistant, "answer", SystemTime::UNIX_EPOCH);
            guard.observe(Cx::NONE, message, vec![], Some("speech".into())).unwrap();
            let observer = calls.recv().await.unwrap();
            let close = guard.aclose();
            tokio::pin!(close);
            assert!(futures_util::poll!(&mut close).is_pending());
            assert!(eager.cancel.is_cancelled());
            assert!(!observer.cancel.is_cancelled());
            observer.answer(0.9);
            close.await;
            let events = handler.0.lock();
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].hook, Hook::AgentTurn);
            assert_eq!(events[0].input_text, "answer");
            assert_eq!(events[0].speech_id.as_deref(), Some("speech"));
            assert_eq!(events[0].item_id.as_deref(), Some("id"));
        })
        .await;
    }

    #[tokio::test]
    async fn deadline_applies_the_failure_policy_without_delivering_a_late_answer() {
        let (model, mut calls) = model("test");
        let clock = Arc::new(VirtualClock::new());
        let env = ProcessEnv { clock: clock.clone(), ..ProcessEnv::current_runtime() };
        let guard = DecisionGuardrail::new(&env, model);
        let handler = Arc::new(Handler::default());
        guard.register(handler.clone(), check(Hook::UserTurn)).unwrap();
        let message = ChatMessage::text("id", Role::User, "question", SystemTime::UNIX_EPOCH);
        let request = ChatRequest::default();
        within("user check deadline", async {
            let (verdict, call) =
                tokio::join!(guard.check_input(&Cx::NONE, &request, message), async {
                    let call = calls.recv().await.unwrap();
                    clock.advance(Duration::from_secs(5));
                    call
                });
            assert!(verdict.unwrap().unwrap().block);
            assert!(call.reply.is_closed());
            assert!(handler.0.lock().is_empty());
            guard.aclose().await;
        })
        .await;
    }
}
