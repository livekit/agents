use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::SystemTime;

use crate::agent_session::machine::activity::scheduling::SpeechId;
use lk_agents_abi::llm::tool_executor::ToolOutcome;
use lk_agents_abi::session::InputRequestRef;
use lk_agents_abi::{ChatContext, ChatItem, Role};
use lk_agents_core::tool_outcome::verbatim;
use serde::{Deserialize, Serialize};

// Owned by the session, not the agent: replacing the speaking agent keeps the queue.

/// Remote identity survives a model-facing tool rename. A local body is eligible only
/// through the same configured child/tool pair; strings from those domains never alias.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
enum ExpertKey {
    RemoteId(String),
    LocalTool { agent: String, tool: String },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpertTool {
    key: ExpertKey,
    /// A saved remote ID cannot restore the authority of a live tool.
    #[serde(skip)]
    pub(crate) remote_scope: Option<u64>,
    /// Used to select a newly detached call from the current installed model tools.
    pub name: String,
}

impl ExpertTool {
    pub fn remote(remote_id: &str, name: &str, remote_scope: Option<u64>) -> Self {
        Self { key: ExpertKey::RemoteId(remote_id.into()), name: name.into(), remote_scope }
    }

    pub fn local(agent: &str, name: &str) -> Self {
        Self {
            key: ExpertKey::LocalTool { agent: agent.into(), tool: name.into() },
            name: name.into(),
            remote_scope: None,
        }
    }
}

/// What the session allows when the queue decides.
#[derive(Debug, Clone, Copy)]
pub struct Floor<'a> {
    /// The expert tools the active agent exposes.
    pub tools: &'a [ExpertTool],
    /// No speech, hold or other reply occupies the conversation.
    pub free: bool,
    /// A `VoiceTask` owns the live interaction: the person's turns answer it.
    pub task: bool,
}

impl<'a> Floor<'a> {
    fn reaches(&self, tool: &ExpertTool) -> bool {
        self.installed(tool).is_some()
    }

    /// The active agent's tool for the work `tool` started: its name can differ.
    pub(crate) fn installed(&self, tool: &ExpertTool) -> Option<&'a ExpertTool> {
        // Restored events can still be presented by ID. Only live scopes can send a reply.
        self.tools.iter().filter(|_| !self.task).find(|candidate| {
            candidate.key == tool.key
                && (tool.remote_scope.is_none() || candidate.remote_scope == tool.remote_scope)
        })
    }
}

/// A delegation's latest progress; older progress was superseded.
#[derive(Debug, Clone, PartialEq)]
pub struct Update {
    pub output_id: String,
    pub text: String,
}

/// A delegation's live question. Native response admission supplies its answers; presentation
/// alone never selects a remote reply destination.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub output_id: String,
    pub request_id: String,
    pub question: String,
    pub verbatim: bool,
}

/// A delegation that has not ended, as the frontend's next request reads it.
#[derive(Debug, PartialEq)]
pub(crate) struct OpenTask<'a> {
    pub tool: &'a ExpertTool,
    /// Known here once the task has asked something.
    pub task_id: Option<&'a str>,
    /// The open question that the person heard. One that waits, or that another speech asks now,
    /// is left out: a model that reads it asks it too, and the person hears it twice.
    pub asked: Option<&'a str>,
    /// The message that put the question to the person.
    pub spoken: Option<&'a str>,
}

/// The most questions the person hears before their next turn: five waiting questions are not
/// one five-part utterance.
const MAX_ASKED_TOGETHER: usize = 2;

/// One presentation opportunity, chosen when the floor permits.
#[derive(Debug, Clone, PartialEq)]
pub enum Presentation {
    /// Every reachable delegation's latest progress, summarized together.
    Progress(Vec<Update>),
    /// Exact text is never coalesced, rephrased or withdrawn by a later question or result.
    Exact { output_id: String, text: String, call: Option<crate::agent_session::SpeechCall> },
    /// Questions asked together; each remains its own request. A verbatim question is asked
    /// alone, word for word.
    Questions(Vec<Question>),
    /// A verbatim result, said as written.
    Verbatim(String),
}

/// The pending input request a person's reply is collected for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingRequest {
    pub output_id: String,
    pub request_id: String,
}

/// An answer for a request that is no longer the one waiting: settled, superseded or never asked.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("the expert is no longer waiting for this answer")]
pub struct Stale;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Delegation {
    tool: ExpertTool,
    /// The last progress occurrence taken: an older or repeated one is a duplicate.
    progress_seen: u64,
    /// Every input request taken.
    requests: BTreeMap<String, Option<InputRequestRef>>,
    /// The latest live input occurrence. Older requests retain only receipt provenance.
    waiting: Option<String>,
    /// The call's pending output, not a placeholder, is on the record: its outcome can replace it.
    recorded: bool,
    /// Preserve the original running fact while a question occupies the output.
    #[serde(default)]
    running: Option<String>,
    settled: bool,
    /// The newest later call whose message the task took: the outcome is its output.
    #[serde(default)]
    newest: Option<Newest>,
    /// Its place among the delegations that ended with an outcome, from 1.
    #[serde(default)]
    ended: Option<u64>,
    /// When the outcome was written: its output keeps the time of the call's first output.
    #[serde(default)]
    written_at: Option<SystemTime>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Newest {
    output_id: String,
    recorded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ExpertInboxEvent {
    Progress(String),
    Exact {
        text: String,
        /// A live speech promise is never recovered as a new caller's authority.
        #[serde(skip)]
        call: Option<crate::agent_session::SpeechCall>,
    },
    Question {
        request_id: String,
        question: String,
        verbatim: bool,
        /// Back in line after the person passed it, at this prompt count: it is not asked
        /// again until another prompt was asked, and only this once.
        #[serde(default)]
        passed: Option<u64>,
    },
    Outcome(ToolOutcome),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Queued {
    output_id: String,
    event: ExpertInboxEvent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Asked {
    request_id: String,
    question: String,
    verbatim: bool,
    // A turn may cut off a speech before its playout receipt arrives. Keep the link to the
    // occurrence while it waits for a retry. Only committed words can go to the router.
    #[serde(skip)]
    speech: Option<SpeechId>,
    #[serde(skip)]
    spoken: Option<Box<lk_agents_abi::ChatMessage>>,
    /// Unheard, or the active agent lost this tool or a task took the interaction. Re-offering
    /// the prompt does not invalidate its earlier native delivery or a recognized response.
    suspended: bool,
    /// The person's turn count from which it can be asked again, after a reply that said nothing
    /// or a confirmation that was cut off.
    #[serde(default)]
    retry_at: Option<u64>,
    /// The person's turn count when it was asked: until they speak, the next prompt waits.
    #[serde(default)]
    turn: u64,
    /// The person took a turn without answering it. It stays open for a later answer.
    #[serde(default)]
    passed: bool,
    /// Asked again after a pass: passing it again leaves it open without asking a third time.
    #[serde(default)]
    repeated: bool,
}

impl Asked {
    fn can_retry(&self, turn: u64) -> bool {
        self.suspended && self.retry_at.is_none_or(|at| at <= turn)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioRetry {
    Once(SpeechId),
    Deferred,
}

/// The queue's records: serializable delegation references, queued events in order, and the
/// asked questions. Saved under the frontend conversation's identity when the application
/// persists frontend delivery; never a live await.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Experts {
    /// By the originating call's canonical output item ID, never its provider call ID.
    delegations: BTreeMap<String, Delegation>,
    queue: VecDeque<Queued>,
    /// Questions presented and still waiting, by delegation: several can be open at once.
    asked: BTreeMap<String, Asked>,
    /// The person's turns so far.
    #[serde(default)]
    turns: u64,
    /// Question prompts presented so far.
    #[serde(default)]
    prompts: u64,
    /// Progress announcements scheduled and not ended, by speech.
    #[serde(skip)]
    announcing: BTreeMap<SpeechId, Vec<Update>>,
    /// Delegations answered and not heard from since: other tasks' questions wait for their
    /// next event, and a follow-up question of theirs goes ahead, once per answer.
    #[serde(skip)]
    answered: BTreeSet<String>,
    /// The follow-up queued ahead, and the delegation whose follow-up led the last prompt: it
    /// does not get a second head start in a row.
    #[serde(skip)]
    follow_up: (Option<String>, Option<String>),
    /// Live output receipts have no meaning after a call ends; communication owns recovery.
    #[serde(skip)]
    presentations: BTreeMap<SpeechId, Vec<Question>>,
    /// Only the questions whose audio failed wait. Others can still take the floor.
    #[serde(skip)]
    audio_retries: BTreeMap<String, AudioRetry>,
    /// Admitted human responses awaiting an eligible live continuation; never persisted here.
    #[serde(skip)]
    responses: BTreeMap<InputRequestRef, lk_agents_abi::ChatMessage>,
}

impl Experts {
    /// A detached call delegates through its canonical output item ID.
    pub fn open(&mut self, output_id: &str, tool: ExpertTool) -> bool {
        if self.delegations.contains_key(output_id) {
            return false;
        }
        let delegation = Delegation {
            tool,
            progress_seen: 0,
            requests: BTreeMap::new(),
            waiting: None,
            recorded: false,
            running: None,
            settled: false,
            newest: None,
            ended: None,
            written_at: None,
        };
        self.delegations.insert(output_id.to_owned(), delegation);
        true
    }

    /// The task of `output_id` took a later call's message, whose output is `newest`. An ended
    /// task keeps its outcome where it is.
    pub fn forwarded(&mut self, output_id: &str, newest: String) {
        if let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) {
            d.newest = Some(Newest { output_id: newest, recorded: false });
        }
    }

    /// A call's own output was committed to the record: the delegation whose question or outcome
    /// may have waited for it.
    pub fn recorded(&mut self, output_id: &str) -> Option<String> {
        if let Some(d) = self.delegations.get_mut(output_id) {
            return (!std::mem::replace(&mut d.recorded, true)).then(|| output_id.to_owned());
        }
        self.delegations.iter_mut().find_map(|(id, d)| {
            let newest = d.newest.as_mut().filter(|newest| newest.output_id == output_id)?;
            newest.recorded = true;
            d.settled.then(|| id.clone())
        })
    }

    /// The reply that made a call is over and its output is not on the record, so nothing waits for
    /// it: a lost newest call leaves the outcome to the first one. The delegation to write now.
    pub fn never_recorded(&mut self, output_id: &str) -> Option<String> {
        if self.delegations.contains_key(output_id) {
            return self.recorded(output_id);
        }
        self.delegations.iter_mut().find_map(|(id, d)| {
            d.newest.take_if(|newest| newest.output_id == output_id && !newest.recorded)?;
            d.settled.then(|| id.clone())
        })
    }

    /// The output a delegation's event is written on, and whether it can be written: an outcome on
    /// the newest call whose message the task took, once the first call's output is on the record
    /// too, a question on the first call.
    pub(crate) fn written_on<'a>(&'a self, output_id: &'a str) -> (&'a str, bool) {
        let Some(d) = self.delegations.get(output_id) else { return (output_id, false) };
        match d.newest.as_ref().filter(|_| d.settled) {
            Some(newest) => (&newest.output_id, d.recorded && newest.recorded),
            None => (output_id, d.recorded),
        }
    }

    /// Either the event or the original call can arrive first. Project the latest
    /// observation once both exist, independently of when it can be spoken. A result leaves the
    /// queue here, unless its verbatim text still waits to be said.
    pub(crate) fn pending_output(&mut self, output_id: &str, output: &str) -> Option<ToolOutcome> {
        if !self.written_on(output_id).1 {
            return None;
        }
        let d = self.delegations.get_mut(output_id)?;
        if d.settled {
            let (at, outcome) =
                self.queue.iter().enumerate().find_map(|(at, q)| match &q.event {
                    ExpertInboxEvent::Outcome(outcome) if q.output_id == output_id => {
                        Some((at, outcome.clone()))
                    }
                    _ => None,
                })?;
            if verbatim(&outcome).is_none() {
                self.queue.remove(at);
            }
            return Some(outcome);
        }
        let id = d.waiting.as_ref()?;
        let question = self.asked.get(output_id).map(|a| &a.question).or_else(|| {
            self.queue.iter().find_map(|q| match &q.event {
                ExpertInboxEvent::Question { question, .. } if q.output_id == output_id => {
                    Some(question)
                }
                _ => None,
            })
        })?;
        d.running.get_or_insert_with(|| output.to_owned());
        let mut text = question.clone();
        if let Some((_, task, _)) = d.requests.get(id)?.as_ref().and_then(InputRequestRef::remote) {
            text.push_str(&lk_agents_core::delegation::remote::facts::asked_by(&task.task_id));
        }
        Some(ToolOutcome::InputRequired { question: text, verbatim: false })
    }

    pub(crate) fn take_running(&mut self, output_id: &str) -> Option<String> {
        self.delegations.get_mut(output_id)?.running.take()
    }

    /// The call's delegation is open and unresolved.
    pub fn owns(&self, output_id: &str) -> bool {
        self.delegations.get(output_id).is_some_and(|d| !d.settled)
    }

    /// The open delegation behind this output, if the active agent can reach it. A question
    /// whose answer is held or on its way is no longer open, although it still waits natively.
    pub(crate) fn open_task(&self, output_id: &str, floor: Floor<'_>) -> Option<OpenTask<'_>> {
        let d = self.delegations.get(output_id).filter(|d| !d.settled && floor.reaches(&d.tool))?;
        let asked = self.asked.get(output_id);
        let spoken = asked.and_then(|a| a.spoken.as_deref()).map(|message| message.id.as_str());
        let asking = self.presentations.values().flatten().any(|q| q.output_id == output_id);
        let asked = asked.filter(|a| !asking && (!a.suspended || spoken.is_some()));
        let task_id = d.requests.values().flatten().find_map(InputRequestRef::remote);
        Some(OpenTask {
            tool: &d.tool,
            spoken,
            task_id: task_id.map(|(_, task, _)| task.task_id.as_str()),
            asked: asked.map(|a| a.question.as_str()),
        })
    }

    /// The active agent's tool for the work behind this output, and when it ended among the
    /// others. `None` while any delegation is open, until its result is on the record, and until the
    /// session started to say it if it is verbatim.
    pub(crate) fn ended_task<'a>(
        &self,
        output_id: &str,
        floor: Floor<'a>,
    ) -> Option<(u64, &'a ExpertTool)> {
        let d = self.delegations.get(output_id)?;
        let open = self.delegations.values().any(|d| !d.settled);
        let waits = self.queue.iter().any(|q| q.output_id == output_id);
        d.ended.filter(|_| !open && !waits).zip(floor.installed(&d.tool))
    }

    pub(crate) fn outcome_written(&mut self, output_id: &str, at: SystemTime) {
        if let Some(d) = self.delegations.get_mut(output_id) {
            d.written_at = Some(at);
        }
    }

    /// Whether the person heard a whole reply that started once the outcome was written.
    pub(crate) fn outcome_told(&self, output_id: &str, context: &ChatContext) -> bool {
        let Some(at) = self.delegations.get(output_id).and_then(|d| d.written_at) else {
            return true;
        };
        context.items.iter().filter_map(ChatItem::as_message).any(|reply| {
            reply.role == Role::Assistant && !reply.interrupted && reply.created_at >= at
        })
    }

    /// The remote task that asked this question, as its native occurrence names it.
    pub fn asking_task(&self, output_id: &str, request_id: &str) -> Option<&str> {
        let reference = self.delegations.get(output_id)?.requests.get(request_id)?.as_ref()?;
        reference.remote().map(|(_, task, _)| task.task_id.as_str())
    }

    /// Progress `occurrence` (from 1, increasing per delegation). Queued progress of the same
    /// delegation is superseded in place.
    pub fn progress(&mut self, output_id: &str, occurrence: u64, text: String) -> bool {
        let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) else {
            return false;
        };
        if occurrence <= d.progress_seen {
            return false;
        }
        d.progress_seen = occurrence;
        self.answered.remove(output_id);
        if text.trim().is_empty() {
            return false;
        }
        let queued = self.queue.iter_mut().rfind(|q| q.output_id == output_id);
        match queued {
            Some(Queued { event: ExpertInboxEvent::Progress(old), .. }) => *old = text,
            Some(_) | None => self.queue.push_back(Queued {
                output_id: output_id.into(),
                event: ExpertInboxEvent::Progress(text),
            }),
        }
        true
    }

    /// Exact output keeps its place even when later progress or a result supersedes ordinary
    /// announcements. Its native call is only a live delivery receipt, never business control.
    pub fn exact(
        &mut self,
        output_id: &str,
        occurrence: u64,
        text: String,
        call: Option<crate::agent_session::SpeechCall>,
    ) -> bool {
        let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) else {
            return false;
        };
        if occurrence <= d.progress_seen {
            return false;
        }
        d.progress_seen = occurrence;
        self.answered.remove(output_id);
        self.queue.push_back(Queued {
            output_id: output_id.into(),
            event: ExpertInboxEvent::Exact { text, call },
        });
        true
    }

    /// The expert asks. Its own earlier request and progress are superseded: only the latest
    /// question of a delegation can be answered. A repeated request is not asked twice.
    pub fn ask(
        &mut self,
        output_id: &str,
        request_id: &str,
        question: String,
        verbatim: bool,
        input_request: Option<InputRequestRef>,
    ) -> bool {
        let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) else {
            return false;
        };
        if d.requests.contains_key(request_id) {
            return false;
        }
        d.requests.insert(request_id.to_owned(), input_request);
        d.waiting = Some(request_id.to_owned());
        self.withdraw(output_id);
        let event = ExpertInboxEvent::Question {
            request_id: request_id.into(),
            question,
            verbatim,
            passed: None,
        };
        let queued = Queued { output_id: output_id.into(), event };
        let (ahead, led) = &mut self.follow_up;
        if self.answered.remove(output_id) && led.as_deref() != Some(output_id) {
            *ahead = Some(output_id.into());
            self.queue.push_front(queued);
        } else {
            self.queue.push_back(queued);
        }
        true
    }

    /// The delegation ended with `outcome`, written once the outputs it changes are recorded.
    pub fn outcome(&mut self, output_id: &str, outcome: ToolOutcome) -> bool {
        let ended = self.delegations.values().filter_map(|d| d.ended).max().unwrap_or_default() + 1;
        let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) else {
            return false;
        };
        d.settled = true;
        d.ended = Some(ended);
        d.running = None;
        d.waiting = None;
        self.answered.remove(output_id);
        self.withdraw(output_id);
        self.queue.push_back(Queued {
            output_id: output_id.into(),
            event: ExpertInboxEvent::Outcome(outcome),
        });
        true
    }

    /// A call's result can be told: a delegation's follows its own exact output, by an agent
    /// that has its tool.
    pub fn offers(&self, output_id: &str, floor: Floor<'_>) -> bool {
        let exact = |q: &Queued| {
            q.output_id == output_id && matches!(q.event, ExpertInboxEvent::Exact { .. })
        };
        self.delegations
            .get(output_id)
            .is_none_or(|d| floor.reaches(&d.tool) && !self.queue.iter().any(exact))
    }

    /// The application settled or cancelled the interaction: nothing of it is presented, and its
    /// pending request can no longer be answered.
    pub fn cancel(&mut self, output_id: &str) -> bool {
        let Some(d) = self.delegations.get_mut(output_id).filter(|d| !d.settled) else {
            return false;
        };
        d.settled = true;
        d.running = None;
        d.waiting = None;
        self.answered.remove(output_id);
        self.withdraw(output_id);
        self.queue.retain(|q| {
            q.output_id != output_id || matches!(q.event, ExpertInboxEvent::Exact { .. })
        });
        true
    }

    /// Drop the call's queued progress and its question, queued or asked.
    fn withdraw(&mut self, output_id: &str) {
        self.audio_retries.remove(output_id);
        if let Some(delegation) = self.delegations.get(output_id) {
            let current = delegation
                .waiting
                .as_ref()
                .and_then(|id| delegation.requests.get(id))
                .and_then(Option::as_ref);
            self.responses.retain(|reference, _| {
                !delegation.requests.values().any(|known| known.as_ref() == Some(reference))
                    || Some(reference) == current
            });
        }
        self.asked.remove(output_id);
        self.queue.retain(|q| {
            q.output_id != output_id
                || matches!(q.event, ExpertInboxEvent::Outcome(_) | ExpertInboxEvent::Exact { .. })
        });
    }

    /// Suspend asked questions the active agent can no longer interact with.
    pub fn observe(&mut self, floor: Floor<'_>) {
        for (output_id, asked) in &mut self.asked {
            if !floor.reaches(&self.delegations[output_id].tool) {
                asked.suspended = true;
            }
        }
    }

    /// The answered tasks' follow-up window passed: their silence no longer holds other
    /// questions, and a later question of theirs takes its place in line.
    pub fn follow_up_window_closed(&mut self) {
        self.answered.clear();
    }

    /// The person took a turn: whatever was asked before it has had its chance.
    pub fn person_turn(&mut self) {
        self.turns += 1;
        self.answered.clear();
        self.audio_retries.clear();
    }

    /// Ask again once per turn and audio output. Several frames can fail on one speech.
    /// Interruption still owns suspending the unheard questions.
    pub(crate) fn output_failed(&mut self, speech: SpeechId) {
        let Some(questions) = self.presentations.get(&speech) else { return };
        for q in questions {
            let retry = self.audio_retries.entry(q.output_id.clone());
            let retry = retry.or_insert(AudioRetry::Once(speech));
            if *retry != AudioRetry::Once(speech) {
                *retry = AudioRetry::Deferred;
            }
        }
    }

    pub(crate) fn output_replaced(&mut self) {
        self.audio_retries.clear();
    }

    fn can_retry_audio(&self, id: &str) -> bool {
        self.audio_retries.get(id) != Some(&AudioRetry::Deferred)
    }

    /// The next presentation among events the active agent's tools reach.
    ///
    /// Pacing: a prompt asks the line's first question with the other waiting questions of the
    /// same expert (related work), at most `MAX_ASKED_TOGETHER`; other experts' questions wait
    /// for later prompts. After a prompt is heard, until the person's next turn only a late
    /// question of an expert already asking may follow, up to that same limit; other questions
    /// and routine progress wait, exact text does not. Questions come first when a
    /// suspended one is reachable again or one leads the queue.
    ///
    /// A prompt only asks: progress is always a presentation of its own.
    ///
    /// Fairness: waiting questions are asked in arrival order, so a newer task never overtakes
    /// an older one, except a bounded follow-up: until a task the person just answered is heard
    /// from again, the person speaks again or the follow-up window passes, other questions
    /// wait, and if it asks a follow-up that goes first, once per answer and never twice in a
    /// row. A question the person passed (a turn without answering it) stays open and
    /// goes back in line behind the questions already waiting; it is asked once more only after
    /// another prompt, never in the prompt right after it was passed.
    ///
    /// Otherwise the next event in arrival order: progress takes every reachable delegation's
    /// latest update with it.
    pub fn next(&mut self, floor: Floor<'_>) -> Option<Presentation> {
        self.observe(floor);
        if !floor.free {
            return None;
        }
        self.pass();
        let awaiting = self.awaiting_person();
        let reaches = |output_id: &str| floor.reaches(&self.delegations[output_id].tool);
        let recorded = |q: &Queued| self.delegations[&q.output_id].recorded;
        let eligible = |q: &Queued| {
            reaches(&q.output_id)
                && match &q.event {
                    ExpertInboxEvent::Exact { .. } => recorded(q),
                    ExpertInboxEvent::Outcome(outcome) => {
                        self.written_on(&q.output_id).1 && verbatim(outcome).is_some()
                    }
                    ExpertInboxEvent::Question { passed, verbatim, .. } => {
                        (*verbatim || recorded(q))
                            && self.can_retry_audio(&q.output_id)
                            && self.due(*passed)
                            && self.can_ask(&q.output_id, *verbatim, &awaiting)
                    }
                    ExpertInboxEvent::Progress(_) => recorded(q) && awaiting.is_empty(),
                }
        };
        let reoffer = awaiting.is_empty()
            && self.answered.is_empty()
            && self.asked.iter().any(|(id, asked)| {
                asked.can_retry(self.turns) && reaches(id) && self.can_retry_audio(id)
            });
        let at = self.queue.iter().position(eligible);
        let leads =
            at.is_some_and(|at| matches!(self.queue[at].event, ExpertInboxEvent::Question { .. }));
        if reoffer || leads {
            return Some(Presentation::Questions(self.take_questions(
                floor,
                self.turns,
                &awaiting,
                Self::can_retry_audio,
            )));
        }
        let Queued { output_id, event } = self.queue.remove(at?)?;
        Some(match event {
            ExpertInboxEvent::Progress(text) => {
                let mut updates = vec![Update { output_id, text }];
                updates.extend(self.take_progress(floor));
                Presentation::Progress(updates)
            }
            ExpertInboxEvent::Exact { text, call } => Presentation::Exact { output_id, text, call },
            ExpertInboxEvent::Question { .. } => unreachable!("a leading question is taken above"),
            ExpertInboxEvent::Outcome(outcome) => {
                Presentation::Verbatim(verbatim(&outcome)?.to_owned())
            }
        })
    }

    /// Heard questions the person has not had a turn to answer yet, counted by expert.
    fn awaiting_person(&self) -> BTreeMap<ExpertKey, usize> {
        let mut awaiting = BTreeMap::new();
        for (output_id, asked) in &self.asked {
            if !asked.suspended && asked.turn >= self.turns {
                *awaiting.entry(self.expert(output_id).clone()).or_default() += 1;
            }
        }
        awaiting
    }

    fn expert(&self, output_id: &str) -> &ExpertKey {
        &self.delegations[output_id].tool.key
    }

    /// How many more of `expert`'s questions the person can hear before their next turn.
    fn room(awaiting: &BTreeMap<ExpertKey, usize>, expert: &ExpertKey) -> usize {
        if awaiting.is_empty() {
            return MAX_ASKED_TOGETHER;
        }
        if !awaiting.contains_key(expert) {
            return 0;
        }
        MAX_ASKED_TOGETHER.saturating_sub(awaiting.values().sum())
    }

    /// Queue selection and prompt assembly must agree. Otherwise an empty prompt
    /// leaves the same question at the head of the idle loop.
    fn can_ask(
        &self,
        output_id: &str,
        verbatim: bool,
        awaiting: &BTreeMap<ExpertKey, usize>,
    ) -> bool {
        (!verbatim || awaiting.is_empty())
            && Self::room(awaiting, self.expert(output_id)) > 0
            && (self.answered.is_empty() || self.follow_up.0.as_deref() == Some(output_id))
    }

    /// A passed question is due again once another prompt was asked after its pass.
    fn due(&self, passed: Option<u64>) -> bool {
        passed.is_none_or(|at| self.prompts > at)
    }

    /// Heard questions the person's turn left unanswered release their place: each stays open
    /// and, the first time, goes back in line behind the questions already waiting.
    fn pass(&mut self) {
        for (output_id, asked) in &mut self.asked {
            if asked.suspended || asked.passed || asked.turn >= self.turns {
                continue;
            }
            asked.passed = true;
            if asked.repeated {
                continue;
            }
            let event = ExpertInboxEvent::Question {
                request_id: asked.request_id.clone(),
                question: asked.question.clone(),
                verbatim: asked.verbatim,
                passed: Some(self.prompts),
            };
            self.queue.push_back(Queued { output_id: output_id.clone(), event });
        }
    }

    /// One prompt: reachable suspended questions, then due queued ones in arrival order. The
    /// first leads; the others of its expert join it. A verbatim question is asked alone.
    fn take_questions(
        &mut self,
        floor: Floor<'_>,
        turn: u64,
        awaiting: &BTreeMap<ExpertKey, usize>,
        visible: impl Fn(&Self, &str) -> bool,
    ) -> Vec<Question> {
        let reaches = |output_id: &str| floor.reaches(&self.delegations[output_id].tool);
        let suspended = self.asked.iter().filter(|(id, a)| a.can_retry(turn) && reaches(id)).map(
            |(output_id, a)| {
                let question = Question {
                    output_id: output_id.clone(),
                    request_id: a.request_id.clone(),
                    question: a.question.clone(),
                    verbatim: a.verbatim,
                };
                (question, a.repeated)
            },
        );
        let queued = self.queue.iter().filter(|q| reaches(&q.output_id)).filter_map(|q| {
            let ExpertInboxEvent::Question { request_id, question, verbatim, passed } = &q.event
            else {
                return None;
            };
            let question = Question {
                output_id: q.output_id.clone(),
                request_id: request_id.clone(),
                question: question.clone(),
                verbatim: *verbatim,
            };
            ((*verbatim || self.delegations[&q.output_id].recorded) && self.due(*passed))
                .then_some((question, passed.is_some()))
        });
        let mut sources = BTreeSet::new();
        let candidates: Vec<_> = suspended
            .chain(queued)
            .filter(|(q, _)| {
                visible(self, &q.output_id) && self.can_ask(&q.output_id, q.verbatim, awaiting)
            })
            .filter(|(q, _)| sources.insert(q.output_id.clone()))
            .collect();
        let Some((first, _)) = candidates.first() else {
            return Vec::new();
        };
        let leader = first.output_id.clone();
        let expert = self.expert(&leader);
        let chosen: Vec<_> = if first.verbatim {
            candidates.into_iter().take(1).collect()
        } else {
            let room = Self::room(awaiting, expert);
            candidates
                .into_iter()
                .filter(|(q, _)| !q.verbatim && self.expert(&q.output_id) == expert)
                .take(room)
                .collect()
        };
        self.prompts += 1;
        // A follow-up's head start lasts until the next prompt.
        self.answered.clear();
        let ahead = self.follow_up.0.take();
        self.follow_up.1 = ahead.filter(|id| *id == leader);
        let mut questions = Vec::with_capacity(chosen.len());
        for (q, repeated) in chosen {
            self.queue.retain(|queued| {
                queued.output_id != q.output_id
                    || !matches!(queued.event, ExpertInboxEvent::Question { .. })
            });
            let previous = self.asked.remove(&q.output_id);
            let asked = Asked {
                request_id: q.request_id.clone(),
                question: q.question.clone(),
                verbatim: q.verbatim,
                speech: None,
                spoken: previous.and_then(|a| a.spoken),
                suspended: false,
                retry_at: None,
                turn,
                passed: false,
                repeated,
            };
            self.asked.insert(q.output_id.clone(), asked);
            questions.push(q);
        }
        questions
    }

    /// The questions a reply to the person's turn asks, in the order and at the pace of an idle
    /// floor. One the person has already heard gets its chance to be answered first.
    pub(crate) fn for_turn(
        &mut self,
        floor: Floor<'_>,
        visible: impl Fn(&str) -> bool,
    ) -> Vec<Question> {
        self.observe(floor);
        let reaches = |id: &str| floor.reaches(&self.delegations[id].tool);
        if !self.awaiting_person().is_empty()
            || self.asked.iter().any(|(id, a)| a.suspended && a.verbatim && reaches(id))
            || self.queue.iter().any(|q| {
                reaches(&q.output_id)
                    && matches!(
                        q.event,
                        ExpertInboxEvent::Question { verbatim: true, .. }
                            | ExpertInboxEvent::Exact { .. }
                    )
            })
        {
            return Vec::new();
        }
        // The human message is committed just after selection.
        self.take_questions(floor, self.turns + 1, &BTreeMap::new(), |_, id| visible(id))
    }

    /// Queued progress of other reachable delegations, unless it waits behind that
    /// delegation's own exact output, question or result.
    fn take_progress(&mut self, floor: Floor<'_>) -> Vec<Update> {
        let mut behind = BTreeSet::new();
        let mut updates = Vec::new();
        let mut rest = VecDeque::new();
        for queued in self.queue.drain(..) {
            match queued.event {
                ExpertInboxEvent::Progress(text)
                    if !behind.contains(&queued.output_id)
                        && self.delegations[&queued.output_id].recorded
                        && floor.reaches(&self.delegations[&queued.output_id].tool) =>
                {
                    updates.push(Update { output_id: queued.output_id, text });
                }
                _ => {
                    behind.insert(queued.output_id.clone());
                    rest.push_back(queued);
                }
            }
        }
        self.queue = rest;
        updates
    }

    /// A progress announcement was scheduled as `speech`.
    pub fn announcing(&mut self, speech: SpeechId, updates: Vec<Update>) {
        self.announcing.insert(speech, updates);
    }

    /// Scheduled announcements that carry progress of `output_id`, which a newer question or
    /// result of that delegation has made stale.
    pub fn overtaken(&self, output_id: &str) -> Vec<SpeechId> {
        self.announcing
            .iter()
            .filter(|(_, updates)| updates.iter().any(|u| u.output_id == output_id))
            .map(|(speech, _)| *speech)
            .collect()
    }

    /// A stale announcement is withdrawn before it was heard. Its other delegations' updates
    /// go back in line unless something newer of theirs is queued or they no longer run.
    pub fn withdraw_announcement(&mut self, speech: SpeechId) {
        for update in self.announcing.remove(&speech).unwrap_or_default() {
            let live = self
                .delegations
                .get(&update.output_id)
                .is_some_and(|d| !d.settled && d.waiting.is_none());
            let newer = self.queue.iter().any(|q| q.output_id == update.output_id);
            if live && !newer {
                let event = ExpertInboxEvent::Progress(update.text);
                self.queue.push_back(Queued { output_id: update.output_id, event });
            }
        }
    }

    /// Keep the same occurrence available. A silent standalone generation waits for the
    /// next human turn so it cannot immediately request itself again.
    pub(crate) fn defer_question(&mut self, request: &Question, retry_now: bool) {
        if let Some(asked) = self
            .asked
            .get_mut(&request.output_id)
            .filter(|asked| asked.request_id == request.request_id)
        {
            asked.suspended = true;
            if !retry_now {
                asked.retry_at = Some(self.turns + 1);
            }
        }
    }

    /// Collection: the requests a person's reply may answer now. Nothing is forwarded to a
    /// suspended question or while a task owns the interaction.
    pub fn collect(&mut self, floor: Floor<'_>) -> Vec<PendingRequest> {
        self.observe(floor);
        self.asked
            .iter()
            .filter(|(_, asked)| !asked.suspended)
            .map(|(output_id, asked)| PendingRequest {
                output_id: output_id.clone(),
                request_id: asked.request_id.clone(),
            })
            .collect()
    }

    /// Delivery to exactly this live continuation, which it consumes. It need not be the
    /// latest asked prompt: a native reservation can answer an earlier presented question.
    pub fn answer(&mut self, request: &PendingRequest) -> Result<(), Stale> {
        let delegation = self
            .delegations
            .get_mut(&request.output_id)
            .filter(|delegation| !delegation.settled)
            .ok_or(Stale)?;
        if delegation.waiting.as_deref() != Some(request.request_id.as_str()) {
            return Err(Stale);
        }
        delegation.waiting = None;
        if let Some(Some(reference)) = delegation.requests.get(&request.request_id) {
            self.responses.remove(reference);
        }
        self.queue.retain(|queued| {
            queued.output_id != request.output_id
                || !matches!(&queued.event, ExpertInboxEvent::Question { request_id, .. }
                    if request_id == &request.request_id)
        });
        self.asked.remove(&request.output_id);
        self.answered.insert(request.output_id.clone());
        Ok(())
    }

    /// Registration supplies the native local reference before its presentation can be admitted.
    pub fn reference_retained(
        &mut self,
        output_id: &str,
        request_id: &str,
        reference: InputRequestRef,
    ) {
        if let Some(request) = self
            .delegations
            .get_mut(output_id)
            .and_then(|delegation| delegation.requests.get_mut(request_id))
        {
            *request = Some(reference);
        }
    }

    pub(crate) fn waiting_output(&self, reference: &InputRequestRef) -> Option<&str> {
        self.delegations.iter().find_map(|(output_id, delegation)| {
            let request = delegation.waiting.as_ref()?;
            (!delegation.settled && delegation.requests.get(request)?.as_ref() == Some(reference))
                .then_some(output_id.as_str())
        })
    }

    /// A response can be queued before the frontend receives its admission.
    pub(crate) fn owns_request(&self, reference: &InputRequestRef) -> bool {
        self.asker(reference).is_some()
    }

    /// The call whose task asked this question, answered or not.
    pub(crate) fn asker(&self, reference: &InputRequestRef) -> Option<&str> {
        self.delegations.iter().find_map(|(output_id, delegation)| {
            let asked = |request: &Option<_>| request.as_ref() == Some(reference);
            delegation.requests.values().any(asked).then_some(output_id.as_str())
        })
    }

    pub(crate) fn forwarding(&self, reference: &InputRequestRef) -> bool {
        self.owns_request(reference) && !self.responses.contains_key(reference)
    }

    pub fn waits_for(&self, reference: &InputRequestRef) -> bool {
        self.waiting_output(reference).is_some()
    }

    pub fn accepts(&self, reference: &InputRequestRef, floor: Floor<'_>) -> bool {
        self.delegations.values().any(|delegation| {
            !delegation.settled
                && floor.reaches(&delegation.tool)
                && delegation
                    .waiting
                    .as_ref()
                    .and_then(|request| delegation.requests.get(request))
                    .and_then(Option::as_ref)
                    == Some(reference)
        })
    }

    pub fn reference(&self, request: &PendingRequest) -> Option<&InputRequestRef> {
        self.delegations.get(&request.output_id)?.requests.get(&request.request_id)?.as_ref()
    }

    pub fn reserve(&mut self, reference: InputRequestRef, message: lk_agents_abi::ChatMessage) {
        if reference.remote().is_some()
            && let Some(output_id) = self.waiting_output(&reference).map(str::to_owned)
        {
            // A handoff can leave a reminder queued. Stop asking while the response is held.
            self.withdraw(&output_id);
            self.responses.insert(reference, message);
        }
    }

    /// A checkpointed outgoing operation owns this exact response. It is no longer a
    /// promptable question; this says nothing about peer acceptance or output delivery.
    /// Returns the calls whose pending output no longer needs the question.
    pub fn response_queued(&mut self, reference: &InputRequestRef) -> Vec<PendingRequest> {
        let waiting: Vec<_> = self
            .delegations
            .iter()
            .filter_map(|(output_id, delegation)| {
                let request_id = delegation.waiting.as_ref()?;
                (!delegation.settled
                    && delegation.requests.get(request_id).and_then(Option::as_ref)
                        == Some(reference))
                .then(|| PendingRequest {
                    output_id: output_id.clone(),
                    request_id: request_id.clone(),
                })
            })
            .collect();
        for request in &waiting {
            self.answer(request)
                .expect("the exact waiting occurrence was checked in this transition");
        }
        self.responses.remove(reference);
        waiting
    }

    /// Hand each reservation to its original task once, when the active agent can reach it.
    /// Only the checkpointed outgoing operation retires the question.
    pub fn take_responses(
        &mut self,
        floor: Floor<'_>,
    ) -> Vec<(InputRequestRef, lk_agents_abi::ChatMessage)> {
        let mut ready = Vec::new();
        if self.responses.is_empty() {
            return ready;
        }
        for (output_id, delegation) in &self.delegations {
            if delegation.settled
                || delegation.tool.remote_scope.is_none()
                || !floor.reaches(&delegation.tool)
            {
                continue;
            }
            if let Some(id) = &delegation.waiting
                && let Some(Some(reference)) = delegation.requests.get(id)
                && let Some(message) = self.responses.remove(reference)
            {
                // The reply can end before the send is checkpointed. Start pacing
                // now, but keep the question open until response_queued.
                self.answered.insert(output_id.clone());
                ready.push((reference.clone(), message));
            }
        }
        ready
    }

    /// Speculation cannot authorize a response to an existing remote input occurrence.
    pub fn needs_input_routing(&self) -> bool {
        self.delegations.values().any(|delegation| {
            !delegation.settled
                && delegation
                    .waiting
                    .as_ref()
                    .and_then(|id| delegation.requests.get(id))
                    .is_some_and(Option::is_some)
        })
    }

    pub(crate) fn presenting(&mut self, speech: SpeechId, questions: Vec<Question>) {
        for q in &questions {
            if let Some(asked) = self.asked.get_mut(&q.output_id)
                && asked.request_id == q.request_id
            {
                asked.speech = Some(speech);
            }
        }
        if !questions.is_empty() {
            self.presentations.insert(speech, questions);
        }
    }

    pub(crate) fn spoken_prompt(&mut self, speech: SpeechId, message: &lk_agents_abi::ChatMessage) {
        for asked in self.asked.values_mut().filter(|a| a.speech == Some(speech)) {
            // Give the person who interrupted the read-back a turn to answer it before
            // replaying. A late receipt must not defer it by another human turn.
            if asked.verbatim && message.interrupted {
                asked.retry_at = Some(asked.turn + 1);
            }
            asked.spoken = Some(Box::new(message.clone()));
        }
    }

    /// A prefix or paraphrase is evidence for the router, not a delivery receipt. A
    /// successful match checkpoints only the question the person actually answered.
    pub(crate) fn remote_prompts(&self) -> Vec<lk_agents_abi::session::InputCandidate> {
        self.asked
            .iter()
            .filter_map(|(id, asked)| {
                let presentation = asked.spoken.as_deref()?;
                let reference = self.delegations[id].requests.get(&asked.request_id)?.as_ref()?;
                reference.remote()?;
                Some(lk_agents_abi::session::InputCandidate {
                    reference: reference.clone(),
                    question: asked.question.clone(),
                    presentation: presentation.clone(),
                    response: None,
                })
            })
            .collect()
    }

    pub(crate) fn presenting_speeches(&self) -> impl Iterator<Item = SpeechId> + '_ {
        self.presentations.keys().copied()
    }

    /// The questions this speech asks, in presentation order.
    pub(crate) fn questions(&self, speech: SpeechId) -> &[Question] {
        self.presentations.get(&speech).map_or(&[], Vec::as_slice)
    }

    /// While a tool ran, a question on this speech may have been answered or replaced.
    pub(crate) fn retain_unanswered(&mut self, speech: SpeechId) {
        let Some(questions) = self.presentations.get_mut(&speech) else { return };
        questions
            .retain(|q| self.asked.get(&q.output_id).is_some_and(|a| a.request_id == q.request_id));
    }

    /// The person heard to its end the reply that was told to ask these questions. The router
    /// reads its words with their answer; the session does not judge them.
    pub(crate) fn delivered(&mut self, speech: SpeechId) -> Vec<PendingRequest> {
        let questions = self.presentations.remove(&speech).unwrap_or_default();
        questions
            .into_iter()
            .map(|q| PendingRequest { output_id: q.output_id, request_id: q.request_id })
            .collect()
    }

    /// The questions this speech did not deliver are asked again when the floor permits.
    pub fn presentation_ended(&mut self, speech: SpeechId, retry: bool) {
        self.announcing.remove(&speech);
        for question in self.presentations.remove(&speech).unwrap_or_default() {
            self.defer_question(&question, retry);
        }
    }
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
