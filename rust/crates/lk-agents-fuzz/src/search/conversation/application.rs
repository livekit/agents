use super::*;
use crate::input::SayInput;
use lk_agents_voice::agent_session::HookKind;

// a usual application: it greets, answers its hooks soon and leaves turns to the session

/// How many turns the person has before anyone ends a real call.
const TURNS_BEFORE_THE_END: u32 = 4;

/// How long the application's hooks take: most return at once, some look something up first.
const HOOK_MS: RangeInclusive<u64> = 0..=50;
const SLOW_HOOK_MS: RangeInclusive<u64> = 200..=1_800;

/// How long a real call lasts, in ms of virtual time.
const REAL_CALL_MS: RangeInclusive<u64> = 60_000..=240_000;

/// The row as a usual application would send it, or `None` for one it never does.
pub(super) fn as_usual(row: Input) -> Option<Input> {
    match row {
        Input::Say { text, allow, .. } if !text.0.is_empty() => {
            Some(Input::Say { text, input: SayInput::Words, allow, to_ctx: true })
        }
        Input::Handoff { agent, instructions, tools, .. } => {
            Some(Input::Handoff { agent, instructions, tools, turn: None })
        }
        Input::GenerateReply { .. }
        | Input::Interrupt { .. }
        | Input::InterruptSpeech { .. }
        | Input::UpdateInstructions { .. }
        | Input::UpdateTools { .. }
        | Input::SetStaticKeyterms { .. }
        | Input::HostMetrics {} => Some(row),
        _ => None,
    }
}

impl Dials {
    /// A call to a usual application, no uniform moves in it.
    pub fn real_call(seed: u64) -> Self {
        let mut rng = Rng::with_seed(seed ^ 0x7265_616c_6361_6c6c);
        Dials { randomness: 0.0, call_length_ms: rng.u64(REAL_CALL_MS) as f64, real: true }
    }
}

impl Host {
    /// How often a usual application acts.
    pub(super) fn usual(self, rng: &mut Rng) -> Self {
        Host {
            unprompted: rng.u8(0..=10),
            during: rng.u8(0..=1),
            speaking: rng.u8(0..=1),
            tool_calls: rng.u8(0..=50),
            voice_tasks: self.voice_tasks.min(10),
            keypad: 0,
            ..self
        }
    }
}

impl Providers {
    /// Providers as they are on most days: a rare failure, each one the session can go on after.
    pub(super) fn usual(self) -> Self {
        Providers {
            latency: self.latency.clamp(50, 200),
            late_finals: self.late_finals.min(10),
            revisions: self.revisions.min(20),
            eot_lost: self.eot_lost.min(5),
            detector_right: self.detector_right.max(80),
            llm_fails: self.llm_fails.min(3),
            stt_fails: self.stt_fails.min(2),
            stt_drops: self.stt_drops.min(5),
            overlap_fails: self.overlap_fails.min(5),
            socket_drops: self.socket_drops.min(3),
            realtime_errors: self.realtime_errors.min(3),
            sink_resets: 0,
            finish_lost: 0,
            storage_cuts: 0,
            voice_down: false,
            aims: self.aims,
        }
    }
}

impl Talk {
    /// Whether the person had their turns, so that somebody may end the call.
    pub(super) fn may_end(&self) -> bool {
        !self.real || self.num_turns >= TURNS_BEFORE_THE_END
    }

    /// Whether a real call is over: the session told its close.
    pub(super) fn over(&self) -> bool {
        self.real
            && self
                .run
                .record
                .journal()
                .iter()
                .rev()
                .any(|(_, step)| matches!(step, Step::Emitted(SessionEvent::Close { .. })))
    }

    /// The agent speaks first, as most do.
    pub(super) async fn greet(&mut self) -> Result<(), Halt> {
        let greeting = match self.rng.u8(0..10) {
            0..5 => Input::Say {
                text: AgentText("Hello, how can I help you today?".into()),
                input: SayInput::Words,
                allow: None,
                to_ctx: true,
            },
            5..8 => Input::GenerateReply {
                user_input: None,
                instructions: Some(AgentText("Greet the caller.".into())),
                allow: None,
            },
            _ => return Ok(()),
        };
        self.send(greeting).await
    }

    /// Plan when a usual application answers each hook opened since the last look.
    pub(super) fn plan_hooks(&mut self) {
        if !self.real {
            return;
        }
        let live = self.run.record.live().of(Kind::Hook);
        self.hook_events.retain(|hook, _| live.contains(hook));
        for nth in live {
            if self.hook_events.contains_key(&nth) {
                continue;
            }
            let Some(resource) = self.run.record.resource(Kind::Hook, nth) else { continue };
            let Detail::Hook { kind } = resource.detail() else { continue };
            let turn_hook = *kind == HookKind::OnUserTurnCompleted;
            let opened = resource.opened_at().at_ms;
            let ms = if self.tool_rng.u8(0..100) < 70 { HOOK_MS } else { SLOW_HOOK_MS };
            let answer = if turn_hook && self.tool_rng.u8(0..100) < 15 {
                HookAnswer::TurnInstructions
            } else {
                HookAnswer::Returned
            };
            let text = AgentText("Keep the answer short.".into());
            let done = Input::HookDone { hook: Ref::new(nth), answer, text };
            let due = opened + self.tool_rng.u64(ms);
            self.hook_events.insert(nth, [(due, done)].into());
        }
    }

    /// Send every hook answer due by now.
    pub(super) async fn answer_hooks_due(&mut self) -> Result<(), Halt> {
        let now = self.now_ms();
        let mut due = Vec::new();
        for queue in self.hook_events.values_mut() {
            due.extend(queue.pop_front_if(|(at, _)| *at <= now).map(|(_, input)| input));
        }
        for input in due {
            self.apply(input).await?;
        }
        Ok(())
    }
}
