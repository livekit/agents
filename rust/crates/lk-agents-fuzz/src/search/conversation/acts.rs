use super::*;
use crate::record::RemoteStep;
use lk_agents_voice::{
    agent_session::effects::{GateCause, GateOp},
    trace::{InterruptStep, PlayoutStep, SinkCall, TurnStep},
};

// acts aimed at moments of the agent's turn, which a free-running caller seldom meets

/// Of a hundred callers, how many aim acts at the agent's turn.
const AIMING: u8 = 80;

/// Of a hundred acts aimed inside a line or at its end, how many hang up.
const HANGS_UP: u8 = 3;

/// What a caller corrects their sentence with, at once.
const CORRECTIONS: &[&str] = &["no, Friday", "sorry, I meant two people", "wait, not that one"];

const FEW_WORDS: &[&str] = &["no", "stop", "hold on", "one moment"];

/// The longest a correction and a few words last.
const LONGEST_CORRECTION_MS: u64 = 1_200;
const LONGEST_FEW_WORDS_MS: u64 = 800;

/// A word the person begins and drops, and how long it lasts.
const FALSE_STARTS: &[&str] = &["so", "I", "um", "wait"];
const FALSE_START_MS: RangeInclusive<u64> = 150..=400;

/// How long a sound lasts. A click or a cough is too short to interrupt by default, a laugh or a
/// slammed door is not, and a passing car or a running tap goes on.
const CLICK_MS: RangeInclusive<u64> = 150..=450;
const LAUGH_MS: RangeInclusive<u64> = 500..=1_000;
const NOISE_MS: RangeInclusive<u64> = 5_000..=10_000;

/// How long the sound lasts that makes the session hold its output, for an act aimed at the pause.
const PAUSING_MS: RangeInclusive<u64> = 300..=900;

/// From the end of one sound to the start of the next, when several come through one line.
const REPEATS_MS: RangeInclusive<u64> = 1_500..=2_000;

/// The silence after the agent's line that a caller who aims one sits through before speaking.
const LONG_SILENCE_MS: RangeInclusive<u64> = 5_000..=15_000;

/// How long a caller who mutes stays muted.
const MUTED_MS: RangeInclusive<u64> = 1_000..=4_000;

/// How much of a line is left when an act lands on its end.
const TAIL_MS: u64 = 300;

/// How far a sentence said over a line goes on past its end.
const PAST_LINE_MS: RangeInclusive<u64> = 300..=1_500;

/// How long a moment is waited for in one reply; one that has not come by then is let go.
const WAIT_MS: u64 = 10_000;

/// How long a pause inside a sentence waits for the agent's answer to begin before going on.
const GOES_ON_WAIT_MS: u64 = 4_000;

/// How many beats a sound waits for the session to pause its output.
const PAUSE_BEATS: usize = 10;

/// A moment of the agent's turn an act is aimed at, in the order they come.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    /// The person's turn is committed, and nothing of the answer has a voice yet.
    Gap,
    /// The answer is being voiced, and none of it was heard.
    BeforeAudio,
    /// The agent is quiet and a tool or a remote task works.
    Busy,
    LineStart,
    MidLine,
    /// Several acts through one line.
    ThroughLine,
    LineEnd,
    /// The output held paused after a sound of the person's.
    Paused,
}

/// What the person does there.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Deed {
    /// A sound with no words.
    Sound,
    FewWords,
    Sentence,
    FalseStart,
    Backchannel,
    Correction,
    Mute,
    HangUp,
}

/// Where the agent's turn has got to.
#[derive(Clone, Copy, PartialEq)]
enum Turn {
    Open,
    Committed,
    Voiced,
    Heard,
    /// Its line was heard and is over, and the person's next turn is not committed.
    Over,
}

/// The caller's aimed acts, drawn from a random stream of their own.
pub(super) struct Acts {
    rng: Rng,
    /// How often each moment of a reply has an act aimed at it.
    rate: u8,
    /// The acts aimed at this reply still to come, in the order their moments come.
    aimed: VecDeque<(Target, Deed)>,
    /// When the next act is due in the line being heard.
    due_ms: Option<u64>,
    /// How long this reply's silence was waited out.
    waited_ms: u64,
}

impl Acts {
    pub(super) fn draw(seed: u64) -> Self {
        let mut rng = Rng::with_seed(seed ^ 0x0041_696d_6564_4163);
        let rate = if rng.u8(0..100) < AIMING { rng.u8(40..=80) } else { 0 };
        Acts { rng, rate, aimed: VecDeque::new(), due_ms: None, waited_ms: 0 }
    }

    /// Aim acts at what comes next, or none: at the moments ahead of a reply's line when one is
    /// still to begin, and over the line either several or one at a time.
    pub(super) fn aim(&mut self, reply: bool) {
        use Deed::*;
        let ahead: &[Target] =
            if reply { &[Target::Gap, Target::BeforeAudio, Target::Busy] } else { &[] };
        let over_line: &[Target] = match self.rng.u8(0..100) {
            0..25 => &[Target::ThroughLine],
            _ => &[Target::LineStart, Target::MidLine, Target::LineEnd, Target::Paused],
        };

        self.aimed.clear();
        (self.due_ms, self.waited_ms) = (None, 0);
        for target in ahead.iter().chain(over_line).copied() {
            if self.rng.u8(0..100) >= self.rate {
                continue;
            }
            let deeds: &[Deed] = match target {
                Target::Gap | Target::BeforeAudio => {
                    &[Sound, Sound, Sound, Correction, Correction, FalseStart, FewWords, Mute]
                }
                Target::Busy => &[Sound, Sentence, FewWords, FalseStart],
                // a correction still lands as the answer begins
                Target::LineStart => &[
                    Sound,
                    Correction,
                    FewWords,
                    FewWords,
                    Sentence,
                    FalseStart,
                    Backchannel,
                    Mute,
                ],
                Target::MidLine | Target::LineEnd => {
                    &[Sound, Sound, FewWords, FewWords, Sentence, FalseStart, Backchannel, Mute]
                }
                Target::ThroughLine => &[Sound],
                Target::Paused => &[FewWords, Sentence, FalseStart, Backchannel],
            };
            // a caller hangs up on a line now and then, which ends the call
            let hangs_up = matches!(target, Target::MidLine | Target::LineEnd);
            let deed = if hangs_up && self.rng.u8(0..100) < HANGS_UP {
                HangUp
            } else {
                deeds[self.rng.usize(0..deeds.len())]
            };
            self.aimed.push_back((target, deed));
        }
    }

    fn next(&mut self) {
        self.aimed.pop_front();
        self.due_ms = None;
    }

    fn pick(&mut self, words: &[&'static str]) -> Option<&'static str> {
        Some(words[self.rng.usize(0..words.len())])
    }
}

impl Talk {
    /// Do the acts aimed at this reply as their moments come, the call going on meanwhile.
    pub(super) async fn cues(&mut self) -> Result<(), Halt> {
        while let Some((target, deed)) = self.acts.aimed.front().copied() {
            let Some(mic) = self.first(Kind::Mic) else { return Ok(()) };
            let listened =
                [Kind::Vad, Kind::Stt, Kind::Realtime].iter().any(|k| self.first(*k).is_some());
            if !listened || self.closing() || self.acts.waited_ms >= WAIT_MS {
                return Ok(());
            }

            let turn = self.agents_turn();
            let heard = turn == Turn::Heard;
            let left_ms = self.line_left_ms().flatten();
            let passed = match target {
                Target::Gap => matches!(turn, Turn::Voiced | Turn::Heard),
                Target::BeforeAudio | Target::Busy => heard,
                _ => !heard && self.acts.due_ms.is_some(),
            };
            if passed {
                self.acts.next();
                continue;
            }
            if heard && self.acts.due_ms.is_none() {
                let line_ms = left_ms.unwrap_or(self.turn_words * self.ms_per_word);
                let into_ms = match target {
                    Target::MidLine => self.acts.rng.u64(line_ms / 4..=line_ms / 2),
                    Target::Paused => self.acts.rng.u64(0..=line_ms / 2),
                    _ => 0,
                };
                self.acts.due_ms = Some(self.now_ms() + into_ms);
            }

            let due = match target {
                Target::Gap => turn == Turn::Committed,
                Target::BeforeAudio => turn == Turn::Voiced,
                Target::Busy => self.first(Kind::Tool).is_some() || self.remote_working(),
                Target::LineEnd => left_ms.is_some_and(|left| left <= TAIL_MS),
                _ => self.acts.due_ms.is_some_and(|at| self.now_ms() >= at),
            };
            if due {
                if target == Target::Paused {
                    self.acts.next();
                    self.cut_into_a_pause(mic, deed).await?;
                } else {
                    self.deed(mic, target, deed, left_ms).await?;
                    if target == Target::ThroughLine {
                        let after_ms = self.acts.rng.u64(REPEATS_MS);
                        self.acts.due_ms = Some(self.now_ms() + after_ms);
                    } else {
                        self.acts.next();
                    }
                }
                continue;
            }

            // the reply goes no further until its hook is answered
            if self.first(Kind::Hook).is_some() && !self.real {
                return Ok(());
            }
            let step_ms = match left_ms {
                Some(left) if target == Target::LineEnd => (left - TAIL_MS).min(BEAT_MS),
                _ => BEAT_MS,
            };
            if !heard {
                self.acts.waited_ms += step_ms;
            }
            self.advance(step_ms).await?;
            self.beat().await?;
            self.predict(true).await?;
        }
        Ok(())
    }

    /// A short sound, then, once the session holds its output paused for it, the deed.
    async fn cut_into_a_pause(&mut self, mic: u32, deed: Deed) -> Result<(), Halt> {
        self.deed(mic, Target::Paused, Deed::Sound, None).await?;
        for _ in 0..PAUSE_BEATS {
            let record = &self.run.record;
            let person = record.person_view();
            let on_an_output = record
                .live()
                .of(Kind::Output)
                .iter()
                .any(|o| person.paused(*o).last().is_some_and(|p| p.to.is_none()));
            let mut in_room: BTreeSet<u64> = BTreeSet::new();
            for (_, step) in record.journal() {
                let Step::Interrupt(InterruptStep::PlayoutGate { speech, op, cause }) = step else {
                    continue;
                };
                match (op, cause) {
                    // a speech that waits to be launched has nothing playing to hold
                    (_, GateCause::Launch) => {}
                    (GateOp::Pause, _) => {
                        in_room.insert(speech.0);
                    }
                    _ => {
                        in_room.remove(&speech.0);
                    }
                }
            }
            if on_an_output || !in_room.is_empty() {
                return self.deed(mic, Target::Paused, deed, None).await;
            }
            self.advance(BEAT_MS).await?;
            self.beat().await?;
        }
        Ok(())
    }

    /// The person does the deed now; over a line, `left_ms` is how much of it is left.
    async fn deed(
        &mut self,
        mic: u32,
        target: Target,
        deed: Deed,
        left_ms: Option<u64>,
    ) -> Result<(), Halt> {
        let seg = match deed {
            Deed::HangUp if !self.may_end() => return Ok(()),
            Deed::HangUp => return self.hang_up().await,
            Deed::Mute => {
                let muted_ms = self.acts.rng.u64(MUTED_MS);
                let leg = IoKind::AudioInput;
                self.send(Input::SetIoEnabled { leg, enabled: false }).await?;
                for _ in 0..muted_ms / BEAT_MS {
                    self.advance(BEAT_MS).await?;
                    self.beat().await?;
                }
                return self.send(Input::SetIoEnabled { leg, enabled: true }).await;
            }
            Deed::Sound => {
                let length_ms = match (target, self.acts.rng.u8(0..10)) {
                    (Target::Paused, _) => PAUSING_MS,
                    (_, 0..6) => CLICK_MS,
                    (_, 6..8) => LAUGH_MS,
                    // a long noise ends the reply it lands ahead of, and fills the gaps of several
                    (Target::ThroughLine, _) | (Target::Gap | Target::BeforeAudio, 8) => CLICK_MS,
                    _ => NOISE_MS,
                };
                Segment::steady(true, self.acts.rng.u64(length_ms), None, true)
            }
            Deed::Backchannel => self.backchannel(),
            Deed::FalseStart => {
                let text = self.acts.pick(FALSE_STARTS);
                Segment::steady(true, self.acts.rng.u64(FALSE_START_MS), text, false)
            }
            Deed::Correction | Deed::FewWords => {
                let (words, longest_ms) = match deed {
                    Deed::Correction => (CORRECTIONS, LONGEST_CORRECTION_MS),
                    _ => (FEW_WORDS, LONGEST_FEW_WORDS_MS),
                };
                let seg = self.segment(true, true);
                let text = self.acts.pick(words);
                Segment { text, dur_ms: seg.dur_ms.min(longest_ms), ..seg }
            }
            // over a line, the sentence goes on past its end
            Deed::Sentence => {
                let mut seg = self.segment(true, true);
                if let Some(left) = left_ms {
                    seg.dur_ms = seg.dur_ms.max(left + self.acts.rng.u64(PAST_LINE_MS));
                }
                seg
            }
        };
        let mut verdicts = self.verdicts(&seg);
        // a false start gives the recogniser something to begin on and nothing to finish
        if deed == Deed::FalseStart {
            verdicts.retain(|v| {
                !matches!(v.word, Word::SttFinal(_) | Word::SttPreflight(_) | Word::SttUsage)
            });
        }
        self.stretch(mic, &seg, verdicts).await
    }

    /// After the agent's line, a caller aiming acts sits through a long silence now and then.
    pub(super) async fn long_silence(&mut self) -> Result<(), Halt> {
        let Some(mic) = self.first(Kind::Mic) else { return Ok(()) };
        if self.agents_turn() != Turn::Over || self.acts.rng.u8(0..100) >= self.acts.rate / 4 {
            return Ok(());
        }
        let silence = Segment::steady(false, self.acts.rng.u64(LONG_SILENCE_MS), None, true);
        self.stretch(mic, &silence, Vec::new()).await
    }

    /// A pause inside the sentence that lasts until the agent's answer begins; false for a caller
    /// who makes none.
    pub(super) async fn pause_into_reply(&mut self, mic: u32) -> Result<bool, Halt> {
        if self.acts.rng.u8(0..100) >= self.acts.rate / 2 {
            return Ok(false);
        }
        let until_ms = self.now_ms() + GOES_ON_WAIT_MS;
        while self.now_ms() < until_ms && !matches!(self.agents_turn(), Turn::Voiced | Turn::Heard)
        {
            let beat = Segment::steady(false, BEAT_MS, None, false);
            self.stretch(mic, &beat, Vec::new()).await?;
        }
        Ok(true)
    }

    /// As the call is being closed, a caller aiming acts says a last few words now and then.
    pub(super) async fn last_words(&mut self) -> Result<(), Halt> {
        let Some(mic) = self.first(Kind::Mic) else { return Ok(()) };
        if self.acts.rng.u8(0..100) >= self.acts.rate / 2 {
            return Ok(());
        }
        let seg = Segment { text: Some("okay thanks bye"), ..self.segment(true, true) };
        let verdicts = self.verdicts(&seg);
        // boxed: a stretch can reach hang_up, which calls this again
        Box::pin(self.stretch(mic, &seg, verdicts)).await
    }

    fn agents_turn(&self) -> Turn {
        if self.line_left_ms().is_some() {
            return Turn::Heard;
        }
        let record = &self.run.record;
        let last = record.journal().iter().rev().find_map(|(at, step)| match step {
            Step::Turn(TurnStep::EndOfTurn { committed: true, .. }) => Some((*at, false)),
            Step::Playout(PlayoutStep::PlaybackStarted { .. }) => Some((*at, true)),
            _ => None,
        });
        let committed = match last {
            None => return Turn::Open,
            Some((_, true)) => return Turn::Over,
            Some((committed, false)) => committed,
        };
        let voiced =
            record.opened().iter().rev().any(|o| {
                matches!(o.kind, Kind::Tts | Kind::Generation) && o.at.seq > committed.seq
            });
        if voiced { Turn::Voiced } else { Turn::Committed }
    }

    /// The line the person hears now, on whichever output: `Some` while one plays, with how much
    /// of it is left once all of it was handed over.
    pub(super) fn line_left_ms(&self) -> Option<Option<u64>> {
        if self.hearing() {
            let segment = self.first(Kind::Segment)?;
            let left = self
                .segment_ms(segment)
                .and_then(|length| self.played_ms(segment, length).map(|played| length - played));
            return Some(left);
        }
        let left_ms = self.run.voice_left_ms();
        if left_ms == 0 {
            return None;
        }
        let handed_over = self.run.record.journal().iter().rev().find_map(|(_, step)| match step {
            Step::Playout(PlayoutStep::SinkCalled { call, .. }) => {
                Some(!matches!(call, SinkCall::Push { .. }))
            }
            _ => None,
        });
        Some((handed_over == Some(true)).then_some(left_ms))
    }

    /// Whether a remote tool body runs.
    fn remote_working(&self) -> bool {
        let mut open: BTreeSet<&str> = BTreeSet::new();
        for (_, step) in self.run.record.remote() {
            match step {
                RemoteStep::BodyStarted { call, .. } => {
                    open.insert(call);
                }
                RemoteStep::Returned { call, .. } => {
                    open.remove(call.as_str());
                }
                _ => {}
            }
        }
        !open.is_empty()
    }
}
