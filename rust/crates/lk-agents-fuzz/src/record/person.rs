use lk_agents_abi::{Ts, voice::io::PlaybackSegment};
use lk_agents_voice::{
    agent_session::{
        effects::{GateCause, GateOp},
        machine::activity::scheduling::SpeechId,
    },
    background_audio::TRACK_NAME,
    trace::{InterruptStep, PlayoutStep, Step},
};

use super::{AvatarStep, Detail, Observed, Recording, Sink, Window};
use crate::input::Input;

// built from what the case did and what the fakes received, never from what the session believes

/// How long after a line's last audio its playback report may still be on its way.
pub const REPORT_ALLOWANCE_MS: u64 = 500;

impl Recording {
    /// The call from the person's side.
    pub fn person_view(&self) -> PersonView<'_> {
        PersonView(self)
    }
}

#[derive(Clone, Copy)]
pub struct PersonView<'a>(&'a Recording);

/// A stretch of the agent's audio one of the case's outputs was handed whole.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub output: u32,
    pub segment: u32,
    pub handed_at: Observed,
    pub length_ms: u64,
    /// When the speaker began it.
    pub started_at: Option<Observed>,
    pub end: Option<(Observed, LineEnd)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineEnd {
    /// It finished: reported, or its report lost.
    Played,
    /// The session cleared it, or its output reset and cut it.
    Cleared,
}

/// Sound the detector took for the person's voice.
#[derive(Clone, Copy, Debug)]
pub struct VoicedStretch {
    /// When the sound began, before the detector told it.
    pub from_ms: u64,
    pub told: Window,
}

impl PersonView<'_> {
    /// The lines the case's outputs were handed, in order.
    pub fn lines(&self) -> Vec<Line> {
        let r = self.0;
        r.sink
            .iter()
            .filter_map(|(at, sink)| match sink {
                Sink::Flush { output, segment, ms } => Some(Line {
                    output: *output,
                    segment: *segment,
                    handed_at: *at,
                    length_ms: *ms,
                    started_at: r.sink.iter().find_map(|(at, sink)| match sink {
                        Sink::Started { segment: s, accepted: true } if s == segment => Some(*at),
                        _ => None,
                    }),
                    end: r.sink.iter().find_map(|(at, sink)| {
                        let end = match sink {
                            Sink::Played { segment: s, accepted: true }
                            | Sink::FinishLost { segment: s, accepted: true }
                                if s == segment =>
                            {
                                LineEnd::Played
                            }
                            Sink::Clear { segments, .. } | Sink::Reset { segments, .. }
                                if segments.contains(segment) =>
                            {
                                LineEnd::Cleared
                            }
                            _ => return None,
                        };
                        Some((*at, end))
                    }),
                }),
                _ => None,
            })
            .collect()
    }

    /// The stretches the session held one of the case's outputs paused.
    pub fn paused(&self, output: u32) -> Vec<Window> {
        windows(self.0.sink.iter().filter_map(|(at, sink)| match sink {
            Sink::Paused { output: o } if *o == output => Some((*at, true)),
            Sink::Resumed { output: o } if *o == output => Some((*at, false)),
            _ => None,
        }))
    }

    /// How long one of the case's outputs could play between two moments: the time between them,
    /// less the time the session held it paused.
    pub fn playing_time_ms(&self, output: u32, from: Observed, to: Observed) -> u64 {
        let paused = paused_ms(&self.paused(output), from.at_ms, to.at_ms);
        to.at_ms - from.at_ms - paused
    }

    /// The stretches the session held the room's output paused under `speech`, which only its
    /// journal shows.
    fn paused_in_room(&self, speech: u64) -> Vec<Window> {
        // a `Launch` pair is a speech waiting to start: it leaves the output's own pause standing
        let (mut launches, mut voice) = (0u32, false);
        windows(self.0.journal.iter().filter_map(move |(at, step)| {
            let Step::Interrupt(InterruptStep::PlayoutGate { speech: s, op, cause }) = step else {
                return None;
            };
            if s.0 != speech {
                return None;
            }
            match (op, cause) {
                (GateOp::Pause, GateCause::Launch) => launches += 1,
                (GateOp::Pause, _) => voice = true,
                (GateOp::Resume, GateCause::Launch) => launches = launches.saturating_sub(1),
                _ => (launches, voice) = (0, false),
            }
            Some((*at, launches > 0 || voice))
        }))
    }

    /// Whether `speech`'s line had its length to play and its report the time to arrive by `at`, or
    /// what cut it off. `None` when its output shows no playback: the avatar, the console.
    pub fn had_its_length(
        &self,
        speech: u64,
        key: PlaybackSegment,
        at: Observed,
    ) -> Option<Result<(), String>> {
        let opened = self.0.opened.iter().find(|o| o.detail == Detail::Segment(key));
        let line = opened.and_then(|o| self.lines().into_iter().find(|l| l.segment == o.nth));
        if let Some(line) = line {
            let (had, length) =
                (self.playing_time_ms(line.output, line.handed_at, at), line.length_ms);
            return Some(if had >= length + REPORT_ALLOWANCE_MS {
                Ok(())
            } else {
                Err(format!("a line of {length} ms its output had {had} ms to play and report"))
            });
        }
        let voices = self.0.room_speakers.iter().filter(|s| s.track != TRACK_NAME);
        let mut voices = voices.peekable();
        voices.peek()?;
        // when the agent's voice last sounded in the room, if it had been heard by `at`
        let heard = voices.flat_map(|s| &s.heard).filter(|h| ms(h.from) < at.at_ms);
        let silent_from = heard.map(|h| ms(h.until).min(at.at_ms)).max();
        let paused = self.paused_in_room(speech);
        Some(if paused.iter().any(|p| p.overlaps(at, at)) {
            Err("a line the room held paused".into())
        } else if silent_from.is_some_and(|from| {
            at.at_ms - from - paused_ms(&paused, from, at.at_ms) < REPORT_ALLOWANCE_MS
        }) {
            Err("a line the room was still playing, or had only just played".into())
        } else {
            Ok(())
        })
    }

    /// Each speech whose audio the person heard begin, and when, in ms. The journal names the
    /// speech.
    pub fn heard_speeches(&self) -> Vec<(SpeechId, u64)> {
        let r = self.0;
        let mut begun: Vec<SpeechId> = Vec::new();
        let mut heard = Vec::new();
        for (at, step) in &r.journal {
            let Step::Playout(PlayoutStep::PlaybackStarted { speech }) = step else { continue };
            if begun.contains(speech) {
                continue;
            }
            begun.push(*speech);
            // a speaker may report only the finish, which the start came before
            let reported = r.sink.iter().any(|(told, sink)| {
                told.at_ms == at.at_ms
                    && matches!(
                        sink,
                        Sink::Started { accepted: true, .. } | Sink::Played { accepted: true, .. }
                    )
            });
            let voices = r.room_speakers.iter().filter(|s| s.track != TRACK_NAME);
            let in_room = voices.flat_map(|s| &s.heard).map(|h| ms(h.from));
            let by_avatar = r.avatar().iter().filter_map(|(_, step)| match step {
                AvatarStep::Pushed { frame, plays_ms } if !frame.video => Some(*plays_ms),
                _ => None,
            });
            // the console tells only that a line has played
            let on_console = r.sink.iter().filter_map(|(told, sink)| {
                matches!(sink, Sink::ConsoleReceipt).then_some(told.at_ms)
            });
            let elsewhere = in_room.chain(by_avatar).chain(on_console).filter(|t| *t >= at.at_ms);
            let first = if reported { Some(at.at_ms) } else { elsewhere.min() };
            heard.extend(first.map(|first| (*speech, first)));
        }
        heard
    }

    /// Each stretch the detector told as the person's voice, whether or not it held any words.
    pub fn voiced(&self) -> Vec<VoicedStretch> {
        let mut stretches: Vec<(u32, VoicedStretch)> = Vec::new();
        for a in self.0.inputs_view().accepted() {
            match &a.input {
                Input::VadStart { vad, speech_ms } => {
                    let from_ms = a.at.at_ms.saturating_sub(speech_ms.0);
                    let told = Window { from: a.at, to: None };
                    stretches.push((vad.nth, VoicedStretch { from_ms, told }));
                }
                Input::VadEnd { vad, .. } => {
                    let open = stretches.iter_mut().rev().find(|(nth, _)| *nth == vad.nth);
                    if let Some((_, stretch)) = open {
                        stretch.told.to.get_or_insert(a.at);
                    }
                }
                _ => {}
            }
        }
        stretches.into_iter().map(|(_, stretch)| stretch).collect()
    }
}

fn ms(ts: Ts) -> u64 {
    ts.saturating_duration_since(Ts::ZERO).as_millis() as u64
}

/// How much of the time between two moments the pauses cover.
fn paused_ms(pauses: &[Window], from_ms: u64, to_ms: u64) -> u64 {
    let within = |t: u64| t.clamp(from_ms, to_ms);
    pauses.iter().map(|p| within(p.to.map_or(to_ms, |to| to.at_ms)) - within(p.from.at_ms)).sum()
}

/// The stretches a level was on, from its changes in order.
fn windows(changes: impl Iterator<Item = (Observed, bool)>) -> Vec<Window> {
    let mut windows: Vec<Window> = Vec::new();
    for (at, on) in changes {
        let open = windows.last_mut().filter(|w| w.to.is_none());
        match (open, on) {
            (None, true) => windows.push(Window { from: at, to: None }),
            (Some(window), false) => window.to = Some(at),
            _ => {}
        }
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        authored::Authored,
        input::{Millis, Ref},
    };

    #[test]
    fn a_paused_line_has_only_the_unpaused_time_to_play() {
        let r = Authored::new()
            .sink(Sink::Flush { output: 0, segment: 0, ms: 2_000 })
            .later(1_000)
            .sink(Sink::Paused { output: 0 })
            .later(3_000)
            .sink(Sink::Resumed { output: 0 })
            .later(500)
            .done();
        let person = r.person_view();
        let line = person.lines()[0];
        assert_eq!((line.length_ms, line.end), (2_000, None));
        // the stamps themselves take a millisecond each
        assert_eq!(person.playing_time_ms(0, line.handed_at, r.now()), 1_502);
    }

    #[test]
    fn a_voiced_stretch_begins_before_the_detector_told_it() {
        let r = Authored::new()
            .later(1_000)
            .sent(Input::VadStart { vad: Ref::new(0), speech_ms: Millis(100) })
            .later(600)
            .sent(Input::VadEnd { vad: Ref::new(0), silence_ms: Millis(250) })
            .done();
        let [stretch] = r.person_view().voiced()[..] else { panic!("one stretch") };
        assert_eq!((stretch.from_ms, stretch.told.to.map(|to| to.at_ms)), (901, Some(1_602)));
    }
}
