use lk_agents_abi::{Ts, voice::io::PlaybackSegment};
use lk_agents_voice::{
    agent_session::effects::{GateCause, GateOp},
    background_audio::TRACK_NAME,
    trace::{InterruptStep, Step},
};

use super::{Detail, Observed, Recording, Sink, Window};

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
    use crate::authored::Authored;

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
}
