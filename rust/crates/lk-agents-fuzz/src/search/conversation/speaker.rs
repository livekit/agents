use super::*;

/// How many in a hundred first finishes after a reset are lost: a resetting transport loses far
/// more than another.
const FINISH_LOST_AFTER_RESET: u8 = 25;

/// What the speaker keeps between beats.
#[derive(Default)]
pub(super) struct Playback {
    /// Segments the speaker began, and how far its reports have got.
    heard: BTreeMap<u32, u64>,
    /// The output reset since the speaker last finished a segment.
    pub(super) reset: bool,
}

impl Talk {
    /// Whether the person is hearing the agent right now: a segment the speaker reported started
    /// and has not finished.
    pub(super) fn hearing(&self) -> bool {
        self.run.record.live().of(Kind::Segment).iter().any(|s| self.begun(*s))
    }

    /// Whether the speaker began the segment, and so counts how far it has played.
    pub(super) fn begun(&self, segment: u32) -> bool {
        self.playback.heard.contains_key(&segment)
    }

    /// Whether the session holds the segment's output paused now: its speaker plays nothing, and
    /// reports nothing.
    fn held(&self, segment: u32) -> bool {
        let output = self.run.segments[&segment];
        self.run.record.person_view().paused(output).last().is_some_and(|p| p.to.is_none())
    }

    /// How much of a segment the speaker has played by now, never past its length: the time since
    /// it began, less its output's pauses. `None` before it began or while its output is paused.
    pub(super) fn played_ms(&self, segment: u32, length: u64) -> Option<u64> {
        self.playback.heard.get(&segment)?;
        let (record, output) = (&self.run.record, self.run.segments[&segment]);
        // the line begins when its output takes the start report, which time may pass before
        let began = record.sink().iter().rev().find_map(|(at, sink)| match sink {
            Sink::Started { segment: s, accepted: true } if *s == segment => Some(*at),
            _ => None,
        })?;
        let played = record.person_view().playing_time_ms(output, began, record.now());
        (!self.held(segment)).then_some(played.min(length))
    }

    /// The speaker starts the oldest segment it was handed and has not started, once nothing is
    /// playing and its output is not paused: one segment at a time, in order, as a speaker plays
    /// them. The moment a listener hears it begin, and the moment the driver marks the agent
    /// speaking.
    pub(super) async fn hear(&mut self) -> Result<(), Halt> {
        if self.hearing() {
            return Ok(());
        }
        let next = self.run.record.live().of(Kind::Segment).into_iter().find(|s| !self.begun(*s));
        if let Some(segment) = next.filter(|s| !self.held(*s)) {
            self.playback.heard.insert(segment, 0);
            self.send(Input::PlayoutStarted { segment: Ref::new(segment) }).await?;
        }
        Ok(())
    }

    /// The speaker reports how much of every segment it is playing has played by now, as a real
    /// output does at a discontinuity: the stretch since its last report, never past the segment.
    pub(super) async fn report_progress(&mut self) -> Result<(), Halt> {
        for segment in self.run.record.live().of(Kind::Segment) {
            let Some(length) = self.segment_ms(segment) else { continue };
            let Some(played) = self.played_ms(segment, length) else { continue };
            let Some(reported) = self.playback.heard.get_mut(&segment) else { continue };
            if played > *reported {
                let ms = Millis(played - *reported);
                *reported = played;
                self.send(Input::PlayoutProgressed { segment: Ref::new(segment), ms }).await?;
            }
        }
        Ok(())
    }

    /// The speaker finishes every segment that has played its length: what played since the last
    /// report, then the end. A segment still taking frames cannot have finished, and the output
    /// refuses the end; it is asked again on a later beat.
    pub(super) async fn finish_played(&mut self) -> Result<(), Halt> {
        for segment in self.run.record.live().of(Kind::Segment) {
            let Some(length) = self.segment_ms(segment) else { continue };
            if self.played_ms(segment, length).is_none_or(|played| played < length) {
                continue;
            }
            self.report_progress().await?;
            let finish = self.finish(segment);
            self.send(finish).await?;
        }
        Ok(())
    }

    /// A segment's end as the speaker reports it: finished, or now and then finished with the
    /// report lost on the way.
    fn finish(&mut self, segment: u32) -> Input {
        let segment = Ref::new(segment);
        let reset = std::mem::take(&mut self.playback.reset);
        let lost = if reset { FINISH_LOST_AFTER_RESET } else { self.providers.finish_lost };
        match self.rng.u8(0..100) < lost {
            true => Input::PlayoutFinishLost { segment },
            false => Input::PlayoutFinished { segment },
        }
    }

    /// Before time moves, the speaker finishes every flushed segment it reported played to the
    /// end, however that report came: a real output's finish follows its last progress at once,
    /// and the playout takes a finish missing for longer than its margin as lost.
    pub(super) async fn finish_drained(&mut self) -> Result<(), Halt> {
        for segment in self.run.record.live().of(Kind::Segment) {
            let Some(length) = self.segment_ms(segment) else { continue };
            let played: u64 = self
                .run
                .record
                .applied()
                .iter()
                .filter(|a| a.accepted)
                .filter_map(|a| match &a.input {
                    Input::PlayoutProgressed { segment: s, ms } if s.nth == segment => Some(ms.0),
                    _ => None,
                })
                .sum();
            if played >= length {
                let finish = self.finish(segment);
                self.apply_now(finish).await?;
            }
        }
        Ok(())
    }

    /// How long a segment plays: the audio captured for it, once flushed. A segment still taking
    /// frames has no length yet, and the speaker says nothing of it.
    pub(super) fn segment_ms(&self, segment: u32) -> Option<u64> {
        self.run.record.sink().iter().rev().find_map(|(_, sink)| match sink {
            Sink::Flush { segment: flushed, ms, .. } if *flushed == segment => Some(*ms),
            _ => None,
        })
    }
}
