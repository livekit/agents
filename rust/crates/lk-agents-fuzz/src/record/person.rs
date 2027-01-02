use super::{Observed, Recording, Sink, Window};

// built from what the case did and what the fakes received, never from what the session believes

impl Recording {
    /// The call from the person's side.
    pub fn person_view(&self) -> PersonView<'_> {
        PersonView(self)
    }
}

#[derive(Clone, Copy)]
pub struct PersonView<'a>(&'a Recording);

impl PersonView<'_> {
    /// The stretches the session held one of the case's outputs paused.
    pub fn paused(&self, output: u32) -> Vec<Window> {
        let mut paused: Vec<Window> = Vec::new();
        for (at, sink) in &self.0.sink {
            let open = paused.last_mut().filter(|p| p.to.is_none());
            match (sink, open) {
                (Sink::Paused { output: o }, None) if *o == output => {
                    paused.push(Window { from: *at, to: None });
                }
                (Sink::Resumed { output: o }, Some(open)) if *o == output => open.to = Some(*at),
                _ => {}
            }
        }
        paused
    }

    /// How long one of the case's outputs could play between two moments: the time between them,
    /// less the time the session held it paused.
    pub fn playing_time_ms(&self, output: u32, from: Observed, to: Observed) -> u64 {
        let within = |at: Observed| at.at_ms.clamp(from.at_ms, to.at_ms);
        let paused: u64 =
            self.paused(output).iter().map(|p| within(p.to.unwrap_or(to)) - within(p.from)).sum();
        to.at_ms - from.at_ms - paused
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authored::Authored;

    #[test]
    fn a_paused_output_plays_only_the_unpaused_time() {
        let r = Authored::new()
            .sink(Sink::Flush { output: 0, segment: 0, ms: 2_000 })
            .later(1_000)
            .sink(Sink::Paused { output: 0 })
            .later(3_000)
            .sink(Sink::Resumed { output: 0 })
            .later(500)
            .done();
        let (handed_at, _) = r.sink()[0];
        // the stamps themselves take a millisecond each
        assert_eq!(r.person_view().playing_time_ms(0, handed_at, r.now()), 1_502);
    }
}
