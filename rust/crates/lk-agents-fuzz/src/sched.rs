use std::collections::BTreeMap;

use fastrand::Rng;

// Schedules queued deliveries and ready process turns, preserving FIFO within each source.
// Arrival follows queue order; BasicPos selects by seeded random priority.
// BasicPos uses Algorithm 2 of Yuan, Yang and Gu (CAV 2018), with age-based priority refresh.

/// How the next step is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// The production order: the oldest queued item (a polled-first source ahead), then the
    /// first ready process.
    Arrival,
    /// Highest-priority enabled step, retaining waiting priorities until the starvation refresh.
    BasicPos,
}

/// Who sent a queued item.
pub trait Source: PartialEq {
    /// The production loop polls this source before the others: in arrival order its oldest item
    /// goes before anything that arrived earlier.
    fn polled_first(&self) -> bool {
        false
    }
}

/// What runs next.
pub enum Step<T> {
    /// A queued item, with its arrival number.
    Item { arrival: u64, item: T },
    /// One step of a ready process.
    Process(u64),
}

/// Priority age in scheduler calls before an eligible step draws again. Refresh reduces
/// starvation without bounding the wait; it extends BasicPOS's fixed-priority algorithm.
const STARVE: u64 = 10_000;

#[derive(Clone, Copy)]
struct Priority {
    /// Seeded random rank; larger values run first.
    value: u64,
    /// Scheduler call count when this rank was drawn, used for age-based refresh.
    drawn_at: u64,
}

struct Queued<S, T> {
    /// FIFO group: only its oldest pending item is eligible.
    source: S,
    /// Global insertion sequence, independent of the item's random priority.
    arrival: u64,
    priority: Priority,
    item: T,
}

enum Pick {
    Item(usize),
    Process(u64),
}

/// Chooses one queued delivery or ready process turn; the caller executes the returned step.
///
/// `S` identifies a FIFO source; `T` is the opaque payload delivered from that source.
/// The voice harness uses `Sched<Source, Item>`: sources identify host origins, provider streams
/// or the microphone, and items contain runtime events or audio-frame batches.
/// A process ID represents a task or the task pool, not an OS process. Its readiness is supplied
/// to `next`; the scheduler retains only its priority, never the task or its execution state.
pub struct Sched<S, T> {
    /// Arrival-order baseline or random-priority selection.
    sampling: Sampling,
    /// The run's seeded priority stream, making choices reproducible.
    rng: Rng,
    /// Undelivered payloads in global insertion order; each source retains FIFO.
    pending: Vec<Queued<S, T>>,
    /// Next global insertion sequence assigned by `push`.
    arrivals: u64,
    /// Calls to `next`, including idle calls; measures priority age.
    num_dispatches: u64,
    /// Priority of each known process's next turn, retained while it is not ready.
    processes: BTreeMap<u64, Priority>,
}

impl<S: Source, T> Sched<S, T> {
    /// `processes` draw their priorities now, in order; any other process draws one the first
    /// time it is ready.
    pub fn new(sampling: Sampling, rng: Rng, processes: &[u64]) -> Self {
        let mut sched = Sched {
            sampling,
            rng,
            pending: Vec::new(),
            arrivals: 0,
            num_dispatches: 0,
            processes: BTreeMap::new(),
        };
        for &id in processes {
            let priority = sched.draw();
            sched.processes.insert(id, priority);
        }
        sched
    }

    /// Queues `item` from `source`; its arrival number.
    pub fn push(&mut self, source: S, item: T) -> u64 {
        let arrival = self.arrivals;
        self.arrivals += 1;
        let priority = self.draw();
        self.pending.push(Queued { source, arrival, priority, item });
        arrival
    }

    /// The oldest item still pending from `source`, to add to.
    pub fn pending_mut(&mut self, source: &S) -> Option<&mut T> {
        self.pending.iter_mut().find(|q| q.source == *source).map(|q| &mut q.item)
    }

    /// The next step among the pending items' heads and the `ready` processes (in the caller's
    /// order, which arrival order follows), or nothing when neither has one.
    pub fn next(&mut self, ready: &[u64]) -> Option<Step<T>> {
        self.num_dispatches += 1;
        let heads: Vec<usize> = (0..self.pending.len())
            .filter(|&i| !self.pending[..i].iter().any(|q| q.source == self.pending[i].source))
            .collect();
        for &id in ready {
            if !self.processes.contains_key(&id) {
                let priority = self.draw();
                self.processes.insert(id, priority);
            }
        }
        // Only a source's oldest item is enabled; later items cannot overtake it under either
        // policy. Processes compete only when the caller reports them ready.
        let pick = match self.sampling {
            // Select the oldest queued item, prioritizing sources marked polled_first.
            // Once the queue is empty, select the first ready process in the caller's order.
            Sampling::Arrival => heads
                .iter()
                .copied()
                .min_by_key(|&i| (!self.pending[i].source.polled_first(), self.pending[i].arrival))
                .map(Pick::Item)
                .or_else(|| ready.first().copied().map(Pick::Process)),
            // Select the highest random priority among source heads and ready process turns.
            // Waiting steps keep their priorities until STARVE calls after the last draw.
            // Refresh depends on priority age, not shared-object conflicts as in full POS.
            Sampling::BasicPos => {
                for &i in &heads {
                    if self.starved(self.pending[i].priority) {
                        self.pending[i].priority = self.draw();
                    }
                }
                for &id in ready {
                    if self.starved(self.processes[&id]) {
                        let priority = self.draw();
                        self.processes.insert(id, priority);
                    }
                }
                let item = heads.iter().copied().max_by_key(|&i| self.pending[i].priority.value);
                let mut best = item.map(|i| (self.pending[i].priority.value, Pick::Item(i)));
                for &id in ready {
                    let value = self.processes[&id].value;
                    if best.as_ref().is_none_or(|(priority, _)| value > *priority) {
                        best = Some((value, Pick::Process(id)));
                    }
                }
                best.map(|(_, pick)| pick)
            }
        };
        Some(match pick? {
            Pick::Item(i) => {
                let queued = self.pending.remove(i);
                Step::Item { arrival: queued.arrival, item: queued.item }
            }
            Pick::Process(id) => {
                // Each process turn has its own priority; draw for the next turn.
                let priority = self.draw();
                self.processes.insert(id, priority);
                Step::Process(id)
            }
        })
    }

    /// Everything still pending, in arrival order.
    pub fn drain(&mut self) -> Vec<T> {
        self.pending.drain(..).map(|q| q.item).collect()
    }

    /// Number of dispatch attempts, including calls with no enabled step.
    pub fn num_dispatches(&self) -> u64 {
        self.num_dispatches
    }

    /// Whether nothing is queued.
    pub fn idle(&self) -> bool {
        self.pending.is_empty()
    }

    fn draw(&mut self) -> Priority {
        Priority { value: self.rng.u64(..), drawn_at: self.num_dispatches }
    }

    fn starved(&self, priority: Priority) -> bool {
        self.num_dispatches - priority.drawn_at >= STARVE
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[derive(PartialEq)]
    struct From(&'static str);

    impl Source for From {
        fn polled_first(&self) -> bool {
            self.0 == "first"
        }
    }

    type Program = Sched<From, &'static str>;

    fn program(seed: u64, sampling: Sampling) -> Program {
        Sched::new(sampling, Rng::with_seed(seed), &[])
    }

    /// Two sources of two items each: `a1 a2` from `a`, `b1 b2` from `b`.
    fn two_by_two(sched: &mut Program) {
        for (source, item) in [("a", "a1"), ("b", "b1"), ("a", "a2"), ("b", "b2")] {
            sched.push(From(source), item);
        }
    }

    /// Every step until nothing is enabled, the processes in `ready` each enabled for `turns`
    /// steps.
    fn run(sched: &mut Program, ready: &[u64], turns: u32) -> Vec<String> {
        let mut left: BTreeMap<u64, u32> = ready.iter().map(|&id| (id, turns)).collect();
        let mut out = Vec::new();
        loop {
            let enabled: Vec<u64> = ready.iter().copied().filter(|id| left[id] > 0).collect();
            match sched.next(&enabled) {
                Some(Step::Item { item, .. }) => out.push(item.to_owned()),
                Some(Step::Process(id)) => {
                    *left.get_mut(&id).unwrap() -= 1;
                    out.push(format!("p{id}"));
                }
                None => return out,
            }
        }
    }

    /// The legal orders of `two_by_two`: each source's items in its own order.
    fn legal(order: &[String]) -> bool {
        let position = |n: &str| order.iter().position(|o| o == n).unwrap();
        position("a1") < position("a2") && position("b1") < position("b2")
    }

    const BOTH: [Sampling; 2] = [Sampling::Arrival, Sampling::BasicPos];

    #[test]
    fn each_source_keeps_its_order() {
        for sampling in BOTH {
            for seed in 0..512 {
                let mut sched = program(seed, sampling);
                two_by_two(&mut sched);
                let order = run(&mut sched, &[], 0);
                assert_eq!(order.len(), 4, "{sampling:?} seed {seed}: {order:?}");
                assert!(legal(&order), "{sampling:?} seed {seed} reordered a source: {order:?}");
            }
        }
    }

    /// BasicPOS reaches every legal interleaving of two independent sources; arrival order only
    /// the one the channel produces.
    #[test]
    fn independent_orders_are_all_reached() {
        let reached = |sampling| -> BTreeSet<Vec<String>> {
            (0..512)
                .map(|seed| {
                    let mut sched = program(seed, sampling);
                    two_by_two(&mut sched);
                    run(&mut sched, &[], 0)
                })
                .collect()
        };
        // a1 a2 b1 b2, a1 b1 a2 b2, a1 b1 b2 a2, b1 a1 a2 b2, b1 a1 b2 a2, b1 b2 a1 a2
        assert_eq!(reached(Sampling::BasicPos).len(), 6);
        let arrival = reached(Sampling::Arrival);
        assert_eq!(arrival.into_iter().collect::<Vec<_>>(), [["a1", "b1", "a2", "b2"]]);
    }

    /// A source the loop polls first goes ahead in arrival order, whatever arrived before it.
    #[test]
    fn arrival_polls_its_first_source_first() {
        let mut sched = program(0, Sampling::Arrival);
        sched.push(From("a"), "a1");
        sched.push(From("first"), "f1");
        assert_eq!(run(&mut sched, &[], 0), ["f1", "a1"]);
    }

    /// A process's step races the pending items: under BasicPOS it runs before, between and after
    /// them across seeds; in arrival order only once nothing is queued.
    #[test]
    fn process_steps_race_pending_items() {
        let positions = |sampling| -> BTreeSet<usize> {
            (0..512)
                .map(|seed| {
                    let mut sched = program(seed, sampling);
                    two_by_two(&mut sched);
                    let order = run(&mut sched, &[7], 1);
                    assert!(legal(&order), "{sampling:?} seed {seed}: {order:?}");
                    order.iter().position(|o| o == "p7").unwrap()
                })
                .collect()
        };
        assert_eq!(positions(Sampling::BasicPos), BTreeSet::from([0, 1, 2, 3, 4]));
        assert_eq!(positions(Sampling::Arrival), BTreeSet::from([4]));
    }

    /// Only a ready process steps: one that stopped being ready (cancelled, done, not due) is
    /// never picked, and nothing is when nothing is enabled.
    #[test]
    fn only_ready_processes_step() {
        for sampling in BOTH {
            for seed in 0..256 {
                let mut sched = program(seed, sampling);
                sched.push(From("a"), "a1");
                let mut ready: &[u64] = &[1, 2];
                loop {
                    match sched.next(ready) {
                        Some(Step::Process(id)) => {
                            assert!(ready.contains(&id), "{sampling:?} seed {seed}: p{id}");
                        }
                        Some(Step::Item { .. }) => break,
                        None => unreachable!("p2 is ready"),
                    }
                    // p1 is cancelled after the first step
                    ready = &[2];
                }
                assert!(sched.next(&[]).is_none(), "a step with nothing enabled");
            }
        }
    }

    /// Both orders of two processes are reached under BasicPOS; arrival order follows the
    /// caller's order of the ready ones.
    #[test]
    fn processes_are_ordered_by_the_seed() {
        let firsts = |sampling| -> BTreeSet<u64> {
            (0..128)
                .filter_map(|seed| match program(seed, sampling).next(&[1, 2]) {
                    Some(Step::Process(id)) => Some(id),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(firsts(Sampling::BasicPos), BTreeSet::from([1, 2]));
        assert_eq!(firsts(Sampling::Arrival), BTreeSet::from([1]));
    }

    /// Across these sampled seeds, age-based redraws let both always-ready processes run
    /// repeatedly. The observed gap is a regression check, not a universal fairness bound.
    #[test]
    fn age_refresh_keeps_ready_processes_progressing_across_sampled_seeds() {
        for seed in 0..64 {
            let mut sched = program(seed, Sampling::BasicPos);
            let mut last = BTreeMap::<u64, u64>::new();
            let mut longest = 0;
            for step in 0..3 * STARVE {
                if let Some(Step::Process(id)) = sched.next(&[1, 2]) {
                    longest = longest.max(step - last.get(&id).copied().unwrap_or(0));
                    last.insert(id, step);
                }
            }
            assert!(longest < 2 * STARVE, "seed {seed}: a process waited {longest} dispatches");
            assert_eq!(last.len(), 2, "seed {seed}: {last:?}");
        }
    }

    #[test]
    fn drain_is_in_arrival_order() {
        let mut sched = program(3, Sampling::BasicPos);
        two_by_two(&mut sched);
        let first = sched.next(&[]);
        assert!(matches!(first, Some(Step::Item { .. })));
        let rest = sched.drain();
        assert_eq!(rest.len(), 3);
        assert!(sched.idle());
        let all = ["a1", "b1", "a2", "b2"];
        let expected: Vec<&str> = all.into_iter().filter(|i| rest.contains(i)).collect();
        assert_eq!(rest, expected);
    }
}
