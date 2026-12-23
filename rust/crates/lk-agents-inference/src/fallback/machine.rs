use crate::effects::FallbackChainEffect;
use std::collections::BTreeMap;
use std::time::Duration;

use lk_agents_abi::Ts;
use lk_agents_abi::errors::{ApiError, ApiErrorKind, ProviderError, Timeout};
use lk_agents_abi::resources::ResourceId;

use lk_agents_core::request::{Policy, Request, Retry, Step};

/// The `conn_options` fields the chain rewrites before handing a request to a child.
/// Visible output always forbids replay. `max_retry` defaults per modality (LLM 0, STT 1, TTS 2); the hard 0s
/// are [`super::caller_default`] and [`super::conn_options_for_attempt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainPolicy {
    pub max_retry_per_backend: u32,
    /// Caps each limit of an attempt; `None` keeps the caller's limits (TTS's default).
    pub attempt_timeout: Option<f64>,
    /// Replaces `conn_options.retry_interval`; `None` keeps the caller's.
    pub retry_interval: Option<f64>,
    /// LLM only: keep the entry that last served until it fails, even once a preferred one
    /// recovers; on failure the rest are tried in order (`llm/fallback_adapter.py:96-105`).
    pub sticky: bool,
}

impl ChainPolicy {
    /// `llm/fallback_adapter.py:45-49`: `attempt_timeout=5.0`, `max_retry_per_llm=0`,
    /// `retry_interval=0.5`.
    pub fn llm_defaults() -> Self {
        ChainPolicy {
            max_retry_per_backend: 0,
            attempt_timeout: Some(5.0),
            retry_interval: Some(0.5),
            sticky: false,
        }
    }

    /// `stt/fallback_adapter.py:57-59`: `attempt_timeout=10.0`, `max_retry_per_stt=1`,
    /// `retry_interval=5`.
    pub fn stt_defaults() -> Self {
        ChainPolicy {
            max_retry_per_backend: 1,
            attempt_timeout: Some(10.0),
            retry_interval: Some(5.0),
            sticky: false,
        }
    }

    /// `tts/fallback_adapter.py:64`: `max_retry_per_tts=2` and nothing else -- the caller's
    /// timeout and retry interval are passed through untouched.
    pub fn tts_defaults() -> Self {
        ChainPolicy {
            max_retry_per_backend: 2,
            attempt_timeout: None,
            retry_interval: None,
            sticky: false,
        }
    }
}

/// Availability, ordering and recovery authorization shared by every provider family.
/// Streaming adapters own this per plugin; realtime owns it per session.
#[derive(Debug, Default)]
pub struct FallbackPolicy {
    entries: BTreeMap<ResourceId, Health>,
}

#[derive(Debug)]
struct Health {
    available: bool,
    generation: u64,
    selected: u64,
    cooldown_until: Option<Ts>,
}

impl Default for Health {
    fn default() -> Self {
        Self { available: true, generation: 0, selected: 0, cooldown_until: None }
    }
}

impl FallbackPolicy {
    pub fn is_available(&self, backend: ResourceId) -> bool {
        self.entries.get(&backend).is_none_or(|entry| entry.available)
    }

    /// Every observation supersedes probes authorized before it, even a repeated failure.
    pub fn observe(
        &mut self,
        backend: ResourceId,
        available: bool,
        cooldown_until: Option<Ts>,
    ) -> bool {
        let entry = self.entries.entry(backend).or_default();
        entry.generation += 1;
        let changed = entry.available != available;
        entry.available = available;
        if changed {
            entry.cooldown_until = if available { None } else { cooldown_until };
        }
        changed
    }

    /// Cancellation is not a provider failure. `Some` reports whether availability changed;
    /// `None` leaves health and recovery authorization untouched.
    pub fn failed(
        &mut self,
        backend: ResourceId,
        kind: Option<ApiErrorKind>,
        cooldown_until: Option<Ts>,
    ) -> Option<bool> {
        (kind != Some(ApiErrorKind::Cancelled))
            .then(|| self.observe(backend, false, cooldown_until))
    }

    pub fn select(&mut self, backend: ResourceId, selection: u64) {
        self.entries.entry(backend).or_default().selected = selection;
    }

    pub fn order(&self, backends: &[ResourceId], sticky: bool) -> Vec<usize> {
        let mut seen = std::collections::BTreeSet::new();
        let mut order: Vec<_> =
            (0..backends.len()).filter(|&index| seen.insert(backends[index])).collect();
        if sticky && !order.is_empty() {
            let selected = |index: usize| {
                self.entries
                    .get(&backends[index])
                    .filter(|entry| entry.available)
                    .map_or(0, |entry| entry.selected)
            };
            let first = order
                .iter()
                .copied()
                .fold(0, |best, index| if selected(index) > selected(best) { index } else { best });
            order.retain(|&index| index != first);
            order.insert(0, first);
        }
        order
    }

    pub fn probe_generation(&self, backend: ResourceId) -> u64 {
        self.entries.get(&backend).map_or(0, |entry| entry.generation)
    }

    pub fn recovered(&mut self, backend: ResourceId, generation: u64) -> bool {
        if self.probe_generation(backend) != generation {
            return false;
        }
        self.observe(backend, true, None)
    }

    /// A backend recovers either on a successful probe or when its declared cooldown expires.
    /// `None` requires a probe. Repeated failure invalidates probes without extending cooldown.
    pub fn refresh(&mut self, priority: &[ResourceId], now: Ts) -> Vec<ResourceId> {
        let mut recovered = Vec::new();
        for &backend in priority {
            if self.entries.get(&backend).is_some_and(|entry| {
                !entry.available && entry.cooldown_until.is_some_and(|at| at <= now)
            }) {
                self.observe(backend, true, None);
                recovered.push(backend);
            }
        }
        recovered
    }

    pub fn candidates(&self, priority: &[ResourceId], sticky: bool) -> Vec<usize> {
        self.order(priority, sticky)
            .into_iter()
            .filter(|&index| self.is_available(priority[index]))
            .collect()
    }
}

#[derive(Debug)]
pub enum ChainEvent {
    Wake,
    Succeeded { attempt: u64 },
    Failed { attempt: u64, error: ProviderError, produced_output: bool },
    Cancel,
}

#[derive(Debug)]
enum Phase {
    Ready,
    Active { attempt: u64, attempts: Request, id: u32 },
    Waiting(Request),
    Finished,
}

#[derive(Debug)]
pub struct ChainRequest {
    entries: Vec<(usize, ResourceId, String)>,
    cursor: usize,
    next_attempt: u64,
    phase: Phase,
    policy: ChainPolicy,
    deadline: Option<Ts>,
    /// Failures since the last provider progress, including same-host diagnostic ownership.
    failures: Vec<ProviderError>,
}

impl ChainRequest {
    pub fn new(
        mut entries: Vec<(usize, ResourceId, String)>,
        policy: ChainPolicy,
        deadline: Option<Ts>,
        health: &FallbackPolicy,
    ) -> Self {
        let priority: Vec<_> = entries.iter().map(|(_, id, _)| *id).collect();
        let candidates = health.candidates(&priority, policy.sticky);
        let order =
            if candidates.is_empty() { health.order(&priority, policy.sticky) } else { candidates };
        entries = order.into_iter().map(|index| entries[index].clone()).collect();
        Self {
            entries,
            cursor: 0,
            next_attempt: 0,
            phase: Phase::Ready,
            policy,
            deadline,
            failures: Vec::new(),
        }
    }

    /// A live stream may recover repeatedly. Retain only the current run of failures.
    pub(super) fn reset_retries(&mut self) {
        if let Phase::Active { attempts, .. } = &mut self.phase {
            attempts.reset_retries();
            self.failures.clear();
        }
    }

    pub(super) fn last_failure(&self) -> Option<&ProviderError> {
        self.failures.last()
    }

    pub(super) fn will_attempt(&self, index: usize) -> bool {
        self.entries[self.cursor..].iter().any(|entry| entry.0 == index)
    }

    pub fn handle(&mut self, event: ChainEvent, now: Ts) -> Vec<FallbackChainEffect> {
        if matches!(self.phase, Phase::Finished) {
            return Vec::new();
        }
        if matches!(event, ChainEvent::Cancel) {
            let mut effects = self.cancel_active(now);
            self.phase = Phase::Finished;
            effects.push(FallbackChainEffect::Finished(Err(ApiError::cancelled(
                "fallback cancelled",
            )
            .into())));
            return effects;
        }
        if self.deadline.is_some_and(|deadline| now >= deadline) {
            let mut effects = self.cancel_active(now);
            self.phase = Phase::Finished;
            effects.push(FallbackChainEffect::Finished(Err(ApiError::timed_out(Timeout::Total)
                .into_final()
                .into())));
            return effects;
        }
        let phase = std::mem::replace(&mut self.phase, Phase::Finished);
        match (event, phase) {
            (ChainEvent::Wake, Phase::Ready) => self.launch(now),
            (ChainEvent::Wake, Phase::Waiting(attempts)) => self.retry(attempts, now),
            (
                ChainEvent::Succeeded { attempt },
                Phase::Active { attempt: active, mut attempts, id },
            ) if active == attempt => {
                attempts.succeeded(id, now);
                attempts.closed(id, now, &mut Vec::new());
                self.phase = Phase::Finished;
                vec![FallbackChainEffect::Finished(Ok(()))]
            }
            (
                ChainEvent::Failed { attempt, error, produced_output },
                Phase::Active { attempt: active, mut attempts, .. },
            ) if active == attempt => {
                let cancelled = error.api_kind() == Some(ApiErrorKind::Cancelled);
                self.failures.push(error.clone());
                if produced_output || cancelled {
                    self.phase = Phase::Finished;
                    return vec![FallbackChainEffect::Finished(Err(error.into_final()))];
                }
                let label = self.entries[self.cursor].2.clone();
                if let Retry::At(backoff) = attempts.attempt_failed(error.attempt_error(), now) {
                    let at = backoff.announce(&label, &error);
                    self.phase = Phase::Waiting(attempts);
                    return vec![FallbackChainEffect::WakeAt(at)];
                }
                self.cursor += 1;
                if let Some((_, _, next)) = self.entries.get(self.cursor) {
                    let subject = format!("{label}, falling back to {next}");
                    let attempt = u32::try_from(self.failures.len()).unwrap_or(u32::MAX);
                    lk_agents_core::request::retrying(
                        log::Level::Warn,
                        &subject,
                        attempt,
                        Duration::ZERO,
                        &error,
                    );
                }
                if self.cursor >= self.entries.len() {
                    self.phase = Phase::Finished;
                    let detail = self
                        .failures
                        .iter()
                        .enumerate()
                        .map(|(i, e)| format!("attempt {}: {}", i + 1, e.message()))
                        .collect::<Vec<_>>()
                        .join("; ");
                    return vec![FallbackChainEffect::Finished(Err(ApiError::connection(Some(
                        format!(
                            "all backends failed ({}): {detail}",
                            self.entries
                                .iter()
                                .map(|(_, _, label)| label.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    ))
                    .into_final()
                    .into()))];
                }
                self.phase = Phase::Ready;
                vec![FallbackChainEffect::WakeAt(now)]
            }
            (_, phase) => {
                self.phase = phase;
                Vec::new()
            }
        }
    }

    fn cancel_active(&mut self, now: Ts) -> Vec<FallbackChainEffect> {
        match &mut self.phase {
            Phase::Active { attempt, attempts, .. } => {
                attempts.cancel(now, &mut Vec::new());
                vec![FallbackChainEffect::Cancel { attempt: *attempt }]
            }
            Phase::Waiting(attempts) => {
                attempts.cancel(now, &mut Vec::new());
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn retry(&mut self, mut attempts: Request, now: Ts) -> Vec<FallbackChainEffect> {
        let mut steps = Vec::new();
        attempts.wake(now, None, &mut steps);
        let label = self.entries.get(self.cursor).map(|(_, _, label)| label.clone());
        if let Some(id) = steps.into_iter().find_map(|step| match step {
            Step::Launch(id) => Some(id),
            // no phase is timed here: a wake never fails an attempt
            Step::Retry(backoff) => {
                let error = backoff.error().clone();
                let _ = backoff.announce(label.as_deref().unwrap_or_default(), &error);
                None
            }
            _ => None,
        }) {
            self.launch_effect(attempts, id)
        } else {
            self.phase = Phase::Waiting(attempts);
            Vec::new()
        }
    }

    fn launch(&mut self, now: Ts) -> Vec<FallbackChainEffect> {
        let policy = Policy {
            connect_timeout: None,
            write_timeout: None,
            read_timeout: None,
            total_timeout: None,
            max_retry: self.policy.max_retry_per_backend,
            retry_interval: Duration::from_secs_f64(self.policy.retry_interval.unwrap_or(0.0)),
        };
        let mut steps = Vec::new();
        let mut attempts = Request::start(policy, now, &mut steps);
        attempts.constrain_deadline(self.deadline);
        for step in steps {
            if let Step::Launch(id) = step {
                return self.launch_effect(attempts, id);
            }
        }
        self.phase = Phase::Waiting(attempts);
        Vec::new()
    }

    fn launch_effect(&mut self, attempts: Request, id: u32) -> Vec<FallbackChainEffect> {
        let Some((index, backend, _)) = self.entries.get(self.cursor).cloned() else {
            self.phase = Phase::Finished;
            return vec![FallbackChainEffect::Finished(Err(ApiError::connection(Some(
                "all backends failed".into(),
            ))
            .into()))];
        };
        self.next_attempt += 1;
        let attempt = self.next_attempt;
        self.phase = Phase::Active { attempt, attempts, id };
        vec![FallbackChainEffect::Start { attempt, index, backend }]
    }
}

#[cfg(test)]
#[path = "machine_tests.rs"]
mod tests;
