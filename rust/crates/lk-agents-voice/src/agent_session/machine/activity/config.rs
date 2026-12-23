//! The driver's option layers and their resolved answer, with what an attached mode requires.

use std::time::Duration;

use crate::agent_session::options::{AgentSessionOptions, ConfigStack, OverrideLayer, SessionLegs};

/// The driver's configuration layers and their resolved answer. `effective` is only written by
/// `resolve`; a change reports what moved as a [`ConfigDiff`].
#[derive(Debug, Clone, PartialEq)]
pub struct DriverConfig {
    pub stack: ConfigStack,
    pub legs: SessionLegs,
    /// What an attached AMD run requires, over every layer of the stack: a host
    /// `override_options` entered while it runs does not undo it.
    required: Option<AgentSessionOptions>,
    pub(super) effective: AgentSessionOptions,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfigDiff {
    /// The endpointing leaves changed: replace the model.
    pub endpointing: Option<crate::turn::EndpointingOptions>,
    pub turn_detection_mode: Option<crate::audio_recognition::TurnDetectionMode>,
    /// `timers.aec_warmup` changed.
    pub aec_warmup: Option<Option<Duration>>,
    pub push_to_talk: Option<bool>,
}

impl DriverConfig {
    pub fn effective(&self) -> &AgentSessionOptions {
        &self.effective
    }

    pub fn refine_turn_detection(&mut self, owner: crate::audio_recognition::TurnDetectionMode) {
        self.effective.turn.owner = Some(owner);
    }

    pub fn new(stack: ConfigStack, legs: SessionLegs) -> Self {
        let effective = stack.resolve(&legs);
        DriverConfig { stack, legs, required: None, effective }
    }

    /// The stack's answer with the requirement laid over it.
    fn resolved(&self) -> AgentSessionOptions {
        let mut cfg = self.stack.resolve(&self.legs);
        if let Some(required) = &self.required {
            cfg.merge(required);
        }
        cfg
    }

    /// Before `start()`: no machine exists yet to tell.
    pub fn edit(&mut self, f: impl FnOnce(&mut AgentSessionOptions, &mut SessionLegs)) {
        f(&mut self.stack.session, &mut self.legs);
        self.effective = self.resolved();
    }

    /// Set or clear what an attached mode requires, re-resolved. Cleared, the layers decide
    /// again.
    pub fn require(&mut self, required: Option<AgentSessionOptions>) -> ConfigDiff {
        self.required = required;
        self.resolve()
    }

    /// Whether the application set `aec_warmup_duration` (on the session or the agent).
    pub fn aec_warmup_given(&self) -> bool {
        self.stack.session.timers.aec_warmup.is_given()
            || self.stack.agent.as_ref().is_some_and(|a| a.timers.aec_warmup.is_given())
    }

    /// Merged into the session layer, re-resolved.
    pub fn configure(&mut self, update: &AgentSessionOptions) -> ConfigDiff {
        self.stack.session.merge(update);
        self.resolve()
    }

    /// An `override_options` layer laid on top, re-resolved.
    pub fn push_override(&mut self, layer: OverrideLayer) -> ConfigDiff {
        self.stack.overrides.push(layer);
        self.resolve()
    }

    /// The layer `id` taken out wherever it sits, re-resolved; an unknown id changes nothing.
    pub fn release_override(&mut self, id: u64) -> ConfigDiff {
        self.stack.overrides.retain(|layer| layer.id != id);
        self.resolve()
    }

    /// The agent layer, replaced whole, re-resolved.
    pub fn set_agent(&mut self, agent: AgentSessionOptions) -> ConfigDiff {
        self.stack.agent = Some(agent);
        self.resolve()
    }

    fn resolve(&mut self) -> ConfigDiff {
        let next = self.resolved();
        let diff = ConfigDiff {
            endpointing: (next.turn.endpointing != self.effective.turn.endpointing)
                .then_some(next.turn.endpointing),
            turn_detection_mode: (next.turn.owner() != self.effective.turn.owner())
                .then_some(next.turn.owner()),
            aec_warmup: (next.timers.aec_warmup() != self.effective.timers.aec_warmup())
                .then_some(next.timers.aec_warmup()),
            push_to_talk: (next.turn.push_to_talk() != self.effective.turn.push_to_talk())
                .then_some(next.turn.push_to_talk()),
        };
        self.effective = next;
        diff
    }
}
