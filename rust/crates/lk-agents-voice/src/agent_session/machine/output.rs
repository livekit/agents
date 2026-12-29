use crate::agent_session::effects::{AudioOp, Timer, VoiceEffect};
use crate::agent_session::machine::activity::scheduling::SpeechId;
use crate::agent_session::{Answer, Outputs, RequestId, VoiceDriver};
use lk_agents_abi::Ts;
use lk_agents_abi::resources::ResourceId;
use lk_agents_abi::voice::io::PlaybackSegment;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// How long a cut segment's sink has to report playback finished before its binding is released.
pub const UNREPORTED_CUT_GRACE: Duration = Duration::from_secs(5);
/// Told when [`UNREPORTED_CUT_GRACE`] ran out.
const UNREPORTED_CUT: &str = "the audio output did not report playback finished within 5 s of \
                              being cleared; the session may have been stuck (unable to speak) \
                              during that time";

// A binding goes reserve -> activate -> settle/release; pending cleanup retains the same binding.
// A segment takes the session's current outputs at activation and keeps them until it settles.

#[derive(Debug, Clone)]
pub struct SegmentBinding {
    /// Numbered at activation, 0 until then.
    pub segment: PlaybackSegment,
    pub outputs: Outputs,
}

impl SegmentBinding {
    fn new(segment: u64, outputs: &Outputs) -> Self {
        let attachment = outputs.audio.as_ref().map_or(0, |a| a.id.0);
        SegmentBinding {
            segment: PlaybackSegment { attachment, segment },
            outputs: outputs.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OutputBindingError {
    #[error("output binding capacity is occupied by unsettled segments")]
    Capacity,
    #[error("the speech already owns an output binding")]
    AlreadyBound,
    #[error("the output binding could not be activated")]
    ActivationUnavailable,
    #[error("the output binding reply was lost")]
    ReplyLost,
}

/// Generation requests and cleanup facts for one output binding.
#[derive(Debug)]
pub enum OutputBindingEvent {
    BindRequested {
        call: RequestId,
        speech: SpeechId,
    },
    ActivationRequested {
        call: RequestId,
        binding: RequestId,
        speech: SpeechId,
    },
    ReleaseRequested {
        binding: RequestId,
        speech: SpeechId,
    },
    /// Physical cleanup is still outstanding. Retain the lease until matched settlement, or
    /// [`UNREPORTED_CUT_GRACE`] at most.
    CleanupPending {
        binding: RequestId,
        speech: SpeechId,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BindingPhase {
    Reserved,
    Active,
}

impl BindingPhase {
    fn is_active(self) -> bool {
        !matches!(self, Self::Reserved)
    }
}

struct Bound {
    speech: SpeechId,
    binding: SegmentBinding,
    phase: BindingPhase,
}

#[derive(Default)]
pub(crate) struct OutputBindings {
    next: u64,
    bound: BTreeMap<RequestId, Bound>,
    audio: BTreeSet<ResourceId>,
    text: BTreeSet<ResourceId>,
}

impl OutputBindings {
    fn bind(
        &mut self,
        request: RequestId,
        speech: SpeechId,
        current: bool,
        outputs: &Outputs,
    ) -> Result<SegmentBinding, OutputBindingError> {
        // Two generations at most bind ahead of their turn; unsettled cleanup takes the same slots,
        // so a silent transport cannot accumulate retired bindings. The current speech always
        // binds: those ahead of their turn wait for it.
        if !current && self.bound.len() >= 2 {
            return Err(OutputBindingError::Capacity);
        }
        if self.bound.values().any(|b| b.speech == speech) || self.bound.contains_key(&request) {
            return Err(OutputBindingError::AlreadyBound);
        }
        let binding = SegmentBinding::new(0, outputs);
        self.bound.insert(
            request,
            Bound { speech, binding: binding.clone(), phase: BindingPhase::Reserved },
        );
        Ok(binding)
    }

    /// Every output a binding names, so its resource outlives the binding.
    pub(crate) fn held(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.bound.values().flat_map(|b| b.binding.outputs.ids())
    }

    /// A speech not yet activated will take the session's current outputs.
    pub(crate) fn speech_outputs(&self, speech: SpeechId) -> Option<&Outputs> {
        self.bound
            .values()
            .find(|b| b.speech == speech && b.phase.is_active())
            .map(|b| &b.binding.outputs)
    }

    /// The captured selection becomes a physical sink only after activation.
    pub(crate) fn active_speech_audio(&self, speech: SpeechId) -> Option<ResourceId> {
        self.bound
            .values()
            .find(|bound| bound.speech == speech && bound.phase.is_active())
            .filter(|bound| bound.binding.outputs.audio_enabled)
            .and_then(|bound| bound.binding.outputs.audio.as_ref())
            .map(|output| output.id)
    }

    pub(crate) fn active_audio(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.audio.iter().copied()
    }

    /// An output stays attached while an activated segment plays on it. A segment not yet
    /// activated holds nothing: it takes the current outputs at its activation.
    #[must_use]
    fn retire(&mut self, selected: &Outputs) -> Vec<AudioOp> {
        let mut operations = Vec::new();
        let held: BTreeSet<_> = self
            .bound
            .values()
            .filter(|b| b.phase.is_active())
            .flat_map(|b| b.binding.outputs.ids())
            .collect();
        let audio = selected.audio.as_ref().filter(|_| selected.audio_enabled).map(|r| r.id);
        let text = selected
            .transcription
            .as_ref()
            .filter(|_| selected.transcription_enabled)
            .map(|r| r.id);
        let old_audio: Vec<_> = self
            .audio
            .iter()
            .copied()
            .filter(|id| Some(*id) != audio && !held.contains(id))
            .collect();
        let old_text: Vec<_> = self
            .text
            .iter()
            .copied()
            .filter(|id| Some(*id) != text && !held.contains(id))
            .collect();
        for id in old_audio {
            self.audio.remove(&id);
            operations.push(AudioOp::SetAudioOutput {
                previous: Some(id),
                next: None,
                enabled: false,
            });
        }
        for id in old_text {
            self.text.remove(&id);
            operations.push(AudioOp::SetTranscriptionOutput {
                previous: Some(id),
                next: None,
                enabled: false,
            });
        }
        operations
    }

    /// The first activation re-targets the binding to `current`: outputs replaced since it was
    /// bound apply to this segment, which has played nothing yet.
    fn activate(
        &mut self,
        request: RequestId,
        speech: SpeechId,
        current: &Outputs,
    ) -> Option<(SegmentBinding, Vec<AudioOp>)> {
        let mut operations = Vec::new();
        if self.bound.iter().any(|(id, b)| *id != request && b.phase.is_active()) {
            return None;
        }
        let bound = self.bound.get_mut(&request).filter(|b| b.speech == speech)?;
        if bound.phase.is_active() {
            return Some((bound.binding.clone(), operations));
        }
        // Not at the bind: a sink takes ascending numbers, and a speech bound ahead of the one it
        // follows plays after it.
        self.next = self.next.checked_add(1)?;
        bound.phase = BindingPhase::Active;
        bound.binding = SegmentBinding::new(self.next, current);
        let outputs = &bound.binding.outputs;
        if let Some(audio) = outputs.audio.as_ref().filter(|_| outputs.audio_enabled)
            && self.audio.insert(audio.id)
        {
            operations.push(AudioOp::SetAudioOutput {
                previous: None,
                next: Some(audio.id),
                enabled: true,
            });
        }
        if let Some(text) = outputs.transcription.as_ref().filter(|_| outputs.transcription_enabled)
            && self.text.insert(text.id)
        {
            operations.push(AudioOp::SetTranscriptionOutput {
                previous: None,
                next: Some(text.id),
                enabled: true,
            });
        }
        Some((bound.binding.clone(), operations))
    }
}

impl VoiceDriver {
    pub(crate) fn on_output_binding(&mut self, now: Ts, event: OutputBindingEvent) {
        match event {
            OutputBindingEvent::BindRequested { call, speech } => self.bind_output(call, speech),
            OutputBindingEvent::ActivationRequested { call, binding, speech } => {
                self.activate_output(call, binding, speech)
            }
            OutputBindingEvent::ReleaseRequested { binding, speech } => {
                self.release_output(binding, speech)
            }
            OutputBindingEvent::CleanupPending { binding, speech } => {
                self.output_unsettled(now, binding, speech)
            }
        }
    }

    /// Attach recorder observations to every admitted playback destination.
    pub fn active_audio_outputs(&self) -> impl Iterator<Item = ResourceId> + '_ {
        self.session.output_bindings.active_audio()
    }

    fn bind_output(&mut self, call: RequestId, speech: SpeechId) {
        let live =
            !self.session.closing_past_edge() && self.activity.speech_can_bind_output(speech);
        let binding = if live {
            let current = self.activity.speech_can_activate_output(speech);
            self.session
                .output_bindings
                .bind(call, speech, current, &self.session.outputs)
                .map(Some)
        } else {
            Ok(None)
        };
        if let Err(reason) = &binding {
            self.record_trace(crate::trace::Step::Playout(
                crate::trace::PlayoutStep::OutputRefused { speech, reason: *reason },
            ));
        }
        self.answer(Some(call), Answer::OutputBinding(binding));
    }

    fn activate_output(&mut self, call: RequestId, binding: RequestId, speech: SpeechId) {
        let live =
            !self.session.closing_past_edge() && self.activity.speech_can_activate_output(speech);
        let activated = if live {
            self.session.output_bindings.activate(binding, speech, &self.session.outputs)
        } else {
            None
        };
        let activated = activated.map(|(binding, operations)| {
            for operation in operations {
                self.record_effect(VoiceEffect::Audio(operation));
            }
            binding
        });
        let result = if live && activated.is_none() {
            let reason = OutputBindingError::ActivationUnavailable;
            self.record_trace(crate::trace::Step::Playout(
                crate::trace::PlayoutStep::OutputRefused { speech, reason },
            ));
            Err(reason)
        } else {
            Ok(activated)
        };
        self.answer(Some(call), Answer::OutputActivation(result));
    }

    fn release_output(&mut self, request: RequestId, speech: SpeechId) {
        if self.session.output_bindings.bound.get(&request).is_some_and(|b| b.speech == speech) {
            self.release_paused_speech(speech);
            self.session.output_bindings.bound.remove(&request);
            self.clear_deadline_if_set(Timer::OutputSettlement(request));
            self.retire_outputs();
        }
    }

    fn output_unsettled(&mut self, now: Ts, request: RequestId, speech: SpeechId) {
        let Some(bound) =
            self.session.output_bindings.bound.get(&request).filter(|b| b.speech == speech)
        else {
            return;
        };
        // The lease stays in its phase: neither activate a reserved binding nor retire an active one.
        let diagnostic =
            crate::events::DiagnosticEvent::warning(crate::events::diagnostics::OUTPUT_UNSETTLED)
                .with("attachment", bound.binding.segment.attachment.to_string())
                .with("segment", bound.binding.segment.segment.to_string());
        self.publish_event(crate::events::SessionEvent::Diagnostic(diagnostic));
        let timer = Timer::OutputSettlement(request);
        if self.deadline(timer).is_none() {
            self.set_deadline(timer, now.saturating_add(UNREPORTED_CUT_GRACE));
        }
    }

    /// The sink never reported the cut segment: it is settled where the sink last reported, the
    /// session is told, and the output goes to the next speech. A report after this is stale.
    pub(crate) fn output_settlement_overdue(&mut self, now: Ts, request: RequestId) {
        let Some(bound) = self.session.output_bindings.bound.get(&request) else { return };
        let (speech, segment) = (bound.speech, bound.binding.segment);
        let outputs = &bound.binding.outputs;
        let output = outputs.audio.as_ref().filter(|_| outputs.audio_enabled);
        let label = output.map_or_else(String::new, |output| output.label.clone());
        if let Some(output) = output.map(|output| output.id) {
            self.record_effect(VoiceEffect::Audio(AudioOp::SettleUnreported { output, segment }));
        }
        let diagnostic = crate::events::DiagnosticEvent::error(UNREPORTED_CUT)
            .with("audio_output", label)
            .with("attachment", segment.attachment.to_string())
            .with("segment", segment.segment.to_string());
        self.publish_event(crate::events::SessionEvent::Diagnostic(diagnostic));
        let error =
            lk_agents_abi::errors::ProviderError::Local(lk_agents_abi::errors::ApiError::new(
                lk_agents_abi::errors::ErrorKind::Connection,
                UNREPORTED_CUT,
            ));
        let source = crate::events::ErrorSource::AudioOutput;
        self.report_error(now, source, true, error, Some(speech));
        self.release_output(request, speech);
    }

    pub(crate) fn retire_outputs(&mut self) {
        for operation in self.session.output_bindings.retire(&self.session.outputs) {
            self.record_effect(VoiceEffect::Audio(operation));
        }
    }

    pub(crate) fn speech_outputs(&self, speech: SpeechId) -> &Outputs {
        self.session.output_bindings.speech_outputs(speech).unwrap_or(&self.session.outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lk_agents_abi::resources::AudioOutputRef;
    use lk_agents_abi::voice::io::AudioOutputCapabilities;

    fn outputs(id: u64, pause: bool) -> Outputs {
        Outputs::new(
            Some(AudioOutputRef {
                id: ResourceId(id),
                label: "speaker".into(),
                capabilities: AudioOutputCapabilities { pause },
            }),
            None,
        )
    }

    /// A cut segment bound and activated on output 1, its cleanup pending from `Ts::ZERO`.
    fn unsettled_cut() -> (VoiceDriver, RequestId, SpeechId) {
        let mut driver = crate::agent_session::tests::driver();
        driver.journalled = true;
        let (speech, request) = (SpeechId(7), RequestId(3));
        let original = outputs(1, true);
        driver.session.output_bindings.bind(request, speech, true, &original).unwrap();
        driver.session.output_bindings.activate(request, speech, &original).unwrap();
        driver.session.outputs = outputs(2, false);
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::CleanupPending { binding: request, speech },
        );
        driver.settle_step();
        (driver, request, speech)
    }

    fn at(after: Duration) -> crate::agent_session::Now {
        crate::agent_session::Now {
            at: Ts::ZERO.saturating_add(after),
            wall: std::time::UNIX_EPOCH,
        }
    }

    fn told(effects: &[VoiceEffect]) -> Vec<&crate::events::ErrorEvent> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                VoiceEffect::Emit(crate::events::SessionEvent::Error(error)) => Some(&**error),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn an_unreported_cut_is_settled_and_released_at_its_grace() {
        let (mut driver, request, speech) = unsettled_cut();
        let timer = Timer::OutputSettlement(request);
        assert_eq!(driver.deadline(timer), Some(Ts::ZERO.saturating_add(UNREPORTED_CUT_GRACE)));
        let early = driver.handle(None, at(UNREPORTED_CUT_GRACE - Duration::from_millis(1)));
        assert!(told(&early).is_empty());
        assert!(driver.session.output_bindings.speech_outputs(speech).is_some(), "still held");

        let effects = driver.handle(None, at(UNREPORTED_CUT_GRACE));
        let segment = PlaybackSegment { attachment: 1, segment: 1 };
        let settled = effects.iter().position(|effect| {
            matches!(effect, VoiceEffect::Audio(AudioOp::SettleUnreported { output: ResourceId(1), segment: s }) if *s == segment)
        });
        let retired = effects.iter().position(|effect| {
            matches!(
                effect,
                VoiceEffect::Audio(AudioOp::SetAudioOutput {
                    previous: Some(ResourceId(1)),
                    next: None,
                    ..
                })
            )
        });
        assert!(settled.expect("settled") < retired.expect("the output is released"));
        let errors = told(&effects);
        let [error] = errors.as_slice() else { panic!("one error: {effects:?}") };
        assert_eq!(error.source, crate::events::ErrorSource::AudioOutput);
        assert!(error.recoverable);
        assert_eq!(error.speech, Some(speech));
        assert!(error.error.to_string().contains("within 5 s of being cleared"), "{}", error.error);
        assert_eq!(driver.session.output_bindings.held().count(), 0);
        assert_eq!(driver.deadline(timer), None);

        // The sink's report, after all: its binding is gone, nothing is told or settled again.
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::ReleaseRequested { binding: request, speech },
        );
        let late = driver.handle(None, at(UNREPORTED_CUT_GRACE * 2));
        assert!(told(&late).is_empty());
        assert!(!late.iter().any(|effect| matches!(effect, VoiceEffect::Audio(_))), "{late:?}");
    }

    #[test]
    fn a_report_within_the_grace_cancels_it() {
        let (mut driver, request, speech) = unsettled_cut();
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::ReleaseRequested { binding: request, speech },
        );
        assert_eq!(driver.deadline(Timer::OutputSettlement(request)), None);
        let effects = driver.handle(None, at(UNREPORTED_CUT_GRACE));
        assert!(told(&effects).is_empty());
        assert!(
            !effects.iter().any(|effect| matches!(
                effect,
                VoiceEffect::Audio(AudioOp::SettleUnreported { .. })
            ))
        );
    }

    #[test]
    fn cleanup_retains_the_lease_until_its_correlated_release() {
        let mut driver = crate::agent_session::tests::driver();
        let speech = SpeechId(7);
        let request = RequestId(3);
        let original = outputs(1, true);
        driver.session.output_bindings.bind(request, speech, true, &original).unwrap();
        driver.session.output_bindings.activate(request, speech, &original).unwrap();
        driver.session.outputs = outputs(2, false);
        driver.take_outbox();
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::CleanupPending { binding: request, speech },
        );
        driver.retire_outputs();
        assert_eq!(driver.session.output_bindings.speech_outputs(speech), Some(&original));
        assert_eq!(driver.session.output_bindings.held().collect::<Vec<_>>(), [ResourceId(1)]);
        assert!(!driver.take_outbox().iter().any(|item| matches!(
            item,
            VoiceEffect::Audio(AudioOp::SetAudioOutput { previous: Some(_), .. })
        )));
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::ReleaseRequested { binding: request, speech: SpeechId(8) },
        );
        assert!(driver.session.output_bindings.speech_outputs(speech).is_some());
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::ReleaseRequested { binding: request, speech },
        );
        assert_eq!(driver.session.output_bindings.held().count(), 0);
        assert!(matches!(
            driver.take_outbox().as_slice(),
            [VoiceEffect::Audio(AudioOp::SetAudioOutput {
                previous: Some(ResourceId(1)),
                next: None,
                ..
            })]
        ));
        driver.on_output_binding(
            Ts::ZERO,
            OutputBindingEvent::ReleaseRequested { binding: request, speech },
        );
        assert!(driver.take_outbox().is_empty(), "duplicate release cannot repeat retirement");
    }

    #[test]
    fn unsettled_bindings_refuse_capacity() {
        let mut bindings = OutputBindings::default();
        bindings.bind(RequestId(1), SpeechId(1), false, &outputs(1, true)).unwrap();
        bindings.bind(RequestId(2), SpeechId(2), false, &outputs(2, false)).unwrap();
        assert!(matches!(
            bindings.bind(RequestId(3), SpeechId(3), false, &outputs(3, false)),
            Err(OutputBindingError::Capacity)
        ));
        bindings.bound.remove(&RequestId(1));
        assert!(bindings.bind(RequestId(3), SpeechId(3), false, &outputs(3, false)).is_ok());
    }

    // Catches: a segment numbered at its bind; a sink refuses a number below one it has played.
    #[test]
    fn segments_are_numbered_in_the_order_they_activate() {
        let output = outputs(1, true);
        let mut bindings = OutputBindings::default();
        let (ahead, current) = (RequestId(1), RequestId(2));
        bindings.bind(ahead, SpeechId(2), false, &output).unwrap();
        bindings.bind(current, SpeechId(1), true, &output).unwrap();
        let (first, _) = bindings.activate(current, SpeechId(1), &output).unwrap();
        bindings.bound.remove(&current);
        let (second, _) = bindings.activate(ahead, SpeechId(2), &output).unwrap();
        assert!(first.segment.segment < second.segment.segment);
    }

    #[test]
    fn the_current_speech_binds_past_those_ahead_of_their_turn() {
        let output = outputs(1, true);
        let mut bindings = OutputBindings::default();
        bindings.bind(RequestId(1), SpeechId(2), false, &output).unwrap();
        bindings.bind(RequestId(2), SpeechId(3), false, &output).unwrap();
        assert!(bindings.bind(RequestId(3), SpeechId(1), true, &output).is_ok());
    }

    #[test]
    fn selecting_a_destination_keeps_the_current_segments_controls_and_cleanup() {
        let original = outputs(1, true);
        let replacement = outputs(2, false);
        let speech = SpeechId(7);
        let request = RequestId(3);
        let mut bindings = OutputBindings::default();
        let grant = bindings.bind(request, speech, true, &original).unwrap();
        assert!(bindings.activate(request, speech, &original).is_some());
        assert!(
            bindings.retire(&replacement).is_empty(),
            "selection cannot detach a playing segment"
        );
        assert_eq!(bindings.speech_outputs(speech), Some(&original));
        assert!(bindings.speech_outputs(speech).unwrap().pause_facts().0.pause);
        assert_eq!(bindings.held().collect::<Vec<_>>(), [ResourceId(1)]);
        assert_eq!(grant.segment.attachment, 1);
        bindings.bound.remove(&request);
        assert!(matches!(
            bindings.retire(&replacement).as_slice(),
            [AudioOp::SetAudioOutput { previous: Some(ResourceId(1)), next: None, .. }]
        ));
    }

    #[test]
    fn reattaching_the_same_object_uses_a_new_binding_after_the_old_segment_settles() {
        let original = outputs(1, true);
        let replacement = outputs(2, true);
        let mut bindings = OutputBindings::default();
        let speech = SpeechId(7);
        bindings.bind(RequestId(1), speech, false, &original).unwrap();
        let (first, _) = bindings.activate(RequestId(1), speech, &original).unwrap();
        assert!(bindings.retire(&replacement).is_empty());
        assert!(bindings.bind(RequestId(2), speech, false, &replacement).is_err());
        bindings.bound.remove(&RequestId(1));
        let mut operations = bindings.retire(&replacement);
        bindings.bind(RequestId(2), speech, false, &replacement).unwrap();
        let (second, activation) = bindings.activate(RequestId(2), speech, &replacement).unwrap();
        operations.extend(activation);
        assert_ne!(first.segment, second.segment);
        assert!(matches!(
            operations.as_slice(),
            [
                AudioOp::SetAudioOutput { previous: Some(ResourceId(1)), next: None, .. },
                AudioOp::SetAudioOutput { previous: None, next: Some(ResourceId(2)), .. },
            ]
        ));
    }

    #[test]
    fn a_segment_activated_after_a_replacement_plays_on_the_replacement() {
        let original = outputs(1, true);
        let replacement = Outputs::new(None, None);
        let mut bindings = OutputBindings::default();
        bindings.bind(RequestId(1), SpeechId(1), false, &original).unwrap();
        assert!(bindings.activate(RequestId(1), SpeechId(1), &original).is_some());
        bindings.bound.remove(&RequestId(1));
        // Synthesized ahead of authorization, reserved but not activated.
        bindings.bind(RequestId(2), SpeechId(2), false, &original).unwrap();
        assert!(matches!(
            bindings.retire(&replacement).as_slice(),
            [AudioOp::SetAudioOutput { previous: Some(ResourceId(1)), next: None, .. }]
        ));
        let (activated, operations) =
            bindings.activate(RequestId(2), SpeechId(2), &replacement).unwrap();
        assert!(activated.outputs.audio.is_none());
        assert_eq!(activated.segment.attachment, 0);
        assert!(operations.is_empty());
    }
}
