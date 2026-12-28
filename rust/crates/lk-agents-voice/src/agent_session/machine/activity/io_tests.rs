use super::*;
use crate::agent_session::Now;
use crate::agent_session::machine::driver::VoiceEvent;
use lk_agents_abi::errors::{ApiError, ErrorKind, ProviderError};
use lk_agents_abi::resources::SttRef;

/// A recogniser set while a failed one waits to reopen is opened once.
#[test]
fn a_recogniser_set_before_the_reopen_is_due_opens_once() {
    let mut driver = crate::agent_session::tests::driver();
    let at = |ms: u64| Now { at: Ts::from_nanos(ms * 1_000_000), wall: std::time::UNIX_EPOCH };
    let stt = |instance| SttRef {
        id: ResourceId(instance as u64),
        provider: lk_agents_abi::ProviderId::of_label("stt"),
        capabilities: Default::default(),
        instance,
    };
    driver.reopen_legs(Maybe::Given(Some(stt(1))), Maybe::NotGiven);
    let refused = ProviderError::Local(ApiError::new(ErrorKind::Server, "refused"));
    let opened = VoiceEvent::StreamOpened {
        open: driver.input.stt_open,
        leg: StreamKind::Stt,
        outcome: Err(refused),
    };
    driver.handle(Some(opened), at(0));
    driver.reopen_legs(Maybe::Given(Some(stt(2))), Maybe::NotGiven);
    driver.take_outbox();
    // the second recogniser is still opening when the first one's reopen would be due
    let effects = driver.handle(None, at(600));
    assert!(!effects.iter().any(|effect| matches!(effect, VoiceEffect::OpenSttStream { .. })));
}
