use super::*;
use crate::{
    drive::{Ending, RoomLegs, simulate},
    record::Answer,
};
use lk_agents_voice::workflows::machine::dtmf::DtmfOutcome;

#[test]
fn named_keypad_workflows_return_exactly_the_requested_sequence() {
    for entry in DTMF_ENTRIES {
        simulate(async {
            let setup = Setup {
                room_legs: Some(RoomLegs { pre_connect: None }),
                tts: false,
                ..Setup::default()
            };
            let mut talk = Talk::start(setup, 0, 500, Dials::conversation(), Policy::Arrival).await;
            talk.host.during = 0;
            talk.host.speaking = 0;
            talk.host.tool_calls = 0;
            talk.providers.llm_fails = 0;
            talk.enter_keypad(entry)
                .await
                .unwrap_or_else(|_| panic!("{:?} must progress", entry.keys));
            let expected = entry.keys.iter().map(|key| key.digit()).collect::<Vec<_>>().join(" ");
            let host = talk.run.record.host_view();
            let returned: Vec<_> = host
                .api_calls()
                .iter()
                .filter_map(|call| match call.returned() {
                    Some((_, Answer::Dtmf(DtmfOutcome::Complete(result)))) => {
                        Some(result.user_input.clone())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                returned,
                [expected],
                "{:?} has a fixed, workflow-defined length",
                entry.keys
            );
            let presses: Vec<_> = talk
                .run
                .record
                .applied()
                .iter()
                .filter(|a| matches!(a.input, Input::Dtmf { input: DtmfInput::Digit, .. }))
                .collect();
            assert!(presses.iter().all(|a| a.accepted));
            assert!(presses.windows(2).all(|pair| pair[1].at.at_ms - pair[0].at.at_ms >= 250));
            let outcome = crate::drive::finish(talk.run, talk.outcome).await;
            assert!(outcome.ok(), "{:?}: {:#?}", entry.keys, outcome.failures);
            assert!(matches!(outcome.ending, Ending::Completed));
        });
    }
}
