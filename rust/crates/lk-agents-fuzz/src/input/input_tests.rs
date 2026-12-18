use super::*;

#[test]
fn candidates_replay_and_do_not_invent_resources_or_overrides() {
    let record = Recording::default();
    let mut rng = Rng::with_seed(73);
    let mut replay = Rng::with_seed(73);
    let mut knobs = std::collections::BTreeSet::new();
    for _ in 0..200 {
        let inputs = Input::available(&mut Sampler::new(&record, &mut rng));
        assert_eq!(inputs, Input::available(&mut Sampler::new(&record, &mut replay)));
        assert!(!inputs.iter().any(|input| matches!(
            input,
            Input::LlmText { .. }
                | Input::VoiceTask { .. }
                | Input::ReleaseOverride { .. }
                | Input::PlayoutProgressed { .. }
                | Input::AwaitAnswer { .. }
                | Input::AwaitSpeech { .. }
                | Input::AwaitExit {}
                | Input::Release {}
                | Input::Settle {}
        )));
        for input in inputs {
            if let Input::Configure { knob, ms, words, .. } = input {
                knobs.insert(format!("{knob:?}"));
                match knob {
                    Knob::MinEndpointing => assert!([0, 1, 499, 500, 501].contains(&ms.0)),
                    Knob::MaxEndpointing => assert!([0, 1, 2_999, 3_000, 3_001].contains(&ms.0)),
                    Knob::UserAway => assert!([0, 1, 14_999, 15_000, 15_001].contains(&ms.0)),
                    _ => assert_eq!(ms.0, 0),
                }
                if !matches!(
                    knob,
                    Knob::MinInterruptionWords | Knob::MaxToolSteps | Knob::UserTurnMaxWords
                ) {
                    assert_eq!(words.0, 0);
                }
            }
        }
    }
    assert_eq!(knobs.len(), 9);
}

#[test]
fn dtmf_sampling_reaches_the_full_protocol_alphabet_and_a_malformed_key() {
    use lk_agents_abi::voice::workflows::dtmf::DtmfEvent;
    use lk_agents_voice::workflows::machine::dtmf::dtmf_event_to_code;
    let record = Recording::default();
    let mut rng = Rng::with_seed(31);
    let mut sampler = Sampler::new(&record, &mut rng);
    let mut codes = std::collections::BTreeSet::new();
    let mut malformed = false;
    for _ in 0..1_024 {
        let key = DtmfKey::make(&mut sampler).unwrap();
        match key.digit().parse::<DtmfEvent>() {
            Ok(event) => {
                codes.insert(dtmf_event_to_code(event));
            }
            Err(_) => {
                assert_eq!(key, DtmfKey::Unknown);
                malformed = true;
            }
        }
    }
    assert_eq!(codes, (0..16).collect());
    assert!(malformed);
}

#[test]
fn override_indices_follow_the_layers_the_host_actually_holds() {
    use crate::drive::{Run, Setup, simulate};
    simulate(async {
        let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
        for _ in 0..2 {
            run.apply(&Input::Override {
                knob: Knob::MinEndpointing,
                mode: TurnMode::Default,
                ms: Millis(500),
            })
            .await;
        }
        let mut rng = Rng::with_seed(5);
        for num_layers in [2, 1] {
            for _ in 0..20 {
                let index =
                    sampling::override_index(&mut Sampler::new(&run.record, &mut rng)).unwrap();
                assert!(index.0 < num_layers);
            }
            run.apply(&Input::ReleaseOverride { nth: Count(0) }).await;
        }
        assert!(sampling::override_index(&mut Sampler::new(&run.record, &mut rng)).is_none());
        let outcome = crate::drive::finish(run, Default::default()).await;
        assert!(outcome.ok(), "{:#?}", outcome.failures);
    });
}

#[test]
fn playout_progress_uses_elapsed_time_and_does_not_report_the_same_audio_twice() {
    use crate::drive::{Run, Setup, simulate};
    simulate(async {
        let mut run = Run::start(&Setup::default(), 0, Default::default()).await;
        run.apply(&Input::Say {
            text: AgentText("One, two, three, four, five, six, seven, eight, nine, ten.".into()),
            input: SayInput::Words,
            allow: None,
            to_ctx: true,
        })
        .await;
        run.apply(&Input::Advance { ms: Millis(100) }).await;
        let segment = Ref::new(0);
        run.apply(&Input::PlayoutStarted { segment }).await;
        let mut rng = Rng::with_seed(5);
        assert!(
            sampling::playout_progress(&mut Sampler::new(&run.record, &mut rng), segment).is_none()
        );
        for _ in 0..2 {
            run.apply(&Input::Advance { ms: Millis(50) }).await;
            let ms = sampling::playout_progress(&mut Sampler::new(&run.record, &mut rng), segment)
                .expect("received audio has played");
            assert_eq!(ms, Millis(50));
            run.apply(&Input::PlayoutProgressed { segment, ms }).await;
            assert!(run.record.applied().last().unwrap().accepted);
            assert!(
                sampling::playout_progress(&mut Sampler::new(&run.record, &mut rng), segment)
                    .is_none()
            );
        }
        let outcome = crate::drive::finish(run, Default::default()).await;
        assert!(outcome.ok(), "{:#?}", outcome.failures);
    });
}
