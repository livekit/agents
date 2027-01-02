use fastrand::Rng;

use super::sample_setup;
use crate::{
    drive::{PreConnect, RealtimeSetup, Setup, StorageSetup},
    fakes::SttSpeech,
    input::TurnMode,
};

/// The session of a real call: sampled as any other, then without what no working voice agent
/// has. It has a voice, the session ends the person's turns, and its storage and connections work.
pub fn real_call_setup(seed: u64) -> Setup {
    let mut rng = Rng::with_seed(seed);
    let mut setup = sample_setup(&mut rng);
    setup.tts = true;
    setup.stt |= setup.realtime.is_none();
    // most sessions run a detector; one that does not has a recogniser that detects speech
    setup.vad |= rng.u8(0..100) < 80;
    if !setup.vad {
        setup.stt_speech = SttSpeech { provider_vad: true, ..setup.stt_speech };
    }
    setup.push_to_talk = false;
    let stt_ends_turns = setup.stt && setup.stt_speech.provider_vad;
    if setup.turn == TurnMode::Manual || (setup.turn == TurnMode::Stt && !stt_ends_turns) {
        setup.turn = TurnMode::Default;
    }
    if let Some(realtime) = setup.realtime.as_mut() {
        *realtime = RealtimeSetup {
            // the server hears the turns where the session has no detector or recogniser for them
            turn_detection: realtime.turn_detection || !(setup.vad && setup.stt),
            tool_calls: realtime.tool_calls.map(|rate| rate / 2),
            delays: Default::default(),
            ..*realtime
        };
    }
    setup.storage = setup.storage.map(|_| StorageSetup { alone: true, ..StorageSetup::default() });
    setup.video = false;
    setup.room_camera = false;
    setup.video_sampler = false;
    setup.connect_ms = None;
    setup.conn = None;
    setup.hook_bound_ms = None;
    setup.transcription_timeout_ms = None;
    setup.speech_gap_ms = None;
    setup.user_turn_max_words = None;
    setup.user_turn_max_ms = None;
    setup.max_unrecoverable_errors = 3;
    setup.max_tool_steps = setup.max_tool_steps.filter(|steps| *steps > 0);
    setup.failing_processors = None;
    setup.stress = None;
    setup.output_fault = None;
    setup.unreported_clear = None;
    setup.tools_refuse_cancel = false;
    setup.ivr = None;
    setup.amd = None;
    if let Some(detection) = setup.keyterm_detection.as_mut() {
        detection.timeout_ms = None;
    }
    if let Some(legs) = setup.room_legs.as_mut() {
        legs.pre_connect = legs.pre_connect.map(|_| PreConnect::Sent);
    }
    setup
}
