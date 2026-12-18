//! An ungated AMD run (`gate_replies=False`, spec §17) on a realtime model: the entry rules of
//! spec §17.1, the server's turn detection reported to the run, and every realtime path taken
//! as without AMD (spec §17.2). On the harness of the parent module. Python: the "Ungated AMD"
//! region of `tests/test_amd.py` on `main`.

use super::*;

/// A model whose server detects turns and that the session cannot switch off.
const SERVER_SIDE: Model = Model { vad_disabled: false, ..CLIENT_SIDE };

/// The session's answer to an ungated attach, or to an ungated check with `check`.
fn attach_ungated_with(
    driver: &mut VoiceDriver,
    amd_stt: bool,
    check: bool,
) -> Result<(), AmdAttachRefused> {
    let call = Some(RequestId(78));
    let command = match check {
        true => AmdCommand::Check { amd_stt, gate_replies: false, call },
        false => AmdCommand::Attach {
            run: RUN,
            dtmf_tool: super::rule_tests::dtmf_tool(),
            amd_stt,
            gate_replies: false,
            call,
        },
    };
    let effects = host(driver, 0, Command::Amd(command));
    effects
        .iter()
        .find_map(|effect| match effect {
            VoiceEffect::Answer(RequestId(78), crate::agent_session::Answer::AmdAttach(result)) => {
                Some(*result)
            }
            _ => None,
        })
        .expect("the attach is answered")
}

/// A realtime session with an ungated run attached and active.
fn observing(model: Model, session_stt: bool, amd_stt: bool) -> VoiceDriver {
    let mut driver = rt_driver(model, session_stt);
    attach_ungated_with(&mut driver, amd_stt, false).expect("the ungated run attaches");
    answer(&mut driver, 0, AmdAnswer::Activated { run: RUN, opening: None });
    let _ =
        driver.activity.audio_recognition.set_turn_detection_mode(at(0), TurnDetectionMode::Vad);
    driver
}

fn turns_committed(effects: &[VoiceEffect]) -> Vec<(TurnId, String)> {
    observations(effects)
        .into_iter()
        .filter_map(|o| match o {
            AmdObservation::TurnCommitted { turn, transcript, .. } => {
                Some((*turn, transcript.clone()))
            }
            _ => None,
        })
        .collect()
}

/// The session STT's final, on the session's recognition stream.
fn stt_final(driver: &mut VoiceDriver, ms: u64, text: &str) -> Vec<VoiceEffect> {
    use lk_agents_abi::stt::events::{SpeechData, SpeechEvent, SpeechEventType};
    let stream = *driver.input.live_stt.get_or_insert(lk_agents_abi::resources::ResourceId(1));
    let mut ev = SpeechEvent::new(SpeechEventType::FinalTranscript);
    ev.alternatives = vec![SpeechData::new("en", text)];
    let tagged = crate::audio::Tagged { stream, item: ev };
    driver.handle(Some(VoiceEvent::Stt(tagged, None)), now(ms))
}

/// The commits the session reported as `ManualCommit`, those that end in no end of turn, with
/// the interim each took.
fn manual_commits(effects: &[VoiceEffect]) -> Vec<Option<String>> {
    observations(effects)
        .into_iter()
        .filter_map(|o| match o {
            AmdObservation::ManualCommit { interim, .. } => Some(interim.clone()),
            _ => None,
        })
        .collect()
}

/// The session STT's interim, on the session's recognition stream.
fn stt_interim(driver: &mut VoiceDriver, ms: u64, text: &str) -> Vec<VoiceEffect> {
    use lk_agents_abi::stt::events::{SpeechData, SpeechEvent, SpeechEventType};
    let stream = *driver.input.live_stt.get_or_insert(lk_agents_abi::resources::ResourceId(1));
    let mut ev = SpeechEvent::new(SpeechEventType::InterimTranscript);
    ev.alternatives = vec![SpeechData::new("en", text)];
    let tagged = crate::audio::Tagged { stream, item: ev };
    driver.handle(Some(VoiceEvent::Stt(tagged, None)), now(ms))
}

fn finals(effects: &[VoiceEffect]) -> Vec<String> {
    observations(effects)
        .into_iter()
        .filter_map(|o| match o {
            AmdObservation::UserSpeech(UserSpeechObservation::Final { text, .. }) => {
                Some(text.clone())
            }
            _ => None,
        })
        .collect()
}

/// What a scenario made the server do: response requests and buffer commits.
fn server_did(effects: &[VoiceEffect]) -> (usize, usize) {
    (responses(effects).len(), buffer_commits(effects))
}

// --- Entry (spec §17.1) ---

// Catches: an ungated run refused for the realtime checks only a gated run needs, or accepted on
// a server that detects turns with nothing to transcribe the callee. Python:
// `test_only_ungated_amd_enters_without_reply_control`,
// `test_ungated_amd_needs_a_transcript_with_a_realtime_model`.
#[test]
fn an_ungated_run_skips_the_gated_realtime_checks() {
    let no_per_response = Model { per_response_tool_choice: false, ..CLIENT_SIDE };
    let auto_tool_reply = Model { auto_tool_reply_generation: true, ..CLIENT_SIDE };
    for check in [false, true] {
        for model in [SERVER_SIDE, no_per_response, auto_tool_reply] {
            let mut driver = rt_driver(model, true);
            assert_eq!(attach_ungated_with(&mut driver, false, check), Ok(()), "check={check}");
        }
        // Client-side detection still needs session STT or AMD's.
        let mut driver = rt_driver(CLIENT_SIDE, false);
        let refused = attach_ungated_with(&mut driver, false, check);
        assert_eq!(refused, Err(AmdAttachRefused::RealtimeNoStt), "check={check}");
    }
    let mut driver = rt_driver(SERVER_SIDE, true);
    attach_ungated_with(&mut driver, false, true).expect("checked");
    assert!(driver.activity.gate.is_none(), "a check installs nothing");
}

// Catches: a server-detected realtime session accepted with no transcript at all, or refused
// although one of the three exists (spec §17.1: session STT, AMD STT, or the model's user
// transcription).
#[test]
fn server_side_detection_needs_one_transcript() {
    let untranscribed = Model { user_transcription: false, ..SERVER_SIDE };
    // (model, session STT, AMD STT, refused)
    let cases = [
        (untranscribed, false, false, true),
        (untranscribed, true, false, false),
        (untranscribed, false, true, false),
        (SERVER_SIDE, false, false, false),
    ];
    for (model, session_stt, amd_stt, refused) in cases {
        for check in [false, true] {
            let mut driver = rt_driver(model, session_stt);
            let expected = match refused {
                true => Err(AmdAttachRefused::RealtimeNoTranscript),
                false => Ok(()),
            };
            assert_eq!(
                attach_ungated_with(&mut driver, amd_stt, check),
                expected,
                "session_stt={session_stt} amd_stt={amd_stt} transcribes={} check={check}",
                model.user_transcription,
            );
        }
    }
}

// Catches: a gated refusal that does not point at the way out (main's messages gain "; set
// gate_replies=False to only detect").
#[test]
fn gated_realtime_refusals_point_to_gate_replies() {
    for refused in [AmdAttachRefused::RealtimeServerTurnDetection, AmdAttachRefused::RealtimeTools]
    {
        let message = refused.to_string();
        assert!(message.ends_with("; set gate_replies=False to only detect"), "{message}");
    }
    assert_eq!(
        AmdAttachRefused::RealtimeServerTurnDetection.to_string(),
        "amd requires client-side turn detection with realtime models; set gate_replies=False \
         to only detect"
    );
    // A gated attach still refuses the server's detection.
    let mut driver = rt_driver(SERVER_SIDE, true);
    assert_eq!(attach(&mut driver, true), Err(AmdAttachRefused::RealtimeServerTurnDetection));
}

// --- What the run hears ---

// Catches: the run not told that no end of turn will reach it, so it never classifies a final
// on a server-detected session (spec §17.3).
#[test]
fn the_run_hears_whether_the_server_detects_turns() {
    let reported = |model: Model| {
        let mut driver = rt_driver(model, true);
        let attach = AmdCommand::Attach {
            run: RUN,
            dtmf_tool: super::rule_tests::dtmf_tool(),
            amd_stt: false,
            gate_replies: false,
            call: None,
        };
        let effects = host(&mut driver, 0, Command::Amd(attach));
        observations(&effects)
            .into_iter()
            .filter_map(|o| match o {
                AmdObservation::TurnDetection { server } => Some(*server),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(reported(SERVER_SIDE), [true], "reported at attach");
    assert!(!reported(CLIENT_SIDE).contains(&true), "a switched-off server is client-side");
}

// Catches: the model's user transcription not reaching the run on a server-detected session,
// where it is the only final the run may classify (spec §17.3), or an end of turn invented for
// it.
#[test]
fn the_models_finals_reach_an_ungated_run_and_no_turn_commits() {
    use crate::agent_session::machine::activity::realtime::RealtimeWake;
    let mut driver = observing(SERVER_SIDE, false, false);
    let heard = rt::InputTranscription {
        item_id: "user_1".into(),
        transcript: "Hi, you have reached Sam. Leave a message.".into(),
        is_final: true,
        confidence: None,
        turn_started_at: None,
    };
    driver.on_realtime(at(10), RealtimeWake::Event(rt::Event::InputTranscription(heard)));
    let effects = driver.handle(None, now(10));
    assert_eq!(finals(&effects), ["Hi, you have reached Sam. Leave a message."]);
    assert!(turns_committed(&effects).is_empty(), "no end of turn reaches the run");
}

// --- The session's realtime paths stay as without AMD (spec §17.2) ---

// Catches: an ungated client-detected turn held for a decision, or its buffer committed by the
// gate's path. Python: `test_ungated_amd_takes_the_end_of_turn_of_the_session` on a realtime
// model.
#[test]
fn an_ungated_realtime_turn_is_answered_at_once() {
    let mut plain = rt_driver(CLIENT_SIDE, true);
    let without = end_of_turn(&mut plain, 10, info(1, "hello?", true));
    let mut driver = observing(CLIENT_SIDE, true, false);
    let effects = end_of_turn(&mut driver, 10, info(1, "hello?", true));
    assert_eq!(turns_committed(&effects), [(TurnId(1), "hello?".to_owned())]);
    assert_eq!(server_did(&effects), server_did(&without), "as without AMD");
    assert_eq!(responses(&effects).len(), 1, "asked at once, with no decision");
}

// Catches: the session STT's words added to the agent's history for a model without user
// transcription, as the gate does, or AMD's `InsertUserItem` taken for an ungated run. Python:
// `test_ungated_amd_adds_no_user_message_to_the_history_of_the_agent`.
#[test]
fn an_ungated_run_adds_no_user_item() {
    let untranscribed = Model { user_transcription: false, ..CLIENT_SIDE };
    let mut driver = observing(untranscribed, true, false);
    end_of_turn(&mut driver, 10, info(1, "Hello.", true));
    assert!(agent_user_items(&driver).is_empty(), "as without AMD");

    let mut driver = observing(untranscribed, false, true);
    end_of_turn(&mut driver, 10, info(1, "", false));
    let insert = AmdAnswer::InsertUserItem { run: RUN, turn: TurnId(1), text: "Hello.".into() };
    let effects = answer(&mut driver, 20, insert);
    assert!(agent_user_items(&driver).is_empty(), "the insert is dropped");
    assert_eq!(items_added(&effects, "Hello."), 0);
}

// Catches: a manual realtime commit routed through the gate's path for an ungated run, or the
// run never hearing of a commit that ends in no end of turn. Python:
// `test_manual_realtime_commit_without_amd[ungated_amd=True]`: the commit path does not change,
// and AMD gets the commit once, with or without an STT.
#[test]
fn a_manual_realtime_commit_is_unchanged_and_reported_once() {
    for session_stt in [false, true] {
        for skip_reply in [false, true] {
            let commit = |driver: &mut VoiceDriver| {
                // `main` hears "Hello." first when the session has an STT. `main` runs with
                // manual turn detection: only the commit ends the turn.
                let _ = (driver.activity.audio_recognition)
                    .set_turn_detection_mode(at(0), TurnDetectionMode::Manual);
                if session_stt {
                    stt_final(driver, 5, "Hello.");
                }
                let commit = SpeechCommand::CommitUserTurn {
                    transcript_timeout: Duration::ZERO,
                    stt_flush_duration: Duration::ZERO,
                    skip_reply,
                    call: None,
                };
                let mut effects = host(driver, 10, Command::Speech(commit));
                effects.extend(run_until(driver, 10, 1_000, 10));
                effects
            };
            let without = commit(&mut rt_driver(CLIENT_SIDE, session_stt));
            let mut driver = observing(CLIENT_SIDE, session_stt, !session_stt);
            let effects = commit(&mut driver);
            let case = format!("session_stt={session_stt} skip_reply={skip_reply}");
            assert_eq!(server_did(&effects), server_did(&without), "{case}: as without AMD");
            assert_eq!(responses(&effects).len(), usize::from(!skip_reply), "{case}");
            assert_eq!(buffer_commits(&effects), 1, "{case}");
            // A realtime commit ends in no end of turn, with or without session STT: the session
            // reports the commit itself (spec §17.3), with no interim left to take here.
            let turns = turns_committed(&effects);
            let manual = manual_commits(&effects);
            let interim = session_stt.then(String::new);
            assert_eq!((turns.len(), manual), (0, vec![interim]), "{case}: the commit, once");
        }
    }
}

// Catches: a realtime commit reported without the interim it took, so the run classified an empty
// turn where `main` promotes the interim and ends the turn with it.
#[test]
fn a_manual_realtime_commit_reports_the_interim_it_takes() {
    let mut driver = observing(CLIENT_SIDE, true, false);
    let _ = (driver.activity.audio_recognition)
        .set_turn_detection_mode(at(0), TurnDetectionMode::Manual);
    stt_final(&mut driver, 5, "Hello,");
    stt_interim(&mut driver, 6, "who is this?");
    let commit = SpeechCommand::CommitUserTurn {
        transcript_timeout: Duration::ZERO,
        stt_flush_duration: Duration::ZERO,
        skip_reply: true,
        call: None,
    };
    let effects = host(&mut driver, 10, Command::Speech(commit));
    assert_eq!(manual_commits(&effects), [Some("who is this?".to_owned())]);
}

// Catches: the turn command's realtime path (`realtime_user_turn`) routed through the gate for
// an ungated run.
#[test]
fn the_turn_commit_command_is_unchanged_for_an_ungated_run() {
    let commit = |driver: &mut VoiceDriver| {
        let mut effects =
            host(driver, 10, Command::Turn(TurnCommand::Commit { skip_reply: false }));
        effects.extend(run_until(driver, 10, 1_000, 10));
        effects
    };
    let without = commit(&mut rt_driver(CLIENT_SIDE, false));
    let effects = commit(&mut observing(CLIENT_SIDE, false, true));
    assert_eq!(server_did(&effects), server_did(&without));
    assert_eq!(responses(&effects).len(), 1, "asked at once");
}

// Catches: the attached rule "no regeneration after a realtime fallback swap" applied to an
// ungated run (spec §17.2; `realtime_fallback_adapter.py` reads `gates_replies`).
#[test]
fn a_fallback_swap_regenerates_while_an_ungated_run_is_attached() {
    use crate::agent_session::machine::activity::realtime::RealtimeWake;
    use lk_agents_abi::voice::events::AgentState;
    let swap = |driver: &mut VoiceDriver| {
        driver.set_agent_state(at(10), AgentState::Speaking);
        driver.handle(None, now(10));
        let swapped = rt::Event::SessionSwapped { regenerate: true };
        driver.on_realtime(at(20), RealtimeWake::Event(swapped));
        let mut effects = driver.handle(None, now(20));
        effects.extend(run_until(driver, 30, 1000, 100));
        effects
    };
    let mut driver = observing(CLIENT_SIDE, true, false);
    assert_eq!(responses(&swap(&mut driver)).len(), 1, "the swap regenerates, as without AMD");
}

// Catches: the gate's backchannel rule (the server's detection running, not the model's
// capability) applied to an ungated run: the session decides as without AMD.
#[test]
fn a_backchannel_is_decided_as_without_amd() {
    let no_server_vad = Model { server_vad: false, vad_disabled: false, ..CLIENT_SIDE };
    for model in [no_server_vad, CLIENT_SIDE] {
        let backchannel = || EndOfTurnInfo { backchannel_over_agent: true, ..info(1, "", false) };
        let mut plain = rt_driver(model, false);
        plain.session.config.effective.turn.interruption.detection_enabled = Some(true);
        let without = end_of_turn(&mut plain, 10, backchannel());
        let mut driver = observing(model, false, true);
        driver.session.config.effective.turn.interruption.detection_enabled = Some(true);
        let effects = end_of_turn(&mut driver, 10, backchannel());
        assert_eq!(server_did(&effects), server_did(&without), "server_vad={}", model.server_vad);
    }
}

// Catches: the ungated opening's `tool_choice=none` dropped on a model that takes no tool choice
// per response (Gemini Live, Nova Sonic, Ultravox, Phonic, NVIDIA), so the opening could call the
// agent's tools. The gated entry refuses such a model; ungated AMD enters. `main` sets the
// session's tool choice for the reply (`agent_activity.py`); here the session offers no tools for
// the opening's response and the agent's again after it.
#[test]
fn the_ungated_opening_calls_no_tool_without_per_response_tool_choice() {
    let no_per_response = Model { per_response_tool_choice: false, ..CLIENT_SIDE };
    let mut driver = rt_driver(no_per_response, true);
    driver.activity.toolset = std::sync::Arc::new(crate::tool_executor::Toolset {
        specs: vec![lk_agents_abi::ToolSpec {
            name: "lookup_account".into(),
            description: "Look up the account.".into(),
            json_schema: serde_json::json!({"type": "object"}),
            flags: Default::default(),
            provider_tool: None,
        }],
        host: None,
        agent: None,
    });
    attach_ungated_with(&mut driver, false, false).expect("the ungated run attaches");
    let opening = Some(Opening::Instructions("Greet the callee.".into()));
    let effects = answer(&mut driver, 0, AmdAnswer::Activated { run: RUN, opening });
    let speech = steps(&effects)
        .find_map(|s| match s {
            Step::Gate(GateStep::OpeningBypass { speech }) => Some(*speech),
            _ => None,
        })
        .expect("the opening plays");
    let commands = sent(&effects);
    let asked = commands.iter().position(|c| matches!(c, RealtimeCommand::GenerateReply(_)));
    let emptied = commands
        .iter()
        .position(|c| matches!(c, RealtimeCommand::UpdateTools(update) if update.tools.is_empty()));
    let (Some(emptied), Some(asked)) = (emptied, asked) else {
        panic!("the opening is asked with no tools on the session: {commands:?}")
    };
    assert!(emptied < asked, "the tools leave before the response is asked");
    let request = responses(&effects)[0].req_id.clone();
    assert_eq!(responses(&effects)[0].tool_choice, None, "the model takes no choice per response");

    let effects = finish_response(&mut driver, 600, &request, speech);
    assert_eq!(
        tool_updates(&effects).last().map(Vec::as_slice),
        Some(["lookup_account".to_owned()].as_slice()),
        "the agent's tools come back after the opening: {effects:?}"
    );
}
