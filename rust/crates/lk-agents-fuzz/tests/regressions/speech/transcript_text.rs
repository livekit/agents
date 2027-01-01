//! Transcript text: what the user and the agent said, as the conversation and the room show it.

use lk_agents_abi::{ChatMessage, Role};
use lk_agents_fuzz::check::check_all;
use lk_agents_fuzz::drive::{RoomLegs, Run, Setup, TtsAlignment, simulate};
use lk_agents_fuzz::input::{AgentText, Count, Input, Millis, Ref, SayInput, TurnMode, UserText};
use lk_agents_fuzz::record::{Recording, Sink};
use lk_agents_voice::events::SessionEvent;
use lk_agents_voice::trace::{PlayoutStep, Step};

/// Consecutive final transcripts join with a space, and streamed punctuation survives in the
/// agent's message and its shown transcript. https://github.com/livekit/agents/pull/566 https://github.com/livekit/agents/issues/587
#[test]
fn split_finals_and_streamed_punctuation_keep_their_boundaries() {
    let setup = Setup { stt: true, turn: TurnMode::Stt, ..Setup::default() };
    let run = simulate(async {
        let mut run = Run::start(&setup, 0, Default::default()).await;
        for input in [
            Input::SttStart { stt: Ref::new(0) },
            Input::SttFinal {
                utterance: Ref::new(0),
                text: UserText("I need".into()),
                speaker: None,
            },
            Input::SttFinal {
                utterance: Ref::new(0),
                text: UserText("a table.".into()),
                speaker: None,
            },
            Input::SttEnd { utterance: Ref::new(0) },
            Input::Advance { ms: Millis(1_000) },
        ] {
            run.apply(&input).await;
        }
        for piece in ["Sure", ",", " one", " moment", "."] {
            let text = AgentText(piece.into());
            run.apply(&Input::LlmText { chat: Ref::new(0), text }).await;
        }
        run.apply(&Input::LlmEnd { chat: Ref::new(0) }).await;
        crate::playout::apply_with_playout(&mut run, &Input::Advance { ms: Millis(5_000) }).await;
        run
    });
    let events = run.record.host_view().events();
    let said = |role: Role| -> Vec<String> {
        events
            .iter()
            .filter_map(|(_, event)| match event {
                SessionEvent::ConversationItemAdded { item, .. } => {
                    item.as_message().filter(|m| m.role == role).and_then(|m| m.raw_text_content())
                }
                _ => None,
            })
            .collect()
    };
    assert_eq!(said(Role::User), ["I need a table."]);
    assert_eq!(said(Role::Assistant), ["Sure, one moment."]);
    let shown: String = run
        .record
        .sink()
        .iter()
        .filter_map(|(_, sink)| match sink {
            Sink::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(shown.trim(), "Sure, one moment.");
}

const TWELVE: &str = "one two three four five six seven eight nine ten eleven twelve";

/// A synchronised session says `text`, played by a speaker that reports its progress or not, then
/// closes.
fn say_synchronised(text: &str, progress: bool) -> Recording {
    let setup = Setup { sync_transcription: true, ..Setup::default() };
    let run = simulate(async {
        let mut run = Run::start(&setup, 0, Default::default()).await;
        let text = AgentText(text.into());
        run.apply(&Input::Say { text, input: SayInput::Words, allow: None, to_ctx: true }).await;
        let advance = Input::Advance { ms: Millis(10_000) };
        if progress {
            crate::playout::apply_with_playout(&mut run, &advance).await;
        } else {
            crate::playout::apply_with_bare_playout(&mut run, &advance).await;
        }
        run.apply(&Input::Close { drain: true }).await;
        run.apply(&Input::Advance { ms: Millis(5_000) }).await;
        run
    });
    run.record
}

/// The words the transcription output received, each with when.
fn shown(record: &Recording) -> Vec<(u64, String)> {
    record
        .sink()
        .iter()
        .filter_map(|(at, sink)| match sink {
            Sink::Text { text, .. } => Some((at.at_ms, text.clone())),
            _ => None,
        })
        .collect()
}

/// A speaker that reports only its start and its finish (`tests/fake_io.FakeAudioOutput`, many
/// custom outputs) still shows the words as they are spoken, not all at once when it finishes.
#[test]
fn words_keep_pace_with_a_speaker_that_reports_no_progress() {
    for progress in [true, false] {
        let record = say_synchronised(TWELVE, progress);
        let when = |step: fn(&PlayoutStep) -> bool| {
            record.journal().iter().find_map(|(at, s)| match s {
                Step::Playout(s) if step(s) => Some(at.at_ms),
                _ => None,
            })
        };
        let started = when(|s| matches!(s, PlayoutStep::PlaybackStarted { .. }));
        let finished = when(|s| matches!(s, PlayoutStep::PlaybackFinished { .. }));
        let (Some(started), Some(finished)) = (started, finished) else {
            panic!("the scenario: the speech played (progress: {progress})")
        };
        assert!(
            finished >= started + 2_000,
            "the scenario: seconds of speech, {started}..{finished}"
        );
        let shown = shown(&record);
        let text: String = shown.iter().map(|(_, w)| w.as_str()).collect();
        assert_eq!(text.trim(), TWELVE, "progress: {progress}");
        let first = shown[0].0;
        assert!(
            first <= started + 500,
            "the first word {}ms in (progress: {progress})",
            first - started
        );
        // Over the playout, not in a burst at its end: at its middle, some words are out and
        // some are not.
        let middle = started + (finished - started) / 2;
        let by_middle: String =
            shown.iter().filter(|(at, _)| *at <= middle).map(|(_, w)| w.as_str()).collect();
        let count = by_middle.split_whitespace().count();
        assert!(
            (3..=9).contains(&count),
            "{count} of 12 words shown halfway through the playout (progress: {progress}): {shown:?}"
        );
        let (failures, _) = check_all(&record);
        assert!(failures.is_empty(), "progress: {progress}: {failures:#?}");
    }
}

/// The transcription output gets one flush per segment with text: none as the synchroniser
/// attaches it, and none as the session closes with nothing more said.
#[test]
fn a_synchronised_transcript_flushes_only_segments_with_text() {
    let record = say_synchronised("Hello there.", true);
    let calls: Vec<&str> = record
        .sink()
        .iter()
        .filter_map(|(_, sink)| match sink {
            Sink::Text { .. } => Some("text"),
            Sink::TextFlush { .. } => Some("flush"),
            _ => None,
        })
        .collect();
    let first_text = calls.iter().position(|c| *c == "text").expect("the scenario: words shown");
    assert!(!calls[..first_text].contains(&"flush"), "flushed before any text: {calls:?}");
    assert_eq!(calls.last(), Some(&"flush"), "the segment is closed: {calls:?}");
    assert_eq!(calls.iter().filter(|c| **c == "flush").count(), 1, "{calls:?}");
}

/// A reply that opens with an expression tag shows its words without the markup on the room's
/// agent transcript, whose header carries the expression as `lk.expression`: what the agents-ui
/// avatar reads (components-js `useAgentExpression`). The framework's `<expr/>` dialect and
/// Cartesia's `<emotion/>` alike, paced against the audio or not, and when the transcript is the
/// voice's own stamped words, which never carry the model's tag.
#[test]
fn a_leading_expression_reaches_the_room_transcript_as_lk_expression() {
    let replies: [&[&str]; 2] = [
        &["<expr type=\"expression\" ", "label=\"happy\"/>", " Great", " news!"],
        &["<emotion value=\"happy\"/>", "Great", " news!"],
    ];
    let cases = replies.into_iter().flat_map(|reply| {
        [(false, false), (true, false), (false, true), (true, true)]
            .map(|(sync, aligned)| (reply, sync, aligned))
    });
    for (reply, sync_transcription, aligned) in cases {
        let case = format!("{reply:?} sync={sync_transcription} aligned={aligned}");
        let setup = Setup {
            sync_transcription,
            room_legs: Some(RoomLegs { pre_connect: None }),
            tts_alignment: if aligned { TtsAlignment::Words } else { TtsAlignment::None },
            // only the voice's own tags are markup: `<emotion/>` is Cartesia's
            tts_markup: "cartesia",
            ..Setup::default()
        };
        let streams = simulate(async {
            let mut run = Run::start(&setup, 0, Default::default()).await;
            run.apply(&Input::Advance { ms: Millis(100) }).await;
            let reply_to =
                Input::GenerateReply { user_input: None, instructions: None, allow: None };
            run.apply(&reply_to).await;
            run.apply(&Input::Advance { ms: Millis(10) }).await;
            for piece in reply {
                run.apply(&Input::LlmText { chat: Ref::new(0), text: AgentText((*piece).into()) })
                    .await;
            }
            run.apply(&Input::LlmEnd { chat: Ref::new(0) }).await;
            run.apply(&Input::Advance { ms: Millis(5_000) }).await;
            run.room_text_streams()
        });

        let transcript = streams
            .iter()
            .find(|s| {
                s.opts.topic == lk_agents_abi::TOPIC_TRANSCRIPTION && s.text().contains("news")
            })
            .unwrap_or_else(|| panic!("the reply's transcript: {case}, {streams:#?}"));
        // The voice's stamps space the words their own way; no markup is shown either way.
        let shown: String = transcript.text().split_whitespace().collect();
        assert_eq!(shown, "Greatnews!", "{case}");
        let expression =
            transcript.opts.attributes.get(lk_agents_abi::ATTRIBUTE_TRANSCRIPTION_EXPRESSION);
        assert_eq!(
            expression.map(String::as_str),
            Some(r#"{"expression":"happy","mood":"happy"}"#),
            "{case}"
        );
    }
}

/// Catches (seed 1574): an output reset cut a segment short on a word ("at"), and the reply went
/// on with its next segment, whose text began mid-word ("st?"). The history joined the two into
/// one word the person never heard ("atst?"): they heard "at", then "st?" in another segment.
#[test]
fn a_segment_cut_short_ends_on_a_whole_word() {
    let setup = Setup {
        sync_transcription: true,
        tts_alignment: TtsAlignment::Words,
        tools: Vec::new(),
        ..Setup::default()
    };
    let run = simulate(async {
        let mut run = Run::start(&setup, 0, Default::default()).await;
        let text = |t: &str| Input::LlmText { chat: Ref::new(0), text: AgentText(t.into()) };
        for input in [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(20) },
            text("We have Wednesday a"),
            text("t two thirty, or Friday at noon, which works best for you"),
            Input::LlmToolCall {
                chat: Ref::new(0),
                name: "transfer".into(),
                args: lk_agents_fuzz::input::ToolArgs("{}".into()),
            },
            text("s"),
            text("t? Shall I book one of them for you right now?"),
            Input::LlmEnd { chat: Ref::new(0) },
        ] {
            run.apply(&input).await;
        }
        crate::playout::apply_with_playout(&mut run, &Input::Advance { ms: Millis(1_200) }).await;
        run.apply(&Input::SinkReset { output: Ref::new(0) }).await;
        crate::playout::apply_with_playout(&mut run, &Input::Advance { ms: Millis(1_500) }).await;
        run.apply(&Input::Interrupt { force: true, wait: false }).await;
        run.apply(&Input::Advance { ms: Millis(3_000) }).await;
        run
    });
    let said: Vec<String> = run
        .record
        .host_view()
        .events()
        .into_iter()
        .filter_map(|(_, event)| match event {
            SessionEvent::ConversationItemAdded { item, .. } => item
                .as_message()
                .filter(|m| m.role == Role::Assistant)
                .and_then(|m| m.raw_text_content()),
            _ => None,
        })
        .collect();
    let [said] = said.as_slice() else { panic!("one reply: {said:?}") };
    assert!(said.starts_with("We have Wednesday at st?"), "{said:?}");
    let rule = "cut_holds_only_shown_words";
    let (failures, expectations) = check_all(&run.record);
    assert!(expectations.get(rule).is_some_and(|n| *n > 0), "{rule} judged no speech");
    let failed: Vec<_> = failures.iter().filter(|f| f.contract == rule).collect();
    assert!(failed.is_empty(), "{failed:?}");
}

/// The model streams adjoining sentences while the voice buffers input. A date at the end of
/// one chunk and the first word of the next must each follow the voice's own stamp.
#[test]
fn adjoining_sentence_chunks_follow_their_own_voice_stamps() {
    let run = simulate(async {
        let setup = Setup { tts_alignment: TtsAlignment::Words, ..Setup::default() };
        let mut run = Run::start(&setup, 0, Default::default()).await;
        for input in [
            Input::GenerateReply { user_input: None, instructions: None, allow: None },
            Input::Advance { ms: Millis(20) },
            Input::LlmText { chat: Ref::new(0), text: AgentText("Payment".into()) },
            Input::Advance { ms: Millis(20) },
            Input::TtsHold { tts: Ref::new(0) },
            Input::LlmText { chat: Ref::new(0), text: AgentText(" is due on 03/14.".into()) },
            Input::LlmText { chat: Ref::new(0), text: AgentText("Before we continue.".into()) },
            Input::LlmEnd { chat: Ref::new(0) },
            Input::Advance { ms: Millis(20) },
            Input::TtsRelease { tts: Ref::new(0) },
        ] {
            run.apply(&input).await;
        }
        crate::playout::apply_with_playout(&mut run, &Input::Advance { ms: Millis(10_000) }).await;
        run
    });
    let (failures, expectations) = check_all(&run.record);
    assert!(expectations.get("aligned_transcript_follows_tts").is_some_and(|count| *count > 0));
    assert!(failures.is_empty(), "{failures:#?}");
}

const NOTICE: &str =
    "This call may be recorded for training. You can ask us to stop the recording at any time.";

fn assistant_messages(record: &Recording) -> Vec<ChatMessage> {
    record
        .host_view()
        .events()
        .into_iter()
        .filter_map(|(_, ev)| match ev {
            SessionEvent::ConversationItemAdded { item, .. } => {
                item.as_message().filter(|m| m.role == Role::Assistant).cloned()
            }
            _ => None,
        })
        .collect()
}

fn run_audio_say(sync_transcription: bool, rest: &[Input]) -> Recording {
    let setup = Setup { sync_transcription, ..Setup::default() };
    simulate(async {
        let mut run = Run::start(&setup, 0, Default::default()).await;
        let text = AgentText(NOTICE.into());
        run.apply(&Input::Say { text, input: SayInput::Audio, allow: None, to_ctx: true }).await;
        for input in rest {
            crate::playout::apply_with_playout(&mut run, input).await;
        }
        run.record
    })
}

/// Catches (#9474): `say(text, audio=...)` overwrote the synchronizer's cut transcript with the
/// full segment text, keeping unheard words in history after an interruption.
#[test]
fn an_interrupted_audio_say_keeps_only_the_heard_words() {
    use Input::*;
    use PlayoutStep::{PlaybackFinished, TranscriptShown};
    let s = Ref::new(0);
    let inputs = [
        FeedAudio { stream: s, chunks: Count(200) },
        Advance { ms: Millis(1_000) },
        FeedAudio { stream: s, chunks: Count(200) },
        FeedEnd { stream: s },
        Advance { ms: Millis(1_000) },
        Interrupt { force: true, wait: false },
        Advance { ms: Millis(3_000) },
    ];

    let synced = run_audio_say(true, &inputs);
    let [msg] = assistant_messages(&synced).try_into().expect("one assistant message");
    let heard = msg.raw_text_content().unwrap_or_default();
    assert!(msg.interrupted && !heard.is_empty() && heard.len() < NOTICE.len());
    let (mut words, mut cut_at) = (lk_agents_voice::transcription::HeardWords::default(), None);
    for (_, step) in synced.journal() {
        match step {
            Step::Playout(TranscriptShown { text, start, end, spoken, .. }) => {
                words.push(text, *spoken, *start, *end);
            }
            Step::Playout(PlaybackFinished { position, interrupted: true, .. }) => {
                cut_at = Some(position.as_secs_f64() + 1e-6);
            }
            _ => {}
        }
    }
    let expected = lk_agents_voice::transcription::plain(&words.heard(cut_at.unwrap()));
    assert!(heard.split_whitespace().eq(expected.split_whitespace()), "{heard:?} != {expected:?}");
    assert!(check_all(&synced).0.is_empty());

    // Without a synchronizer, Frames::text() still supplies the fallback text.
    let unsynced = run_audio_say(false, &inputs);
    let [msg] = assistant_messages(&unsynced).try_into().expect("one assistant message");
    assert!(msg.interrupted && msg.raw_text_content().as_deref() == Some(NOTICE));
    assert!(check_all(&unsynced).0.is_empty());
}

/// An audio say interrupted before any frame keeps no unheard words, while an empty audio stream
/// ending normally preserves the full text.
#[test]
fn unplayed_and_empty_audio_say_keep_expected_history() {
    use Input::*;
    let empty =
        run_audio_say(true, &[FeedEnd { stream: Ref::new(0) }, Advance { ms: Millis(500) }]);
    let [msg] = assistant_messages(&empty).try_into().expect("one assistant message");
    assert!(!msg.interrupted && msg.raw_text_content().as_deref() == Some(NOTICE));

    let cut = [
        Advance { ms: Millis(20) },
        Interrupt { force: true, wait: false },
        Advance { ms: Millis(1_000) },
    ];
    let unplayed = assistant_messages(&run_audio_say(true, &cut));
    assert!(unplayed.iter().all(|m| m.raw_text_content().unwrap_or_default().is_empty()));
}
