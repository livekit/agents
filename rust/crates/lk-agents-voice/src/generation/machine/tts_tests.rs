use super::*;
use lk_agents_core::lexer::Vocabulary;

fn stamp(word: &str, start: f64, end: f64) -> TranscriptChunk {
    TranscriptChunk { start_time: Some(start), end_time: Some(end), ..TranscriptChunk::new(word) }
}

/// `(text, start, end, spoken)` of every piece the transcript is shown, stamps then the end.
fn aligned(
    reply: &str,
    stamps: &[TranscriptChunk],
) -> Vec<(String, Option<f64>, Option<f64>, bool)> {
    let said = Visible::of(reply, &Vocabulary::LiveKit);
    let mut state = AlignedTranscript::default();
    let mut effects: Vec<_> = stamps.iter().flat_map(|s| state.word(s, &said)).collect();
    effects.extend(state.end(&said));
    effects
        .into_iter()
        .flat_map(|e| match e {
            AlignedTranscriptEffect::CaptureTimed(c) => vec![c],
            AlignedTranscriptEffect::Capture(cs) => cs,
            _ => Vec::new(),
        })
        .map(|c| (c.text, c.start_time, c.end_time, c.spoken))
        .collect()
}

fn shown(pieces: &[(String, Option<f64>, Option<f64>, bool)]) -> String {
    pieces.iter().map(|p| p.0.as_str()).collect()
}

#[test]
fn the_transcript_keeps_its_text_and_takes_the_voices_timings() {
    let reply = "Say **very** important 🎉";
    let got = aligned(
        reply,
        &[stamp("Say", 0.0, 0.2), stamp("very", 0.2, 0.4), stamp("important", 0.4, 0.8)],
    );
    assert_eq!(shown(&got), reply);
    let at = |text: &str| got.iter().find(|p| p.0 == text).cloned().expect(text);
    assert_eq!(at("very"), ("very".into(), Some(0.2), Some(0.4), true));
    // syntax shows the moment its word starts, at no cost
    assert_eq!(at("**"), ("**".into(), Some(0.2), Some(0.2), false));
    // what no stamp reached is shown at the end
    assert_eq!(got.last().map(|p| p.0.as_str()), Some("🎉"));
}

/// Seed 283's "Wednesday 9-1 ☕": no word follows the emoji, so no stamp releases it. It is the
/// voice's text all the same and shows with the word before it, never untimed as the model's.
#[test]
fn silent_text_after_the_last_word_shows_with_it() {
    let got = aligned("Open 9-1 \u{2615}", &[stamp("Open", 0.0, 0.3), stamp("9-1", 0.3, 0.7)]);
    assert_eq!(got.last(), Some(&("\u{2615}".into(), Some(0.3), Some(0.3), false)));
    // a word no stamp reached is still shown at the end, untimed
    let got = aligned("Open now", &[stamp("Open", 0.0, 0.3)]);
    assert_eq!(got.last().map(|p| (p.0.trim(), p.1)), Some(("now", None)));
}

#[test]
fn a_word_the_voice_expanded_takes_its_span_and_nothing_drifts() {
    let got = aligned(
        "It costs $5 now",
        &[
            stamp("It", 0.0, 0.1),
            stamp("costs", 0.1, 0.3),
            stamp("five", 0.3, 0.5),
            stamp("dollars", 0.5, 0.8),
            stamp("now", 0.8, 1.0),
        ],
    );
    assert_eq!(shown(&got), "It costs $5 now");
    let five = got.iter().find(|p| p.0.contains("$5")).expect("$5");
    assert_eq!((five.1, five.2), (Some(0.3), Some(0.8)));
    let now = got.iter().find(|p| p.0.contains("now")).expect("now");
    assert_eq!((now.1, now.2), (Some(0.8), Some(1.0)));
}

#[test]
fn a_word_the_voice_rewrote_keeps_its_place() {
    let got = aligned(
        "Buy 15 apples",
        &[stamp("Buy", 0.0, 0.2), stamp("fifteen", 0.2, 0.6), stamp("apples", 0.6, 0.9)],
    );
    let fifteen = got.iter().find(|p| p.0.contains("15")).expect("15");
    assert_eq!((fifteen.1, fifteen.2), (Some(0.2), Some(0.6)));
}

#[test]
fn stamps_that_never_match_map_by_position_rather_than_stall() {
    let words: Vec<_> = (0..8).map(|i| stamp("zzz", f64::from(i), f64::from(i) + 1.0)).collect();
    let got = aligned("one two three four five six seven eight", &words);
    assert_eq!(shown(&got), "one two three four five six seven eight");
    // held stamps beyond the lookahead release words in order
    assert_eq!(got[0].1, Some(0.0));
}

#[test]
fn an_unstamped_segment_shows_the_transcript_whole() {
    let said = Visible::of("**Hi** there", &Vocabulary::LiveKit);
    let mut state = AlignedTranscript::default();
    let effects = state.end(&said);
    assert!(matches!(effects[0], AlignedTranscriptEffect::WarnUnaligned));
    let AlignedTranscriptEffect::Capture(chunks) = &effects[1] else { panic!() };
    assert_eq!(chunks, &said.shown);
    assert!(state.end(&said).is_empty(), "closing flushes once");
}

// Catches: a word the reply's deltas split (`Re` + `f`) read as two words, so the voice's stamp for
// the whole word matched neither and every word after was mapped by position (survey seed 152).
#[test]
fn a_word_split_across_deltas_is_one_word() {
    let mut said = Visible::of("Re", &Vocabulary::LiveKit);
    said.extend(Visible::of("f #A1 and **Up", &Vocabulary::LiveKit));
    said.extend(Visible::of("grade** now", &Vocabulary::LiveKit));
    let mut state = AlignedTranscript::default();
    let stamps = [
        stamp("Ref ", 0.0, 0.3),
        stamp("#A1 ", 0.3, 0.6),
        stamp("and ", 0.6, 0.7),
        stamp("Upgrade ", 0.7, 1.0),
        stamp("now", 1.0, 1.2),
    ];
    let pieces: Vec<_> = stamps
        .iter()
        .flat_map(|s| state.word(s, &said))
        .filter_map(|e| match e {
            AlignedTranscriptEffect::CaptureTimed(c) => Some((c.text, c.start_time)),
            _ => None,
        })
        .collect();
    let at = |text: &str| pieces.iter().find(|p| p.0 == text).map(|p| p.1).expect(text);
    assert_eq!((at("Re"), at("f")), (Some(0.0), Some(0.0)), "{pieces:?}");
    assert_eq!((at("**Up"), at("grade**")), (Some(0.7), Some(0.7)), "{pieces:?}");
    assert_eq!(at(" now"), Some(1.0), "every word after keeps its own stamp: {pieces:?}");
}

// Catches: a stamp mapped by position onto a word the reply had not finished writing, so the
// transcript showed half a word (`Tuesda`) and a cut there kept it in the history (survey seed 152).
#[test]
fn a_word_still_being_written_waits_for_the_rest_of_it() {
    let mut said = Visible::of("Monday. Tuesda", &Vocabulary::LiveKit);
    let mut state = AlignedTranscript::default();
    let shown = |effects: Vec<AlignedTranscriptEffect>| -> Vec<String> {
        effects
            .into_iter()
            .flat_map(|e| match e {
                AlignedTranscriptEffect::CaptureTimed(c) => vec![c.text],
                AlignedTranscriptEffect::Capture(cs) => cs.into_iter().map(|c| c.text).collect(),
                _ => Vec::new(),
            })
            .collect()
    };
    let mut got = shown(state.word(&stamp("Monday. ", 0.0, 0.5), &said));
    for (i, word) in ["Tuesday ", "nine ", "to ", "five ", "sharp "].iter().enumerate() {
        let at = 0.5 + i as f64 * 0.3;
        got.extend(shown(state.word(&stamp(word, at, at + 0.3), &said)));
    }
    assert!(!got.iter().any(|t| t.contains("Tuesda")), "a half word was shown: {got:?}");
    said.extend(Visible::of("y 9-5 sharp", &Vocabulary::LiveKit));
    got.extend(shown(state.end(&said)));
    assert_eq!(got.concat(), "Monday. Tuesday 9-5 sharp", "{got:?}");
}

// Catches (survey seed 1010): a voice that stamps each sentence whole (the sentence adapter) said
// "Note: the office is closed on Monday." in one stamp, which matched no single word and was held,
// so the sentence never showed while it played.
#[test]
fn a_sentence_stamped_whole_releases_its_words() {
    let said =
        Visible::of("> Note: *the office is closed* on Monday.\n- Tuesday", &Vocabulary::LiveKit);
    let mut state = AlignedTranscript::default();
    let effects = state.word(&stamp("Note: the office is closed on Monday.", 0.0, 1.8), &said);
    let shown: String = effects
        .iter()
        .filter_map(|e| match e {
            AlignedTranscriptEffect::CaptureTimed(c) => Some(c.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(shown, "> Note: *the office is closed* on Monday.\n");
    assert!(effects.iter().all(|e| matches!(e,
        AlignedTranscriptEffect::CaptureTimed(c) if c.start_time == Some(0.0))));
}

// Catches (survey seed 1010): a stamp that matched no word counted as accepted, so when the voice
// was then lost the transcript kept only the stamped words (none) and dropped the whole text of a
// speech that completed.
#[test]
fn a_held_stamp_never_stands_for_what_was_heard() {
    let said = Visible::of("**Hi** there \u{2615}", &Vocabulary::LiveKit);
    let mut state = AlignedTranscript::default();
    assert!(state.word(&stamp("zzz", 0.0, 0.4), &said).is_empty(), "held");
    assert!(!state.stamped);
    let lost = Lost {
        failure: None,
        lost: true,
        opening: said.clone(),
        synchronized: None,
        played: true,
        heard: Heard::default(),
    };
    let effects = SynthesisLoss::default()
        .handle(SynthesisLossEvent::Failed { lost: Box::new(lost), aligned: Some(state) });
    assert!(effects.iter().any(|e| matches!(e,
        SynthesisLossEffect::Capture(chunks) if *chunks == said.shown)));
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, SynthesisLossEffect::Drain { text: DrainedText::Forward, .. }))
    );
}

/// Separate provider words keep their own stamps when sentence chunks have no intervening
/// blank. The display keeps the original punctuation instead of merging both word timings.
#[test]
fn adjoining_sentences_keep_their_provider_word_boundaries() {
    let mut said = Visible::of("03/14.", &Vocabulary::LiveKit);
    said.extend(Visible::of("Before we continue.", &Vocabulary::LiveKit));
    let mut state = AlignedTranscript::default();
    let first = state.word(&stamp("03/14. ", 0.0, 0.5), &said);
    assert_eq!(state.words, "03/14.");
    let second = state.word(&stamp("Before ", 0.5, 0.8), &said);
    let timed = |effects: Vec<AlignedTranscriptEffect>| -> Vec<_> {
        effects
            .into_iter()
            .filter_map(|effect| match effect {
                AlignedTranscriptEffect::CaptureTimed(chunk) => {
                    Some((chunk.text, chunk.start_time))
                }
                _ => None,
            })
            .collect()
    };
    assert_eq!(timed(first), [("03/14.".into(), Some(0.0))]);
    assert_eq!(timed(second), [("Before".into(), Some(0.5))]);
}

// Catches: a voice that times blanks and punctuation apart from their word (Inworld). The blank
// after "ID" matched the reply's blank tail and released it early, and every stamp after the last
// word shown added its own text: "user ID for you.\n\nID for you. ".
#[test]
fn a_stamp_without_a_word_releases_and_adds_nothing() {
    let mut said = Visible::of("Is that the user ID for you?", &Vocabulary::LiveKit);
    said.extend(Visible::of("\n\n", &Vocabulary::LiveKit));
    let mut state = AlignedTranscript::default();
    let words = ["Is", "that", "the", "user", "ID", "for", "you"];
    for (i, word) in words.iter().enumerate() {
        let at = i as f64;
        state.word(&stamp(word, at, at + 0.9), &said);
        assert!(state.words.trim_end_matches('?').ends_with(word), "{:?}", state.words);
        let mark = if i + 1 == words.len() { "? " } else { " " };
        assert!(state.word(&stamp(mark, at + 0.9, at + 1.0), &said).is_empty());
    }
    state.end(&said);
    assert_eq!(state.words, "Is that the user ID for you?\n\n");
}

// Catches: a number the voice times digit by digit: the stamps left once its word was shown added
// their digits to the transcript.
#[test]
fn the_transcript_never_takes_the_voices_text() {
    let mut said = Visible::of("It is 50698173.", &Vocabulary::LiveKit);
    said.extend(Visible::of("\n\n", &Vocabulary::LiveKit));
    let stamps = ["It", "is", "5", "0", "6", "9", "8", "1", "7", "3"];
    let mut state = AlignedTranscript::default();
    for (i, word) in stamps.iter().enumerate() {
        state.word(&stamp(word, i as f64, i as f64 + 1.0), &said);
    }
    state.end(&said);
    assert_eq!(state.words, "It is 50698173.\n\n");
}
