use lk_agents_core::markup::strip_all_markup;
use lk_agents_voice::{
    agent_session::machine::activity::scheduling::SpeechId,
    trace::{GenerationStep, PlayoutStep, Step},
    transcription::continues_word,
};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule},
    record::{Handle, Recording, Shown, TranscriptSetup},
};

// The option is the agent's, else the session's. A non-streaming voice is stamped by the stream
// adapter, one stamp per sentence. A voice that advertises alignment but stamps nothing falls back
// to the model's text (`text_conservation` judges that). The transcript keeps its own text
// (markdown, emoji) and takes the voice's timings: every forwarded piece starts at a stamp the
// voice gave, and a piece with a word shows the word the voice said there (case, punctuation and
// blanks ignored); silent pieces show at the next word's stamp.

/// A forwarded piece: its text, its stamp, whether the voice says it, and its synthesis.
type Forwarded = (String, Option<f64>, bool, usize);

/// The forwarded pieces as words, each its whole text and what of it is said: a word the reply's
/// deltas split, and the markdown glued to it, come as consecutive pieces at one stamp with no
/// blank between them. Each synthesis stamps on its own timeline, so a word the reply's segments
/// split is one word per segment, each stamped by its own synthesis.
fn words(forwarded: &[Forwarded]) -> Vec<(String, String, Option<f64>)> {
    let mut out: Vec<(String, String, Option<f64>, usize)> = Vec::new();
    for (text, start, spoken, segment) in forwarded {
        let said = if *spoken { text.as_str() } else { "" };
        match out.last_mut() {
            Some((word, words, at, of))
                if at.is_some() && at == start && of == segment && continues_word(word, text) =>
            {
                word.push_str(text);
                words.push_str(said);
            }
            _ => out.push((text.clone(), said.to_owned(), *start, *segment)),
        }
    }
    out.into_iter().map(|(word, said, at, _)| (word, said, at)).collect()
}

/// What float arithmetic may leave between a stamp and the pacer's start, in seconds.
const EPSILON: f64 = 1e-6;

pub struct AlignedTranscriptFollowsTts;

impl Rule for AlignedTranscriptFollowsTts {
    const CONTRACT: Contract = Contract {
        id: "aligned_transcript_follows_tts",
        guarantee: "With a voice that aligns its words, the transcript is shown on the voice's stamps: each piece at a stamp the voice gave, each word at the stamp of the word the voice said.",
        examples: &[
            aligned_and_shown_at_stamps,
            a_sentence_shown_from_its_stamp,
            off_forwards_the_model_text,
            a_word_split_across_syntheses,
        ],
        counterexamples: &[
            stamped_while_off,
            model_text_while_on,
            a_stamp_the_voice_never_gave,
            shown_off_its_stamp,
        ],
        probe: None,
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        let setup = r.transcript();
        let (inputs, host, internal) = (r.inputs_view(), r.host_view(), r.internal_view());
        let stamped = r.stamped();
        for speech in host.speeches() {
            let trace = internal.speech(speech.id);
            let mut segment = 0;
            let forwarded: Vec<Forwarded> = trace
                .steps()
                .filter_map(|(_, step)| match step {
                    Step::Generation(GenerationStep::TtsRequested { .. }) => {
                        segment += 1;
                        None
                    }
                    Step::Playout(PlayoutStep::TranscriptForwarded {
                        text,
                        start_time,
                        spoken,
                        ..
                    }) => Some((strip_all_markup(text), *start_time, *spoken, segment)),
                    _ => None,
                })
                .collect();
            for (text, said, start) in &words(&forwarded) {
                check.expect(
                    speech,
                    setup.aligned || start.is_none(),
                    format!("{text:?} was forwarded with the voice's stamp, the option being off"),
                );
                // An adapted voice's stamps are the adapter's, one per sentence.
                let Some(start) = start.filter(|_| !setup.adapted) else { continue };
                let word = normalized(said);
                check.expect(
                    speech,
                    stamped.iter().any(|(_, w, t)| {
                        (t - start).abs() <= EPSILON && (word.is_empty() || normalized(w) == word)
                    }),
                    format!(
                        "{text:?} was forwarded stamped {start:.4}s, which the voice never sent"
                    ),
                );
            }

            let until = speech.done_at().unwrap_or(r.now());
            if setup.aligned
                && setup.stamps
                && speech.completed_normally()
                && trace.synthesis_requested_at().is_some()
                && trace.audio_played()
                && !inputs.voice_failed()
                && !inputs.outputs_touched_by(until)
            {
                // a blank the end released has no word to be stamped for
                let unstamped: Vec<&str> = forwarded
                    .iter()
                    .filter(|(t, s, ..)| s.is_none() && !t.trim().is_empty())
                    .map(|(t, ..)| t.as_str())
                    .collect();
                check.expect(
                    speech,
                    unstamped.is_empty(),
                    format!("the option on, forwarded the model's {unstamped:?}"),
                );
            }

            if setup.synchronized && forwarded.iter().all(|(_, s, ..)| s.is_some()) {
                // Segment by segment: each synthesis is stamped from its own start.
                type Segment<'a> = (Vec<(String, Option<f64>)>, Vec<Shown<'a>>);
                let mut segments: Vec<Segment<'_>> = Vec::new();
                for (at, step) in trace.steps() {
                    match step {
                        Step::Generation(GenerationStep::TtsRequested { .. }) => {
                            segments.push(Default::default())
                        }
                        Step::Playout(PlayoutStep::TranscriptForwarded {
                            text,
                            start_time,
                            ..
                        }) => {
                            if let Some((words, _)) = segments.last_mut() {
                                words.push((strip_all_markup(text), *start_time));
                            }
                        }
                        Step::Playout(PlayoutStep::TranscriptShown {
                            text,
                            start,
                            end,
                            played,
                            ..
                        }) => {
                            if let Some((_, shown)) = segments.last_mut() {
                                shown.push(Shown {
                                    at,
                                    text,
                                    start: *start,
                                    end: *end,
                                    played: *played,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                for (words, shown) in &segments {
                    shown_at_stamps(&speech, words, shown, check);
                }
            }
        }
    }
}

/// Walk the shown tokens along the stamped words, by their position in the joined text.
fn shown_at_stamps(
    speech: &crate::record::SpeechView<'_>,
    forwarded: &[(String, Option<f64>)],
    shown: &[Shown<'_>],
    check: &mut Check,
) {
    // Each stamp's first and past-last character, whitespace ignored, and the stamp. The words of
    // one stamp (an adapted voice's sentence) are said one after the other: the first starts at it.
    let mut words: Vec<(usize, usize, f64)> = Vec::new();
    let mut at = 0;
    for (text, start) in forwarded {
        let len = text.chars().filter(|c| !c.is_whitespace()).count();
        let start = start.unwrap_or_default();
        match words.last_mut() {
            Some((_, last, stamp)) if (*stamp - start).abs() <= EPSILON => *last += len,
            _ => words.push((at, at + len, start)),
        }
        at += len;
    }
    let mut at = 0;
    for token in shown {
        let len = token.text.chars().filter(|c| !c.is_whitespace()).count();
        if len == 0 {
            continue;
        }
        let Some(&(first, _, stamp)) =
            words.iter().find(|(first, last, _)| *first <= at && at < *last)
        else {
            // Shown past what was forwarded: `shown_transcript_is_conserved`'s to judge.
            return;
        };
        if at == first {
            check.expect(
                speech,
                (token.start - stamp).abs() <= EPSILON,
                format!(
                    "{:?} starts at {:.4}s, the voice stamped {stamp:.4}s",
                    token.text, token.start
                ),
            );
        } else {
            check.expect(
                speech,
                token.start >= stamp - EPSILON,
                format!(
                    "{:?} starts at {:.4}s, before its word's stamp {stamp:.4}s",
                    token.text, token.start
                ),
            );
        }
        at += len;
    }
}

fn forwarded(text: &str, start_time: Option<f64>) -> Step {
    Step::Playout(PlayoutStep::TranscriptForwarded {
        speech: SpeechId(1),
        text: text.into(),
        start_time,
        spoken: true,
    })
}

fn shown(text: &str, start: f64) -> Step {
    Step::Playout(PlayoutStep::TranscriptShown {
        speech: SpeechId(1),
        text: text.into(),
        start,
        end: start + 0.005,
        played: std::time::Duration::from_secs_f64(start),
        spoken: true,
    })
}

fn requested() -> Step {
    Step::Generation(GenerationStep::TtsRequested {
        speech: SpeechId(1),
        segment: 0,
        text: "Sure, I".into(),
    })
}

fn setup(aligned: bool) -> TranscriptSetup {
    TranscriptSetup { synchronized: true, aligned, stamps: true, ..TranscriptSetup::default() }
}

/// "Sure, I" stamped at 0 and 5 ms, forwarded as stamped, shown at the stamps ("," after "Sure").
fn aligned_and_shown_at_stamps() -> Recording {
    Authored::new()
        .transcript(setup(true))
        .stamped(0, 0, "Sure, I", &[("Sure, ", 0.0), ("I ", 0.005)])
        .journal(requested())
        .journal(forwarded("Sure, ", Some(0.0)))
        .journal(forwarded("I ", Some(0.005)))
        .journal(shown("Sure", 0.0))
        .journal(shown(",", 0.002))
        .journal(shown(" ", 0.004))
        .journal(shown("I ", 0.005))
        .speech(1, Handle::finished())
        .done()
}

/// An adapted voice stamps "Sure, I" once, at its start: "I" is shown after "Sure,".
fn a_sentence_shown_from_its_stamp() -> Recording {
    Authored::new()
        .transcript(TranscriptSetup { adapted: true, stamps: false, ..setup(true) })
        .journal(requested())
        .journal(forwarded("Sure, ", Some(0.0)))
        .journal(forwarded("I ", Some(0.0)))
        .journal(shown("Sure,", 0.0))
        .journal(shown(" I ", 0.005))
        .speech(1, Handle::finished())
        .done()
}

/// The reply's segments split "Upgrade": each synthesis stamps its part at its own start.
fn a_word_split_across_syntheses() -> Recording {
    Authored::new()
        .transcript(setup(true))
        .stamped(0, 0, "Up", &[("Up", 0.0)])
        .stamped(1, 0, "grade", &[("grade", 0.0)])
        .journal(requested())
        .journal(forwarded("Up", Some(0.0)))
        .journal(requested())
        .journal(forwarded("grade", Some(0.0)))
        .speech(1, Handle::finished())
        .done()
}

fn off_forwards_the_model_text() -> Recording {
    Authored::new()
        .transcript(setup(false))
        .stamped(0, 0, "Sure, I", &[("Sure, ", 0.0), ("I ", 0.005)])
        .journal(forwarded("Sure, I", None))
        .speech(1, Handle::finished())
        .done()
}

fn stamped_while_off() -> Recording {
    Authored::new()
        .transcript(setup(false))
        .stamped(0, 0, "Sure", &[("Sure ", 0.0)])
        .journal(forwarded("Sure ", Some(0.0)))
        .speech(1, Handle::finished())
        .done()
}

/// The option on, a voice stamping every word, and the model's text forwarded.
fn model_text_while_on() -> Recording {
    Authored::new()
        .transcript(setup(true))
        .journal(requested())
        .stamped(0, 0, "Sure", &[("Sure ", 0.0)])
        .journal(forwarded("Sure", None))
        .journal(Step::Playout(PlayoutStep::AudioPlayed { speech: SpeechId(1), frames: 1 }))
        .speech(1, Handle::finished())
        .done()
}

fn a_stamp_the_voice_never_gave() -> Recording {
    Authored::new()
        .transcript(setup(true))
        .stamped(0, 0, "Sure", &[("Sure ", 0.0)])
        .journal(forwarded("Sure ", Some(0.25)))
        .speech(1, Handle::finished())
        .done()
}

fn shown_off_its_stamp() -> Recording {
    Authored::new()
        .transcript(setup(true))
        .stamped(0, 0, "Sure, I", &[("Sure, ", 0.0), ("I ", 0.005)])
        .journal(requested())
        .journal(forwarded("Sure, ", Some(0.0)))
        .journal(forwarded("I ", Some(0.005)))
        .journal(shown("Sure", 0.0))
        .journal(shown(",", 0.002))
        .journal(shown(" I ", 0.004))
        .speech(1, Handle::finished())
        .done()
}

/// A word as the voice and the transcript both mean it: letters and digits, lowercase.
fn normalized(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}
