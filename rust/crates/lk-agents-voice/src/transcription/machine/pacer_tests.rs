use super::*;

fn paced(text: &str, audio_secs: f64) -> TranscriptPacer {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for ev in [
        TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new(text),
            start_time: None,
            end_time: None,
        },
        TranscriptPacerEvent::TextEnd,
        TranscriptPacerEvent::Audio { secs: audio_secs },
        TranscriptPacerEvent::AudioEnd,
    ] {
        p = p.step(ev).0;
    }
    p
}

fn warned(effects: &[TranscriptSyncEffect]) -> Vec<TranscriptPacerWarning> {
    effects
        .iter()
        .filter_map(|e| match e {
            TranscriptSyncEffect::Warn(w) => Some(*w),
            _ => None,
        })
        .collect()
}

// Catches: an event out of order (a missing rotation upstream) silently changing a segment
// instead of being warned about and ignored, or a segment that finished early never reporting
// what was heard.
#[test]
fn events_out_of_order_are_warned_and_change_nothing() {
    let text = || TranscriptPacerEvent::Text {
        chunk: lk_agents_abi::TranscriptChunk::new("late"),
        start_time: None,
        end_time: None,
    };
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for ev in [text(), TranscriptPacerEvent::TextEnd] {
        p = p.step(ev).0;
    }
    let (p, effects) = p.step(text());
    assert_eq!(warned(&effects), [TranscriptPacerWarning::TextAfterEnd]);
    let (p, _) = p.step(TranscriptPacerEvent::Audio { secs: 0.2 });
    let (p, _) = p.step(TranscriptPacerEvent::AudioEnd);
    let (p, effects) = p.step(TranscriptPacerEvent::AudioEnd);
    assert_eq!(warned(&effects), [TranscriptPacerWarning::AudioAfterEnd]);

    // Audio first: the text's end is what ends the inputs.
    let mut q = TranscriptPacer::new(TranscriptPacerOptions::default());
    for ev in [
        text(),
        TranscriptPacerEvent::Audio { secs: 0.2 },
        TranscriptPacerEvent::AudioEnd,
        TranscriptPacerEvent::TextEnd,
    ] {
        let (next, effects) = q.step(ev);
        assert!(warned(&effects).is_empty());
        q = next;
    }
    assert!(q.text_ended() && q.audio_ended());

    // Finished before the inputs ended: warned, and still heard once.
    let early = TranscriptPacer::new(TranscriptPacerOptions::default()).step(text()).0;
    let finish = TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(50),
        interrupted: false,
    };
    let (early, effects) = early.step(finish.clone());
    assert_eq!(warned(&effects), [TranscriptPacerWarning::PlaybackFinishedTooEarly]);
    assert_eq!(
        effects.iter().filter(|e| matches!(e, TranscriptSyncEffect::ReportHeard(_))).count(),
        1
    );
    let (early, effects) = early.step(TranscriptPacerEvent::Position(Duration::from_millis(60)));
    assert_eq!(warned(&effects), [TranscriptPacerWarning::AfterFinished]);
    let (early, effects) = early.step(TranscriptPacerEvent::Close);
    assert!(effects.is_empty() && early.is_over());
    let (_, effects) = early.step(finish);
    assert_eq!(warned(&effects), [TranscriptPacerWarning::AfterClose]);
    let _ = p;
}

// Catches: an aligned delta (a TTS that reports where each word starts) planned on the
// estimated pace instead of its own onset.
#[test]
fn an_aligned_delta_starts_where_the_voice_says() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for ev in [
        TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new("one "),
            start_time: Some(0.0),
            end_time: None,
        },
        TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new("two"),
            start_time: Some(1.0),
            end_time: None,
        },
        TranscriptPacerEvent::TextEnd,
        TranscriptPacerEvent::Audio { secs: 2.0 },
        TranscriptPacerEvent::AudioEnd,
    ] {
        p = p.step(ev).0;
    }
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(900)));
    assert_eq!(shown(&effects), "one", "the second word starts at its aligned onset, 1 s");
    let (_, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(1900)));
    assert_eq!(shown(&effects), " two");
}

// Catches: a sentence stamped whole (a voice behind the `StreamAdapter`) reaching the pacer word by
// word, each with the sentence's start, and every word planned at that start: a cut soon after it
// kept the whole sentence as heard.
#[test]
fn the_words_of_one_stamp_are_said_one_after_the_other() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for word in ["one ", "two ", "three ", "four"] {
        let (next, _) = p.step(TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new(word),
            start_time: Some(0.0),
            end_time: None,
        });
        p = next;
    }
    for ev in [
        TranscriptPacerEvent::TextEnd,
        TranscriptPacerEvent::Audio { secs: 2.0 },
        TranscriptPacerEvent::AudioEnd,
    ] {
        p = p.step(ev).0;
    }
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(800)));
    assert_eq!(shown(&effects), "one two", "two of four words in 0.8 of 2 s");
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(800),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("one"), "\"two\" was still playing");
}

fn shown(effects: &[TranscriptSyncEffect]) -> String {
    effects
        .iter()
        .filter_map(|e| match e {
            TranscriptSyncEffect::PublishWord { chunk, .. } => Some(chunk.text.as_str()),
            _ => None,
        })
        .collect()
}

// A word is shown halfway through its delay and counted heard only once the whole delay passed:
// a cut keeps the words whose audio ended, not the one playing.
#[test]
fn a_cut_keeps_the_words_whose_audio_ended() {
    // Four one-hyphen words over 0.4 s: 0.1 s each, shown at 0.05, 0.15, ...
    let p = paced("one two three four", 0.4);
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(160)));
    assert_eq!(shown(&effects), "one two");
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(160),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("one"), "\"two\" was shown but still playing");
}

// Catches: a sink that reports no progress (`DataStreamAudioOutput`, an avatar) cut after
// seconds of speech leaving nothing heard, so the interrupted reply had no item and the caller
// no transcript.
#[test]
fn a_cut_without_progress_hears_up_to_the_reported_playhead() {
    let p = paced("one two three four", 0.4);
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(260),
        interrupted: true,
    });
    assert_eq!(shown(&effects), "one two three");
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("one two"));
}

// A word shows when its audio starts: at a pause, every word that started is already out and the
// pause adds none; a cut there hears only the words that ended.
#[test]
fn a_pause_shows_no_word_ahead_of_the_playhead() {
    let p = paced("one two three four", 0.4);
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(120)));
    assert_eq!(shown(&effects).trim_end(), "one two");
    let (p, effects) = p.step(TranscriptPacerEvent::Paused);
    assert_eq!(shown(&effects), "", "nothing more than what started");
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(120),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("one"), "\"two\" was shown but still playing");
}

// An aligned word starts at its stamp: a pause before it shows nothing (the pause shows only
// a word already playing).
#[test]
fn a_pause_shows_no_aligned_word_ahead_of_its_stamp() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for (raw, at) in [("one ", 0.0), ("two ", 0.2)] {
        p = p
            .step(TranscriptPacerEvent::Text {
                chunk: lk_agents_abi::TranscriptChunk::new(raw),
                start_time: Some(at),
                end_time: None,
            })
            .0;
    }
    p = p.step(TranscriptPacerEvent::Audio { secs: 0.4 }).0;
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(100)));
    assert_eq!(shown(&effects), "one");
    let (_, effects) = p.step(TranscriptPacerEvent::Paused);
    assert_eq!(shown(&effects), "", "nothing after \"one\" has started by the pause at 0.1 s");
}

// An aligned word's audio is over at the TTS's `end_time`, however long its hyphens pace it: a
// cut after it keeps it.
#[test]
fn an_aligned_word_ends_at_its_stamp() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for (raw, at) in [("Okay. ", 0.0), ("I've ", 0.01)] {
        let ev = TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new(raw),
            start_time: Some(at),
            end_time: Some(at + 0.01),
        };
        p = p.step(ev).0;
    }
    p = p.step(TranscriptPacerEvent::Audio { secs: 0.24 }).0;
    let (p, _) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(240)));
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(240),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("Okay. I've"));
}

// An aligned delta's trailing space, paced a hyphen past the word, holds back no stamped word
// after it.
#[test]
fn a_paced_space_holds_back_no_stamped_word() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for (raw, at, end) in
        [("That's ", 0.0, None), ("outside ", 0.008, None), ("what", 0.016, Some(0.03))]
    {
        let ev = TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new(raw),
            start_time: Some(at),
            end_time: end,
        };
        p = p.step(ev).0;
    }
    p = p.step(TranscriptPacerEvent::TextEnd).0;
    let (_, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(120)));
    assert_eq!(shown(&effects).trim_end(), "That's outside what");
}

// A word's audio is over once the next one's starts: an adapted voice stamps a whole sentence,
// its first word paced at the standard rate until the audio ended, the rest at the segment's.
#[test]
fn a_word_ends_where_the_next_starts() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    let ev = TranscriptPacerEvent::Text {
        chunk: lk_agents_abi::TranscriptChunk::new("one two three "),
        start_time: Some(0.0),
        end_time: None,
    };
    p = p.step(ev).0;
    p = p.step(TranscriptPacerEvent::Audio { secs: 0.03 }).0;
    // "one" shows at the start, paced at the standard rate (to 0.26 s).
    p = p.step(TranscriptPacerEvent::Position(Duration::ZERO)).0;
    p = p.step(TranscriptPacerEvent::TextEnd).0;
    p = p.step(TranscriptPacerEvent::AudioEnd).0;
    let (p, _) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(25)));
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(25),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("one two"));
}

// Catches: words placed at the prior rate before the audio was complete left waiting past its end,
// or shown before the playhead reached them, once its length was known.
#[test]
fn the_words_fill_the_audio_once_it_is_complete() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    for event in [
        TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk::new("one two three"),
            start_time: None,
            end_time: None,
        },
        TranscriptPacerEvent::TextEnd,
        TranscriptPacerEvent::Audio { secs: 0.3 },
        TranscriptPacerEvent::AudioEnd,
    ] {
        p = p.step(event).0;
    }
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::ZERO));
    assert_eq!(shown(&effects).trim_end(), "one");
    let (_, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(290)));
    assert_eq!(shown(&effects).trim_end(), " two three", "every word starts inside the audio");
}

// Catches: a word the reply's deltas split (`Tuesda` + `y`, forwarded at one stamp) counted as two,
// the first heard the moment the second began, so a cut mid-word kept `Tuesda` in the history;
// and the list marker leading it (`- `, silent) heard on its own, kept as a stray `-` (survey
// seed 152).
#[test]
fn a_cut_mid_word_keeps_no_part_of_it() {
    let mut p = TranscriptPacer::new(TranscriptPacerOptions::default());
    let pieces = [
        ("Monday.\n", 0.0, 0.2, true),
        ("- ", 0.2, 0.2, false),
        ("Tuesda", 0.2, 0.5, true),
        ("y ", 0.2, 0.5, true),
    ];
    for (raw, at, end, spoken) in pieces {
        let ev = TranscriptPacerEvent::Text {
            chunk: lk_agents_abi::TranscriptChunk {
                spoken,
                ..lk_agents_abi::TranscriptChunk::new(raw)
            },
            start_time: Some(at),
            end_time: Some(end),
        };
        p = p.step(ev).0;
    }
    p = p.step(TranscriptPacerEvent::Audio { secs: 0.6 }).0;
    let (p, effects) = p.step(TranscriptPacerEvent::Position(Duration::from_millis(300)));
    assert_eq!(shown(&effects).trim_end(), "Monday.\n- Tuesday");
    let (_, effects) = p.step(TranscriptPacerEvent::PlaybackFinished {
        position: Duration::from_millis(300),
        interrupted: true,
    });
    let heard = effects.iter().find_map(|e| match e {
        TranscriptSyncEffect::ReportHeard(h) => Some(h.text.clone()),
        _ => None,
    });
    assert_eq!(heard.as_deref(), Some("Monday."), "\"Tuesday\" was still playing");
}

// Catches: a line break that arrives inside spoken text (`"\n\nOnce"`) lost, so the word before
// it ends no break and its list item's pause anchors nothing.
#[test]
fn a_line_break_inside_spoken_text_breaks_the_word_before_it() {
    let pacer = TranscriptPacer::new(TranscriptPacerOptions::default());
    let ev = TranscriptPacerEvent::Text {
        chunk: TranscriptChunk::new("run it\n\nOnce done, a lone — dash"),
        start_time: None,
        end_time: None,
    };
    let (pacer, _) = pacer.step(ev);
    let (pacer, _) = pacer.step(TranscriptPacerEvent::TextEnd);
    let at = |text: &str| pacer.untimed.iter().find(|w| w.text.trim() == text).expect(text);
    assert!(at("it").line_break);
    assert_eq!(at("lone").mark, Some(crate::transcription::estimate::Break::Clause));
}
