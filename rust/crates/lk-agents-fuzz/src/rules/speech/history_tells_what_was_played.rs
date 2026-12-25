use std::time::Duration;

use lk_agents_abi::{
    ChatItem, ChatMessage, Role,
    errors::{ApiError, ErrorKind, ProviderError},
    voice::io::PlaybackSegment,
};
use lk_agents_voice::{
    agent::{Source, Visibility},
    agent_session::machine::activity::scheduling::SpeechId,
    events::{ErrorEvent, ErrorSource, SessionEvent},
    trace::{FailureClass, InterruptCause, InterruptStep, PlayoutStep, SinkCall, SpeechStep, Step},
};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule, Subject},
    drive::{Case, Setup},
    input::{AgentText, Input, Millis, Ref, SayInput},
    record::{Detail, Kind, Line, LineEnd, REPORT_ALLOWANCE_MS, Recording, Sink},
};

// room, avatar and console lines are judged only at a give-up: the case plays none of them

/// One frame: how far a position may lead the speaker's count by rounding.
const FRAME_MS: u64 = 10;

pub struct HistoryTellsWhatWasPlayed;

impl Rule for HistoryTellsWhatWasPlayed {
    const CONTRACT: Contract = Contract {
        id: "history_tells_what_was_played",
        guarantee: "What the history says the person heard of the agent is what the speaker played.",
        examples: &[
            played_to_the_end,
            cut_by_the_person,
            heard_whole_as_the_person_spoke,
            heard_whole_as_the_call_closed,
            heard_whole_as_the_application_interrupted,
            heard_whole_as_the_session_replaced_it,
            heard_whole_as_its_output_failed,
            heard_whole_as_its_output_reset,
            heard_whole_as_its_voice_failed,
            heard_whole_as_its_reply_failed,
            its_report_lost_after_its_length,
        ],
        counterexamples: &[
            saved_whole_part_way,
            cut_by_nothing,
            given_up_inside_its_own_pause,
            kept_past_what_was_played,
        ],
        probe: Some(a_lost_finish),
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        let (person, journal) = (r.person_view(), r.journal());

        // a give-up is judged where it happens, on every output that shows its playback
        for (at, step) in journal {
            let Step::Playout(PlayoutStep::FinishLost { speech, segment, .. }) = step else {
                continue;
            };
            let Some(had) = person.had_its_length(speech.0, *segment, *at) else { continue };
            check.expect_with(Subject::Speech(speech.0), had.is_ok(), || {
                format!("gave up at {} ms on {}", at.at_ms, had.unwrap_err())
            });
        }

        // each line with the speech whose flush handed it over, journalled in the same millisecond
        let lines: Vec<(SpeechId, Line)> = person
            .lines()
            .into_iter()
            .filter_map(|line| {
                let mut owners = journal.iter().filter_map(|(at, step)| match step {
                    Step::Playout(PlayoutStep::SinkCalled { speech, call: SinkCall::Flush })
                        if at.at_ms == line.handed_at.at_ms =>
                    {
                        *speech
                    }
                    _ => None,
                });
                let owner = owners.next().filter(|first| owners.all(|o| o == *first))?;
                Some((owner, line))
            })
            .collect();

        for (at, event) in r.host_view().events() {
            let SessionEvent::ConversationItemAdded { item, source, .. } = event else { continue };
            let ChatItem::Message(m) = &**item else { continue };
            let (Source::Reply { speech, .. } | Source::Say { speech }) = source else { continue };
            if m.role != Role::Assistant {
                continue;
            }
            let mine: Vec<&Line> = lines
                .iter()
                .filter(|(owner, line)| owner == speech && line.handed_at <= at)
                .map(|(_, line)| line)
                .collect();
            if mine.is_empty() {
                continue;
            }
            // how much of a line the speaker played by `until`, never past its length
            let played_by = |line: &Line, until| {
                let until = line.end.map_or(until, |(end, _)| end.min(until));
                let started = line.started_at.filter(|s| *s <= until);
                started
                    .map_or(0, |s| person.playing_time_ms(line.output, s, until))
                    .min(line.length_ms)
            };
            let heard_whole = |line: &&Line| {
                let ended = line.end.is_some_and(|(e, end)| e <= at && end != LineEnd::Cleared);
                ended || played_by(line, at) >= line.length_ms
            };
            let subject = Subject::Speech(speech.0);
            if !m.interrupted {
                for line in &mine {
                    check.expect_with(subject.clone(), heard_whole(line), || {
                        format!(
                            "message {} saved whole at {} ms, {} ms played of a line of {} ms",
                            m.id,
                            at.at_ms,
                            played_by(line, at),
                            line.length_ms
                        )
                    });
                }
                continue;
            }

            let before = || journal.iter().take_while(|(step_at, _)| *step_at <= at);
            let cause = before().find_map(|(step_at, step)| match step {
                Step::Interrupt(InterruptStep::Interrupted { speech: s, cause, .. })
                    if s == speech =>
                {
                    Some(match cause {
                        InterruptCause::ByAudioActivity | InterruptCause::UserTurn => {
                            "the person spoke"
                        }
                        InterruptCause::Closing => "the call closed",
                        InterruptCause::OutputFailed => "its output failed",
                        InterruptCause::Host => "the application interrupted",
                        InterruptCause::OutputReplaced
                        | InterruptCause::Detector
                        | InterruptCause::Superseded
                        | InterruptCause::ScheduleRejected
                        | InterruptCause::ModelSwapped
                        | InterruptCause::RunCancelled
                        | InterruptCause::VoiceTask => "the session replaced it",
                    })
                }
                Step::Playout(PlayoutStep::SinkReset { speech: s }) if s == speech => {
                    Some("its output reset")
                }
                Step::Speech(SpeechStep::ReplyFailed { speech: s, .. }) if s == speech => {
                    Some("its reply failed")
                }
                Step::Emitted(SessionEvent::Error(e))
                    if e.source == ErrorSource::Tts
                        && !e.recoverable
                        && e.speech == Some(*speech) =>
                {
                    Some("its voice failed")
                }
                Step::Playout(PlayoutStep::FinishLost { speech: s, segment, .. })
                    if s == speech
                        && person
                            .had_its_length(s.0, *segment, *step_at)
                            .is_none_or(|h| h.is_ok()) =>
                {
                    Some("its report was lost after its length")
                }
                _ => None,
            });
            let Some(cause) = cause else {
                check.expect_with(subject, false, || {
                    format!("message {} saved interrupted at {} ms, cut by nothing", m.id, at.at_ms)
                });
                continue;
            };
            // heard whole and saved interrupted: the history says less than the person heard
            match mine.iter().all(heard_whole) {
                true => check.excuse(cause),
                false => check.expect(subject.clone(), true, ""),
            }

            // the words kept for a cut line run to the position the session stopped it at
            for (cut_at, step) in before() {
                let Step::Playout(PlayoutStep::PlaybackFinished {
                    speech: s,
                    position,
                    interrupted: true,
                }) = step
                else {
                    continue;
                };
                if s != speech {
                    continue;
                }
                let Some(line) = mine.iter().rfind(|l| l.handed_at <= *cut_at) else { continue };
                let (kept, heard) = (position.as_millis() as u64, played_by(line, *cut_at));
                check.expect_with(subject.clone(), kept <= heard + FRAME_MS, || {
                    format!(
                        "message {} keeps words to {kept} ms of a line played for {heard} ms",
                        m.id
                    )
                });
            }
        }
    }
}

const SPEECH: SpeechId = SpeechId(4);
const KEY: PlaybackSegment = PlaybackSegment { attachment: 1, segment: 1 };

fn saved(interrupted: bool) -> SessionEvent {
    let mut message =
        ChatMessage::text("item_1", Role::Assistant, "Let me check.", std::time::UNIX_EPOCH);
    message.interrupted = interrupted;
    SessionEvent::ConversationItemAdded {
        item: Box::new(ChatItem::Message(message)),
        agent: "agent".into(),
        source: Source::Say { speech: SPEECH },
        visibility: Visibility::Both,
        presents: Vec::new(),
    }
}

/// A line of 2 s of the speech, begun at once, 1 s of it played.
fn line() -> Authored {
    Authored::new()
        .opens(Kind::Segment, Detail::Segment(KEY))
        .sink(Sink::Flush { output: 0, segment: 0, ms: 2_000 })
        .journal_at_once(Step::Playout(PlayoutStep::SinkCalled {
            speech: Some(SPEECH),
            call: SinkCall::Flush,
        }))
        .sink(Sink::Started { segment: 0, accepted: true })
        .later(1_000)
}

fn cleared() -> Authored {
    line().sink(Sink::Clear { output: 0, segments: vec![0] })
}

fn played_to_the_end() -> Recording {
    line()
        .later(1_000)
        .sink(Sink::Played { segment: 0, accepted: true })
        .session(saved(false))
        .done()
}

fn saved_whole_part_way() -> Recording {
    line().session(saved(false)).done()
}

fn interrupted(cause: InterruptCause) -> Step {
    Step::Interrupt(InterruptStep::Interrupted { speech: SPEECH, cause, force: false })
}

fn cut_by_the_person() -> Recording {
    cleared().journal(interrupted(InterruptCause::UserTurn)).session(saved(true)).done()
}

fn cut_by_nothing() -> Recording {
    cleared().session(saved(true)).done()
}

/// The line played whole, then the session marked it interrupted for `step`.
fn whole_then(step: Step) -> Recording {
    line().later(1_000).journal(step).session(saved(true)).done()
}

/// The person began to speak as the line ended.
fn heard_whole_as_the_person_spoke() -> Recording {
    whole_then(interrupted(InterruptCause::ByAudioActivity))
}

/// The call closed over the line's last frames.
fn heard_whole_as_the_call_closed() -> Recording {
    whole_then(interrupted(InterruptCause::Closing))
}

/// The application called `interrupt()`.
fn heard_whole_as_the_application_interrupted() -> Recording {
    whole_then(interrupted(InterruptCause::Host))
}

/// A newer reply took the line's place.
fn heard_whole_as_the_session_replaced_it() -> Recording {
    whole_then(interrupted(InterruptCause::Superseded))
}

/// The output raised on a frame.
fn heard_whole_as_its_output_failed() -> Recording {
    whole_then(interrupted(InterruptCause::OutputFailed))
}

/// The output reset its count, so the session keeps what it counted before.
fn heard_whole_as_its_output_reset() -> Recording {
    whole_then(Step::Playout(PlayoutStep::SinkReset { speech: SPEECH }))
}

/// The voice failed for good, reported as an error.
fn heard_whole_as_its_voice_failed() -> Recording {
    whole_then(Step::Emitted(SessionEvent::Error(Box::new(ErrorEvent {
        source: ErrorSource::Tts,
        recoverable: false,
        error: ProviderError::Local(ApiError::new(ErrorKind::Server, "voice provider is down")),
        speech: Some(SPEECH),
        processor_failure: None,
    }))))
}

/// The model's reply failed, reported as an error.
fn heard_whole_as_its_reply_failed() -> Recording {
    whole_then(Step::Speech(SpeechStep::ReplyFailed {
        speech: SPEECH,
        class: FailureClass::NonRetryable,
    }))
}

fn gave_up() -> Step {
    Step::Playout(PlayoutStep::FinishLost {
        speech: SPEECH,
        segment: KEY,
        position: Duration::ZERO,
    })
}

/// The output never reported the line finished, and the session gave up after its length.
fn its_report_lost_after_its_length() -> Recording {
    line().later(1_000 + REPORT_ALLOWANCE_MS).journal(gave_up()).session(saved(true)).done()
}

/// Paused 1 s in for 3 s, resumed, and given up on 500 ms later with 500 ms still to play.
fn given_up_inside_its_own_pause() -> Recording {
    line()
        .sink(Sink::Paused { output: 0 })
        .later(3_000)
        .sink(Sink::Resumed { output: 0 })
        .later(500)
        .journal(gave_up())
        .session(saved(true))
        .done()
}

/// Cut 1 s into the line, the words kept to 1.5 s.
fn kept_past_what_was_played() -> Recording {
    cleared()
        .journal(interrupted(InterruptCause::UserTurn))
        .journal(Step::Playout(PlayoutStep::PlaybackFinished {
            speech: SPEECH,
            position: Duration::from_millis(1_500),
            interrupted: true,
        }))
        .session(saved(true))
        .done()
}

/// The speaker plays a line whose finish is lost on the way, and the session stops waiting for it.
fn a_lost_finish() -> Case {
    let say = Input::Say {
        text: AgentText("Hello there.".into()),
        input: SayInput::Words,
        allow: None,
        to_ctx: true,
    };
    let segment = Ref::new(0);
    let inputs = vec![
        say,
        Input::Advance { ms: Millis(100) },
        Input::PlayoutStarted { segment },
        Input::Advance { ms: Millis(1_500) },
        Input::PlayoutFinishLost { segment },
        Input::Advance { ms: Millis(8_000) },
    ];
    Case { setup: Setup::default(), inputs, ..Case::default() }
}
