use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lk_agents_abi::{ChatItem, ChatMessage, Role};
use lk_agents_voice::{
    agent::{Source, Visibility},
    agent_session::machine::activity::scheduling::SpeechId,
    audio_recognition::TurnId,
    events::SessionEvent,
    trace::{GenerationStep, PlayoutStep, Step},
};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule, Subject},
    drive::{Case, Setup},
    input::{AgentText, Count, Input, Millis, Ref, SayInput, UserText},
    record::{Kind, Observed, Recognised, Recording, Sink, SttReport},
};

pub struct SaidWordsFollowTheHeardLines;

impl Rule for SaidWordsFollowTheHeardLines {
    const CONTRACT: Contract = Contract {
        id: "said_words_follow_the_heard_lines",
        guarantee: "Outside a realtime session, what the person said is placed after every agent line they heard begin before they started to say it, by its time in the history and by its place in a request to the model.",
        examples: &[said_after_the_line, said_as_the_line_began],
        counterexamples: &[
            stamped_before_the_line,
            requested_before_the_line,
            stamped_before_the_consoles_line,
        ],
        probe: Some(an_answer_to_a_heard_line),
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        // a realtime model takes its turns from the audio, not from the recogniser's words
        if r.opened().iter().any(|o| o.kind == Kind::Realtime) {
            return;
        }
        let mut messages: Vec<(Observed, &ChatMessage, &Source)> = Vec::new();
        for (at, event) in r.host_view().events() {
            // a corrected message is shown again under its id
            if let SessionEvent::ConversationItemAdded { item, source, .. } = event
                && let ChatItem::Message(m) = &**item
                && messages.iter().all(|(_, seen, _)| seen.id != m.id)
            {
                messages.push((at, m, source));
            }
        }
        let voiced = r.person_view().voiced();
        let spoken = |speech: SpeechId| {
            messages.iter().find(|(_, m, source)| {
                let (Source::Reply { speech: of, .. } | Source::Say { speech: of }) = source else {
                    return false;
                };
                m.role == Role::Assistant && *of == speech
            })
        };
        let heard = r.person_view().heard_speeches().into_iter();
        let lines: Vec<(&ChatMessage, u64)> =
            heard.filter_map(|(speech, at_ms)| Some((spoken(speech)?.1, at_ms))).collect();

        let mut since = None;
        for (at, message, source) in &messages {
            if !matches!(source, Source::UserTurn { .. }) {
                continue;
            }
            let text = message.raw_text_content().unwrap_or_default();
            let after = since.replace(*at);
            // a turn committed with nothing said holds no words to place
            if text.is_empty() {
                continue;
            }
            let begins = |event: &Recognised| {
                let (Recognised::Interim(w) | Recognised::Preflight(w) | Recognised::Final(w)) =
                    event
                else {
                    return false;
                };
                !w.is_empty() && (text.starts_with(w.as_str()) || w.starts_with(text.as_str()))
            };
            let first_word = r.recognition().iter().find(|n| {
                n.at < *at && after.is_none_or(|after| after < n.at) && n.emitted.iter().any(begins)
            });
            let Some(first_word) = first_word else { continue };
            // without a detector the start of the person's voice is not known
            let Some(said) = voiced.iter().rfind(|v| v.told.from < first_word.at) else { continue };
            // words that come late belong to a speech the recogniser heard start earlier
            let started = r.recognition().iter().rfind(|n| {
                n.stt == first_word.stt
                    && n.at <= first_word.at
                    && n.emitted.contains(&Recognised::Start)
            });
            let said_ms = started.map_or(said.from_ms, |s| said.from_ms.min(s.at.at_ms));
            for (line, _) in lines.iter().filter(|(_, heard_ms)| *heard_ms < said_ms) {
                let requested = r.journal().iter().find_map(|(_, step)| match step {
                    Step::Generation(GenerationStep::ChatRequested { ctx_ids, .. }) => {
                        let place = |id: &str| ctx_ids.iter().position(|i| i == id);
                        Some(place(&line.id)? < place(&message.id)?)
                    }
                    _ => None,
                });
                let follows = line.created_at <= message.created_at && requested != Some(false);
                check.expect_with(Subject::Session, follows, || {
                    format!("{text:?}, said from {said_ms} ms, is placed before {}", line.id)
                });
            }
        }
    }
}

const SPEECH: SpeechId = SpeechId(4);

fn stamp(secs: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(secs)
}

fn added(message: ChatMessage, source: Source) -> SessionEvent {
    SessionEvent::ConversationItemAdded {
        item: Box::new(ChatItem::Message(message)),
        agent: "agent".into(),
        source,
        visibility: Visibility::Both,
        presents: Vec::new(),
    }
}

/// The agent's line begins, stamped at 5 s, as `told` by its output.
fn line_begins(authored: Authored, told: Sink) -> Authored {
    let line = ChatMessage::text("line", Role::Assistant, "One moment.", stamp(5));
    authored
        .sink(told)
        .journal_at_once(Step::Playout(PlayoutStep::PlaybackStarted { speech: SPEECH }))
        .session(added(line, Source::Say { speech: SPEECH }))
}

const STARTED: Sink = Sink::Started { segment: 0, accepted: true };

fn voice_starts(authored: Authored) -> Authored {
    authored.later(1_000).sent(Input::VadStart { vad: Ref::new(0), speech_ms: Millis(100) })
}

/// The sentence is recognised and kept in a message stamped at `secs`.
fn sentence(authored: Authored, secs: u64) -> Authored {
    let words = "Back next Thursday.".to_owned();
    let message = ChatMessage::text("said", Role::User, words.clone(), stamp(secs));
    authored
        .recognised(0, SttReport::Final(words.clone()), vec![Recognised::Final(words)])
        .session(added(message, Source::UserTurn { turn: TurnId(1) }))
}

fn requested(authored: Authored, ids: [&str; 2]) -> Recording {
    let request = Step::Generation(GenerationStep::ChatRequested {
        speech: SPEECH,
        step: 0,
        ctx_hash: 0,
        tools: Vec::new(),
        instructions_hash: 0,
        ctx_ids: ids.map(str::to_owned).to_vec(),
        tool_choice: None,
    });
    authored.journal(request).done()
}

fn said_after_the_line() -> Recording {
    let said = sentence(voice_starts(line_begins(Authored::new(), STARTED)), 9);
    requested(said, ["line", "said"])
}

/// The person hears one line, then talks over the start of the next.
fn said_as_the_line_began() -> Recording {
    let first = ChatMessage::text("first", Role::Assistant, "Hello.", stamp(1));
    let greeted = Authored::new()
        .sink(STARTED)
        .journal_at_once(Step::Playout(PlayoutStep::PlaybackStarted { speech: SpeechId(3) }))
        .session(added(first, Source::Say { speech: SpeechId(3) }));
    sentence(line_begins(voice_starts(greeted), STARTED), 4).done()
}

fn stamped_before_the_line() -> Recording {
    sentence(voice_starts(line_begins(Authored::new(), STARTED)), 4).done()
}

fn requested_before_the_line() -> Recording {
    let said = sentence(voice_starts(line_begins(Authored::new(), STARTED)), 9);
    requested(said, ["said", "line"])
}

fn stamped_before_the_consoles_line() -> Recording {
    sentence(voice_starts(line_begins(Authored::new(), Sink::ConsoleReceipt)), 4).done()
}

/// The agent says a line, the person speaks once it has played, and the model is asked to reply.
fn an_answer_to_a_heard_line() -> Case {
    let (segment, vad, utterance) = (Ref::new(0), Ref::new(0), Ref::new(0));
    let inputs = vec![
        Input::Say {
            text: AgentText("One moment.".into()),
            input: SayInput::Words,
            allow: None,
            to_ctx: true,
        },
        Input::Advance { ms: Millis(100) },
        Input::PlayoutStarted { segment },
        Input::Advance { ms: Millis(1_500) },
        Input::PlayoutFinished { segment },
        Input::Advance { ms: Millis(500) },
        Input::MicFrames { mic: Ref::new(0), chunks: Count(5) },
        Input::VadStart { vad, speech_ms: Millis(50) },
        Input::SttStart { stt: Ref::new(0) },
        Input::MicFrames { mic: Ref::new(0), chunks: Count(5) },
        Input::SttFinal { utterance, text: UserText("Back next Thursday.".into()), speaker: None },
        Input::SttEnd { utterance },
        Input::VadEnd { vad, silence_ms: Millis(50) },
        Input::Advance { ms: Millis(2_000) },
    ];
    Case { setup: Setup { stt: true, vad: true, ..Setup::default() }, inputs, ..Case::default() }
}
