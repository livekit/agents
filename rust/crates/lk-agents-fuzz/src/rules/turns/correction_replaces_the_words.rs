use std::collections::BTreeSet;

use lk_agents_abi::{ChatItem, Role, SpeechEvent, SpeechEventType, voice::events::Leg};
use lk_agents_voice::agent_session::machine::activity::scheduling::{SpeechId, SpeechKind};
use lk_agents_voice::agent::Source;
use lk_agents_voice::audio_recognition::observation::RecognitionObservation;
use lk_agents_voice::events::{SessionEvent, SpeechOutcome, UserTranscriptEvent};
use lk_agents_voice::trace::{
    GenerationStep, HandoffStep, InputStep, InterruptCause, InterruptStep, SpeechStep, Step,
};

use crate::{
    authored::Authored,
    check::{Check, Contract, Rule, Subject},
    record::{Kind, Observed, Recognised, Recording, StorageOperation, StorageStep, SttReport},
};

pub struct CorrectionReplacesTheWords;

impl Rule for CorrectionReplacesTheWords {
    const CONTRACT: Contract = Contract {
        id: "correction_replaces_the_words",
        guarantee: "The final of an utterance whose interim a committed turn took replaces those words in that turn's user message, as no turn of its own, and an empty final changes nothing; a reply none of which was heard is made again from the corrected record, and one partly heard plays on.",
        examples: &[
            corrected_before_the_reply_played,
            corrected_while_the_reply_plays,
            corrected_beside_a_generate_reply,
            the_next_streams_first_words,
            handed_off_before_the_final,
        ],
        counterexamples: &[
            correction_dropped,
            dropped_in_a_later_utterance,
            dropped_before_the_close,
            empty_final_corrected,
            restarted_after_playback,
            correction_not_saved,
        ],
        probe: None,
    };

    fn on_complete(r: &Recording, check: &mut Check) {
        // A realtime model hears the audio itself: the recogniser's words are not its record.
        if r.opened().iter().any(|o| o.kind == Kind::Realtime) {
            return;
        }
        let messages = user_messages(r);
        for (at, step) in r.journal() {
            let Step::Emitted(SessionEvent::UserInputCorrected { item_id, text, .. }) = step else {
                continue;
            };
            check.expect(Subject::Session, !text.is_empty(), "an empty final corrected words");
            let Some(held) = item_id else { continue };
            corrected(r, check, &messages, held, *at, text);
        }
        every_late_final_corrects(r, check);
    }
}

/// A correction of `held`: its last version reads `text`, the thread saves that, no user message
/// of its own appears, and its reply is made again only while none of it was heard.
fn corrected(
    r: &Recording,
    check: &mut Check,
    messages: &[UserMessage],
    held: &str,
    at: Observed,
    text: &str,
) {
    let last = messages.iter().rev().find(|m| m.id == held);
    check.expect(
        Subject::Session,
        last.is_some_and(|m| m.text.contains(text)),
        format!("the correction {text:?} never reached {held}"),
    );
    // A turn saved after the correction saves the whole conversation: its thread holds the same
    // words, unless a fault cost the store its writes.
    if saved_after(r, at)
        && let Some(saved) = saved_text(r, held)
    {
        check.expect(
            Subject::Session,
            saved.contains(text),
            format!("the thread saved {held} as {saved:?}, not with {text:?}"),
        );
    }
    // Only a user turn's message can be the correction's own: one a host command added in the same
    // instant (`generate_reply(user_input=)`) is that command's.
    let within = |o: &Observed| o.seq >= at.seq && o.at_ms == at.at_ms;
    let first_seen = |id: &str| messages.iter().find(|m| m.id == id).map(|m| m.at);
    check.expect(
        Subject::Session,
        !messages.iter().any(|m| m.turn && within(&m.at) && first_seen(&m.id) == Some(m.at)),
        format!("the correction {text:?} added a user message of its own"),
    );
    reply_after(r, check, messages, held, at, text);
}

/// A recogniser's stream gives the final of words a turn already took: it corrects them, unless
/// it says the same, or the record moved on first.
fn every_late_final_corrects(r: &Recording, check: &mut Check) {
    // each final with its utterance's interims; the session counts a stream's utterances from 1
    let mut finals = Vec::new();
    let streams: BTreeSet<u32> = r.recognition().iter().map(|report| report.stt).collect();
    for stt in streams {
        let mut utterance = 0;
        let mut interims: Vec<(Observed, &str)> = Vec::new();
        for report in r.recognition().iter().filter(|report| report.stt == stt) {
            for event in &report.emitted {
                match event {
                    Recognised::Start => {
                        utterance += 1;
                        interims.clear();
                    }
                    Recognised::Interim(text) | Recognised::Preflight(text) => {
                        interims.push((report.at, text.trim()));
                    }
                    Recognised::Final(text) => {
                        let interims = std::mem::take(&mut interims);
                        finals.push((utterance, interims, report.at, text.trim()));
                    }
                    Recognised::End => {}
                }
            }
        }
    }
    let journal = r.journal();
    for (utterance, interims, late, text) in finals {
        // the session made one of the interims final before the provider did
        let taken = journal.iter().rev().find_map(|(at, step)| match step {
            Step::Emitted(SessionEvent::UserInputTranscribed(t))
                if t.is_final && t.ev.utterance == Some(utterance) && *at < late =>
            {
                let words = t.ev.best_alternative()?.text.trim();
                interims.iter().any(|(heard, i)| heard < at && *i == words).then_some((*at, words))
            }
            _ => None,
        });
        let Some((taken, words)) = taken else { continue };
        if text.is_empty() || text == words {
            continue;
        }
        let since = || {
            let steps = journal.iter().filter(|(at, _)| *at > taken && at.at_ms <= late.at_ms);
            steps.map(|(_, step)| step)
        };
        let moved_on = since().any(|step| {
            matches!(
                step,
                Step::Input(InputStep::LegItemDiscarded { leg: Leg::Stt, .. })
                    | Step::Handoff(
                        HandoffStep::AgentUpdated { .. }
                            | HandoffStep::TaskEntered { .. }
                            | HandoffStep::TaskEnded { .. }
                    )
                    | Step::Emitted(SessionEvent::Close { .. })
            )
        });
        // the first is the turn that took them; an empty one moves nothing on
        let turns = since().filter(|step| {
            matches!(step, Step::Decided(RecognitionObservation::EndOfTurn(turn))
                if !turn.new_transcript.is_empty())
        });
        if moved_on || turns.count() > 1 {
            continue;
        }
        let corrects = journal.iter().any(|(at, step)| {
            *at > late
                && matches!(step, Step::Emitted(SessionEvent::UserInputCorrected { text: t, .. })
                    if t == text)
        });
        check.expect(
            Subject::Session,
            corrects,
            format!("at {} ms the final {text:?} never corrected {words:?}", late.at_ms),
        );
    }
}

/// Whether a turn's save was asked after `at` and answered.
fn saved_after(r: &Recording, at: Observed) -> bool {
    let storage = r.host_view().storage();
    storage.iter().any(|(o, step)| {
        o.seq > at.seq
            && matches!(
                step,
                StorageStep::Answered { operation: StorageOperation::Settle, result: Ok(()), .. }
            )
    }) && storage.iter().any(|(o, step)| {
        o.seq > at.seq
            && matches!(step, StorageStep::Requested { operation: StorageOperation::Settle, .. })
    })
}

/// The text the thread saved `id` with, from a store that met no fault.
fn saved_text(r: &Recording, id: &str) -> Option<String> {
    let storage = r.host_view().storage();
    let faulted = storage.iter().any(|(_, step)| {
        matches!(step, StorageStep::PartitionSettled { faulted: true, .. })
            || matches!(step, StorageStep::Fault { .. })
    });
    if faulted {
        return None;
    }
    storage.iter().rev().find_map(|(_, step)| match step {
        StorageStep::Saved { items } => items.iter().find_map(|item| match item {
            ChatItem::Message(m) if m.id == id && m.role == Role::User => m.raw_text_content(),
            _ => None,
        }),
        _ => None,
    })
}

/// One version of a user message the host was shown.
struct UserMessage {
    at: Observed,
    id: String,
    text: String,
    /// A user turn made it, not a host command.
    turn: bool,
}

/// Every version of every user message the host was shown.
fn user_messages(r: &Recording) -> Vec<UserMessage> {
    r.journal()
        .iter()
        .filter_map(|(o, step)| match step {
            Step::Emitted(SessionEvent::ConversationItemAdded { item, source, .. }) => {
                match &**item {
                    ChatItem::Message(m) if m.role == Role::User => Some(UserMessage {
                        at: *o,
                        id: m.id.clone(),
                        text: m.raw_text_content().unwrap_or_default(),
                        turn: matches!(source, Source::UserTurn { .. }),
                    }),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

/// The reply made with the corrected turn: made again when none of it was heard, left playing
/// when some was.
fn reply_after(
    r: &Recording,
    check: &mut Check,
    messages: &[UserMessage],
    held: &str,
    at: Observed,
    text: &str,
) {
    let within = |o: &Observed| o.seq >= at.seq && o.at_ms == at.at_ms;
    let Some(committed) = messages.iter().find(|m| m.id == held).map(|m| m.at) else { return };
    // A newer turn since: the reply being made is that one's.
    if messages.iter().any(|m| m.at.seq > committed.seq && m.at.seq < at.seq && m.id != held) {
        return;
    }
    let journal = r.journal();
    // Made in the instant the message was committed, just before it.
    let made_with = |o: &Observed| o.at_ms == committed.at_ms && o.seq < committed.seq;
    let reply = journal.iter().rev().find_map(|(o, step)| match step {
        Step::Emitted(SessionEvent::SpeechCreated {
            speech,
            kind: SpeechKind::TurnReply | SpeechKind::Preemptive,
            ..
        }) if made_with(o) => Some(*speech),
        _ => None,
    });
    let Some(reply) = reply else { return };
    let before = |o: &Observed| o.seq < at.seq;
    let done = journal.iter().any(|(o, s)| {
        before(o) && matches!(s, Step::Emitted(SessionEvent::SpeechDone { speech, .. }) if *speech == reply)
    });
    let interrupted_before = journal.iter().any(|(o, s)| {
        before(o)
            && matches!(s, Step::Interrupt(InterruptStep::Interrupted { speech, .. }) if *speech == reply)
    });
    if done || interrupted_before {
        return;
    }
    let played = journal.iter().any(|(o, s)| {
        before(o)
            && matches!(s, Step::Speech(SpeechStep::AgentStartedSpeaking { speech }) if *speech == reply)
    });
    let cut_now = journal.iter().any(|(o, s)| {
        within(o)
            && matches!(s, Step::Interrupt(InterruptStep::Interrupted { speech, cause: InterruptCause::Superseded, .. }) if *speech == reply)
    });
    if played {
        check.expect(
            Subject::Speech(reply.0),
            !cut_now,
            "a reply partly heard was cut for a correction",
        );
        return;
    }
    check.expect(
        Subject::Speech(reply.0),
        cut_now,
        format!("a reply none of which was heard was not made again for {text:?}"),
    );
    let again = journal.iter().find_map(|(o, s)| match s {
        Step::Emitted(SessionEvent::SpeechCreated {
            speech, kind: SpeechKind::TurnReply, ..
        }) if within(o) => Some(*speech),
        _ => None,
    });
    let Some(again) = again else {
        check.expect(Subject::Speech(reply.0), false, "no reply was made again");
        return;
    };
    // Its model request reads the corrected message.
    if let Some((asked, ids)) = journal.iter().find_map(|(o, s)| match s {
        Step::Generation(GenerationStep::ChatRequested { speech, ctx_ids, .. })
            if *speech == again =>
        {
            Some((*o, ctx_ids))
        }
        _ => None,
    }) {
        let read = messages.iter().rev().find(|m| m.id == held && m.at.seq <= asked.seq);
        check.expect(
            Subject::Speech(again.0),
            ids.iter().any(|id| id == held) && read.is_some_and(|m| m.text.contains(text)),
            format!("the reply made again did not read {text:?}"),
        );
    }
}

fn user(id: &str, text: &str) -> Step {
    let turn = Source::UserTurn { turn: lk_agents_voice::audio_recognition::TurnId(1) };
    user_from(id, text, turn)
}

fn user_from(id: &str, text: &str, source: Source) -> Step {
    Step::Emitted(SessionEvent::ConversationItemAdded {
        item: Box::new(ChatItem::Message(lk_agents_abi::ChatMessage::text(
            id,
            Role::User,
            text,
            std::time::UNIX_EPOCH,
        ))),
        agent: "agent".into(),
        source,
        visibility: lk_agents_voice::agent::Visibility::Both,
        presents: Vec::new(),
    })
}

/// The session made the interim "hello" of the stream's n-th utterance final as its turn committed.
fn promoted_of(utterance: u64) -> Step {
    let mut ev = SpeechEvent::new(SpeechEventType::FinalTranscript);
    ev.alternatives = vec![lk_agents_abi::SpeechData::new("en", "hello")];
    ev.utterance = Some(utterance);
    Step::Emitted(SessionEvent::UserInputTranscribed(Box::new(UserTranscriptEvent {
        has_onset: false,
        ev,
        is_final: true,
        speaking: None,
        item_id: None,
        segment: "SG_1".into(),
    })))
}

fn corrected_event(text: &str) -> Step {
    Step::Emitted(SessionEvent::UserInputCorrected {
        segment: "SG_1".into(),
        item_id: Some("item_1".into()),
        text: text.into(),
    })
}

fn created(speech: u64) -> Step {
    Step::Emitted(SessionEvent::SpeechCreated {
        speech: SpeechId(speech),
        kind: SpeechKind::TurnReply,
        user_initiated: false,
    })
}

fn interrupted(speech: u64) -> Step {
    Step::Interrupt(InterruptStep::Interrupted {
        speech: SpeechId(speech),
        cause: InterruptCause::Superseded,
        force: true,
    })
}

fn requested(speech: u64, ids: &[&str]) -> Step {
    Step::Generation(GenerationStep::ChatRequested {
        speech: SpeechId(speech),
        step: 0,
        ctx_hash: 0,
        tools: Vec::new(),
        instructions_hash: 0,
        ctx_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        tool_choice: None,
    })
}

/// The recogniser finishes the sentence of its n-th stream.
fn finished(authored: Authored, stt: u32, text: &str) -> Authored {
    let text = text.to_owned();
    authored.recognised(stt, SttReport::Final(text.clone()), vec![Recognised::Final(text)])
}

/// The turn committed with the interim "hello", its reply not yet heard.
fn committed() -> Authored {
    Authored::new()
        .recognised(
            0,
            SttReport::Interim("hello".into()),
            vec![Recognised::Start, Recognised::Interim("hello".into())],
        )
        .journal(promoted_of(1))
        .journal_at_once(created(1))
        .journal_at_once(user("item_1", "hello"))
}

/// The late final rewrites the message and the reply is made again from it.
fn corrected_before_the_reply_played() -> Recording {
    corrected_and_made_again().journal(requested(2, &["item_1"])).done()
}

fn corrected_and_made_again() -> Authored {
    finished(committed(), 0, "hello there")
        .journal(corrected_event("hello there"))
        .journal_at_once(user("item_1", "hello there"))
        .journal_at_once(interrupted(1))
        .journal_at_once(created(2))
}

/// A `generate_reply(user_input=)` lands in the instant of the correction: its message is the
/// command's, not one the correction added (seed 1729).
fn corrected_beside_a_generate_reply() -> Recording {
    use lk_agents_voice::agent_session::machine::activity::scheduling::SpeechId;
    corrected_and_made_again()
        .journal_at_once(Step::Emitted(SessionEvent::SpeechCreated {
            speech: SpeechId(3),
            kind: SpeechKind::GenerateReply,
            user_initiated: true,
        }))
        .journal_at_once(user_from("item_2", "my number is 555", Source::UserInput {
            speech: SpeechId(3),
        }))
        .journal(requested(2, &["item_1"]))
        .done()
}

/// The reply plays when the final comes: the message is rewritten, the reply plays on.
fn corrected_while_the_reply_plays() -> Recording {
    finished(playing(), 0, "hello there")
        .journal(corrected_event("hello there"))
        .journal_at_once(user("item_1", "hello there"))
        .later(5_000)
        .journal(Step::Emitted(SessionEvent::SpeechDone {
            speech: SpeechId(1),
            outcome: SpeechOutcome::Completed,
        }))
        .storage(settled(false))
        .storage(settled(true))
        .storage(saved("hello there"))
        .done()
}

fn playing() -> Authored {
    committed().journal(Step::Speech(SpeechStep::AgentStartedSpeaking { speech: SpeechId(1) }))
}

fn settled(answered: bool) -> StorageStep {
    let (speech, operation) = (1, StorageOperation::Settle);
    if answered {
        StorageStep::Answered { speech, operation, result: Ok(()), delivered: true }
    } else {
        StorageStep::Requested { speech, operation }
    }
}

fn saved(text: &str) -> StorageStep {
    StorageStep::Saved {
        items: vec![ChatItem::Message(lk_agents_abi::ChatMessage::text(
            "item_1", Role::User, text, std::time::UNIX_EPOCH,
        ))],
    }
}

/// The history reads the full words, the saved thread still the words they replaced.
fn correction_not_saved() -> Recording {
    finished(playing(), 0, "hello there")
        .journal(corrected_event("hello there"))
        .journal_at_once(user("item_1", "hello there"))
        .later(5_000)
        .storage(settled(false))
        .storage(settled(true))
        .storage(saved("hello"))
        .done()
}

/// The late final never reaches the message.
fn correction_dropped() -> Recording {
    finished(playing(), 0, "hello there").later(5_000).done()
}

/// Another stream numbers its first sentence as the corrected one was, and nothing took its words.
fn the_next_streams_first_words() -> Recording {
    let next = corrected_and_made_again().journal(requested(2, &["item_1"])).recognised(
        1,
        SttReport::Interim("thanks".into()),
        vec![Recognised::Start, Recognised::Interim("thanks".into())],
    );
    finished(next, 1, "thanks a lot").done()
}

/// The first sentence is corrected, and a turn took the interim of the second.
fn second_sentence_taken() -> Authored {
    corrected_and_made_again()
        .journal(requested(2, &["item_1"]))
        .recognised(0, SttReport::Ended, vec![Recognised::End])
        .recognised(
            0,
            SttReport::Interim("hello".into()),
            vec![Recognised::Start, Recognised::Interim("hello".into())],
        )
        .journal(promoted_of(2))
}

fn handed_off_before_the_final() -> Recording {
    let handed_off = second_sentence_taken().journal(Step::Handoff(HandoffStep::AgentUpdated {
        agent: "billing".into(),
        tools: 0,
        chat_ctx: false,
        stt_reopened: false,
        vad_reopened: false,
        legs: Default::default(),
    }));
    finished(handed_off, 0, "hello again").done()
}

fn dropped_in_a_later_utterance() -> Recording {
    finished(second_sentence_taken(), 0, "hello again").done()
}

/// The late final never reaches the message, and the call closes a while later.
fn dropped_before_the_close() -> Recording {
    finished(playing(), 0, "hello there")
        .later(5_000)
        .journal(Step::Emitted(SessionEvent::Close {
            reason: lk_agents_abi::voice::events::CloseReason::UserInitiated,
            error: None,
        }))
        .done()
}

/// An empty final took back the words the turn committed with.
fn empty_final_corrected() -> Recording {
    finished(playing(), 0, "")
        .journal(corrected_event(""))
        .journal_at_once(user("item_1", ""))
        .done()
}

/// The reply was heard, and the correction cut it to make it again.
fn restarted_after_playback() -> Recording {
    finished(playing(), 0, "hello there")
        .journal(corrected_event("hello there"))
        .journal_at_once(user("item_1", "hello there"))
        .journal_at_once(interrupted(1))
        .journal_at_once(created(2))
        .done()
}
