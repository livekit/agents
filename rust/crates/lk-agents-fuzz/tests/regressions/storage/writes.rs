//! A voice turn's durable points: each store write, and what the partition keeps if the worker
//! crashes right after it.

use lk_agents_abi::{ChatItem, Role};
use lk_agents_fuzz::drive::{Run, Setup, StorageSetup, simulate};
use lk_agents_fuzz::input::{
    AgentText, Input, Millis, Ref, SayInput, ToolAnswer, ToolArgs, TurnMode, UserText,
};
use lk_agents_fuzz::record::{DurableWrite, StorageStep};

use DurableWrite::{Acquire, Checkpoint, Commit, Renewal};

/// The simulated wall clock at session time zero, in Unix milliseconds.
const WALL_EPOCH_MS: i64 = 1_704_067_200_000;

/// One applied write, and the partition it left.
#[derive(Debug)]
struct Wrote {
    at_ms: u64,
    write: DurableWrite,
    items: Vec<ChatItem>,
    /// Immutable `value` journal entries, every write so far.
    values: usize,
    /// Those whose payload an earlier entry already holds.
    repeated: usize,
    /// How long after the write its lease lapses; `None` once released.
    lease_left_ms: Option<i64>,
}

impl Wrote {
    /// The conversation a crash right after this write keeps, one line per item.
    fn kept(&self) -> Vec<String> {
        conversation(&self.items)
    }
}

fn conversation(items: &[ChatItem]) -> Vec<String> {
    items
        .iter()
        .filter_map(|item| match item {
            ChatItem::Message(m) if m.role == Role::User => {
                Some(format!("user: {}", m.raw_text_content().unwrap_or_default().trim()))
            }
            ChatItem::Message(m) if m.role == Role::Assistant => {
                let cut = if m.interrupted { " (cut)" } else { "" };
                Some(format!("agent: {}{cut}", m.raw_text_content().unwrap_or_default().trim()))
            }
            ChatItem::FunctionCall(call) => Some(format!("call: {}", call.name)),
            ChatItem::FunctionCallOutput(output) => Some(format!("output: {}", output.name)),
            _ => None,
        })
        .collect()
}

fn setup() -> Setup {
    Setup {
        vad: true,
        stt: true,
        turn: TurnMode::Stt,
        tools: vec!["lookup".into()],
        storage: Some(StorageSetup { trace_writes: true, ..StorageSetup::default() }),
        ..Setup::default()
    }
}

/// The person says `text`. As on a call, local VAD hears the end first and the recogniser's
/// final follows 250 ms later.
fn user_says(utterance: u32, text: &str) -> Vec<Input> {
    vec![
        Input::VadStart { vad: Ref::new(0), speech_ms: Millis(300) },
        Input::SttStart { stt: Ref::new(0) },
        Input::Advance { ms: Millis(300) },
        Input::VadEnd { vad: Ref::new(0), silence_ms: Millis(500) },
        Input::Advance { ms: Millis(250) },
        Input::SttFinal {
            utterance: Ref::new(utterance),
            text: UserText(text.into()),
            speaker: None,
        },
        Input::SttEnd { utterance: Ref::new(utterance) },
        Input::Advance { ms: Millis(1_000) },
    ]
}

/// `segment` plays for `ms`, then finishes: the person heard all of it.
fn plays(segment: u32, ms: u64) -> Vec<Input> {
    vec![
        Input::PlayoutStarted { segment: Ref::new(segment) },
        Input::Advance { ms: Millis(ms) },
        Input::PlayoutProgressed { segment: Ref::new(segment), ms: Millis(ms) },
        Input::PlayoutFinished { segment: Ref::new(segment) },
        Input::Advance { ms: Millis(50) },
    ]
}

/// A `say` whose words arrive as `sentences`, each its own segment, each heard over `ms`.
fn says(sentences: &[&str], ms: u64) -> Vec<Input> {
    let mut inputs = vec![
        Input::Say {
            text: AgentText(String::new()),
            input: SayInput::TextStream,
            allow: None,
            to_ctx: true,
        },
        Input::Advance { ms: Millis(50) },
    ];
    for (segment, sentence) in sentences.iter().enumerate() {
        inputs.push(Input::FeedText { stream: Ref::new(0), text: AgentText((*sentence).into()) });
        inputs.push(Input::Advance { ms: Millis(50) });
        inputs.extend(plays(segment as u32, ms));
    }
    inputs.push(Input::FeedEnd { stream: Ref::new(0) });
    inputs.push(Input::Advance { ms: Millis(2_000) });
    inputs
}

fn writes(inputs: &[Input]) -> Vec<Wrote> {
    writes_with(&setup(), inputs)
}

fn writes_with(setup: &Setup, inputs: &[Input]) -> Vec<Wrote> {
    let run = simulate(async {
        let mut run = Run::start(setup, 0, Default::default()).await;
        for input in inputs {
            run.apply(input).await;
        }
        run
    });
    let storage = run.record.host_view().storage();
    let writes: Vec<Wrote> = storage
        .iter()
        .filter_map(|(at, step)| match step {
            StorageStep::Wrote { write, items, journal, lease_until_ms } => Some(Wrote {
                at_ms: at.at_ms,
                write: *write,
                items: items.clone(),
                values: journal.iter().filter(|e| e.r#type == "value").count(),
                repeated: {
                    let values: Vec<_> = journal
                        .iter()
                        .filter(|e| e.r#type == "value")
                        .map(|e| &e.payload)
                        .collect();
                    let distinct: std::collections::BTreeSet<_> =
                        values.iter().map(|payload| payload.to_string()).collect();
                    values.len() - distinct.len()
                },
                lease_left_ms: lease_until_ms.map(|until| until - WALL_EPOCH_MS - at.at_ms as i64),
            }),
            _ => None,
        })
        // Binding the call writes before any turn.
        .skip_while(|wrote| wrote.write != Acquire)
        .collect();
    for wrote in &writes {
        eprintln!(
            "{:>6} ms {:?} lease {:?} values {} kept {:?}",
            wrote.at_ms,
            wrote.write,
            wrote.lease_left_ms,
            wrote.values,
            wrote.kept()
        );
    }
    writes
}

fn kinds(writes: &[Wrote]) -> Vec<DurableWrite> {
    writes.iter().map(|wrote| wrote.write).collect()
}

/// A turn answered in one model call: the user's words and the reply become durable together,
/// in the commit. A crash before it keeps nothing of the turn.
#[test]
fn a_spoken_reply_is_acquired_then_committed() {
    let mut inputs = user_says(0, "Book me a table for two.");
    inputs.extend([
        Input::LlmText { chat: Ref::new(0), text: AgentText("Which evening works best?".into()) },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(100) },
    ]);
    inputs.extend(plays(0, 3_000));
    let writes = writes(&inputs);

    assert_eq!(kinds(&writes), [Acquire, Commit]);
    assert!(writes[0].kept().is_empty(), "the acquire writes no conversation");
    assert_eq!(
        writes[1].kept(),
        ["user: Book me a table for two.", "agent: Which evening works best?"]
    );
}

/// A tool's intent is saved before it runs and its result before the model reads it: a crash
/// during the tool keeps the call without a result, which is reconciled, never run again.
#[test]
fn a_tool_turn_saves_the_tool_intent_and_its_result() {
    let mut inputs = user_says(0, "Is Friday free?");
    inputs.extend([
        Input::LlmToolCall {
            chat: Ref::new(0),
            name: "lookup".into(),
            args: ToolArgs(r#"{"label":"friday"}"#.into()),
        },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(1_000) },
        Input::ToolAnswered {
            tool: Ref::new(0),
            answer: ToolAnswer::Value,
            text: AgentText("Friday is free.".into()),
        },
        Input::Advance { ms: Millis(500) },
        Input::LlmText { chat: Ref::new(1), text: AgentText("Friday is free.".into()) },
        Input::LlmEnd { chat: Ref::new(1) },
        Input::Advance { ms: Millis(100) },
    ]);
    inputs.extend(plays(0, 2_000));
    let writes = writes(&inputs);

    assert_eq!(kinds(&writes), [Acquire, Checkpoint, Checkpoint, Commit]);
    assert_eq!(writes[1].kept(), ["user: Is Friday free?", "call: lookup"]);
    assert_eq!(writes[2].kept(), ["user: Is Friday free?", "call: lookup", "output: lookup"]);
    assert_eq!(
        writes[3].kept(),
        ["user: Is Friday free?", "call: lookup", "output: lookup", "agent: Friday is free."]
    );
}

/// Heard speech is saved once its oldest unsaved words are 5 s old, not per segment: a crash
/// mid-reply loses at most the last 5 s of what the person heard, and never keeps words they
/// did not hear.
#[test]
fn heard_speech_is_durable_within_five_seconds() {
    let sentences = ["One. ", "Two. ", "Three. ", "Four. ", "Five. ", "Six. "];
    let segment_ms = 2_000;
    let writes = writes(&says(&sentences, segment_ms));

    assert_eq!(kinds(&writes), [Acquire, Checkpoint, Commit]);
    // In progress, the heard words are saved as a cut reply until the reply ends.
    assert_eq!(writes[1].kept(), ["agent: One. Two. Three. (cut)"]);
    assert_eq!(writes[2].kept(), ["agent: One. Two. Three. Four. Five. Six."]);
    for (segment, sentence) in sentences.iter().enumerate() {
        // `says` finishes each segment's playout this long into the session.
        let heard_at = 50 + segment as u64 * (segment_ms + 100) + 50 + segment_ms;
        let saved = writes
            .iter()
            .find(|wrote| wrote.kept().iter().any(|line| line.contains(sentence.trim())))
            .expect("every heard sentence is saved");
        // The checkpoint is sent 5 s after; the fake database answers within milliseconds.
        assert!(saved.at_ms <= heard_at + 5_010, "{sentence} saved at {}", saved.at_ms);
        let unheard_before = writes.iter().filter(|wrote| wrote.at_ms < heard_at);
        for wrote in unheard_before {
            let kept = wrote.kept().concat();
            assert!(!kept.contains(sentence.trim()), "{sentence} saved before it was heard");
        }
    }
}

/// An interruption mid-reply commits only the words heard, marked cut; nothing unheard is saved
/// before or after.
#[test]
fn an_interrupted_reply_keeps_only_what_was_heard() {
    let mut inputs = says(&["Your table is booked. "], 2_000);
    inputs.truncate(inputs.len() - 2);
    inputs.extend([
        Input::FeedText { stream: Ref::new(0), text: AgentText("It is by the window.".into()) },
        Input::Advance { ms: Millis(50) },
        Input::Interrupt { force: true, wait: false },
        Input::Advance { ms: Millis(2_000) },
    ]);
    // The output reports only the playout the case scripts: the second segment never played.
    let setup = Setup { sync_transcription: true, lagging_output: true, ..setup() };
    let writes = writes_with(&setup, &inputs);

    assert_eq!(kinds(&writes), [Acquire, Commit]);
    let kept = writes[1].kept();
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert!(kept[0].starts_with("agent: Your table is booked."), "{kept:?}");
    assert!(kept[0].ends_with("(cut)"), "{kept:?}");
    assert!(!kept[0].contains("by the window."), "unheard words were saved: {kept:?}");
}

/// A turn's writes renew its lease: only a 10 s stretch with no write sends a renewal, and a
/// crash right after any write leaves the partition to the next holder within 30 s.
#[test]
fn writes_renew_the_lease_and_a_crash_frees_it_within_thirty_seconds() {
    let mut inputs = user_says(0, "Is Friday free?");
    inputs.extend([
        Input::LlmToolCall {
            chat: Ref::new(0),
            name: "lookup".into(),
            args: ToolArgs(r#"{"label":"friday"}"#.into()),
        },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(25_000) },
        Input::ToolAnswered {
            tool: Ref::new(0),
            answer: ToolAnswer::Value,
            text: AgentText("Friday is free.".into()),
        },
        Input::Advance { ms: Millis(500) },
        Input::LlmText { chat: Ref::new(1), text: AgentText("Friday is free.".into()) },
        Input::LlmEnd { chat: Ref::new(1) },
        Input::Advance { ms: Millis(100) },
    ]);
    inputs.extend(plays(0, 2_000));
    let writes = writes(&inputs);

    assert_eq!(kinds(&writes), [Acquire, Checkpoint, Renewal, Renewal, Checkpoint, Commit]);
    // Each renewal is sent a full 10 s after the request that last renewed, write or renewal.
    for (renewed, previous) in [(2, 1), (3, 2)] {
        let after = writes[renewed].at_ms - writes[previous].at_ms;
        assert!((9_990..=10_010).contains(&after), "{after} ms between renewals");
    }
    for wrote in &writes {
        if let Some(left) = wrote.lease_left_ms {
            assert!((29_990..=30_000).contains(&left), "{wrote:?}");
        }
    }
}

/// Across a call of many tool turns, each write stores only what changed: the history stays the
/// partition's rows, and a value is written once. A row that dropped a field the history carries
/// (the recogniser's model) made every tool checkpoint rewrite the whole history and dialogue as
/// values, again on each turn.
#[test]
fn many_tool_turns_store_each_message_once() {
    let turns = 8;
    let mut inputs = Vec::new();
    for turn in 0..turns {
        inputs.extend(user_says(turn, &format!("Is slot {turn} free?")));
        inputs.extend([
            Input::LlmToolCall {
                chat: Ref::new(2 * turn),
                name: "lookup".into(),
                args: ToolArgs(format!(r#"{{"label":"slot {turn}"}}"#)),
            },
            Input::LlmEnd { chat: Ref::new(2 * turn) },
            Input::Advance { ms: Millis(600) },
            Input::ToolAnswered {
                tool: Ref::new(turn),
                answer: ToolAnswer::Value,
                text: AgentText(format!("Slot {turn} is free.")),
            },
            Input::Advance { ms: Millis(500) },
            Input::LlmText {
                chat: Ref::new(2 * turn + 1),
                text: AgentText(format!("Slot {turn} is free.")),
            },
            Input::LlmEnd { chat: Ref::new(2 * turn + 1) },
            Input::Advance { ms: Millis(100) },
        ]);
        inputs.extend(plays(turn, 2_000));
    }
    let writes = writes(&inputs);

    let kept = writes.last().expect("writes").kept();
    let count = |line: &str| kept.iter().filter(|kept| kept.as_str() == line).count();
    assert_eq!(count("output: lookup"), turns as usize, "every turn's tool ran: {kept:?}");
    let checkpoints = writes.iter().filter(|wrote| wrote.write == Checkpoint).count();
    assert!(checkpoints >= 2 * turns as usize, "a tool turn checkpoints intent and result");
    assert!(writes.iter().all(|wrote| wrote.repeated == 0), "a value was written twice");
    let values = writes.last().map_or(0, |wrote| wrote.values);
    assert!(values <= kept.len(), "{values} values for {} messages", kept.len());
}

/// The output reports the reply played to its end, then its finish arrives past the allowance
/// (a slow transport): the reply is saved as heard to the confirmed progress, marked cut as its
/// finish was never confirmed. It was dropped with the whole turn, the user's words included.
#[test]
fn a_late_playback_finish_keeps_the_heard_reply() {
    let mut inputs = user_says(0, "Book me a table for two.");
    inputs.extend([
        Input::LlmText { chat: Ref::new(0), text: AgentText("Which evening works best?".into()) },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(100) },
        Input::PlayoutStarted { segment: Ref::new(0) },
    ]);
    // Progress every 500 ms to the audio's end (the output refuses progress past it).
    for _ in 0..10 {
        inputs.push(Input::Advance { ms: Millis(500) });
        inputs.push(Input::PlayoutProgressed { segment: Ref::new(0), ms: Millis(500) });
    }
    inputs.extend([
        Input::Advance { ms: Millis(2_500) },
        Input::PlayoutFinished { segment: Ref::new(0) },
        Input::Advance { ms: Millis(1_000) },
    ]);
    let writes = writes(&inputs);

    let last = writes.last().expect("writes");
    assert_eq!(
        last.kept(),
        ["user: Book me a table for two.", "agent: Which evening works best? (cut)"]
    );
}

/// The reply fails before a word of it is heard: the person's words were heard by the agent and
/// are committed all the same. The failed turn was abandoned, the user's words with it.
#[test]
fn a_failed_reply_still_commits_what_the_person_said() {
    let mut inputs = user_says(0, "Book me a table for two.");
    // The model fails, and each retry fails too.
    for chat in 0..6 {
        inputs.push(Input::LlmFail { chat: Ref::new(chat) });
        inputs.push(Input::Advance { ms: Millis(5_000) });
    }
    let writes = writes(&inputs);

    let last = writes.last().expect("writes");
    assert_eq!(last.write, Commit, "{writes:?}");
    assert_eq!(last.kept(), ["user: Book me a table for two."]);
}

/// The voice conversation is stored once, as the partition's rows: no write copies it into
/// immutable `value` journal entries.
#[test]
fn the_voice_history_is_not_copied_into_the_journal() {
    let mut inputs = user_says(0, "Book me a table for two.");
    inputs.extend([
        Input::LlmText { chat: Ref::new(0), text: AgentText("Which evening works best?".into()) },
        Input::LlmEnd { chat: Ref::new(0) },
        Input::Advance { ms: Millis(100) },
    ]);
    inputs.extend(plays(0, 3_000));
    inputs.extend(user_says(1, "Friday."));
    inputs.extend([
        Input::LlmText { chat: Ref::new(1), text: AgentText("Friday it is.".into()) },
        Input::LlmEnd { chat: Ref::new(1) },
        Input::Advance { ms: Millis(100) },
    ]);
    inputs.extend(plays(1, 2_000));
    let writes = writes(&inputs);

    assert_eq!(kinds(&writes), [Acquire, Commit, Acquire, Commit]);
    assert_eq!(writes.last().map(|wrote| wrote.values), Some(0));
}
