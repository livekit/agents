use super::*;
use std::sync::{Arc, Weak};

use lk_agents_abi::BoxFuture;
use lk_agents_abi::session::{SessionCheckpoint, SessionCommands};
use lk_agents_abi::storage::StorageError;
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::text_session::{SessionSnapshot, SessionStateSink};
use lk_agents_abi::voice::store::VoiceHistory;
use lk_agents_fuzz::drive::{Policy, simulate};
use lk_agents_fuzz::fakes::a2a_peer::{PeerScript, question, result};
use lk_agents_fuzz::input::TurnMode;
use lk_agents_runtime::persistence::session_binding::SessionBinding;
use parking_lot::Mutex;
use tokio::sync::Semaphore;

/// The frontend delegates `request`, then lets `ms` pass.
async fn delegate(run: &mut Run, call: &mut Call, request: &str, ms: u64) {
    call.next_call = Some(request.into());
    call.prompt(run).await;
    call.advance(run, ms).await;
}

/// The person answers with `words`, and the frontend forwards them through the remote tool.
async fn answer(run: &mut Run, call: &mut Call, words: &str, ms: u64) {
    call.say(run, words).await;
    call.next_call = Some(words.into());
    call.advance(run, ms).await;
}

fn count(steps: &[RemoteStep], want: impl Fn(&RemoteStep) -> bool) -> usize {
    steps.iter().filter(|step| want(step)).count()
}

/// What each call reads in the conversation, in order.
fn outputs(run: &Run) -> Vec<String> {
    use lk_agents_abi::voice::session::VoiceSession as _;
    let history = run.registry.session().unwrap().agent_chat_ctx();
    let outputs = history.into_iter().filter_map(|item| match item {
        lk_agents_abi::ChatItem::FunctionCallOutput(output) => Some(output.output),
        _ => None,
    });
    outputs.collect()
}

fn print(steps: &[RemoteStep]) {
    for step in steps {
        println!("{step:?}");
    }
}

// Catches: a remote question handed to the session again when a later progress burst, an answer
// or the next question replays the task's state, so the person is asked twice.
#[test]
fn each_remote_question_is_presented_once_through_progress_bursts() {
    simulate(async {
        let script = PeerScript { asks: 2, progress: 4, work_ms: 150, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, true), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 3_000).await;
        answer(&mut run, &mut call, "Friday", 3_000).await;
        answer(&mut run, &mut call, "Eight in the evening", 3_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        for k in 1..=2 {
            let asked = question("task-1", k);
            assert_eq!(
                count(
                    &steps,
                    |s| matches!(s, RemoteStep::Presented { text, .. } if *text == asked)
                ),
                1,
                "question {k} was not presented exactly once"
            );
        }
    });
}

// Catches: an answer whose acknowledgement was lost after the peer applied it being sent again,
// so the remote booking receives the person's reply twice; or the result leaving the first call,
// though the session forwarded the answer itself.
#[test]
fn a_reply_whose_acknowledgement_was_lost_reaches_the_peer_once() {
    simulate(async {
        let script = PeerScript { asks: 1, lost_ack: true, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, true), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 3_000).await;
        answer(&mut run, &mut call, "Friday", 3_000).await;
        let outputs = outputs(&run);
        assert!(
            matches!(outputs.as_slice(), [first, answer]
                    if *first == result("task-1") && answer.contains("already forwarding")),
            "{outputs:?}"
        );
        // The frontend tries again with the same words; the peer already has them.
        call.next_call = Some("Friday".into());
        call.prompt(&mut run).await;
        call.advance(&mut run, 3_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        assert!(steps.iter().any(|s| matches!(s, RemoteStep::AckLost { .. })));
        assert_eq!(
            count(&steps, |s| matches!(s, RemoteStep::Received { text, .. } if text == "Friday")),
            1,
            "the person's reply reached the peer more than once"
        );
    });
}

/// The conversation's store, slow to open one checkpoint.
struct SlowStore {
    store: SessionBinding,
    /// How many checkpoints open before the held one.
    held_after: Mutex<Option<usize>>,
    gate: Semaphore,
}

impl SessionStateSink for SlowStore {
    fn bind_commands(&self, commands: Weak<dyn SessionCommands>) -> Result<(), StorageError> {
        self.store.bind_commands(commands)
    }

    fn checkpoint_voice<'a>(
        &'a self,
        history: VoiceHistory,
    ) -> BoxFuture<'a, Result<Arc<dyn SessionCheckpoint>, StorageError>> {
        Box::pin(async move {
            let left = self.held_after.lock().take();
            *self.held_after.lock() = left.and_then(|left| left.checked_sub(1));
            if left == Some(0) {
                self.gate.acquire().await.expect("the gate stays open").forget();
            }
            self.store.checkpoint_voice(history).await
        })
    }

    fn restore(&self) -> Result<Option<SessionSnapshot>, StorageError> {
        self.store.restore()
    }

    fn stage_voice(&self, state: SessionSnapshot) -> Result<(), StorageError> {
        self.store.stage_voice(state)
    }

    fn publish<'a>(
        &'a self,
        cx: &Cx,
        state: SessionSnapshot,
    ) -> BoxFuture<'a, Result<serde_json::Value, StorageError>> {
        self.store.publish(cx, state)
    }
}

/// The person answers "Friday" and its final transcript corrects that to "Friday." while the
/// store holds the checkpoint `held_after` others, `heard_ms` into the reply. What the task
/// received, and what its call returned.
async fn corrected_while_saving(held_after: usize, heard_ms: u64) -> (Vec<String>, Vec<String>) {
    let script = PeerScript { asks: 1, progress: 0, ..PeerScript::default() };
    let setup = Setup { stt: true, turn: TurnMode::Manual, ..frontend(script, true) };
    let store = Arc::new(SlowStore {
        store: SessionBinding::memory(),
        held_after: Mutex::new(None),
        gate: Semaphore::new(0),
    });
    let sink = store.clone();
    let mut run = Run::start_with(&setup, 0, Default::default(), move |args, _| {
        args.session_sink = Some(sink);
    })
    .await;
    let mut call = Call::new();
    delegate(&mut run, &mut call, "Book a table for two", 3_000).await;
    let (utterance, speaker) = (Ref::new(0), None);
    run.apply(&Input::SttStart { stt: Ref::new(0) }).await;
    run.apply(&Input::SttInterim { utterance, text: UserText("Friday".into()), speaker }).await;
    call.advance(&mut run, 100).await;
    let models = call.answered.len();
    run.apply(&Input::CommitTurn { skip_reply: false }).await;
    *store.held_after.lock() = Some(held_after);
    while call.answered.len() == models {
        call.advance(&mut run, 10).await;
    }
    call.advance(&mut run, heard_ms).await;
    run.apply(&Input::SttFinal { utterance, text: UserText("Friday.".into()), speaker }).await;
    call.advance(&mut run, 100).await;
    store.gate.add_permits(1);
    call.advance(&mut run, 3_000).await;
    let failures = call.hang_up(&mut run).await;
    let steps = steps(&run);
    print(&steps);
    assert!(remote_failures(&failures).is_empty(), "{failures:?}");
    let answers = steps.iter().filter_map(|s| match s {
        RemoteStep::Received { answering: Some(_), text, .. } => Some(text.clone()),
        _ => None,
    });
    let returned = steps.iter().filter_map(|s| match s {
        RemoteStep::Returned { outcome, .. } => outcome.clone(),
        _ => None,
    });
    (answers.collect(), returned.collect())
}

// Catches: a final transcript that rewrites the matched answer while its send waits for the
// store. The send was refused, the task's own call failed with it, and the answer was lost.
#[test]
fn an_answer_corrected_while_its_send_waits_reaches_the_task_once() {
    for heard_ms in [10, 1_000] {
        let sent: Vec<_> = (0..8)
            .map(|held_after| {
                let (answers, returned) = simulate(corrected_while_saving(held_after, heard_ms));
                let at = format!("checkpoint {held_after} held, {heard_ms} ms of the reply heard");
                assert_eq!(answers.len(), 1, "{at}: the task received {answers:?}");
                assert!(
                    matches!(&returned[..], [outcome] if outcome.contains(&result("task-1"))),
                    "{at}: the call returned {returned:?}"
                );
                answers.concat()
            })
            .collect();
        assert!(sent.contains(&"Friday.".to_owned()), "no correction came before its send");
        assert!(sent.contains(&"Friday".to_owned()), "no correction came after its send");
    }
}

// Catches: the task's result resolving the call twice, or reaching the later call that only
// forwarded the person's answer.
#[test]
fn the_result_resolves_its_original_call_once() {
    simulate(async {
        let script = PeerScript { asks: 1, progress: 1, work_ms: 200, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, true), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 3_000).await;
        answer(&mut run, &mut call, "Friday", 5_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        let original = steps
            .iter()
            .find_map(|s| match s {
                RemoteStep::BodyStarted { call, .. } => Some(call.clone()),
                _ => None,
            })
            .unwrap();
        let booked = result("task-1");
        let returned: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                RemoteStep::Returned { call, outcome: Some(o) } if o.contains(&booked) => {
                    Some(call.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(returned, [original], "the result did not return once, to its own call");
    });
}

// Catches: the task's outcome reaching the session before the notice that a later call's message
// continued the task, so the result is written above the change it answers.
#[test]
fn a_result_right_after_a_change_is_on_the_changes_call() {
    for schedule in 0..64 {
        simulate(async move {
            // every other peer replies to the change right before the outcome, on the same stream
            let progress = (schedule % 2) as u8;
            let lost_ack = schedule % 4 > 1;
            let script = PeerScript { progress, lost_ack, work_ms: 0, ..PeerScript::default() };
            let mut run = Run::start(&frontend(script, true), schedule, Policy::TaskOrder).await;
            let mut call = Call::new();
            // the words match no question, so the session leaves them to the frontend's call
            call.recognised = r#"{"candidates":[],"unclear":false}"#;
            call.verdict = r#"{"action":"continue","candidate":0,"response":null}"#;
            delegate(&mut run, &mut call, "Book a table for two", 1_000).await;
            answer(&mut run, &mut call, "Friday", 1_000).await;
            let outputs = outputs(&run);
            call.hang_up(&mut run).await;
            assert!(
                matches!(outputs.as_slice(), [first, change]
                        if first.contains("has ended") && *change == result("task-1")),
                "schedule {schedule}: {outputs:?}"
            );
        });
    }
}

// Catches: hanging up while the desk works cancelling the remote task: ending the call stops the
// local wait only.
#[test]
fn hanging_up_leaves_the_remote_task_running() {
    simulate(async {
        let script = PeerScript { asks: 0, progress: 2, work_ms: 20_000, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, false), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 3_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        assert!(steps.iter().any(|s| matches!(s, RemoteStep::Returned { outcome: None, .. })));
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::CancelReceived { .. })), 0);
    });
}

// Catches: a delegation still waiting on its response stream after the session exited: every
// body settles and every stream it opened at the peer is closed.
#[test]
fn hanging_up_settles_the_delegation_and_closes_its_stream() {
    simulate(async {
        let script = PeerScript { asks: 1, progress: 3, work_ms: 5_000, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, false), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 1_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        let opened = count(&steps, |s| matches!(s, RemoteStep::StreamOpened { .. }));
        assert!(opened > 0);
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::StreamClosed { .. })), opened);
        assert_eq!(
            count(&steps, |s| matches!(s, RemoteStep::BodySettled { .. })),
            count(&steps, |s| matches!(s, RemoteStep::BodyStarted { .. }))
        );
    });
}

// Catches: a remote task that works for a minute without a word failing its call with the
// stream's read timeout while the task keeps running, so its result is lost.
#[test]
fn a_silent_minute_of_remote_work_still_delivers_its_result_once() {
    simulate(async {
        let script = PeerScript { asks: 0, progress: 0, work_ms: 60_000, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, false), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 70_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::Received { .. })), 1, "one send");
        let returned: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                RemoteStep::Returned { outcome, .. } => Some(outcome.clone()),
                _ => None,
            })
            .collect();
        let booked = result("task-1");
        assert!(
            matches!(returned.as_slice(), [Some(outcome)] if outcome.contains(&booked)),
            "the result did not return once and alone: {returned:?}"
        );
    });
}

// Catches: a silent remote task whose session ends failing, cancelling or leaving its
// delegation waiting: the call stops waiting, the task is left running, every stream closes.
#[test]
fn hanging_up_on_a_silent_remote_task_leaves_it_running_and_settles() {
    simulate(async {
        let script = PeerScript { asks: 0, progress: 0, work_ms: 60_000, ..PeerScript::default() };
        let mut run = Run::start(&frontend(script, false), 0, Default::default()).await;
        let mut call = Call::new();
        delegate(&mut run, &mut call, "Book a table for two", 50_000).await;
        let failures = call.hang_up(&mut run).await;
        let steps = steps(&run);
        print(&steps);
        assert!(remote_failures(&failures).is_empty(), "{failures:?}");
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::Received { .. })), 1, "one send");
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::CancelReceived { .. })), 0);
        let returned: Vec<_> = steps
            .iter()
            .filter_map(|s| match s {
                RemoteStep::Returned { outcome, .. } => Some(outcome.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(returned, [None], "the silent task's call did not just stop waiting");
        let opened = count(&steps, |s| matches!(s, RemoteStep::StreamOpened { .. }));
        assert_eq!(count(&steps, |s| matches!(s, RemoteStep::StreamClosed { .. })), opened);
        assert_eq!(
            count(&steps, |s| matches!(s, RemoteStep::BodySettled { .. })),
            count(&steps, |s| matches!(s, RemoteStep::BodyStarted { .. }))
        );
    });
}
