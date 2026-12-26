use std::time::Duration;

use serde_json::json;

use super::*;
use crate::testing::{TempDir, threads};

async fn streams(dir: &TempDir) -> LocalStreams {
    LocalStreams::open(&dir.0, threads()).await.expect("the streams file")
}

fn values(batch: &StreamBatch) -> Vec<Value> {
    batch.records.iter().map(|(_, value)| value.clone()).collect()
}

/// Records read back in order from the start or after any cursor, and the close ends the stream
/// only for a read that reaches its end.
#[tokio::test]
async fn a_reader_resumes_after_any_cursor_and_sees_the_close_at_the_end() {
    let dir = TempDir::new("streams_");
    let streams = streams(&dir).await;
    let mut writer = streams.writer("AST_a", "AT_t");

    let first = writer.append(&[json!(1), json!(2)], false).await.unwrap();
    let last = writer.append(&[json!(3)], true).await.unwrap();

    assert_eq!(first, ["0000000000000001", "0000000000000002"]);
    assert_eq!(last, ["0000000000000003"]);
    let all = streams.read("AST_a", START, false).await.unwrap();
    assert_eq!(values(&all), [json!(1), json!(2), json!(3)]);
    assert_eq!((all.next.as_str(), all.closed), ("0000000000000003", true));
    let rest = streams.read("AST_a", &first[0], false).await.unwrap();
    assert_eq!(values(&rest), [json!(2), json!(3)]);
    let end = streams.read("AST_a", &last[0], true).await.unwrap();
    assert!(end.records.is_empty() && end.closed);
}

/// A closed stream refuses an append; a writer of a continued task appends after the records
/// an earlier writer left.
#[tokio::test]
async fn a_second_writer_continues_the_stream_and_a_closed_one_refuses_appends() {
    let dir = TempDir::new("streams_");
    let streams = streams(&dir).await;
    streams.writer("AST_a", "AT_t").append(&[json!("asked")], false).await.unwrap();

    let mut continued = streams.writer("AST_a", "AT_t");
    let cursors = continued.append(&[json!("answered")], true).await.unwrap();
    let refused = continued.append(&[json!("late")], false).await;

    assert_eq!(cursors, ["0000000000000002"]);
    assert!(matches!(refused, Err(StorageError::Invalid(_))), "{refused:?}");
    let all = streams.read("AST_a", START, false).await.unwrap();
    assert_eq!(values(&all), [json!("asked"), json!("answered")]);
}

/// A virtual clock that counts the waits parked on it: a live read at the end of its stream
/// parks one.
#[derive(Default)]
struct Watched {
    clock: lk_agents_abi::VirtualClock,
    waits: std::sync::atomic::AtomicUsize,
}

impl lk_agents_abi::Clock for Watched {
    fn now(&self) -> lk_agents_abi::Ts {
        self.clock.now()
    }
    fn wait_until(&self, at: lk_agents_abi::Ts) -> lk_agents_abi::BoxFuture<'_, ()> {
        self.waits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.clock.wait_until(at)
    }
    fn wall(&self) -> std::time::SystemTime {
        self.clock.wall()
    }
}

/// A live read waits at the end until an append, in this process or in another one sharing the
/// directory: the one here wakes it at once, the other at its next poll.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_read_wakes_at_an_append_here_or_in_another_process() {
    let dir = TempDir::new("streams_");
    let clock = std::sync::Arc::new(Watched::default());
    let mut env = lk_agents_net::env::ProcessEnv::current_runtime();
    env.clock = clock.clone();
    let workers =
        || crate::backends::sqlite::connection::Workers::threads(env.background().unwrap());
    let here = LocalStreams::open(&dir.0, workers()).await.unwrap();
    let elsewhere = LocalStreams::open(&dir.0, workers()).await.unwrap();
    let mut writer = here.writer("AST_a", "AT_t");
    let mut cursor = writer.append(&[json!(0)], false).await.unwrap().remove(0);

    for (n, reader) in [&here, &elsewhere].into_iter().enumerate() {
        let parked = clock.waits.load(std::sync::atomic::Ordering::SeqCst);
        let from = cursor.clone();
        let read = reader.read("AST_a", &from, true);
        tokio::pin!(read);
        // Until the read found nothing and waits.
        while clock.waits.load(std::sync::atomic::Ordering::SeqCst) == parked {
            tokio::select! {
                biased;
                batch = &mut read => panic!("a live read at the end answered {batch:?}"),
                () = tokio::task::yield_now() => {}
            }
        }
        cursor = writer.append(&[json!(n)], false).await.unwrap().remove(0);
        // An append here wakes the read at once; another process's is seen at the next poll.
        if n == 1 {
            clock.clock.advance(POLL);
        }
        let batch = tokio::time::timeout(Duration::from_secs(2), read).await.unwrap();
        assert_eq!(values(&batch.unwrap()), [json!(n)]);
    }
}

/// A missing stream is `NotFound`, a malformed offset `Invalid`; deleting the thread deletes its
/// streams and leaves another thread's.
#[tokio::test]
async fn deleting_a_thread_deletes_its_streams_only() {
    let dir = TempDir::new("streams_");
    let streams = streams(&dir).await;
    streams.writer("AST_a", "AT_gone").append(&[json!(1)], false).await.unwrap();
    streams.writer("AST_b", "AT_kept").append(&[json!(2)], false).await.unwrap();

    streams.delete_thread("AT_gone").await.unwrap();

    let gone = streams.read("AST_a", START, false).await;
    assert!(matches!(gone, Err(StorageError::NotFound(_))), "{gone:?}");
    assert_eq!(values(&streams.read("AST_b", START, false).await.unwrap()), [json!(2)]);
    let bad = streams.read("AST_b", "x1", false).await;
    assert!(matches!(bad, Err(StorageError::Invalid(_))), "{bad:?}");
}

/// A directory opened without streams still deletes a thread's streams kept by a run with them:
/// they are its conversation.
#[tokio::test]
async fn a_thread_deleted_without_streams_on_loses_its_streams_too() {
    use crate::Storage as _;
    let dir = TempDir::new("streams_");
    let storage =
        super::super::SqliteStorage::open(&dir.0, Default::default(), threads()).await.unwrap();
    let request = livekit_protocol::agent::agent_thread::CreateRequest {
        scope: "s".into(),
        ..Default::default()
    };
    let thread = storage.create_thread(request).await.unwrap().thread_id;
    let kept = streams(&dir).await;
    kept.writer("AST_a", &thread).append(&[json!(1)], false).await.unwrap();

    storage.delete_thread(&thread).await.unwrap();

    let gone = kept.read("AST_a", START, false).await;
    assert!(matches!(gone, Err(StorageError::NotFound(_))), "{gone:?}");
    kept.close().await;
    crate::Storage::close(&storage).await;
}

/// Of the writers that continue a stream after one record, the first to append keeps its records
/// and the others append nothing; a later record is claimed again, as agentstore's `Stream-Seq`.
#[tokio::test]
async fn one_writer_continues_a_record_and_a_later_record_is_claimed_again() {
    let dir = TempDir::new("streams_");
    let streams = streams(&dir).await;
    let question = streams.writer("AST_c", "AT_t").append(&[json!("asked")], false).await.unwrap();

    let (mut first, mut second) =
        (streams.writer("AST_c", "AT_t"), streams.writer("AST_c", "AT_t"));
    let won = first.append_after(&question[0], &[json!("first")], false).await.unwrap();
    let lost = second.append_after(&question[0], &[json!("second")], true).await.unwrap();
    assert_eq!(won.as_deref(), Some(&["0000000000000002".to_owned()][..]));
    assert_eq!(lost, None);
    assert!(!streams.read("AST_c", START, false).await.unwrap().closed, "a refused claim closed");
    let asked = first.append(&[json!("asked again")], false).await.unwrap();
    let next = second.append_after(&asked[0], &[json!("answered")], true).await.unwrap();

    assert!(next.is_some());
    let all = streams.read("AST_c", START, false).await.unwrap();
    assert_eq!(
        values(&all),
        [json!("asked"), json!("first"), json!("asked again"), json!("answered")]
    );
}
