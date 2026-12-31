use std::sync::Arc;

use lk_agents_abi::storage::context::{ContextActivation as _, ContextField};
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::voice::store::{VoiceHistory, VoiceStorage as _, VoiceStore as _};
use serde_json::json;

use super::VoiceStore;
use crate::persistence::context::store::ContextStore;
use lk_agents_storage::testing::Backend;

fn name(value: &str) -> Vec<ContextField> {
    vec![ContextField {
        name: "name".into(),
        schema: json!({"type": "string"}),
        value: json!(value),
    }]
}

#[tokio::test]
async fn an_idle_checkpoint_releases_its_partition_and_leaves_application_saves_explicit() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = Arc::new(
        VoiceStore::bound(
            fixture.storage.clone(),
            fixture.thread_id.clone(),
            "desk".into(),
            None,
            Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let activation = store.activation();
    let loaded = activation.load("app".into(), "Person".into(), name("")).await.unwrap();
    let scope = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    activation
        .stage_session(
            crate::persistence::session_state::voice_value("desk".into(), vec![], None).unwrap(),
        )
        .unwrap();
    let mut save = std::pin::pin!(activation.save(
        "app".into(),
        "Person".into(),
        loaded.revision,
        name("Ada"),
        None,
    ));
    assert!(
        std::future::Future::poll(
            save.as_mut(),
            &mut std::task::Context::from_waker(std::task::Waker::noop()),
        )
        .is_pending(),
        "an app save cannot join an idle bookkeeping run"
    );
    let saved = scope.commit().await.unwrap();
    assert!(store.state.lock().await.active.is_none(), "the idle scope releases its lease");
    save.await.unwrap();
    let independent = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let reloaded = independent.load("app".into(), "Person".into(), name("")).await.unwrap();
    assert_eq!(reloaded.fields["name"], json!("Ada"), "the app save commits on its own");
    assert_eq!(independent.load_session().await.unwrap(), Some(saved));
    independent.close();
    store.aclose().await.unwrap();
    fixture.cleanup(&[]).await;
}

#[tokio::test]
async fn a_speech_can_take_an_idle_checkpoint_and_commit_its_explicit_application_saves() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = Arc::new(
        VoiceStore::bound(
            fixture.storage.clone(),
            fixture.thread_id.clone(),
            "desk".into(),
            None,
            Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let activation = store.activation();
    let loaded = activation.load("app".into(), "Person".into(), name("")).await.unwrap();
    let scope = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    let history = store.acquire(1, VoiceHistory::default()).await.unwrap();
    activation
        .save("app".into(), "Person".into(), loaded.revision, name("Ada"), None)
        .await
        .unwrap();
    let history = store.checkpoint(1, 1, "desk".into(), history).await.unwrap();
    store.finish(Some(1), 2, history).await.unwrap();
    assert!(store.state.lock().await.active.is_some(), "the checkpoint still owns the run");
    scope.commit().await.unwrap();
    let independent = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let reloaded = independent.load("app".into(), "Person".into(), name("")).await.unwrap();
    assert_eq!(reloaded.fields["name"], json!("Ada"));
    independent.close();
    store.aclose().await.unwrap();
    fixture.cleanup(&[]).await;
}

#[tokio::test]
async fn an_abandoned_speech_cannot_make_an_old_checkpoint_release_a_new_run() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = Arc::new(
        VoiceStore::bound(
            fixture.storage.clone(),
            fixture.thread_id.clone(),
            "desk".into(),
            None,
            Cx::NONE,
        )
        .await
        .unwrap(),
    );
    let initial = store.acquire(1, VoiceHistory::default()).await.unwrap();
    store.checkpoint(1, 1, "desk".into(), initial).await.unwrap();
    let old = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    store.abandon(1).await.unwrap();
    let current = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    assert!(matches!(old.commit().await, Err(lk_agents_storage::StorageError::Cancelled(_))));
    assert_eq!(store.state.lock().await.active.as_ref().unwrap().controls, 1);
    current.commit().await.unwrap();
    assert!(store.state.lock().await.active.is_none());
    store.aclose().await.unwrap();
    fixture.cleanup(&[]).await;
}

#[tokio::test(start_paused = true)]
async fn the_last_speech_commits_once_after_an_overlapping_checkpoint_is_uncertain() {
    use lk_agents_abi::{ChatItem, ChatMessage, Role};
    use lk_agents_storage::backends::sqlite::SqliteStorage;
    use lk_agents_storage::testing::{
        Faults, TempDir, Wrapped, WriteFault, conversation, journal, lessee, tasks,
    };
    use lk_agents_storage::{Storage as _, StorageError, ThreadDbConnection};
    use std::time::{Duration, UNIX_EPOCH};

    let dir = TempDir::new("overlapping_checkpoint_");
    let sqlite = Arc::new(SqliteStorage::open(&dir.0, Default::default(), tasks()).await.unwrap());
    let faults = Arc::<Faults>::default();
    let connection_faults = faults.clone();
    let wrap =
        move |conn| Arc::new(connection_faults.over(Box::new(conn))) as Arc<dyn ThreadDbConnection>;
    let storage = Arc::new(Wrapped { storage: sqlite.clone(), wrap });
    let message =
        |id, text| ChatItem::Message(ChatMessage::text(id, Role::Assistant, text, UNIX_EPOCH));
    for fault in [WriteFault::LoseAckBefore, WriteFault::LoseAckAfter] {
        let id = storage.create_thread(Default::default()).await.unwrap().thread_id;
        let observer = sqlite.connect(&id).await.unwrap();
        let store = VoiceStore::bound(storage.clone(), id.clone(), "desk".into(), None, Cx::NONE)
            .await
            .unwrap();
        let mut history = store.acquire(1, VoiceHistory::default()).await.unwrap();
        history.items.push(message("first", "Checking."));
        let saved = store.checkpoint(1, 1, "desk".into(), history).await.unwrap();
        let mut shared = store.acquire(2, saved.clone()).await.unwrap();
        shared.items.push(message("second", "I found it."));

        // Settling the first speech checkpoints the shared run. Block the read-back
        // so both possible database outcomes look identical to the caller.
        faults.fail_next_write("UPDATE partitions SET state =", fault);
        faults.unreachable_after_commit_for(Duration::from_secs(60));
        let error = store.finish(Some(1), 2, shared.clone()).await.unwrap_err();
        assert!(matches!(error, StorageError::Uncertain(_)));
        faults.unreachable_for(Duration::ZERO);
        let next = store.checkpoint(2, 3, "desk".into(), shared.clone()).await;
        assert_eq!(next.unwrap_err(), error);
        let expected = if fault == WriteFault::LoseAckAfter { &shared } else { &saved };
        assert_eq!(conversation(&observer, "desk").await.unwrap(), expected.items);
        assert!(lessee(&observer, "desk").await.is_some());

        shared.items.push(message("last", "It ships today."));
        store.finish(Some(2), 4, shared.clone()).await.unwrap();
        assert_eq!(conversation(&observer, "desk").await.unwrap(), shared.items);
        let events = journal(&observer, "desk").await.unwrap();
        assert_eq!(events.iter().filter(|e| e.r#type == "run_ended").count(), 1);
        assert!(lessee(&observer, "desk").await.is_none());
        observer.close().await;
        store.aclose().await.unwrap();
        storage.delete_thread(&id).await.unwrap();
    }
    storage.close().await;
}

#[tokio::test]
async fn a_refused_final_commit_releases_the_partition_pinned_by_a_checkpoint() {
    use lk_agents_storage::Storage as _;
    use lk_agents_storage::testing::{Faults, TempDir, Wrapped, WriteFault, tasks};

    let dir = TempDir::new("refused_checkpoint_");
    let sqlite = Arc::new(
        lk_agents_storage::backends::sqlite::SqliteStorage::open(
            &dir.0,
            lk_agents_storage::thread::LeaseTiming::default(),
            tasks(),
        )
        .await
        .unwrap(),
    );
    let faults = Arc::<Faults>::default();
    let shared = faults.clone();
    let wrap = move |conn: lk_agents_storage::backends::sqlite::FileConnection| {
        Arc::new(shared.over(Box::new(conn))) as Arc<dyn lk_agents_storage::ThreadDbConnection>
    };
    let storage = Arc::new(Wrapped { storage: sqlite.clone(), wrap });
    let thread_id = storage.create_thread(Default::default()).await.unwrap().thread_id;
    let store = Arc::new(
        VoiceStore::bound(storage.clone(), thread_id.clone(), "desk".into(), None, Cx::NONE)
            .await
            .unwrap(),
    );
    let activation = store.activation();
    let loaded = activation.load("app".into(), "Person".into(), name("")).await.unwrap();
    let scope = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    let history = store.acquire(1, VoiceHistory::default()).await.unwrap();
    activation
        .save("app".into(), "Person".into(), loaded.revision, name("Ada"), None)
        .await
        .unwrap();
    let history = store.checkpoint(1, 1, "desk".into(), history).await.unwrap();
    store.finish(Some(1), 2, history).await.unwrap();
    faults.fail_next_commit(WriteFault::RefuseTooLarge);
    assert!(matches!(scope.commit().await, Err(lk_agents_storage::StorageError::TooLarge { .. })));
    let observer = sqlite.connect(&thread_id).await.unwrap();
    assert!(
        lk_agents_storage::testing::lessee(&observer, "desk").await.is_none(),
        "a refused commit cannot strand its lease"
    );
    lk_agents_storage::ThreadDbConnection::close(&observer).await;
    store.aclose().await.unwrap();
    storage.delete_thread(&thread_id).await.unwrap();
    storage.close().await;
}

#[tokio::test]
async fn canceling_a_checkpoint_waiter_after_the_write_applied_cannot_roll_it_back() {
    use lk_agents_storage::Storage as _;
    use lk_agents_storage::testing::{Faults, TempDir, Wrapped, tasks};

    let dir = TempDir::new("cancel_checkpoint_receipt_");
    let sqlite = Arc::new(
        lk_agents_storage::backends::sqlite::SqliteStorage::open(
            &dir.0,
            lk_agents_storage::thread::LeaseTiming::default(),
            tasks(),
        )
        .await
        .unwrap(),
    );
    let faults = Arc::<Faults>::default();
    let shared = faults.clone();
    let wrap = move |conn: lk_agents_storage::backends::sqlite::FileConnection| {
        Arc::new(shared.over(Box::new(conn))) as Arc<dyn lk_agents_storage::ThreadDbConnection>
    };
    let storage = Arc::new(Wrapped { storage: sqlite.clone(), wrap });
    let thread_id = storage.create_thread(Default::default()).await.unwrap().thread_id;
    let store = Arc::new(
        VoiceStore::bound(storage.clone(), thread_id.clone(), "desk".into(), None, Cx::NONE)
            .await
            .unwrap(),
    );
    let activation = store.activation();
    let initial =
        crate::persistence::session_state::voice_value("desk".into(), vec![], None).unwrap();
    activation.stage_session(initial.clone()).unwrap();
    let scope = store.acquire_checkpoint(VoiceHistory::default()).await.unwrap();
    let mut received = initial;
    let mut remote =
        lk_agents_abi::delegation::remote::RemoteAgentState::new("https://booking.test".into());
    remote.default_context_id = Some("trip".into());
    received["state"]["remote_agents"]["booking"] = serde_json::to_value(remote).unwrap();
    activation.stage_session(received.clone()).unwrap();
    let (applied, release) = faults.hold_next_receipt("UPDATE partitions SET state =");
    let background = storage.background();
    let (completed, ended) = lk_agents_net::signal::once();
    let waiter = background.tasks.scoped(&*background.spawner, "checkpoint caller", async move {
        completed.resolve(scope.commit().await);
    });
    applied.wait().await.unwrap();
    drop(waiter);
    assert!(ended.wait().await.is_err(), "the caller has ended before the receipt");
    release.resolve(());
    assert!(store.tasks.wait_empty(&*background.clock, None).await);
    assert_eq!(
        activation.committed_session(),
        Some(received.clone()),
        "the native acknowledgement must describe the applied checkpoint"
    );
    let thread = storage.open(&thread_id).await.unwrap();
    let partition = thread.partition("desk");
    let raw = partition.info().await.unwrap().unwrap().state;
    let rows = partition.history().await.unwrap();
    let saved = crate::persistence::snapshot::hydrate(&partition, raw, &rows).await.unwrap();
    thread.close().await;
    let observer = sqlite.connect(&thread_id).await.unwrap();
    assert_eq!(
        saved,
        Some(received),
        "cleanup cannot replace the applied checkpoint with older state"
    );
    assert!(lk_agents_storage::testing::lessee(&observer, "desk").await.is_none());
    lk_agents_storage::ThreadDbConnection::close(&observer).await;
    store.aclose().await.unwrap();
    storage.delete_thread(&thread_id).await.unwrap();
    storage.close().await;
}
