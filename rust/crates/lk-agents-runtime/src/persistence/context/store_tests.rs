use crate::persistence::context::store::ContextStore;
use lk_agents_abi::storage::context::{AppTransaction as _, ContextActivation as _, ContextField};
use lk_agents_abi::telemetry::Cx;
use lk_agents_storage::testing::Backend;
use lk_agents_storage::{CommitOptions, RunOptions, StorageError};
use serde_json::{Value, json};

fn field(name: &str, value: Value) -> ContextField {
    ContextField { name: name.into(), schema: json!({"type": "string"}), value }
}

/// The database committed the checkpoint, but its caller has not received the acknowledgement.
struct CheckpointGate {
    store: ContextStore,
    committed: parking_lot::Mutex<Option<lk_agents_net::signal::Producer<Option<()>>>>,
    release: lk_agents_net::signal::Cell<Option<()>>,
}

impl lk_agents_abi::a2a::turn::HandlerPort for CheckpointGate {
    fn checkpoint(&self) -> lk_agents_abi::BoxFuture<'_, bool> {
        Box::pin(async { false })
    }
    fn progress(&self, _: String) -> lk_agents_abi::BoxFuture<'_, ()> {
        Box::pin(async {})
    }
    fn token(&self, _: String) -> lk_agents_abi::BoxFuture<'_, ()> {
        Box::pin(async {})
    }
    fn save_session(
        &self,
        state: Value,
        history: Vec<lk_agents_abi::ChatItem>,
    ) -> lk_agents_abi::BoxFuture<'_, Result<Value, StorageError>> {
        Box::pin(async move {
            let committed = self.committed.lock().take().expect("the story checkpoints once");
            let state = self.store.checkpoint_owned_session(state, history).await?;
            committed.resolve(());
            self.release
                .wait()
                .await
                .map_err(|_| StorageError::Cancelled("the checkpoint observer ended".into()))?;
            Ok(state)
        })
    }
}

#[tokio::test]
async fn a_checkpoint_acknowledges_only_the_state_it_wrote_before_new_input_arrived() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    store.begin_session().await.unwrap();
    let first =
        crate::persistence::session_state::voice_value("desk".into(), vec![], None).unwrap();
    store.stage_session(first.clone()).unwrap();
    let (committed, stored) = lk_agents_net::signal::once();
    let (release, released) = lk_agents_net::signal::once();
    let _attachment = store
        .attach_session_sink(std::sync::Arc::new(CheckpointGate {
            store: store.clone(),
            committed: parking_lot::Mutex::new(Some(committed)),
            release: released,
        }))
        .unwrap();
    let (done, result) = lk_agents_net::signal::once();
    let writing = store.clone();
    let background = fixture.storage.background();
    let _flush =
        background.tasks.scoped(&*background.spawner, "conversation checkpoint", async move {
            done.resolve(writing.flush_session(vec![]).await);
        });
    stored.wait().await.unwrap();
    let human = lk_agents_abi::ChatMessage::text(
        "late-input",
        lk_agents_abi::Role::User,
        "Friday",
        std::time::UNIX_EPOCH,
    );
    let newer = crate::persistence::session_state::voice_value(
        "desk".into(),
        vec![human.into()],
        Some(&first),
    )
    .unwrap();
    store.stage_session(newer.clone()).unwrap();
    release.resolve(());
    result.wait().await.unwrap().unwrap();
    assert_eq!(store.session_state(), Some(newer), "the live view keeps the later input");

    // Ending the execution keeps its durable checkpoint, rather than claiming the later input
    // was included in the already completed write.
    store.finish_session(false).await.unwrap();
    assert_eq!(store.session_state(), Some(first.clone()));
    assert_eq!(store.load_session().await.unwrap(), Some(first));
    store.close();
    fixture.cleanup(&[]).await;
}

#[tokio::test]
async fn standalone_session_owns_a_run_and_settles_only_explicit_app_saves() {
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let values = store
        .load("root:desk".into(), "App".into(), vec![field("draft", json!("initial"))])
        .await
        .unwrap();
    store.begin_session().await.unwrap();
    store
        .save(
            "root:desk".into(),
            "App".into(),
            values.revision,
            vec![field("draft", json!("saved"))],
            None,
        )
        .await
        .unwrap();
    store
        .stage_session(
            crate::persistence::session_state::voice_value("desk".into(), vec![], None).unwrap(),
        )
        .unwrap();
    store.flush_session(vec![]).await.unwrap();
    let thread = fixture.thread().await;
    assert!(thread.context_scopes("desk").await.unwrap().is_empty());
    store.finish_session(true).await.unwrap();
    assert_eq!(thread.context_scopes("desk").await.unwrap()[0].fields["draft"], json!("saved"));
    store.begin_session().await.unwrap();
    let values = store
        .load("root:desk".into(), "App".into(), vec![field("draft", json!("default"))])
        .await
        .unwrap();
    store
        .save(
            "root:desk".into(),
            "App".into(),
            values.revision,
            vec![field("draft", json!("discard"))],
            None,
        )
        .await
        .unwrap();
    store.finish_session(false).await.unwrap();
    assert_eq!(thread.context_scopes("desk").await.unwrap()[0].fields["draft"], json!("saved"));
    assert_eq!(thread.partition("desk").info().await.unwrap().unwrap().lease_expires_at_ms, 0);
    store.close();
    fixture.cleanup(&[&thread]).await;
}

async fn direct_context_saves_survive_reload_and_refuse_stale_activations(backend: Backend) {
    let fixture = backend.fixture(None).await;
    let first = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let stale = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let fields = vec![field("draft", json!("first"))];
    let a = first.load("root:desk".into(), "Booking".into(), fields.clone()).await.unwrap();
    let b = stale.load("root:desk".into(), "Booking".into(), fields.clone()).await.unwrap();
    let session =
        crate::persistence::session_state::voice_value("desk".into(), vec![], None).unwrap();
    let saved = first
        .save(
            "root:desk".into(),
            "Booking".into(),
            a.revision,
            fields.clone(),
            Some(session.clone()),
        )
        .await
        .unwrap();
    assert_eq!(saved.revision, 1);
    assert!(first.writes().is_empty(), "returning success means the direct save committed");
    first.close();

    let restored = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let loaded = restored
        .load("root:desk".into(), "Booking".into(), vec![field("draft", json!("default"))])
        .await
        .unwrap();
    assert_eq!(loaded.fields["draft"], json!("first"));
    assert_eq!(loaded.revision, 1);
    assert_eq!(restored.load_session().await.unwrap(), Some(session.clone()));
    assert!(matches!(
        stale
            .save(
                "root:desk".into(),
                "Booking".into(),
                b.revision,
                vec![field("draft", json!("stale"))],
                Some(
                    crate::persistence::session_state::voice_value("stale".into(), vec![], None)
                        .unwrap()
                )
            )
            .await,
        Err(StorageError::VersionConflict { .. })
    ));
    let unchanged = restored.load("root:desk".into(), "Booking".into(), fields).await.unwrap();
    assert_eq!(unchanged.fields["draft"], json!("first"));
    assert_eq!(restored.load_session().await.unwrap(), Some(session));
    let refreshed = stale
        .load("root:desk".into(), "Booking".into(), vec![field("draft", json!("default"))])
        .await
        .unwrap();
    assert_eq!(refreshed.fields["draft"], json!("first"));
    restored.close();
    stale.close();
    fixture.cleanup(&[]).await;
}

async fn several_context_declarations_share_one_direct_scope(backend: Backend) {
    let fixture = backend.fixture(None).await;
    let store = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let draft = vec![field("draft", json!("booking"))];
    let preferences = vec![field("language", json!("fr"))];
    let a = store.load("root:desk".into(), "Booking".into(), draft.clone()).await.unwrap();
    store.load("root:desk".into(), "Preferences".into(), preferences).await.unwrap();
    store.save("root:desk".into(), "Booking".into(), a.revision, draft, None).await.unwrap();
    assert!(store.load("root:desk".into(), "Booking".into(), Vec::new()).await.is_err());
    store.close();
    fixture.cleanup(&[]).await;
}

async fn notes(store: &ContextStore) -> Vec<Vec<Value>> {
    let read = store.transaction(true).await.unwrap();
    let rows = read.fetch("SELECT body FROM notes ORDER BY id".into(), None).await.unwrap();
    read.commit().await.unwrap();
    rows
}

/// An independent transaction (and a joining one outside a managed turn) commits when it ends; a
/// managed turn's joins its commit.
async fn application_transactions_commit_on_exit_or_with_the_turn(backend: Backend) {
    let fixture = backend.fixture(None).await;
    let (storage, thread_id) = (fixture.storage.clone(), fixture.thread_id.clone());
    let direct = ContextStore::bound(storage.clone(), thread_id.clone(), "desk".into(), Cx::NONE)
        .await
        .unwrap();
    let tx = direct.transaction(false).await.unwrap();
    tx.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL)".into(), None)
        .await
        .unwrap();
    tx.execute("INSERT INTO notes (body) VALUES (?)".into(), Some(vec![json!("first")]))
        .await
        .unwrap();
    let unseen = tx.fetch("SELECT body FROM notes".into(), None).await;
    assert!(matches!(unseen, Err(StorageError::Invalid(_))), "a read after a staged write");
    tx.commit().await.unwrap();
    assert_eq!(notes(&direct).await, [[json!("first")]]);

    let discarded = direct.transaction(true).await.unwrap();
    discarded.execute("INSERT INTO notes (body) VALUES ('gone')".into(), None).await.unwrap();
    discarded.rollback();
    assert_eq!(notes(&direct).await.len(), 1);

    let turn =
        ContextStore::turn(storage, thread_id, "desk".into(), Vec::new(), None, false, Cx::NONE)
            .await
            .unwrap();
    let staged = turn.transaction(false).await.unwrap();
    staged
        .execute("INSERT INTO notes (body) VALUES (?)".into(), Some(vec![json!("turn")]))
        .await
        .unwrap();
    staged.commit().await.unwrap();
    assert_eq!(notes(&direct).await.len(), 1, "staged until the turn commits");
    let thread = fixture.thread().await;
    let mut run = thread
        .partition("desk")
        .open(RunOptions::new("r1", "AST_1"), &lk_agents_storage::Holder::new("test"))
        .await
        .unwrap();
    run.stage_statements(turn.statements());
    run.commit(CommitOptions::default()).await.unwrap();
    assert_eq!(notes(&direct).await, [[json!("first")], [json!("turn")]]);
    fixture.cleanup(&[&thread]).await;
}

/// A turn's application writes are fenced with it: after a takeover they never apply.
async fn a_turns_application_writes_never_apply_after_a_takeover(backend: Backend) {
    let fixture = backend.fixture(None).await;
    let direct = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let tx = direct.transaction(true).await.unwrap();
    tx.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL)".into(), None)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let (s1, s2) = (fixture.thread().await, fixture.thread().await);
    let mut stale = s1
        .partition("desk")
        .open(RunOptions::new("r1", "AST_1"), &lk_agents_storage::Holder::new("test"))
        .await
        .unwrap();
    stale.lease().unwrap().release(None).await.unwrap();
    let mut fresh = s2
        .partition("desk")
        .open(RunOptions::new("r2", "AST_2"), &lk_agents_storage::Holder::new("test"))
        .await
        .unwrap();
    fresh.commit(CommitOptions::default()).await.unwrap();

    stale.stage_statements(vec![lk_agents_abi::storage::context::AppStatement {
        sql: "INSERT INTO notes (body) VALUES ('late')".into(),
        params: Vec::new(),
    }]);
    let err = stale.commit(CommitOptions::default()).await.expect_err("fenced out");
    assert!(matches!(err, StorageError::VersionConflict { .. }), "{err}");
    assert!(notes(&direct).await.is_empty(), "the loser's application SQL wrote nothing");
    fixture.cleanup(&[&s1, &s2]).await;
}

/// The SQLite backend on paused time, every thread connection under the returned faults: the
/// store, one thread's id, and the directory it lives in.
async fn faulty_store() -> (
    std::sync::Arc<dyn lk_agents_storage::Storage>,
    std::sync::Arc<lk_agents_storage::testing::Faults>,
    String,
    lk_agents_storage::testing::TempDir,
) {
    use lk_agents_storage::Storage as _;
    use lk_agents_storage::testing::{Faults, TempDir, Wrapped, tasks};
    use std::sync::Arc;
    let dir = TempDir::new("faulty_store_");
    let lease = lk_agents_storage::thread::LeaseTiming::default();
    let storage = lk_agents_storage::backends::sqlite::SqliteStorage::open(&dir.0, lease, tasks());
    let faults = Arc::<Faults>::default();
    let shared = faults.clone();
    let wrap = move |conn: lk_agents_storage::backends::sqlite::FileConnection| {
        Arc::new(shared.over(Box::new(conn))) as Arc<dyn lk_agents_storage::ThreadDbConnection>
    };
    let storage = Wrapped { storage: Arc::new(storage.await.unwrap()), wrap };
    let thread = storage.create_thread(Default::default()).await.unwrap().thread_id;
    (Arc::new(storage), faults, thread, dir)
}

/// Catches: a direct save left unknown at its deadline kept resolving in the background, or the
/// next save staged over values the database may not hold. The host learns `Uncertain`; the next
/// save reloads the committed scopes first: the lost save committed, so it builds on it instead
/// of failing a stale revision.
#[tokio::test(start_paused = true)]
async fn a_direct_save_unknown_at_its_deadline_is_reloaded_by_the_next_save() {
    use lk_agents_storage::testing::WriteFault;
    let (storage, faulty, thread, _dir) = faulty_store().await;
    let store = ContextStore::bound(storage, thread, "desk".into(), Cx::NONE).await.unwrap();
    let first = vec![field("draft", json!("first"))];
    let loaded = store.load("root:desk".into(), "Booking".into(), first.clone()).await.unwrap();
    let outage = lk_agents_storage::deadline::REQUEST_WAIT * 2;
    faulty.fail_next_commit(WriteFault::LoseAckAfter);
    faulty.unreachable_after_commit_for(outage);
    let lost = store.save("root:desk".into(), "Booking".into(), loaded.revision, first, None).await;
    assert!(matches!(lost, Err(StorageError::Uncertain(_))), "{lost:?}");
    tokio::time::sleep(outage).await;
    let second = vec![field("draft", json!("second"))];
    let saved =
        store.save("root:desk".into(), "Booking".into(), loaded.revision + 1, second, None).await;
    assert_eq!(saved.expect("the lost save committed; this one builds on it").revision, 2);
    let fields = vec![field("draft", json!("default"))];
    let reloaded = store.load("root:desk".into(), "Booking".into(), fields).await.unwrap();
    assert_eq!(reloaded.fields["draft"], json!("second"));
}

/// A refused direct save leaves nothing staged, even when the database cannot be read right
/// after: the next save never carries the refused values.
#[tokio::test(start_paused = true)]
async fn a_refused_direct_save_keeps_none_of_its_values() {
    use lk_agents_storage::testing::WriteFault;
    let (storage, faulty, thread, _dir) = faulty_store().await;
    let store = ContextStore::bound(storage, thread, "desk".into(), Cx::NONE).await.unwrap();
    let fields = vec![field("draft", json!("refused"))];
    let loaded = store.load("root:desk".into(), "Booking".into(), fields.clone()).await.unwrap();
    faulty.fail_next_commit(WriteFault::Refuse);
    faulty.unreachable_after_commit_for(std::time::Duration::from_secs(20));
    let refused =
        store.save("root:desk".into(), "Booking".into(), loaded.revision, fields, None).await;
    assert!(refused.is_err(), "{refused:?}");
    assert!(store.writes().is_empty(), "the refused values stayed staged");
}

/// An application transaction whose acknowledgment was lost after it applied is sent again
/// under its request id: it commits once and reports the commit.
#[tokio::test(start_paused = true)]
async fn a_lost_application_transaction_applies_once() {
    use lk_agents_storage::testing::WriteFault;
    let (storage, faulty, thread, _dir) = faulty_store().await;
    let store = ContextStore::bound(storage, thread, "desk".into(), Cx::NONE).await.unwrap();
    let tx = store.transaction(true).await.unwrap();
    tx.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT NOT NULL)".into(), None)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let tx = store.transaction(true).await.unwrap();
    tx.execute("INSERT INTO notes (body) VALUES ('once')".into(), None).await.unwrap();
    faulty.fail_next_write("INSERT INTO notes", WriteFault::LoseAckAfter);
    tx.commit().await.expect("the resend finds its own commit");
    assert_eq!(notes(&store).await, [[json!("once")]]);
}

lk_agents_storage::contract!(
    direct_context_saves_survive_reload_and_refuse_stale_activations,
    several_context_declarations_share_one_direct_scope,
    application_transactions_commit_on_exit_or_with_the_turn,
    a_turns_application_writes_never_apply_after_a_takeover,
);

#[tokio::test]
async fn an_idle_control_checkpoints_only_session_state_and_releases_its_short_owner() {
    use lk_agents_abi::session::control::ControlOwner;
    use lk_agents_abi::storage::session::{PersistedSessionState as _, SessionBinding as _};
    let fixture = Backend::Sqlite.fixture(None).await;
    let store = ContextStore::bound(
        fixture.storage.clone(),
        fixture.thread_id.clone(),
        "desk".into(),
        Cx::NONE,
    )
    .await
    .unwrap();
    let values = store
        .load("root:desk".into(), "App".into(), vec![field("draft", json!("initial"))])
        .await
        .unwrap();
    store
        .save(
            "root:desk".into(),
            "App".into(),
            values.revision,
            vec![field("draft", json!("saved"))],
            None,
        )
        .await
        .unwrap();
    let item: lk_agents_abi::ChatItem = lk_agents_abi::ChatMessage::text(
        "delivered",
        lk_agents_abi::Role::User,
        "Book a seat",
        std::time::UNIX_EPOCH,
    )
    .into();
    store.begin_session().await.unwrap();
    store
        .stage_session(
            crate::persistence::session_state::voice_value("desk".into(), vec![item.clone()], None)
                .unwrap(),
        )
        .unwrap();
    store.flush_session(vec![item]).await.unwrap();
    store.finish_session(false).await.unwrap();
    let view = crate::persistence::session_state::SessionState::new(Some(
        store.load_session_snapshot().await.unwrap(),
    ))
    .unwrap();
    let binding =
        crate::persistence::session_binding::SessionBinding::new(store.clone(), view.clone())
            .unwrap();
    binding.close();
    let control = store.control_binding(view.clone());
    let thread = fixture.thread().await;
    let before_scopes = thread.context_scopes("desk").await.unwrap();
    let before_history = thread.list_items(Some("desk"), None, 100).await.unwrap();
    let ControlOwner::Fenced(mut scope) = control.acquire().await.unwrap() else {
        panic!("an idle binding acquires one fenced state-only owner")
    };
    let mut snapshot = scope.snapshot().clone();
    snapshot.remote_agents.insert(
        "remote".into(),
        lk_agents_abi::delegation::remote::RemoteAgentState::new("https://remote.test".into()),
    );
    scope.checkpoint(snapshot).await.unwrap();
    scope.close().await.unwrap();
    assert!(view.remote_agents().contains_key("remote"), "the original bound view advances");
    assert_eq!(thread.context_scopes("desk").await.unwrap(), before_scopes);
    assert_eq!(thread.list_items(Some("desk"), None, 100).await.unwrap(), before_history);
    assert_eq!(thread.partition("desk").info().await.unwrap().unwrap().lease_expires_at_ms, 0);
    store.close();
    fixture.cleanup(&[&thread]).await;
}
