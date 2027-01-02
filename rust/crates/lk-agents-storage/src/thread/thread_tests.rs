use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use livekit_protocol::agent::chat_context::chat_item;
use livekit_protocol::agent::chat_message::{ChatContent, chat_content::Payload};
use livekit_protocol::agent::{ChatMessage, ChatRole};
use serde_json::json;

use crate::backends::sqlite::FileConnection;
use crate::sql::{BatchResult, Row, Statement};
use crate::testing::Backend;
use crate::thread::db;
use crate::thread::run::{ItemRow, TaskState};
use crate::thread::schema::TaskData;
use crate::thread::{LeaseTiming, SchemaCell};
use crate::{CommitOptions, RunOptions, TaskWrite, Thread, ThreadDbConnection};
use crate::{RunOutcome, StorageError, Unapplied};

pub(crate) const PARTITION_KEY: &str = "front-desk";

pub(crate) fn message(id: &str, role: ChatRole, text: &str) -> ItemRow {
    ItemRow::new(chat_item::Item::Message(ChatMessage {
        id: id.into(),
        role: role as i32,
        content: vec![ChatContent { payload: Some(Payload::Text(text.into())) }],
        ..Default::default()
    }))
}

pub(crate) fn submitted(task_id: &str) -> TaskWrite {
    TaskWrite {
        task_id: task_id.into(),
        status: TaskState::Submitted,
        message_id: Some(format!("m_{task_id}")),
        name: None,
        data: TaskData::default(),
        internal: None,
    }
}

struct Diagnostics {
    primary: Arc<FileConnection>,
    contender: Arc<FileConnection>,
    reword: AtomicBool,
    install_race: AtomicBool,
    contender_version: Option<i64>,
    /// The database becomes unreachable once the contender installed its schema.
    lost_after_race: bool,
    unreachable: AtomicBool,
}

impl Diagnostics {
    fn error(&self, error: StorageError) -> StorageError {
        match error {
            StorageError::Invalid(_) if self.reword.load(Ordering::Relaxed) => {
                StorageError::Invalid("backend diagnostic was reworded".into())
            }
            other => other,
        }
    }
}

#[async_trait]
impl ThreadDbConnection for Diagnostics {
    async fn query(&self, statement: Statement) -> Result<Vec<Row>, StorageError> {
        if self.unreachable.load(Ordering::Relaxed) {
            return Err(StorageError::Unavailable(Unapplied::local("database unreachable")));
        }
        self.primary.query(statement).await.map_err(|error| self.error(error))
    }

    async fn batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        if self.install_race.swap(false, Ordering::Relaxed) {
            self.contender.batch(db::bootstrap()).await?;
            if let Some(version) = self.contender_version {
                self.contender
                    .batch(vec![Statement::raw(format!(
                        "UPDATE schema_version SET version = {version}"
                    ))])
                    .await?;
            }
            self.unreachable.store(self.lost_after_race, Ordering::Relaxed);
        }
        self.primary.batch(statements).await.map_err(|error| self.error(error))
    }

    async fn close(&self) {
        self.primary.close().await;
        self.contender.close().await;
    }
}

async fn initialize(reword_initial: bool, install_race: bool, version: Option<i64>) {
    let store = Backend::Sqlite.store(LeaseTiming::default()).await;
    let file = store.dir.as_ref().unwrap().join("schema-probe.sqlite");
    let diagnostics = Arc::new(Diagnostics {
        primary: Arc::new(
            FileConnection::open(file.clone(), true, crate::testing::threads()).await.unwrap(),
        ),
        contender: Arc::new(
            FileConnection::open(file, false, crate::testing::threads()).await.unwrap(),
        ),
        reword: AtomicBool::new(reword_initial),
        install_race: AtomicBool::new(install_race),
        contender_version: version,
        lost_after_race: false,
        unreachable: AtomicBool::new(false),
    });
    let result = async {
        let thread = Thread::new(
            diagnostics.clone(),
            "AT_schema_probe",
            LeaseTiming::default(),
            SchemaCell::default(),
            crate::testing::background(),
        )
        .await?;
        diagnostics.reword.store(true, Ordering::Relaxed);
        let partition_key = thread.partition("desk");
        let mut run = partition_key
            .open(RunOptions::new("schema-run", "AST_schema"), &crate::Holder::new("test"))
            .await?;
        run.set_state(json!({"saved": true}));
        run.commit(CommitOptions::default()).await?;
        let mut restored = partition_key
            .open(RunOptions::new("schema-read", "AST_read"), &crate::Holder::new("test"))
            .await?;
        if restored.state() != Some(&json!({"saved": true})) {
            return Err(StorageError::Unavailable(Unapplied::local(
                "the initialized schema lost the committed state",
            )));
        }
        restored.abandon(RunOutcome::Completed, "verified").await?;
        thread.close().await;
        Ok(())
    }
    .await;
    diagnostics.close().await;
    store.close().await;
    if version.is_some() {
        assert!(matches!(result, Err(StorageError::Invalid(_))), "{result:?}");
    } else {
        result.unwrap();
    }
}

#[tokio::test]
async fn opening_a_new_database_does_not_depend_on_error_prose() {
    initialize(true, false, None).await;
}

#[tokio::test]
async fn a_schema_install_race_reconciles_reworded_errors() {
    initialize(false, true, None).await;
}

#[tokio::test]
async fn a_schema_install_race_refuses_an_incompatible_version() {
    initialize(false, true, Some(99)).await;
}

#[tokio::test]
async fn a_lost_install_race_reports_why_the_schema_could_not_be_checked() {
    let store = Backend::Sqlite.store(LeaseTiming::default()).await;
    let file = store.dir.as_ref().unwrap().join("schema-probe.sqlite");
    let diagnostics = Arc::new(Diagnostics {
        primary: Arc::new(
            FileConnection::open(file.clone(), true, crate::testing::threads()).await.unwrap(),
        ),
        contender: Arc::new(
            FileConnection::open(file, false, crate::testing::threads()).await.unwrap(),
        ),
        reword: AtomicBool::new(false),
        install_race: AtomicBool::new(true),
        contender_version: None,
        lost_after_race: true,
        unreachable: AtomicBool::new(false),
    });
    let thread = Thread::new(
        diagnostics.clone(),
        "AT_schema_probe",
        LeaseTiming::default(),
        SchemaCell::default(),
        crate::testing::background(),
    )
    .await
    .unwrap();
    let opened = thread
        .partition("desk")
        .open(RunOptions::new("schema-run", "AST_schema"), &crate::Holder::new("test"))
        .await;
    assert!(matches!(opened, Err(StorageError::Unavailable(_))), "{:?}", opened.err());
    diagnostics.close().await;
    store.close().await;
}

/// Items page by insertion position with an optional partition filter; the cursor is opaque,
/// bound to its filter, and pages neither skip nor repeat.
async fn items_page_by_position_with_a_filter_bound_cursor(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    for (partition_key, n) in
        [("partition_key-a", 0), ("partition_key-b", 1), ("partition_key-a", 2)]
    {
        let mut run = s
            .partition(partition_key)
            .open(RunOptions::new(format!("r{n}"), ""), &crate::Holder::new("test"))
            .await
            .unwrap();
        run.history_mut().push(message(&format!("i{n}"), ChatRole::User, "hi"));
        run.commit(CommitOptions::default()).await.unwrap();
    }
    let ids = |p: &crate::thread::db::ItemPage| -> Vec<String> {
        p.items.iter().map(|i| format!("{}/{}", i.partition_key, i.item.id)).collect()
    };
    let first = s.list_items(None, None, 2).await.unwrap();
    assert_eq!(ids(&first), vec!["partition_key-a/i0", "partition_key-b/i1"]);
    let rest = s.list_items(None, first.next.as_deref(), 2).await.unwrap();
    assert_eq!((ids(&rest), rest.next), (vec!["partition_key-a/i2".to_owned()], None));
    let a = s.list_items(Some("partition_key-a"), None, 10).await.unwrap();
    assert_eq!(ids(&a), vec!["partition_key-a/i0", "partition_key-a/i2"]);
    let crossed = s.list_items(Some("partition_key-a"), first.next.as_deref(), 2).await;
    assert!(matches!(crossed, Err(StorageError::Invalid(_))), "a cursor of another filter");
    fx.cleanup(&[&s]).await;
}

/// A2A ListTasks pages by last update (ties by task id) without skipping or
/// repeating, filters by status, and refuses a page token made under other filters.
async fn tasks_page_by_last_update_with_a_filter_bound_token(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    let partition_key = s.partition(PARTITION_KEY);
    for id in ["AST_1", "AST_2", "AST_3", "AST_4", "AST_5"] {
        assert!(partition_key.submit(&submitted(id)).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
    partition_key.cancel_task("AST_2", Default::default()).await.unwrap();
    let query = |status, page_token| crate::thread::db::TaskQuery {
        status,
        page_size: 2,
        page_token,
        ..Default::default()
    };
    let (mut seen, mut token) = (Vec::new(), None);
    loop {
        let page = s.list_tasks(&query(None, token)).await.unwrap();
        assert_eq!(page.total_size, 5);
        seen.extend(page.tasks.iter().map(|t| (t.updated_at_ms, t.task_id.clone())));
        if page.next_page_token.is_empty() {
            break;
        }
        token = Some(page.next_page_token);
    }
    let mut ordered = seen.clone();
    ordered.sort_by(|a, b| b.cmp(a));
    ordered.dedup();
    assert_eq!(seen, ordered, "last update first, ties by id, nothing repeated");
    assert_eq!(seen.len(), 5);
    assert_eq!(seen[0].1, "AST_2", "the canceled task was updated last");

    let canceled = s.list_tasks(&query(Some(TaskState::Canceled), None)).await.unwrap();
    assert_eq!(canceled.tasks.iter().map(|t| t.task_id.as_str()).collect::<Vec<_>>(), ["AST_2"]);
    let submitted = s.list_tasks(&query(Some(TaskState::Submitted), None)).await.unwrap();
    assert_eq!(submitted.total_size, 4);
    let crossed = s.list_tasks(&query(None, Some(submitted.next_page_token))).await;
    assert!(matches!(crossed, Err(StorageError::Invalid(_))), "a token of another filter");
    fx.cleanup(&[&s]).await;
}

/// A thread's tasks browse in insertion order, of one partition when asked, whatever was updated
/// since; the token is bound to that order and partition.
async fn tasks_browse_in_insertion_order_by_lane(backend: Backend) {
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    for (partition_key, id) in [
        (PARTITION_KEY, "AST_1"),
        ("expert", "AST_2"),
        (PARTITION_KEY, "AST_3"),
        (PARTITION_KEY, "AST_4"),
    ] {
        assert!(s.partition(partition_key).submit(&submitted(id)).await.unwrap());
    }
    tokio::time::sleep(Duration::from_millis(5)).await;
    s.partition(PARTITION_KEY).cancel_task("AST_1", Default::default()).await.unwrap();
    let query = |page_token| crate::thread::db::TaskQuery {
        partition_key: Some(PARTITION_KEY.into()),
        order: crate::thread::db::TaskOrder::Inserted,
        page_size: 2,
        page_token,
        ..Default::default()
    };
    let (mut seen, mut token) = (Vec::new(), None);
    loop {
        let page = s.list_tasks(&query(token)).await.unwrap();
        assert_eq!(page.total_size, 3);
        seen.extend(page.tasks.into_iter().map(|t| t.task_id));
        if page.next_page_token.is_empty() {
            break;
        }
        token = Some(page.next_page_token);
    }
    assert_eq!(seen, ["AST_1", "AST_3", "AST_4"], "oldest first, the partition_key's only");
    let first = s.list_tasks(&query(None)).await.unwrap();
    let crossed = s
        .list_tasks(&crate::thread::db::TaskQuery {
            page_token: Some(first.next_page_token),
            ..Default::default()
        })
        .await;
    assert!(matches!(crossed, Err(StorageError::Invalid(_))), "a token of another listing");
    fx.cleanup(&[&s]).await;
}

/// Application SQL has sqlite-vec's scalar functions on either backend, and no `vec0` index: an
/// embedding stored with `vec_f32` is found by distance, and the index is an invalid statement.
async fn application_sql_searches_vectors_without_a_vec0_index(backend: Backend) {
    use crate::sql::SqlValue;
    let fx = backend.fixture(None).await;
    let s = fx.thread().await;
    s.apply_once(vec![
        Statement::raw("CREATE TABLE memories (id INTEGER PRIMARY KEY, embedding BLOB)"),
        Statement::raw(
            "INSERT INTO memories VALUES (1, vec_f32('[1, 0]')), (2, vec_f32('[0.6, 0.8]')), \
             (3, vec_f32('[0, 1]'))",
        ),
    ])
    .await
    .unwrap();
    let nearest = Statement::raw(
        "SELECT id FROM memories ORDER BY vec_distance_cosine(embedding, vec_f32(?1)) LIMIT 2",
    )
    .with(vec![SqlValue::Text("[0.1, 1]".into())]);
    assert_eq!(
        s.query(nearest).await.unwrap(),
        vec![vec![SqlValue::Int(3)], vec![SqlValue::Int(2)]]
    );
    let measured = Statement::raw(
        "SELECT vec_distance_l2(vec_f32('[0, 0]'), vec_f32('[3, 4]')), vec_length(embedding) \
         FROM memories WHERE id = 1",
    );
    assert_eq!(
        s.query(measured).await.unwrap(),
        vec![vec![SqlValue::Double(5.0), SqlValue::Int(2)]]
    );
    let index = s
        .apply_once(vec![Statement::raw(
            "CREATE VIRTUAL TABLE near USING vec0(embedding float[2])",
        )])
        .await;
    assert!(matches!(index, Err(StorageError::Invalid(_))), "{index:?}");
    fx.cleanup(&[&s]).await;
}

crate::contract!(
    items_page_by_position_with_a_filter_bound_cursor,
    tasks_page_by_last_update_with_a_filter_bound_token,
    tasks_browse_in_insertion_order_by_lane,
    application_sql_searches_vectors_without_a_vec0_index,
);

/// Catches: a request refused unapplied resent with no wait, a fixed pause every client shares,
/// or after a backoff past the point a whole request fits. Each resend waits between half and all
/// of a step doubling from 100 ms to 5 s, and none starts the deadline could cut.
#[tokio::test(start_paused = true)]
async fn a_refused_request_is_resent_after_a_jittered_doubling_backoff_within_its_deadline() {
    use crate::deadline::REQUEST_TIMEOUT;
    let clock: Arc<dyn lk_agents_abi::Clock> = Arc::new(lk_agents_net::clock::RealClock::new());
    let (start, ms) = (clock.now(), Duration::from_millis);
    let deadline = start.saturating_add(Duration::from_secs(40));
    let attempts = parking_lot::Mutex::new(Vec::new());
    let refused = super::Retry::until(clock.clone(), deadline, &crate::telemetry::Cx::NONE, 0)
        .send(|| async {
            attempts.lock().push(clock.now().saturating_duration_since(start));
            Err::<(), _>(StorageError::Unavailable(Unapplied::local("retry: snapshot too old")))
        })
        .await;
    assert!(matches!(refused, Err(StorageError::Unavailable(_))), "{refused:?}");
    let attempts = attempts.into_inner();
    assert_eq!(attempts[0], Duration::ZERO);
    for (k, pair) in attempts.windows(2).enumerate() {
        let step = (ms(100) * 2u32.pow(k as u32)).min(ms(5000));
        let waited = pair[1] - pair[0];
        assert!(waited >= step / 2 && waited <= step, "resend {k} waited {waited:?}: {attempts:?}");
    }
    let last = *attempts.last().unwrap();
    assert!(start.saturating_add(last + REQUEST_TIMEOUT) <= deadline, "{attempts:?}");
    assert!(attempts.len() >= 9, "resent until the deadline left no room: {attempts:?}");
}
