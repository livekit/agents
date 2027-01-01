use std::path::PathBuf;
use std::sync::Arc;

use lk_agents_abi::Clock;

use super::connection::{Request, connect, run};
use super::{InsertRegistryThread, SqliteStorage, ThreadRecord, batch, query, sqlite_error};
use crate::sql::{Bind, SqlValue, first_cell, statement};
use crate::thread::db;
use crate::{StorageError, shortuuid};

pub(super) const KEYS: &str = "CREATE TABLE IF NOT EXISTS thread_keys (
  scope TEXT NOT NULL, request_key TEXT NOT NULL, thread_id TEXT NOT NULL UNIQUE,
  PRIMARY KEY (scope, request_key)
)";

pub(super) const FORGET_KEY: &str = "CREATE TRIGGER IF NOT EXISTS forget_thread_key
AFTER DELETE ON threads BEGIN DELETE FROM thread_keys WHERE thread_id = OLD.thread_id; END";

statement! {
    Lookup<'a> { scope: &'a str, key: &'a str, now: i64 } => r#"
SELECT thread_id FROM thread_keys JOIN threads USING (thread_id, scope)
WHERE scope = :scope AND request_key = :key AND (expires_at = 0 OR expires_at > :now)
"#
}

statement! {
    Claim<'a> { scope: &'a str, key: &'a str, id: &'a str } => r#"
INSERT INTO thread_keys (scope, request_key, thread_id) VALUES (:scope, :key, :id)
ON CONFLICT(scope, request_key) DO UPDATE SET thread_id = excluded.thread_id
"#
}

pub(super) struct Resolve {
    directory: PathBuf,
    clock: Arc<dyn Clock>,
    scope: String,
    key: String,
}

impl SqliteStorage {
    pub(crate) async fn resolve_thread(
        &self,
        scope: &str,
        key: &str,
    ) -> Result<ThreadRecord, StorageError> {
        let request = Resolve {
            directory: self.directory.clone(),
            clock: self.workers.clock().clone(),
            scope: scope.into(),
            key: key.into(),
        };
        let id = self.registry.send(|reply| Request::ResolveThread(request, reply)).await?;
        self.live(&id).await
    }
}

impl Resolve {
    /// The registry's write lock covers lookup through publication, including across processes.
    /// As for an ordinary create, a new database is ready before the registry exposes its ID.
    pub(super) fn execute(
        self,
        registry: &mut rusqlite::Connection,
    ) -> Result<String, StorageError> {
        let tx = registry
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(sqlite_error)?;
        let now = (lk_agents_abi::unix_secs(self.clock.wall()) * 1000.0) as i64;
        let (scope, key) = (self.scope.as_str(), self.key.as_str());
        let found = query(&tx, &Lookup { scope, key, now }.bind())?;
        if let Some(id) = first_cell(&found).and_then(SqlValue::as_str) {
            return Ok(id.to_owned());
        }
        let id = shortuuid("AT_");
        let path = self.directory.join("threads").join(format!("{id}.sqlite"));
        let mut db = connect(&path, true, &self.clock)?;
        batch(&mut db, &db::bootstrap())?;
        let insert = InsertRegistryThread {
            thread_id: &id,
            scope,
            attributes: SqlValue::Text("{}".into()),
            now,
            idle_ttl: 0,
            expires_at: 0,
        }
        .bind();
        run(&tx, &insert, false)?;
        run(&tx, &Claim { scope, key, id: &id }.bind(), false)?;
        tx.commit().map_err(sqlite_error)?;
        Ok(id)
    }
}

#[cfg(test)]
#[tokio::test]
async fn first_message_keys_follow_the_live_thread_in_their_scope() {
    use livekit_protocol::agent::agent_thread::UpdateRequest;
    use lk_agents_abi::VirtualClock;
    use lk_agents_net::env::ProcessEnv;

    let mut env = ProcessEnv::current_runtime();
    let clock = Arc::new(VirtualClock::new());
    env.clock = clock.clone();
    let store = crate::testing::Backend::streaming_store_with(&env).await;
    let resolve = || store.namespace.resolve_thread("alice", "first");
    let id = resolve().await.unwrap().thread_id;
    let other = store.namespace.resolve_thread("bob", "first").await.unwrap();
    assert_ne!(id, other.thread_id);
    store
        .storage
        .update_thread(UpdateRequest {
            thread_id: id.clone(),
            idle_ttl: Some(pbjson_types::Duration { seconds: 60, nanos: 0 }),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(resolve().await.unwrap().thread_id, id);
    clock.advance(std::time::Duration::from_secs(61));
    let next = resolve().await.unwrap().thread_id;
    assert_ne!(next, id);
    store.storage.delete_thread(&next).await.unwrap();
    assert_ne!(resolve().await.unwrap().thread_id, next);
    store.close().await;
}
