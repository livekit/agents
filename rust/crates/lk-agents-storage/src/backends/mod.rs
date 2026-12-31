pub mod agentdb;
pub mod sqlite;

use crate::sql::{BatchResult, Row, Statement};
use crate::telemetry::StorageRetryReason;
use crate::{StorageError, Thread, Unapplied};
use async_trait::async_trait;
use livekit_protocol::agent::agent_thread::{
    CreateRequest, ListRequest, ListResponse, Thread as ThreadRecord, UpdateRequest,
};
use lk_agents_abi::storage::{DEFAULT_THREAD_PAGE, MAX_THREAD_PAGE};
use lk_agents_net::owned::Background;

/// A `ListThreads` page size: unset (or not positive) is the default, larger is clamped.
pub(crate) fn thread_page_limit(limit: i32) -> i32 {
    if limit <= 0 { DEFAULT_THREAD_PAGE } else { limit.min(MAX_THREAD_PAGE) }
}

/// One thread database's execution: typed reads and atomic ordered batches. Statements and
/// results are backend-neutral; an `Err` from `batch` never claims a rollback it did not see.
#[async_trait]
pub trait ThreadDbConnection: Send + Sync {
    /// One write's retry jitter. Simulated connections draw from the case's seed.
    fn retry_seed(&self) -> u64 {
        rand::random()
    }

    /// A read's rows; changes nothing.
    async fn query(&self, statement: Statement) -> Result<Vec<Row>, StorageError>;
    /// The statements in one transaction, in order, each answered; success means committed.
    async fn batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError>;
    /// Reads sent as one batch: they change nothing, so a lost answer is only retryable.
    async fn read_batch(&self, statements: Vec<Statement>) -> Result<BatchResult, StorageError> {
        self.batch(statements).await.map_err(|error| match error {
            StorageError::Uncertain(why) => {
                StorageError::Unavailable(Unapplied::new(StorageRetryReason::Transport, why))
            }
            error => error,
        })
    }
    /// Releases the connection; repeat-safe.
    async fn close(&self);
}

/// Thread lifecycle and opening a thread, the same contract on every backend.
#[async_trait]
pub trait Storage: Send + Sync {
    /// A new `AT_` thread, returned only once its metadata and database exist.
    async fn create_thread(&self, request: CreateRequest) -> Result<ThreadRecord, StorageError>;
    /// Unknown, deleted or expired threads fail [`StorageError::NotFound`].
    async fn get_thread(&self, thread_id: &str) -> Result<ThreadRecord, StorageError>;
    /// One page of threads: `request.scope`'s, or the project's when it is empty. The order is
    /// unspecified, stable across pages; the opaque page token continues the listing that issued
    /// it and nothing else. Rows leave `last_active` and `expires_at` unset; `limit` goes
    /// through [`thread_page_limit`].
    async fn list_threads(&self, request: ListRequest) -> Result<ListResponse, StorageError>;
    /// Merges attributes (an empty value deletes the key) and moves expiry: the activity
    /// boundary.
    async fn update_thread(&self, request: UpdateRequest) -> Result<ThreadRecord, StorageError>;
    /// Makes the thread unavailable and reclaims it; repeat-safe.
    async fn delete_thread(&self, thread_id: &str) -> Result<(), StorageError>;
    /// The shared engine's handle on an existing thread. Opening takes no lease.
    async fn open(&self, thread_id: &str) -> Result<Thread, StorageError>;
    /// Namespace reads use the backend's read interface; the local default borrows a thread.
    async fn get_thread_items(
        &self,
        id: &str,
        partition_key: Option<&str>,
        after: Option<&str>,
        limit: i64,
    ) -> Result<lk_agents_abi::storage::ThreadItemPage, StorageError> {
        with_thread(self, id, async |thread| {
            crate::storage::thread_item_page(thread.list_items(partition_key, after, limit).await?)
        })
        .await
    }
    async fn get_thread_tasks(
        &self,
        id: &str,
        status: Option<crate::TaskState>,
    ) -> Result<Vec<lk_agents_abi::storage::ThreadTask>, StorageError> {
        with_thread(self, id, async |thread| crate::storage::thread_tasks(thread, id, status).await)
            .await
    }
    /// Where its work outliving a caller runs (a lease's renewal and release, a thread's
    /// deferred close, a caller's settle), on the executor and clock every wait of its
    /// threads reads. [`Storage::close`] joins its tasks.
    fn background(&self) -> &Background;
    /// Releases backend resources, its background tasks settled or, past their bound,
    /// cancelled; repeat-safe.
    async fn close(&self);
}

/// Waits, at most [`HOST_TEARDOWN_TIMEOUT`](lk_agents_abi::HOST_TEARDOWN_TIMEOUT), for a
/// storage's background tasks, then cancels and names the stragglers.
pub(crate) async fn settle(background: &Background) {
    let late = background.tasks.drain(&*background.clock, background.deadline()).await;
    if !late.is_empty() {
        log::warn!(target: lk_agents_abi::LOG_TARGET, "storage closed with its background work cancelled: {late:?}");
    }
}

/// Executes one operation on a borrowed thread and releases its connection on either result.
pub async fn with_thread<T, E: From<StorageError>>(
    storage: &(impl Storage + ?Sized),
    id: &str,
    f: impl AsyncFnOnce(&Thread) -> Result<T, E>,
) -> Result<T, E> {
    let thread = storage.open(id).await?;
    let result = f(&thread).await;
    thread.close().await;
    result
}

#[cfg(test)]
#[path = "backends_tests.rs"]
mod tests;
