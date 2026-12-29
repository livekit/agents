//! Tasks' durable streams in a local directory's `streams.sqlite`, with agentstore's offsets and
//! closing. A reader in this process wakes at an append; one in another process sharing the
//! directory sees it at its next poll.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use lk_agents_abi::Clock;
use lk_agents_net::signal::Shared;
use serde_json::Value;

use crate::sql::{Bind, Cells, Statement, statement};
use crate::streams::{START, StreamBatch};
use crate::{StorageError, ThreadDbConnection};

use super::{FileConnection, Workers};

const SCHEMA: [&str; 4] = [
    "CREATE TABLE IF NOT EXISTS streams (
  stream_id TEXT PRIMARY KEY,
  thread_id TEXT NOT NULL,
  closed INTEGER NOT NULL DEFAULT 0
)",
    "CREATE INDEX IF NOT EXISTS streams_thread ON streams (thread_id)",
    // The record each stream's last continuing writer claimed, as agentstore's `Stream-Seq`.
    "CREATE TABLE IF NOT EXISTS stream_claims (
  stream_id TEXT PRIMARY KEY,
  after TEXT NOT NULL,
  claimant TEXT NOT NULL
) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS stream_records (
  stream_id TEXT NOT NULL,
  seq INTEGER NOT NULL,
  body TEXT NOT NULL,
  PRIMARY KEY (stream_id, seq)
) WITHOUT ROWID",
];

/// Records one read returns at most.
const READ_LIMIT: i64 = 1000;
/// How long a live read waits at the end before answering empty, as agentstore's long-poll.
const LIVE_WAIT: Duration = Duration::from_secs(20);
/// How often a waiting reader looks for another process's appends.
const POLL: Duration = Duration::from_millis(100);
/// The width of an offset: agentstore's zero-padded record count.
const OFFSET_WIDTH: usize = 16;

statement! {
    /// The stream, or nothing when it exists: a continued task appends to the stream it has.
    CreateStream<'a> { stream_id: &'a str, thread_id: &'a str } => r#"
INSERT INTO streams (stream_id, thread_id) VALUES (:stream_id, :thread_id)
ON CONFLICT (stream_id) DO NOTHING
"#
}

statement! {
    /// One record after the stream's last, unless it is closed, or `claimant` does not hold its
    /// claim.
    AppendRecord<'a> { stream_id: &'a str, body: String, claimant: Option<&'a str> } => r#"
INSERT INTO stream_records (stream_id, seq, body)
SELECT :stream_id,
  COALESCE((SELECT MAX(seq) FROM stream_records WHERE stream_id = :stream_id), 0) + 1, :body
FROM streams WHERE stream_id = :stream_id AND closed = 0
  AND (:claimant IS NULL OR EXISTS (
    SELECT 1 FROM stream_claims WHERE stream_id = :stream_id AND claimant = :claimant))
RETURNING seq
"#
}

statement! {
    /// Claims the record at `after` for `claimant`, unless the stream's last claim is at it or
    /// later: a row when it is claimed.
    ClaimRecord<'a> { stream_id: &'a str, after: &'a str, claimant: &'a str } => r#"
INSERT INTO stream_claims (stream_id, after, claimant) VALUES (:stream_id, :after, :claimant)
ON CONFLICT (stream_id) DO UPDATE SET after = excluded.after, claimant = excluded.claimant
WHERE excluded.after > stream_claims.after
RETURNING after
"#
}

statement! {
    /// Unless `claimant` does not hold the stream's claim.
    CloseStream<'a> { stream_id: &'a str, claimant: Option<&'a str> } => r#"
UPDATE streams SET closed = 1 WHERE stream_id = :stream_id
  AND (:claimant IS NULL OR EXISTS (
    SELECT 1 FROM stream_claims WHERE stream_id = :stream_id AND claimant = :claimant))
"#
}

statement! {
    SelectClosed<'a> { stream_id: &'a str } => r#"
SELECT closed FROM streams WHERE stream_id = :stream_id
"#
}

statement! {
    SelectRecords<'a> { stream_id: &'a str, after: i64, limit: i64 } => r#"
SELECT seq, body FROM stream_records WHERE stream_id = :stream_id AND seq > :after
ORDER BY seq LIMIT :limit
"#
}

statement! {
    DeleteThreadRecords<'a> { thread_id: &'a str } => r#"
DELETE FROM stream_records
WHERE stream_id IN (SELECT stream_id FROM streams WHERE thread_id = :thread_id)
"#
}

statement! {
    DeleteThreadClaims<'a> { thread_id: &'a str } => r#"
DELETE FROM stream_claims
WHERE stream_id IN (SELECT stream_id FROM streams WHERE thread_id = :thread_id)
"#
}

statement! {
    DeleteThreadStreams<'a> { thread_id: &'a str } => r#"
DELETE FROM streams WHERE thread_id = :thread_id
"#
}

/// A local directory's task streams.
#[derive(Clone)]
pub struct LocalStreams {
    conn: Arc<FileConnection>,
    clock: Arc<dyn Clock>,
    /// Counts the appends, closes and deletes made in this process; its readers wake on each.
    appended: Arc<Shared<u64>>,
}

impl std::fmt::Debug for LocalStreams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalStreams").finish_non_exhaustive()
    }
}

impl LocalStreams {
    /// Opens `directory/streams.sqlite`, creating it and its tables when missing.
    pub(super) async fn open(directory: &Path, workers: Workers) -> Result<Self, StorageError> {
        Self::open_file(directory, true, workers).await
    }

    /// Opens `directory/streams.sqlite` if it exists: a directory whose tasks kept streams
    /// before still holds them when opened without.
    pub(super) async fn open_existing(
        directory: &Path,
        workers: Workers,
    ) -> Result<Option<Self>, StorageError> {
        match Self::open_file(directory, false, workers).await {
            Ok(streams) => Ok(Some(streams)),
            Err(StorageError::NotFound(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }

    async fn open_file(
        directory: &Path,
        create: bool,
        workers: Workers,
    ) -> Result<Self, StorageError> {
        let clock = workers.clock().clone();
        let conn = FileConnection::open(directory.join("streams.sqlite"), create, workers).await?;
        conn.batch(SCHEMA.into_iter().map(Statement::ddl).collect()).await?;
        Ok(Self { conn: Arc::new(conn), clock, appended: Arc::new(Shared::new(0)) })
    }

    /// One publisher's writer of `task_id`'s stream, which belongs to `thread_id`.
    pub fn writer(&self, task_id: &str, thread_id: &str) -> LocalWriter {
        LocalWriter {
            streams: self.clone(),
            task_id: task_id.to_owned(),
            thread_id: thread_id.to_owned(),
            created: false,
            claimant: crate::shortuuid("clm_"),
        }
    }

    /// The records of `task_id`'s stream after `offset`. With `live`, a read at the end waits for
    /// the next record or the close, answering empty after [`LIVE_WAIT`].
    pub async fn read(
        &self,
        task_id: &str,
        offset: &str,
        live: bool,
    ) -> Result<StreamBatch, StorageError> {
        let after = parse_offset(offset)?;
        let until = self.clock.now().saturating_add(LIVE_WAIT);
        loop {
            // Taken before reading, so an append between the read and the wait wakes it.
            let seen = self.appended.with(|n| *n);

            // `closed` first: when it is set, every record is already there.
            let closed = self.closed(task_id).await?;
            let rows = self
                .conn
                .query(SelectRecords { stream_id: task_id, after, limit: READ_LIMIT }.bind())
                .await?;
            let mut records = Vec::with_capacity(rows.len());
            for row in &rows {
                let cells = Cells::new(row, &["seq", "body"])?;
                let body: String = cells.get(1)?;
                let value = serde_json::from_str(&body)
                    .map_err(|e| StorageError::Invalid(format!("stream {task_id} record: {e}")))?;
                records.push((format_offset(cells.get(0)?), value));
            }
            let reached_end = (records.len() as i64) < READ_LIMIT;
            let now = self.clock.now();
            if !records.is_empty() || closed || !live || now >= until {
                let next = records.last().map_or_else(|| offset.to_owned(), |(c, _)| c.clone());
                return Ok(StreamBatch { records, next, closed: closed && reached_end });
            }
            let poll = self.clock.wait_until(now.saturating_add(POLL).min(until));
            tokio::select! {
                () = self.appended.wait_until(move |n| (*n != seen).then_some(())) => {}
                () = poll => {}
            }
        }
    }

    /// Whether `task_id`'s stream is closed; `NotFound` when there is none.
    async fn closed(&self, task_id: &str) -> Result<bool, StorageError> {
        let rows = self.conn.query(SelectClosed { stream_id: task_id }.bind()).await?;
        let row =
            rows.first().ok_or_else(|| StorageError::NotFound(format!("stream {task_id}")))?;
        Ok(Cells::new(row, &["closed"])?.get::<i64>(0)? != 0)
    }

    /// Deletes the streams of `thread_id`, with their records.
    pub(super) async fn delete_thread(&self, thread_id: &str) -> Result<(), StorageError> {
        self.conn
            .batch(vec![
                DeleteThreadRecords { thread_id }.bind(),
                DeleteThreadClaims { thread_id }.bind(),
                DeleteThreadStreams { thread_id }.bind(),
            ])
            .await?;
        self.appended.modify(|n| *n += 1);
        Ok(())
    }

    pub(super) async fn close(&self) {
        self.conn.close().await;
    }
}

/// One publisher's appends to a local task stream. Each append is one transaction, applied
/// whole or not at all, so it needs no producer to deduplicate a resend.
#[derive(Debug)]
pub struct LocalWriter {
    streams: LocalStreams,
    task_id: String,
    thread_id: String,
    created: bool,
    /// Its name in the stream's claims.
    claimant: String,
}

impl LocalWriter {
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    /// Appends `records` and with `close` closes the stream after them: the offset after each.
    /// A closed stream refuses an append.
    pub async fn append(
        &mut self,
        records: &[Value],
        close: bool,
    ) -> Result<Vec<String>, StorageError> {
        let cursors = self.send(None, records, close).await?;
        cursors.ok_or_else(|| StorageError::Invalid(format!("stream {}: refused", self.task_id)))
    }

    /// [`append`](Self::append) claiming the record at `after`, in the same transaction: `None`
    /// when the stream's last claim is at it or later.
    pub async fn append_after(
        &mut self,
        after: &str,
        records: &[Value],
        close: bool,
    ) -> Result<Option<Vec<String>>, StorageError> {
        self.send(Some(after), records, close).await
    }

    async fn send(
        &mut self,
        claim: Option<&str>,
        records: &[Value],
        close: bool,
    ) -> Result<Option<Vec<String>>, StorageError> {
        if records.is_empty() && !close {
            return Ok(Some(Vec::new()));
        }
        let stream_id = self.task_id.as_str();
        let claimant = claim.map(|_| self.claimant.as_str());
        let mut statements = Vec::with_capacity(records.len() + 3);
        if !self.created {
            statements.push(CreateStream { stream_id, thread_id: &self.thread_id }.bind());
        }
        let claimed = statements.len();
        if let Some(after) = claim {
            statements.push(ClaimRecord { stream_id, after, claimant: &self.claimant }.bind());
        }
        let first = statements.len();
        for record in records {
            let body = serde_json::to_string(record).map_err(|e| {
                StorageError::NotSerializable("stream record".into(), e.to_string())
            })?;
            statements.push(AppendRecord { stream_id, body, claimant }.bind());
        }
        if close {
            statements.push(CloseStream { stream_id, claimant }.bind());
        }
        let result = self.streams.conn.batch(statements).await?;
        self.created = true;
        if claim.is_some() && result.at(claimed)?.rows().is_empty() {
            return Ok(None);
        }
        let mut cursors = Vec::with_capacity(records.len());
        for i in first..first + records.len() {
            let row =
                result.at(i)?.rows().first().ok_or_else(|| {
                    StorageError::Invalid(format!("stream {stream_id} is closed"))
                })?;
            cursors.push(format_offset(Cells::new(row, &["seq"])?.get(0)?));
        }
        self.streams.appended.modify(|n| *n += 1);
        Ok(Some(cursors))
    }
}

/// The record count an offset names: [`START`] is before the first record.
fn parse_offset(offset: &str) -> Result<i64, StorageError> {
    if offset == START {
        return Ok(0);
    }
    if offset.is_empty() || !offset.bytes().all(|b| b.is_ascii_digit()) {
        return Err(StorageError::Invalid("bad offset".into()));
    }
    offset.parse().map_err(|_| StorageError::Invalid("bad offset".into()))
}

fn format_offset(seq: i64) -> String {
    format!("{seq:0width$}", width = OFFSET_WIDTH)
}

#[cfg(test)]
#[path = "streams_tests.rs"]
mod tests;
