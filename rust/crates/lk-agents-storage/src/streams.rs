//! A task's durable stream: the A2A events a task published, in order, each at an offset a reader
//! resumes after. The stream's id is the task's (`AST_...`). A Cloud namespace keeps it on
//! agentstore, a local one in its directory; both answer the same offsets and closing.

use serde_json::Value;

use crate::StorageError;
use crate::backends::{agentdb, sqlite};

/// The offset before a stream's first record.
pub const START: &str = "-1";

/// Records read from a stream, each with the offset a reader resumes after it.
#[derive(Debug, Default)]
pub struct StreamBatch {
    pub records: Vec<(String, Value)>,
    /// The offset after the last record read, where the next read starts.
    pub next: String,
    /// The stream is closed and this read reached its end: no record follows.
    pub closed: bool,
}

/// A namespace's task streams.
#[derive(Clone, Debug)]
pub enum TaskStreams {
    Cloud(agentdb::streams::TaskStreams),
    Local(sqlite::streams::LocalStreams),
}

impl TaskStreams {
    /// One publisher's writer of `task_id`'s stream, which belongs to `thread_id`.
    pub fn writer(&self, task_id: &str, thread_id: &str, producer: String) -> StreamWriter {
        match self {
            Self::Cloud(streams) => {
                StreamWriter::Cloud(streams.writer(task_id, thread_id, producer))
            }
            Self::Local(streams) => StreamWriter::Local(streams.writer(task_id, thread_id)),
        }
    }

    /// The records of `task_id`'s stream after `offset`. With `live`, a read at the end waits for
    /// the next record, answering empty when its wait ends first.
    pub async fn read(
        &self,
        task_id: &str,
        offset: &str,
        live: bool,
    ) -> Result<StreamBatch, StorageError> {
        match self {
            Self::Cloud(streams) => streams.read(task_id, offset, live).await,
            Self::Local(streams) => streams.read(task_id, offset, live).await,
        }
    }
}

/// One publisher's appends to a task's stream.
#[derive(Debug)]
pub enum StreamWriter {
    Cloud(agentdb::streams::StreamWriter),
    Local(sqlite::streams::LocalWriter),
}

impl StreamWriter {
    /// The task, and stream, it writes.
    pub fn task_id(&self) -> &str {
        match self {
            Self::Cloud(writer) => writer.task_id(),
            Self::Local(writer) => writer.task_id(),
        }
    }

    /// Appends `records`, each one JSON value, and with `close` closes the stream after them. The
    /// offset after each record, in order.
    pub async fn append(
        &mut self,
        records: &[Value],
        close: bool,
    ) -> Result<Vec<String>, StorageError> {
        match self {
            Self::Cloud(writer) => writer.append(records, close).await,
            Self::Local(writer) => writer.append(records, close).await,
        }
    }

    /// [`append`](Self::append), as the one writer that continues the stream after its record
    /// at `after`: `None`, appending nothing, when another writer already claimed that record,
    /// or a later one. Writers that continue the same record race for it; exactly one wins.
    pub async fn append_after(
        &mut self,
        after: &str,
        records: &[Value],
        close: bool,
    ) -> Result<Option<Vec<String>>, StorageError> {
        match self {
            Self::Cloud(writer) => writer.append_after(after, records, close).await,
            Self::Local(writer) => writer.append_after(after, records, close).await,
        }
    }
}
