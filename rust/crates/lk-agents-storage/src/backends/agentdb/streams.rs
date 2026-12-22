//! A task's durable stream on agentstore: the A2A events a task published, in order, each at an
//! offset a reader resumes after. The stream's id is the task's (`AST_...`).

use std::sync::Arc;
use std::time::Duration;

use lk_agents_abi::Clock;
use lk_agents_abi::storage::Unacknowledged;

use reqwest::{Client, Method, RequestBuilder, Response, StatusCode};
use serde_json::Value;

use crate::backends::agentdb::TokenMinter;
use crate::streams::StreamBatch;
use crate::{StorageError, Unapplied};

const NEXT_OFFSET: &str = "stream-next-offset";
const CLOSED: &str = "stream-closed";
const THREAD: &str = "stream-thread";
const PRODUCER_ID: &str = "producer-id";
const PRODUCER_EPOCH: &str = "producer-epoch";
const PRODUCER_SEQ: &str = "producer-seq";
/// A writer's claim: agentstore refuses an append whose `Stream-Seq` is not above the stream's
/// last, `409 Conflict`.
const STREAM_SEQ: &str = "stream-seq";

/// How long one append or create waits for its answer.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
/// How long one read waits: past agentstore's long-poll, which answers empty at its end.
const READ_TIMEOUT: Duration = Duration::from_secs(40);

/// The project's task streams: `<base>/<task id>`.
#[derive(Clone)]
pub struct TaskStreams {
    base: String,
    minter: TokenMinter,
    http: Client,
    /// Bounds each request's wait.
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for TaskStreams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskStreams").field("base", &self.base).finish_non_exhaustive()
    }
}

impl TaskStreams {
    /// `base` is the streams collection, such as `https://host/v0/agentstore/streams`.
    pub fn new(
        base: impl Into<String>,
        minter: TokenMinter,
        http: Client,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self { base: base.into().trim_end_matches('/').to_owned(), minter, http, clock }
    }

    /// `request`'s answer, its head and body, unless `limit` passes first on the clock. A `write`
    /// that fails once sent may have applied: it is `Uncertain`. A claimed append's `409
    /// Conflict` is an answer, its claim refused, not an error.
    async fn exchange(
        &self,
        request: RequestBuilder,
        limit: Duration,
        task_id: &str,
        write: bool,
        claimed: bool,
    ) -> Result<Answer, StorageError> {
        let exchange = async {
            let response = send(request, write).await?;
            let status = response.status();
            let next = header(&response, NEXT_OFFSET);
            let closed = header(&response, CLOSED).is_some_and(|v| v.eq_ignore_ascii_case("true"));
            let refused = claimed && status == StatusCode::CONFLICT;
            let body = if status == StatusCode::NO_CONTENT || refused {
                Vec::new()
            } else {
                answered(response, task_id, write).await?
            };
            Ok(Answer { status, next, closed, body })
        };
        // A write dropped mid-request by the deadline is left Uncertain, and its stream is closed
        // after it: an append carries its producer's sequence, so agentstore applies it once even
        // when it did arrive, and no later append of that producer is attempted.
        lk_agents_abi::timeout(&*self.clock, limit, exchange).await.unwrap_or_else(|_| {
            Err(lost(write, format!("stream {task_id}: no answer within {limit:?}")))
        })
    }

    /// One publisher's writer of `task_id`'s stream, which belongs to `thread_id`.
    pub fn writer(&self, task_id: &str, thread_id: &str, producer: String) -> StreamWriter {
        StreamWriter {
            streams: self.clone(),
            task_id: task_id.to_owned(),
            thread_id: thread_id.to_owned(),
            producer,
            seq: 0,
            created: false,
        }
    }

    /// The records of `task_id`'s stream after `offset`. With `live`, a read at the end waits for
    /// the next record, answering empty when agentstore's long-poll ends first.
    pub async fn read(
        &self,
        task_id: &str,
        offset: &str,
        live: bool,
    ) -> Result<StreamBatch, StorageError> {
        let token = self.token(task_id, "", false)?;
        let mut query = vec![("offset", offset)];
        if live {
            query.push(("live", "long-poll"));
        }
        let request = self.request(Method::GET, task_id, &token).query(&query);
        let Answer { status, next, closed, body } =
            self.exchange(request, READ_TIMEOUT, task_id, false, false).await?;
        let next = next.unwrap_or_else(|| offset.to_owned());
        if status == StatusCode::NO_CONTENT {
            return Ok(StreamBatch { records: Vec::new(), next, closed });
        }
        let values: Vec<Value> = serde_json::from_slice(&body).map_err(|e| {
            StorageError::Unavailable(Unapplied::local(format!("stream {task_id} read: {e}")))
        })?;
        let records = cursors(&next, values.len())
            .ok_or_else(|| {
                StorageError::Unavailable(Unapplied::local(format!(
                    "stream {task_id} answered offset {next:?}, not a record count"
                )))
            })?
            .into_iter()
            .zip(values)
            .collect();
        Ok(StreamBatch { records, next, closed })
    }

    fn token(&self, task_id: &str, thread_id: &str, write: bool) -> Result<String, StorageError> {
        lk_agents_net::token::stream_token(
            self.minter.api_key(),
            self.minter.api_secret(),
            task_id,
            thread_id,
            write,
        )
        .map_err(|e| StorageError::Invalid(format!("token: {e}")))
    }

    fn request(&self, method: Method, task_id: &str, token: &str) -> RequestBuilder {
        self.http.request(method, format!("{}/{task_id}", self.base)).bearer_auth(token)
    }
}

/// One publisher's appends to a task's stream, deduplicated by agentstore as one idempotent
/// producer: an append sent again after a lost answer is not applied twice.
#[derive(Debug)]
pub struct StreamWriter {
    streams: TaskStreams,
    task_id: String,
    thread_id: String,
    producer: String,
    seq: u64,
    created: bool,
}

impl StreamWriter {
    /// The task, and stream, it writes.
    pub fn task_id(&self) -> &str {
        &self.task_id
    }

    /// Appends `records`, each one JSON value, and with `close` closes the stream after them. The
    /// offset after each record, in order.
    pub async fn append(
        &mut self,
        records: &[Value],
        close: bool,
    ) -> Result<Vec<String>, StorageError> {
        let cursors = self.send(None, records, close).await?;
        cursors.ok_or_else(|| StorageError::Invalid(format!("stream {}: refused", self.task_id)))
    }

    /// [`append`](Self::append) claiming the record at `after`, as its `Stream-Seq`: offsets
    /// have one width, so a later record's claim is above an earlier one's. `None` when
    /// agentstore refuses it as no longer above the stream's last.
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
        let token = self.streams.token(&self.task_id, &self.thread_id, true)?;
        if !self.created {
            self.create(&token).await?;
        }
        let body = if records.is_empty() {
            Vec::new()
        } else {
            serde_json::to_vec(records)
                .map_err(|e| StorageError::NotSerializable("stream record".into(), e.to_string()))?
        };
        let mut request = self
            .streams
            .request(Method::POST, &self.task_id, &token)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(PRODUCER_ID, &self.producer)
            .header(PRODUCER_EPOCH, "0")
            .header(PRODUCER_SEQ, self.seq.to_string())
            .body(body);
        if close {
            request = request.header(CLOSED, "true");
        }
        if let Some(claim) = claim {
            request = request.header(STREAM_SEQ, claim);
        }
        let answer = self
            .streams
            .exchange(request, WRITE_TIMEOUT, &self.task_id, true, claim.is_some())
            .await?;
        if answer.status == StatusCode::CONFLICT {
            return Ok(None);
        }
        self.seq += 1;
        let next = answer.next.unwrap_or_default();
        let cursors = cursors(&next, records.len()).ok_or_else(|| {
            StorageError::Unavailable(Unapplied::local(format!(
                "stream {} answered offset {next:?}, not a record count",
                self.task_id
            )))
        })?;
        Ok(Some(cursors))
    }

    /// Creates the stream, or finds it: a continued task appends to the stream it already has.
    async fn create(&mut self, token: &str) -> Result<(), StorageError> {
        let request = self
            .streams
            .request(Method::PUT, &self.task_id, token)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(THREAD, &self.thread_id);
        self.streams.exchange(request, WRITE_TIMEOUT, &self.task_id, true, false).await?;
        self.created = true;
        Ok(())
    }
}

/// The offset after each of the `count` records that end at `next`. agentstore's offsets are
/// fixed-width decimal record counts, so record `i` of the batch ends at `next - count + i + 1`.
fn cursors(next: &str, count: usize) -> Option<Vec<String>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let width = next.len();
    let end: u64 = next.parse().ok()?;
    let start = end.checked_sub(count as u64)?;
    Some((1..=count as u64).map(|i| format!("{:0width$}", start + i)).collect())
}

/// An answer's status, stream headers and body.
struct Answer {
    status: StatusCode,
    next: Option<String>,
    closed: bool,
    body: Vec<u8>,
}

/// The answer's head. A request that never connected was not sent.
async fn send(request: RequestBuilder, write: bool) -> Result<Response, StorageError> {
    request.send().await.map_err(|e| {
        let why = format!("stream request: {}", lk_agents_net::http::error_chain(&e));
        if e.is_connect() || e.is_builder() {
            StorageError::Unavailable(Unapplied::local(why))
        } else {
            lost(write, why)
        }
    })
}

/// A failure after the request was sent: a write's may have applied.
fn lost(write: bool, why: String) -> StorageError {
    if write {
        StorageError::Uncertain(Unacknowledged::sent(why))
    } else {
        StorageError::Unavailable(Unapplied::local(why))
    }
}

/// The body of a successful answer, else the error its status means.
async fn answered(response: Response, task_id: &str, write: bool) -> Result<Vec<u8>, StorageError> {
    let status = response.status();
    let body =
        response.bytes().await.map_err(|e| lost(write, format!("stream {task_id} answer: {e}")))?;
    if status.is_success() {
        return Ok(body.to_vec());
    }
    let why = format!("stream {task_id}: {status} {}", String::from_utf8_lossy(&body));
    Err(match status {
        StatusCode::NOT_FOUND => StorageError::NotFound(why),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => StorageError::Unauthorized(why),
        StatusCode::BAD_REQUEST | StatusCode::CONFLICT => StorageError::Invalid(why),
        _ if status.is_server_error() => lost(write, why),
        _ => StorageError::Unavailable(Unapplied::local(why)),
    })
}

fn header(response: &Response, name: &str) -> Option<String> {
    response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::cursors;

    #[test]
    fn each_record_ends_one_past_the_last() {
        assert_eq!(
            cursors("0000000000000005", 2),
            Some(vec!["0000000000000004".to_owned(), "0000000000000005".to_owned()])
        );
        assert_eq!(cursors("0000000000000001", 2), None);
        assert_eq!(cursors("x", 1), None);
        assert_eq!(cursors("x", 0), Some(Vec::new()));
    }
}
