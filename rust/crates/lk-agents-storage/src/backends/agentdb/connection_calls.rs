use lk_agents_abi::Ts;

use super::{Conn, ExecResult, MAX_BATCH_RESULT_BYTES, Request, WriteError, WsdbError, pb};
use crate::backends::agentdb::rows::{Results, statement};
use crate::sql::{BatchResult, Row, Statement, StatementResult};
use crate::telemetry::StorageOp;

/// The calls: an exec, a query's rows, a batch, each sent again on the next socket while it
/// applied nothing.
impl Conn {
    /// One write statement; returns once durable, or fails unsent past `deadline`.
    pub async fn exec(&self, s: &Statement, deadline: Ts) -> Result<ExecResult, WriteError> {
        let exec = pb::client_message::Message::Exec(statement(s));
        let (mut frame, mut moved) =
            (pb::ClientMessage { request_id: 0, message: Some(exec) }, false);
        let started = self.0.clock.now();
        let out = loop {
            // its result, or an error
            let sent = self.send(&mut frame, deadline, 1, &mut moved).await;
            let mut req = match sent {
                Ok(req) => req,
                Err(error) => break Err(WriteError::NotSent(error)),
            };
            match self.exec_answer(&mut req).await {
                Err(WsdbError::Drained) if self.again(&mut moved) => {}
                answer => break answer.map_err(WriteError::Sent),
            }
        };
        self.measure(StorageOp::Exec, started, out.as_ref().err().map(WriteError::error));
        out
    }

    async fn exec_answer(&self, req: &mut Request<'_>) -> Result<ExecResult, WsdbError> {
        let r = match req.next().await?.message {
            Some(pb::server_message::Message::ExecResult(r)) => r,
            other => {
                return Err(WsdbError::Protocol(format!("unexpected exec response {other:?}")));
            }
        };
        req.answered = true;
        self.observe_tip(r.tip);
        Ok(ExecResult {
            rows_affected: r.rows_affected,
            last_insert_id: r.last_insert_id,
            tip: r.tip,
        })
    }

    /// A query's rows, all of them, sent by `deadline`: one credit back per batch consumed, so the
    /// server sends no further than the caller reads.
    pub async fn query_all(&self, s: &Statement, deadline: Ts) -> Result<Vec<Row>, WsdbError> {
        let query = pb::client_message::Message::Query(statement(s));
        let (mut frame, mut moved) =
            (pb::ClientMessage { request_id: 0, message: Some(query) }, false);
        let started = self.0.clock.now();
        let out = loop {
            let mut req = match self.send(&mut frame, deadline, self.window(), &mut moved).await {
                Ok(req) => req,
                Err(error) => break Err(error),
            };
            match self.query_answer(&mut req).await {
                Err(WsdbError::Drained) if self.again(&mut moved) => {}
                answer => break answer,
            }
        };
        self.measure(StorageOp::Query, started, out.as_ref().err());
        out
    }

    async fn query_answer(&self, req: &mut Request<'_>) -> Result<Vec<Row>, WsdbError> {
        let id = req.id;
        let mut results = Results::new(1);
        loop {
            match req.next().await?.message {
                Some(pb::server_message::Message::Columns(columns)) => results.columns(columns)?,
                Some(pb::server_message::Message::ColumnBatch(batch)) => {
                    results.batch(batch)?;
                    self.credit(id, 1);
                }
                Some(pb::server_message::Message::Done(done)) => {
                    let mut result = results.finish(&done)?;
                    req.answered = true;
                    self.observe_tip(done.tip);
                    return match result.results.pop() {
                        Some(StatementResult::Rows(rows)) => Ok(rows),
                        _ => Err(WsdbError::Protocol("a query did not return rows".into())),
                    };
                }
                other => {
                    return Err(WsdbError::Protocol(format!(
                        "unexpected query response {other:?}"
                    )));
                }
            }
        }
    }

    /// Statements applied atomically, in order, each answered in order, sent by `deadline`.
    pub async fn batch(
        &self,
        statements: &[Statement],
        deadline: Ts,
    ) -> Result<BatchResult, WriteError> {
        let statements: Vec<pb::Statement> = statements.iter().map(statement).collect();
        let n = statements.len();
        let batch = pb::client_message::Message::Batch(pb::Batch { statements });
        let (mut frame, mut moved) =
            (pb::ClientMessage { request_id: 0, message: Some(batch) }, false);
        // its whole result, credited as the read loop takes it: its `Committed`, one `Columns` or
        // `ExecResult` per statement and its `Done` or error, and its row batches, each at least
        // a byte of the most the server holds of a batch's result
        let answers = 2 * n + 2 + MAX_BATCH_RESULT_BYTES;
        let started = self.0.clock.now();
        let out = loop {
            let mut req = match self.send(&mut frame, deadline, answers, &mut moved).await {
                Ok(req) => req,
                Err(error) => break Err(WriteError::NotSent(error)),
            };
            match self.batch_answer(&mut req, n).await {
                Err(WriteError::Sent(WsdbError::Drained)) if self.again(&mut moved) => {}
                answer => break answer,
            }
        };
        self.measure(StorageOp::Batch, started, out.as_ref().err().map(WriteError::error));
        out
    }

    /// The batch's answers, its row batches credited by the read loop. Once its `Committed`
    /// came, it applied: a cut after it fails `Applied`.
    async fn batch_answer(
        &self,
        req: &mut Request<'_>,
        n: usize,
    ) -> Result<BatchResult, WriteError> {
        let mut committed = None;
        let out = self.batch_results(req, n, &mut committed).await;
        out.map_err(|cut| match committed {
            Some(tip) => WriteError::Applied { tip, cut },
            None => WriteError::Sent(cut),
        })
    }

    /// Reads the batch's answers to its `Done`, noting its `Committed` tip in `committed`.
    async fn batch_results(
        &self,
        req: &mut Request<'_>,
        n: usize,
        committed: &mut Option<i64>,
    ) -> Result<BatchResult, WsdbError> {
        let mut results = Results::new(n);
        loop {
            match req.next().await?.message {
                Some(pb::server_message::Message::Committed(c)) => {
                    *committed = Some(c.tip);
                    self.observe_tip(c.tip);
                }
                Some(pb::server_message::Message::Columns(columns)) => results.columns(columns)?,
                Some(pb::server_message::Message::ColumnBatch(batch)) => results.batch(batch)?,
                Some(pb::server_message::Message::ExecResult(result)) => results.exec(result)?,
                Some(pb::server_message::Message::Done(done)) => {
                    let result = results.finish(&done)?;
                    req.answered = true;
                    self.observe_tip(done.tip);
                    return Ok(result);
                }
                other => {
                    return Err(WsdbError::Protocol(format!(
                        "unexpected batch response {other:?}"
                    )));
                }
            }
        }
    }
}
