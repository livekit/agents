use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use lk_agents_abi::{BoxFuture, VirtualClock};
use lk_agents_net::http::exchange::ResponsePolicy;
use lk_agents_net::http::port::{AttemptFailure, HttpExchangePort, HttpResponse};
use lk_agents_net::http::{HeaderMap, Method, Reporter, Sent, StatusCode};
use lk_agents_net::transport::HttpRequest;
use parking_lot::Mutex;
use serde_json::json;

use super::TaskStreams;
use crate::StorageError;
use crate::backends::agentdb::TokenMinter;

/// What agentstore answers one request with.
enum Reply {
    Answer(StatusCode, &'static [(&'static str, &'static str)], &'static str),
    /// Sent, and never answered.
    Silent,
}

/// agentstore's streams, answering each request with the next scripted reply.
#[derive(Default)]
struct Agentstore {
    replies: Mutex<VecDeque<Reply>>,
    requests: Mutex<Vec<(Method, HttpRequest)>>,
}

impl HttpExchangePort for Agentstore {
    fn send<'a>(
        &'a self,
        method: Method,
        request: HttpRequest,
        _policy: ResponsePolicy,
        reporter: Reporter<(u32, Sent)>,
        attempt: u32,
    ) -> BoxFuture<'a, Result<HttpResponse, AttemptFailure>> {
        Box::pin(async move {
            self.requests.lock().push((method, request));
            reporter.report((attempt, Sent::Connected)).await;
            reporter.report((attempt, Sent::RequestWritten)).await;
            let reply = self.replies.lock().pop_front().expect("a scripted reply");
            match reply {
                Reply::Answer(status, headers, body) => {
                    let mut map = HeaderMap::new();
                    for (name, value) in headers {
                        map.insert(*name, value.parse().unwrap());
                    }
                    let chunks = vec![Ok(Bytes::from_static(body.as_bytes()))];
                    Ok(HttpResponse {
                        status,
                        headers: map,
                        body: Box::pin(futures_util::stream::iter(chunks)),
                    })
                }
                Reply::Silent => std::future::pending().await,
            }
        })
    }
}

/// On a clock that moves only when a test moves it.
fn streams(replies: Vec<Reply>) -> (TaskStreams, Arc<Agentstore>, Arc<VirtualClock>) {
    let agentstore =
        Arc::new(Agentstore { replies: Mutex::new(replies.into()), ..Default::default() });
    let clock = Arc::new(VirtualClock::new());
    let minter = TokenMinter::new("devkey", "secret").unwrap();
    let base = "https://agentstore/streams";
    (TaskStreams::new(base, minter, agentstore.clone(), clock.clone()), agentstore, clock)
}

/// `operation`'s result, the clock moving a second at a time while it waits.
async fn waited<T>(clock: &VirtualClock, operation: impl std::future::Future<Output = T>) -> T {
    tokio::pin!(operation);
    loop {
        tokio::select! {
            biased;
            result = &mut operation => return result,
            () = tokio::task::yield_now() => clock.advance(Duration::from_secs(1)),
        }
    }
}

fn header<'a>(request: &'a HttpRequest, name: &str) -> Option<&'a str> {
    request.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

const CREATED: Reply = Reply::Answer(StatusCode::CREATED, &[], "");

/// An append is sent once with its producer's sequence and claim; a refused claim, `409`, is an
/// answer, not an error, and does not advance the sequence.
#[tokio::test]
async fn a_refused_claim_is_an_answer_and_keeps_the_sequence() {
    let (streams, agentstore, _) = streams(vec![
        CREATED,
        Reply::Answer(StatusCode::CONFLICT, &[], r#"{"code":"Conflict"}"#),
        Reply::Answer(StatusCode::NO_CONTENT, &[("stream-next-offset", "0000000000000002")], ""),
    ]);
    let mut writer = streams.writer("AST_a", "AT_t", "prd_a".into());
    let refused = writer.append_after("0000000000000001", &[json!(1)], false).await.unwrap();
    assert_eq!(refused, None);
    let kept = writer.append(&[json!(1)], false).await.unwrap();
    assert_eq!(kept, ["0000000000000002"]);

    let requests = agentstore.requests.lock();
    let methods: Vec<_> = requests.iter().map(|(method, _)| method.clone()).collect();
    assert_eq!(methods, [Method::PUT, Method::POST, Method::POST]);
    let (claimed, unclaimed) = (&requests[1].1, &requests[2].1);
    assert_eq!(header(claimed, "stream-seq"), Some("0000000000000001"));
    assert_eq!(header(unclaimed, "stream-seq"), None);
    assert_eq!(header(claimed, "producer-seq"), Some("0"));
    assert_eq!(header(unclaimed, "producer-seq"), Some("0"));
}

/// A write left unanswered past its limit may have applied: `Uncertain`. A read is
/// `Unavailable`.
#[tokio::test]
async fn an_unanswered_write_is_uncertain() {
    let (streams, _, clock) = streams(vec![CREATED, Reply::Silent, Reply::Silent]);
    let mut writer = streams.writer("AST_a", "AT_t", "prd_a".into());
    let lost = waited(&clock, writer.append(&[json!(1)], false)).await;
    assert!(matches!(lost, Err(StorageError::Uncertain(_))), "{lost:?}");
    let read = waited(&clock, streams.read("AST_a", crate::streams::START, false)).await;
    assert!(matches!(read, Err(StorageError::Unavailable(_))), "{read:?}");
}

/// Each status means its error; a `5xx` to a write may have applied.
#[tokio::test]
async fn a_status_is_the_error_it_means() {
    let (streams, _, _) = streams(vec![
        Reply::Answer(StatusCode::NOT_FOUND, &[], "no stream"),
        Reply::Answer(StatusCode::FORBIDDEN, &[], "no grant"),
        Reply::Answer(StatusCode::BAD_GATEWAY, &[], ""),
    ]);
    let read = streams.read("AST_a", crate::streams::START, false).await;
    assert!(matches!(read, Err(StorageError::NotFound(_))), "{read:?}");
    let read = streams.read("AST_a", crate::streams::START, false).await;
    assert!(matches!(read, Err(StorageError::Unauthorized(_))), "{read:?}");
    let mut writer = streams.writer("AST_a", "AT_t", "prd_a".into());
    let create = writer.append(&[json!(1)], false).await;
    assert!(matches!(create, Err(StorageError::Uncertain(_))), "{create:?}");
}

/// A read sends its offset and long-poll, and gives each record the offset after it; an answer
/// whose next offset is not a record count is refused.
#[tokio::test]
async fn a_read_numbers_its_records_and_refuses_a_bad_offset() {
    let (streams, agentstore, _) = streams(vec![
        Reply::Answer(
            StatusCode::OK,
            &[("stream-next-offset", "0000000000000003"), ("stream-closed", "true")],
            "[1, 2]",
        ),
        Reply::Answer(StatusCode::OK, &[("stream-next-offset", "x")], "[1]"),
    ]);
    let batch = streams.read("AST_a", "0000000000000001", true).await.unwrap();
    let cursors: Vec<_> = batch.records.iter().map(|(cursor, _)| cursor.as_str()).collect();
    assert_eq!(cursors, ["0000000000000002", "0000000000000003"]);
    assert!(batch.closed);
    let bad = streams.read("AST_a", "0000000000000003", false).await;
    assert!(matches!(bad, Err(StorageError::Unavailable(_))), "{bad:?}");

    let requests = agentstore.requests.lock();
    assert_eq!(
        requests[0].1.url,
        "https://agentstore/streams/AST_a?offset=0000000000000001&live=long-poll"
    );
    assert_eq!(requests[1].1.url, "https://agentstore/streams/AST_a?offset=0000000000000003");
}
