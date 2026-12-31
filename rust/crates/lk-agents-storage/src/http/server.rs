use std::convert::Infallible;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{StreamExt, stream::FuturesUnordered};
use http_body_util::{BodyExt, Full, Limited};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode, body::Incoming};
use hyper_util::rt::TokioIo;
use lk_agents_abi::SpawnerExt;
use lk_agents_net::owned::Background;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use super::{ApiError, HttpError, ThreadService};
use crate::{Storage, StorageError, Unapplied};

const BODY_LIMIT: usize = 64 * 1024;
const CONNECTION_LIMIT: usize = 64;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

pub struct ThreadServer {
    port: u16,
    stop: CancellationToken,
    task: Mutex<Option<lk_agents_abi::OwnedTask<()>>>,
}

impl ThreadServer {
    pub async fn start(
        storage: Arc<dyn Storage>,
        project_id: String,
        api_key: String,
        api_secret: String,
        port: u16,
    ) -> Result<Self, StorageError> {
        if project_id.is_empty()
            || project_id == "p_"
            || api_key.is_empty()
            || api_secret.is_empty()
        {
            return Err(StorageError::Invalid(
                "local ThreadService requires a project id and verification credentials".into(),
            ));
        }
        let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))
            .await
            .map_err(|error| {
                StorageError::Unavailable(Unapplied::local(format!("thread API listener: {error}")))
            })?;
        let port = listener
            .local_addr()
            .map_err(|e| StorageError::Unavailable(Unapplied::local(e)))?
            .port();
        let background = storage.background().clone();
        let service = Arc::new(ThreadService::new(storage, project_id, api_key, api_secret));
        let stop = CancellationToken::new();
        let served = serve(listener, service, stop.clone(), background.clone());
        let task = background.spawner.spawn(served);
        Ok(Self { port, stop, task: Mutex::new(Some(task)) })
    }
}

impl lk_agents_abi::storage::http::ThreadServer for ThreadServer {
    fn port(&self) -> u16 {
        self.port
    }
    async fn aclose(&self) {
        self.stop.cancel();
        let mut task = self.task.lock().await;
        if let Some(task) = task.take() {
            task.settled().await;
        }
    }
}

impl Drop for ThreadServer {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

/// Accepts until `stopped`; each connection runs on the storage's executor and clock.
async fn serve(
    listener: TcpListener,
    service: Arc<ThreadService>,
    stopped: CancellationToken,
    background: Background,
) {
    let mut connections = FuturesUnordered::new();
    loop {
        tokio::select! {
            biased;
            () = stopped.cancelled() => break,
            _ = connections.next(), if !connections.is_empty() => {},
            accepted = listener.accept(), if connections.len() < CONNECTION_LIMIT => {
                let accepted = accepted.inspect_err(|error| log::warn!(target: lk_agents_abi::LOG_TARGET, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "thread API accept failed"));
                let Ok((socket, _)) = accepted else { break };
                let clock = background.clock.clone();
                let served = connection(socket, service.clone(), stopped.clone(), clock);
                connections.push(background.spawner.spawn(served));
            }
        }
    }
    // Each connection observes the same stop signal and closes its socket before we return.
    while connections.next().await.is_some() {}
}

async fn connection(
    socket: TcpStream,
    service: Arc<ThreadService>,
    stopped: CancellationToken,
    clock: Arc<dyn lk_agents_abi::Clock>,
) {
    let handler = service_fn(move |request| {
        let service = service.clone();
        async move { Ok::<_, Infallible>(handle(service, request).await) }
    });
    let connection = http1::Builder::new()
        .keep_alive(false)
        .max_buf_size(64 * 1024)
        .serve_connection(TokioIo::new(socket), handler);
    tokio::select! {
        biased;
        () = stopped.cancelled() => {},
        _ = lk_agents_abi::timeout(&*clock, REQUEST_TIMEOUT, connection) => {},
    }
}

fn local_origin(origin: &str) -> bool {
    url::Url::parse(origin).is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https")
            && matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))
            && url.username().is_empty()
            && url.password().is_none()
            && url.path() == "/"
            && url.query().is_none()
            && url.fragment().is_none()
    })
}

async fn handle(service: Arc<ThreadService>, request: Request<Incoming>) -> Response<Full<Bytes>> {
    let origin =
        request.headers().get("origin").and_then(|value| value.to_str().ok()).map(str::to_owned);
    if origin.as_deref().is_some_and(|origin| !local_origin(origin)) {
        return response(
            Err(ApiError::forbidden("origin is not a local development frontend")),
            None,
        );
    }
    if request.method() == hyper::Method::OPTIONS {
        return response(Ok(serde_json::json!({})), origin.as_deref());
    }
    let (parts, body) = request.into_parts();
    let result = match Limited::new(body, BODY_LIMIT).collect().await {
        Ok(body) => {
            service
                .request(
                    parts.method.as_str(),
                    parts.uri.path(),
                    parts.uri.query().unwrap_or_default(),
                    parts.headers.get("authorization").and_then(|value| value.to_str().ok()),
                    &body.to_bytes(),
                )
                .await
        }
        Err(_) => Err(ApiError::status("request body exceeds limit", 413, None)),
    };
    response(result, origin.as_deref())
}

fn response(
    result: Result<serde_json::Value, ApiError>,
    origin: Option<&str>,
) -> Response<Full<Bytes>> {
    let (status, body) = match result {
        Ok(body) => (StatusCode::OK, body),
        Err(error) => (
            StatusCode::from_u16(error.status_code.unwrap_or(500) as u16)
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            error_body(&error),
        ),
    };
    let mut response = Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .header("vary", "Origin");
    if let Some(origin) = origin {
        response = response
            .header("access-control-allow-origin", origin)
            .header("access-control-allow-methods", "GET, POST, PATCH, DELETE, OPTIONS")
            .header("access-control-allow-headers", "Authorization, Content-Type, Api-Version");
    }
    response.body(Full::new(Bytes::from(body.to_string()))).expect("fixed response headers")
}

fn error_body(error: &ApiError) -> serde_json::Value {
    let code = match error.status_code.unwrap_or(500) {
        400 => "invalid_argument",
        401 => "unauthenticated",
        403 => "permission_denied",
        404 => "not_found",
        409 => "aborted",
        413 => "resource_exhausted",
        499 => "canceled",
        503 => "unavailable",
        _ => "internal",
    };
    serde_json::json!({"error": {"code": code, "message": error.message}})
}
