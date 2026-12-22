use lk_agents_abi::a2a::auth::{AuthError, AuthPrincipal, bearer_token};
use lk_agents_abi::a2a::card::EndpointDescriptor;
use lk_agents_abi::a2a::door::{DoorError, TextServing};
use lk_agents_abi::a2a::metadata::{AGENT_CARD_PATH, EXTENSIONS_HEADER, RPC_PATH};
use lk_agents_abi::errors::HostError;
use lk_agents_abi::worker::http::{
    ExchangeEvent, ExchangeMessage, HttpExchange, HttpScheme, RequestHead,
};
use lk_agents_net::a2a_auth::endpoint_caller;
use serde_json::json;

use super::{Door, MAX_PAYLOAD_BYTES};
use crate::telemetry;

type Headers = Vec<(Vec<u8>, Vec<u8>)>;

/// An event stream with nothing to send this long writes an SSE comment: a client that left is
/// noticed only by a write failing, so a subscription to a quiet task still ends with its caller.
const KEEP_ALIVE: std::time::Duration = std::time::Duration::from_secs(15);
const KEEP_ALIVE_COMMENT: &[u8] = b": keep-alive\n\n";

enum Route {
    Card,
    Rpc,
}

/// Answer one exchange. A refused caller gets `401` or `403`, an unknown path `404` and another
/// method `405`, each with a JSON `{"error": message}` body.
pub async fn serve<E: HttpExchange>(
    door: &Door,
    exchange: &E,
    serving: TextServing,
    cx: telemetry::Cx,
) -> Result<(), HostError> {
    let head = exchange.head();
    let path =
        head.path.strip_prefix('/').and_then(|path| path.strip_prefix(door.endpoint.name.as_str()));
    let route = match (path, head.method.as_str()) {
        (Some(AGENT_CARD_PATH), "GET" | "HEAD") => Route::Card,
        (Some(RPC_PATH), "POST") => Route::Rpc,
        (Some(AGENT_CARD_PATH | RPC_PATH), _) => {
            return answer(exchange, 405, error("Method Not Allowed"), Vec::new()).await;
        }
        _ => return answer(exchange, 404, error("Not Found"), Vec::new()).await,
    };
    let principal = match caller(&head, &serving) {
        Ok(principal) => principal,
        Err(refused) => return refuse(exchange, &refused).await,
    };
    match route {
        Route::Card => card(door, exchange, &head, &serving).await,
        Route::Rpc => rpc(door, exchange, &head, principal, serving, cx).await,
    }
}

/// The caller: the console's listener vouches for everyone; otherwise the claims of the token the
/// node verified, its `Authorization` bearer else its `access_token` query parameter, and no
/// other. The worker never verifies a signature: the LiveKit node in front of it
/// did, or nobody did.
fn caller(head: &RequestHead, serving: &TextServing) -> Result<AuthPrincipal, AuthError> {
    let request = &serving.request;
    if request.unauthenticated {
        return Ok(lk_agents_core::a2a::auth::unauthenticated());
    }
    let token = match header(&head.headers, "authorization") {
        Some(value) => Some(
            bearer_token(&value)
                .ok_or_else(|| AuthError::Unauthorized("invalid Authorization header".into()))?
                .to_owned(),
        ),
        None => url::form_urlencoded::parse(&head.query_string)
            .find(|(key, _)| key == "access_token")
            .map(|(_, token)| token.into_owned()),
    };
    endpoint_caller(token.as_deref(), request.authorized, &serving.agent_name, &serving.deployment)
}

/// The card, its URL where the request reached the endpoint: Cloud's, else the worker's path on
/// the request's own address.
async fn card<E: HttpExchange>(
    door: &Door,
    exchange: &E,
    head: &RequestHead,
    serving: &TextServing,
) -> Result<(), HostError> {
    let root = match serving.endpoint_url.as_deref() {
        Some(url) if !url.starts_with('/') => url.to_owned(),
        path => {
            let scheme = match serving.request.scheme {
                HttpScheme::Http => "http",
                HttpScheme::Https => "https",
            };
            let host = header(&head.headers, "host").unwrap_or_default();
            let fallback = format!("/{}", door.endpoint.name.as_str());
            format!("{scheme}://{host}{}", path.unwrap_or(&fallback))
        }
    };
    let descriptor = EndpointDescriptor {
        url: format!("{}{RPC_PATH}", root.trim_end_matches('/')),
        ..door.endpoint.clone()
    };
    let card = lk_agents_core::a2a::card::agent_card(descriptor)?;
    answer(exchange, 200, card.to_string(), Vec::new()).await
}

/// One JSON-RPC request: its body read up to the payload budget, then the door's first frame as
/// a JSON body, or every frame as an SSE stream for a streaming method.
async fn rpc<E: HttpExchange>(
    door: &Door,
    exchange: &E,
    head: &RequestHead,
    principal: AuthPrincipal,
    serving: TextServing,
    cx: telemetry::Cx,
) -> Result<(), HostError> {
    let mut body = Vec::new();
    let mut received = 0usize;
    loop {
        match exchange.receive().await.map_err(host)? {
            ExchangeEvent::Body { data, more } => {
                received = received.saturating_add(data.len());
                if received > MAX_PAYLOAD_BYTES {
                    break;
                }
                body.extend_from_slice(&data);
                if !more {
                    break;
                }
            }
            // The client left before its body ended: nothing to answer.
            _ => return Ok(()),
        }
    }
    let mut headers = Headers::new();
    let requested = header(&head.headers, EXTENSIONS_HEADER);
    if let Some(negotiated) = lk_agents_core::a2a::rpc::extensions_header(requested.as_deref()) {
        headers.push((EXTENSIONS_HEADER.to_ascii_lowercase().into_bytes(), negotiated.into()));
    }
    let responses = door
        .dispatch(
            body,
            principal,
            header(&head.headers, "a2a-version"),
            header(&head.headers, "last-event-id"),
            Some(received),
            serving.host_context,
            Some(cx),
        )
        .await;
    // A refusal comes before any wait. A streaming method quiet past `KEEP_ALIVE` (a subscription
    // resuming at the end of a quiet task) starts its event stream with a keep-alive, so a client
    // that leaves before the first event is noticed too.
    // The node's deadline for the response head, when it sets one, comes first.
    let head_by = match serving.request.timeout_ms {
        0 => KEEP_ALIVE,
        ms => KEEP_ALIVE.min(std::time::Duration::from_millis(ms) / 2),
    };
    let first = if responses.streaming() {
        lk_agents_abi::timeout(&*door.env.clock, head_by, responses.next()).await.ok()
    } else {
        Some(responses.next().await)
    };
    let mut pending = match first {
        Some(first) => {
            let first = match first {
                Ok(Some(first)) => first,
                Ok(None) => return Err(HostError::new("the A2A door produced no response")),
                Err(DoorError::Auth(refused)) => return refuse(exchange, &refused).await,
                Err(DoorError::Storage(error)) => return Err(HostError::new(error.to_string())),
            };
            if !responses.streaming() || first.is_error {
                return answer(exchange, 200, first.json, headers).await;
            }
            Some(first)
        }
        None => None,
    };
    headers.push((b"content-type".to_vec(), b"text/event-stream".to_vec()));
    headers.push((b"cache-control".to_vec(), b"no-cache".to_vec()));
    send(exchange, ExchangeMessage::Start { status: 200, headers }).await?;
    if pending.is_none() {
        send(exchange, ExchangeMessage::Body { data: KEEP_ALIVE_COMMENT.to_vec(), more: true })
            .await?;
    }
    loop {
        let frame = match pending.take() {
            Some(frame) => frame,
            None => {
                // Receiving is cancel-safe: a frame that arrives at the deadline is the next one.
                let next = loop {
                    match lk_agents_abi::timeout(&*door.env.clock, KEEP_ALIVE, responses.next())
                        .await
                    {
                        Ok(next) => break next,
                        Err(_) => {
                            let data = KEEP_ALIVE_COMMENT.to_vec();
                            send(exchange, ExchangeMessage::Body { data, more: true }).await?;
                        }
                    }
                };
                match next {
                    Ok(Some(frame)) => frame,
                    Ok(None) => break,
                    Err(error) => return Err(HostError::new(error.to_string())),
                }
            }
        };
        let data = frame.sse.into_bytes();
        send(exchange, ExchangeMessage::Body { data, more: true }).await?;
    }
    responses.aclose().await;
    send(exchange, ExchangeMessage::Body { data: Vec::new(), more: false }).await
}

fn error(message: &str) -> String {
    json!({ "error": message }).to_string()
}

async fn refuse<E: HttpExchange>(exchange: &E, refused: &AuthError) -> Result<(), HostError> {
    let (status, message) = match refused {
        AuthError::Unauthorized(message) => (401, message),
        AuthError::Forbidden(message) => (403, message),
    };
    answer(exchange, status, error(message), Vec::new()).await
}

/// A whole JSON response.
async fn answer<E: HttpExchange>(
    exchange: &E,
    status: u16,
    json: String,
    mut headers: Headers,
) -> Result<(), HostError> {
    headers.push((b"content-type".to_vec(), b"application/json".to_vec()));
    headers.push((b"content-length".to_vec(), json.len().to_string().into_bytes()));
    send(exchange, ExchangeMessage::Start { status, headers }).await?;
    send(exchange, ExchangeMessage::Body { data: json.into_bytes(), more: false }).await
}

async fn send<E: HttpExchange>(exchange: &E, message: ExchangeMessage) -> Result<(), HostError> {
    exchange.send(message).await.map_err(host)
}

fn host(error: lk_agents_abi::worker::http::ExchangeError) -> HostError {
    HostError::new(error.to_string())
}

/// A request header by name, case-insensitively.
fn header(headers: &Headers, name: &str) -> Option<String> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name.as_bytes()))
        .and_then(|(_, value)| String::from_utf8(value.clone()).ok())
}
