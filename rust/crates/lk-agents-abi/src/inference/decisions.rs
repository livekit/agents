use crate::errors::{ApiError, Invalid};
use crate::llm::decisions::{DecisionBatch, DecisionResponse};
use crate::{Extra, Headers};

#[crate::host(file(module = "decision_gateway"))]
const _: () = ();

#[crate::host(record(module = "decision_gateway", dataclass, emit))]
pub struct DecisionPost {
    pub url: String,
    pub headers: Headers,
    pub body: Extra,
}

#[crate::host(record(module = "decision_gateway", dataclass, emit))]
pub struct DecisionHttpError {
    pub message: String,
    pub request_id: Option<String>,
    pub body: serde_json::Value,
}

#[crate::host(record(module = "decision_gateway", transparent, emit))]
pub enum DecisionReply {
    Success(DecisionResponse),
    Failure(DecisionHttpError),
}

#[crate::host(functions)]
pub trait DecisionRegions {
    #[host(function)]
    fn decision_region(
        regions: Option<Vec<String>>,
        duplex_decisions: bool,
    ) -> Result<Option<String>, Invalid>;
}

/// Gateway protocol over the caller's HTTP session. Each attempt signs a new token.
#[crate::host(class(name = "DecisionGateway"))]
pub trait DecisionGateway: Send + Sync + Sized + 'static {
    #[host(new)]
    fn new(
        model: Option<String>,
        fallback: Option<Vec<String>>,
        region: Option<String>,
        base_url: Option<String>,
        api_key: Option<String>,
        api_secret: Option<String>,
    ) -> Result<Self, Invalid>;

    #[host(getter)]
    fn model(&self) -> String;

    #[host(getter)]
    fn credentials(&self) -> super::GatewayCredentials;

    #[host(call)]
    fn request(
        &self,
        cx: crate::telemetry::Cx,
        batch: DecisionBatch,
    ) -> Result<DecisionPost, ApiError>;

    #[host(call)]
    fn reply(&self, status: i64, headers: Headers, text: String)
    -> Result<DecisionReply, ApiError>;
}
