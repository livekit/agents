use std::sync::Arc;

use crate::credentials::Credentials;
use lk_agents_abi::errors::{ApiError, ErrorKind, HostError, Invalid, ProviderError};
use lk_agents_abi::inference::decisions::{self as abi, DecisionEvents};
use lk_agents_abi::inference::{GatewayCredentials, InferenceCredentials};
use lk_agents_abi::invoke::Cancellation;
use lk_agents_abi::llm::decisions::{
    DecisionBatch, DecisionCapabilities, DecisionKind, DecisionModel, DecisionResponse,
};
use lk_agents_abi::metrics::base::DecisionMetrics;
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::{ApiConnectOptions, BoxFuture, Clock, Extra, Headers, ProviderId};
use lk_agents_core::llm::decisions;
use lk_agents_net::env::ProcessEnv;
use lk_agents_net::http::exchange::{Exchange, HttpEvent, ResponsePolicy};
use lk_agents_net::http::{GatewayHttp, HeaderMap, Method};
use lk_agents_net::transport::HttpRequest;
use serde::Deserialize;
use serde_json::{Value, json};

pub struct DecisionGateway {
    http: Arc<GatewayHttp>,
    clock: Arc<dyn Clock>,
    label: String,
    events: Arc<dyn DecisionEvents>,
    credentials: GatewayCredentials,
    model: String,
    region: Option<String>,
    fallback: Option<Vec<String>>,
}

impl abi::DecisionRegions for DecisionGateway {
    fn decision_region(
        regions: Option<Vec<String>>,
        duplex_decisions: bool,
    ) -> Result<Option<String>, Invalid> {
        let Some(regions) = regions else { return Ok(None) };
        let Some(region) = regions.first() else {
            return Err(Invalid("region_restrictions is empty; pass a region or None".into()));
        };
        if !matches!(region.as_str(), "us" | "eu" | "india") {
            return Err(Invalid("unsupported region_restrictions; use us, eu or india".into()));
        }
        if regions.iter().any(|r| r != region) {
            return Err(Invalid("region_restrictions takes one region per model".into()));
        }
        if duplex_decisions {
            return Err(Invalid(
                "region_restrictions does not support decisions or triggers".into(),
            ));
        }
        Ok(Some(region.clone()))
    }
}

#[derive(Deserialize)]
struct Envelope {
    answers: Extra,
    #[serde(default)]
    model: String,
    #[serde(default)]
    id: String,
    #[serde(default)]
    usage: Usage,
}

#[derive(Deserialize, Default)]
struct Usage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

#[derive(Deserialize, serde::Serialize, Default)]
#[serde(default)]
struct ErrorBody {
    r#type: String,
    error: String,
    hint: String,
}

impl abi::DecisionGateway for DecisionGateway {
    type Env = ProcessEnv;

    fn new(
        env: &Self::Env,
        label: String,
        events: Arc<dyn DecisionEvents>,
        model: Option<String>,
        fallback: Option<Vec<String>>,
        region: Option<String>,
        base_url: Option<String>,
        api_key: Option<String>,
        api_secret: Option<String>,
    ) -> Result<Self, Invalid> {
        let model = match (model, region.as_deref()) {
            (Some(model), _) => model,
            (None, None) => "openai/gpt-6-luna-decisions".into(),
            (None, Some("us")) => "openai-us/gpt-6-luna-decisions".into(),
            (None, Some("eu")) => "openai-eu/gpt-6-luna-decisions".into(),
            (None, Some(r)) => {
                return Err(Invalid(format!(
                    "no default decision model is served in '{r}'; pass 'model'"
                )));
            }
        };
        let url = match base_url {
            Some(url) => url,
            None => Credentials::decision_gateway_url(region.clone())?,
        };
        let credentials = Credentials::inference_credentials(Some(url), api_key, api_secret)?;
        let http = (env.http)().map_err(|e| Invalid(e.to_string()))?;
        Ok(Self {
            http,
            clock: env.clock.clone(),
            label,
            events,
            credentials,
            model,
            region,
            fallback,
        })
    }

    fn model(&self) -> String {
        self.model.clone()
    }

    fn base_url(&self) -> String {
        self.credentials.base_url.clone()
    }

    fn capabilities(&self) -> DecisionCapabilities {
        DecisionModel::capabilities(self)
    }
}

impl DecisionModel for DecisionGateway {
    fn label(&self) -> String {
        format!("{} ({})", self.label, self.model)
    }

    fn read_id(&self) -> Result<Option<ProviderId>, HostError> {
        Ok(Some(ProviderId {
            label: self.label.clone(),
            model: self.model.clone(),
            provider: "livekit".into(),
        }))
    }

    fn capabilities(&self) -> DecisionCapabilities {
        DecisionCapabilities {
            decision_kinds: vec![
                DecisionKind::Probability,
                DecisionKind::Choice,
                DecisionKind::Score,
            ],
            input_modalities: vec!["text".into()],
        }
    }

    fn metrics<'a>(
        &'a self,
        _: &Cx,
        metrics: DecisionMetrics,
    ) -> BoxFuture<'a, Result<(), HostError>> {
        self.events.collected(metrics);
        Box::pin(std::future::ready(Ok(())))
    }

    fn attempt<'a>(
        &'a self,
        cx: &Cx,
        cancel: Arc<dyn Cancellation>,
        batch: &'a DecisionBatch,
        options: ApiConnectOptions,
    ) -> BoxFuture<'a, Result<DecisionResponse, ProviderError>> {
        let cx = cx.clone();
        Box::pin(async move {
            let request = self.request(cx, batch)?;
            // DecisionRequest owns retries. Each new attempt must mint fresh credentials.
            let mut exchange = Exchange::with_response_policy(
                self.http.clone(),
                Method::POST,
                request,
                &ApiConnectOptions { max_retry: 0, ..options },
                self.clock.clone(),
                ResponsePolicy::Protocol,
            );
            let mut headers = HeaderMap::new();
            let mut body = Vec::new();
            loop {
                let event = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(ApiError::cancelled("decision cancelled").into()),
                    event = exchange.next() => event?,
                };
                match event {
                    HttpEvent::Started => {}
                    HttpEvent::Headers(received) => headers = received,
                    HttpEvent::Bytes(bytes) => body.extend_from_slice(&bytes),
                    HttpEvent::End => break,
                }
            }
            let status = exchange.status().expect("a completed exchange received headers");
            Ok(self.reply(status.as_u16(), &headers, &body)?)
        })
    }
}

impl DecisionGateway {
    fn request(&self, cx: Cx, batch: &DecisionBatch) -> Result<HttpRequest, ApiError> {
        let credentials = &self.credentials;
        let mut headers: Headers = batch.extra_headers.clone().into_iter().collect();
        for (name, value) in Credentials::decision_gateway_headers(
            cx,
            credentials.api_key.clone(),
            credentials.api_secret.clone(),
            self.region.clone(),
        )? {
            headers.insert(name, value);
        }
        let questions: Extra = batch
            .decisions
            .iter()
            .map(|(name, question)| (name.clone(), Value::Object(decisions::encode(question))))
            .collect();
        let mut body = Extra::new();
        body.insert("model".into(), json!(self.model));
        body.insert("state".into(), Value::String(batch.input.clone()));
        body.insert("questions".into(), Value::Object(questions));
        if let Some(models) = &self.fallback {
            let models: Vec<_> = models.iter().map(|model| json!({"model":model})).collect();
            body.insert("fallback".into(), json!({"models":models}));
        }
        Ok(HttpRequest {
            url: format!("{}/decisions", credentials.base_url.trim_end_matches('/')),
            headers,
            body: serde_json::to_vec(&body).expect("decision request is JSON"),
        })
    }

    fn reply(
        &self,
        status: u16,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<DecisionResponse, ApiError> {
        let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok());
        let request_id = header("X-LiveKit-Request-Id").map(str::to_owned);
        if status >= 400 {
            let mut message = "inference gateway returned an error".to_owned();
            let body = match serde_json::from_slice::<ErrorBody>(body) {
                Ok(body) => {
                    let detail = if body.error.is_empty() { &body.r#type } else { &body.error };
                    if !detail.is_empty() {
                        message.push_str(": ");
                        message.push_str(detail);
                    }
                    json!(body)
                }
                Err(_) => Value::String(String::from_utf8_lossy(body).into_owned()),
            };
            let mut error = ApiError::from_http(&message, status.into(), request_id);
            error.body = Some(Box::new(body));
            return Err(error);
        }
        let envelope: Envelope = serde_json::from_slice(body).map_err(|_| {
            ApiError::new(ErrorKind::Protocol, "invalid inference decision response")
        })?;
        let mut response = decisions::decode(envelope.answers, "invalid decision answer");
        response.model = envelope.model;
        if let Some(fallback) =
            header("X-LiveKit-Inference-Decisions-Model-Fallback").filter(|v| !v.is_empty())
        {
            log::warn!(target: lk_agents_abi::LOG_TARGET, model=self.model.as_str(), fallback_model=fallback; "inference decision was served by a fallback model");
            if response.model.is_empty() {
                response.model = fallback.to_owned();
            }
        }
        response.request_id = request_id.filter(|id| !id.is_empty()).unwrap_or(envelope.id);
        response.input_tokens = envelope.usage.input_tokens;
        response.output_tokens = envelope.usage.output_tokens;
        response.provider = "livekit".into();
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::decisions::batch;
    use abi::{DecisionGateway as _, DecisionRegions as _};
    use lk_agents_abi::llm::decisions::DecisionResult;
    struct Events;
    impl DecisionEvents for Events {
        fn collected(&self, _: DecisionMetrics) {}
    }

    fn gateway(fallback: Option<Vec<String>>) -> DecisionGateway {
        DecisionGateway::new(
            &crate::testkit::env(),
            "test".into(),
            Arc::new(Events),
            None,
            fallback,
            Some("eu".into()),
            Some("https://test.invalid/v1/".into()),
            Some("test-key".into()),
            Some("test-secret".into()),
        )
        .unwrap()
    }

    #[test]
    fn region_restrictions_must_select_one_supported_region() {
        let select = |regions: &[&str], duplex| {
            DecisionGateway::decision_region(
                Some(regions.iter().map(|r| r.to_string()).collect()),
                duplex,
            )
        };
        assert_eq!(select(&["eu", "eu"], false).unwrap().as_deref(), Some("eu"));
        assert!(select(&[], false).is_err());
        assert!(select(&["us", "eu"], false).is_err());
        assert!(select(&["unknown"], false).is_err());
        assert!(select(&["us"], true).is_err());
    }

    #[test]
    fn request_uses_regional_credentials_and_preserves_custom_headers() {
        let mut input = batch("hello");
        input.extra_headers = [
            ("authorization".into(), "caller".into()),
            ("x-livekit-deployment-tags".into(), "us".into()),
            ("X-Custom".into(), "keep".into()),
        ]
        .into();
        let post = gateway(None).request(Cx::NONE, &input).unwrap();
        assert_eq!(post.url, "https://test.invalid/v1/decisions");
        assert!(post.headers.get("authorization").unwrap().starts_with("Bearer "));
        assert_eq!(post.headers.get("x-livekit-deployment-tags"), Some("eu"));
        assert_eq!(post.headers.get("x-custom"), Some("keep"));
        assert_eq!(
            serde_json::from_slice::<Value>(&post.body).unwrap(),
            json!({
                "model": "openai-eu/gpt-6-luna-decisions",
                "state": "hello",
                "questions": {"ready": {"type": "noul", "instructions": "Ready?"}}
            })
        );
    }

    #[test]
    fn explicit_fallback_overrides_the_default_even_when_empty() {
        let fallback = |models| {
            let post = gateway(Some(models)).request(Cx::NONE, &batch("hi")).unwrap();
            serde_json::from_slice::<Value>(&post.body).unwrap()
        };
        assert_eq!(fallback(vec![])["fallback"], json!({"models": []}));
        assert_eq!(
            fallback(vec!["a".into(), "b".into()])["fallback"],
            json!({"models": [{"model": "a"}, {"model": "b"}]})
        );
    }

    #[test]
    fn a_partial_response_keeps_usage_and_reports_the_serving_model() {
        let mut headers = HeaderMap::new();
        headers.insert("x-livekit-request-id", "header-id".parse().unwrap());
        headers.insert("x-livekit-inference-decisions-model-fallback", "backup".parse().unwrap());
        let body = json!({
            "id": "body-id",
            "answers": {
                "ready": {"type": "noul", "noul": 0.6},
                "invalid": {"type": "noul", "noul": 2},
                "refused": {"type": "refusal"}
            },
            "usage": {"input_tokens": 4, "output_tokens": 2}
        });
        let response =
            gateway(None).reply(200, &headers, &serde_json::to_vec(&body).unwrap()).unwrap();
        assert_eq!(response.provider, "livekit");
        assert_eq!(response.request_id, "header-id");
        assert_eq!(response.model, "backup");
        assert_eq!((response.input_tokens, response.output_tokens), (Some(4), Some(2)));
        let DecisionResult::Probability(answer) = &response.results["ready"] else {
            panic!("expected a probability");
        };
        assert_eq!(answer.value, 0.6);
        assert_eq!(response.errors["invalid"], "invalid decision answer");
        assert_eq!(response.errors["refused"], "the model declined this decision");
    }

    #[test]
    fn http_failures_keep_the_gateway_detail_and_malformed_successes_are_final() {
        let gateway = gateway(None);
        let mut headers = HeaderMap::new();
        headers.insert("x-livekit-request-id", "trace".parse().unwrap());
        let body = json!({"type":"invalid", "error":"bad model", "hint":"check the name"});
        let error = gateway.reply(400, &headers, &serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.status_code, Some(400));
        assert_eq!(error.request_id.as_deref(), Some("trace"));
        assert!(error.message.contains("bad model"));
        assert_eq!(error.body.as_deref(), Some(&body));

        let error = gateway.reply(200, &HeaderMap::new(), b"not json").unwrap_err();
        assert_eq!(error.error_kind, ErrorKind::Protocol);
        assert!(!error.retryable);
    }
}
