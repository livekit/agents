use crate::credentials::Credentials;
use lk_agents_abi::errors::{ApiError, ErrorKind, Invalid};
use lk_agents_abi::inference::decisions::{
    self as abi, DecisionHttpError, DecisionPost, DecisionReply,
};
use lk_agents_abi::inference::{GatewayCredentials, InferenceCredentials};
use lk_agents_abi::llm::decisions::DecisionBatch;
use lk_agents_abi::{Extra, Headers};
use lk_agents_core::llm::decisions;
use serde::Deserialize;
use serde_json::{Value, json};

pub struct DecisionGateway {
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
    fn new(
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
        Ok(Self { credentials, model, region, fallback })
    }

    fn model(&self) -> String {
        self.model.clone()
    }
    fn credentials(&self) -> GatewayCredentials {
        self.credentials.clone()
    }

    fn request(
        &self,
        cx: lk_agents_abi::telemetry::Cx,
        batch: DecisionBatch,
    ) -> Result<DecisionPost, ApiError> {
        let credentials = &self.credentials;
        let mut headers: Headers = batch.extra_headers.into_iter().collect();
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
            .into_iter()
            .map(|(name, question)| (name, Value::Object(decisions::encode(&question))))
            .collect();
        let mut body = Extra::new();
        body.insert("model".into(), json!(self.model));
        body.insert("state".into(), Value::String(batch.input));
        body.insert("questions".into(), Value::Object(questions));
        if let Some(models) = &self.fallback {
            let models: Vec<_> = models.iter().map(|model| json!({"model":model})).collect();
            body.insert("fallback".into(), json!({"models":models}));
        }
        Ok(DecisionPost {
            url: format!("{}/decisions", credentials.base_url.trim_end_matches('/')),
            headers,
            body,
        })
    }

    fn reply(
        &self,
        status: i64,
        headers: Headers,
        text: String,
    ) -> Result<DecisionReply, ApiError> {
        let request_id = headers.get("X-LiveKit-Request-Id").map(str::to_owned);
        if status >= 400 {
            let mut message = "inference gateway returned an error".to_owned();
            let body = match serde_json::from_str::<ErrorBody>(&text) {
                Ok(body) => {
                    let detail = if body.error.is_empty() { &body.r#type } else { &body.error };
                    if !detail.is_empty() {
                        message.push_str(": ");
                        message.push_str(detail);
                    }
                    json!(body)
                }
                Err(_) => Value::String(text),
            };
            return Ok(DecisionReply::Failure(DecisionHttpError { message, request_id, body }));
        }
        let envelope: Envelope = serde_json::from_str(&text).map_err(|_| {
            ApiError::new(ErrorKind::Protocol, "invalid inference decision response")
        })?;
        let mut response = decisions::decode(envelope.answers, "invalid decision answer");
        response.model = envelope.model;
        if let Some(fallback) =
            headers.get("X-LiveKit-Inference-Decisions-Model-Fallback").filter(|v| !v.is_empty())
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
        Ok(DecisionReply::Success(response))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::decisions::batch;
    use abi::{DecisionGateway as _, DecisionRegions as _};
    use lk_agents_abi::llm::decisions::DecisionResult;
    use lk_agents_abi::telemetry::Cx;

    fn gateway(fallback: Option<Vec<String>>) -> DecisionGateway {
        DecisionGateway::new(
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
        let post = gateway(None).request(Cx::NONE, input).unwrap();
        assert_eq!(post.url, "https://test.invalid/v1/decisions");
        assert!(post.headers.get("authorization").unwrap().starts_with("Bearer "));
        assert_eq!(post.headers.get("x-livekit-deployment-tags"), Some("eu"));
        assert_eq!(post.headers.get("x-custom"), Some("keep"));
        assert_eq!(
            Value::Object(post.body),
            json!({
                "model": "openai-eu/gpt-6-luna-decisions",
                "state": "hello",
                "questions": {"ready": {"type": "noul", "instructions": "Ready?"}}
            })
        );
    }

    #[test]
    fn explicit_fallback_overrides_the_default_even_when_empty() {
        let fallback = |models| gateway(Some(models)).request(Cx::NONE, batch("hi")).unwrap().body;
        assert_eq!(fallback(vec![])["fallback"], json!({"models": []}));
        assert_eq!(
            fallback(vec!["a".into(), "b".into()])["fallback"],
            json!({"models": [{"model": "a"}, {"model": "b"}]})
        );
    }

    #[test]
    fn a_partial_response_keeps_usage_and_reports_the_serving_model() {
        let mut headers = Headers::new();
        headers.insert("x-livekit-request-id", "header-id");
        headers.insert("x-livekit-inference-decisions-model-fallback", "backup");
        let body = json!({
            "id": "body-id",
            "answers": {
                "ready": {"type": "noul", "noul": 0.6},
                "invalid": {"type": "noul", "noul": 2},
                "refused": {"type": "refusal"}
            },
            "usage": {"input_tokens": 4, "output_tokens": 2}
        });
        let DecisionReply::Success(response) =
            gateway(None).reply(200, headers, body.to_string()).unwrap()
        else {
            panic!("unexpected gateway failure");
        };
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
        let mut headers = Headers::new();
        headers.insert("X-LiveKit-Request-Id", "trace");
        let body = json!({"type":"invalid", "error":"bad model", "hint":"check the name"});
        let DecisionReply::Failure(error) = gateway.reply(400, headers, body.to_string()).unwrap()
        else {
            panic!("accepted a failed request");
        };
        assert_eq!(error.request_id.as_deref(), Some("trace"));
        assert!(error.message.contains("bad model"));
        assert_eq!(error.body, body);

        let Err(error) = gateway.reply(200, Headers::new(), "not json".into()) else {
            panic!("accepted a broken response");
        };
        assert_eq!(error.error_kind, ErrorKind::Protocol);
        assert!(!error.retryable);
    }
}
