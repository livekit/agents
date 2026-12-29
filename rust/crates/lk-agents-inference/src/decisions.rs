use std::sync::Arc;
use std::time::Duration;

use lk_agents_abi::errors::{ApiError, ErrorKind, Invalid, ProviderError, Timeout};
use lk_agents_abi::invoke::Cancellation;
use lk_agents_abi::llm::decisions::{
    self as abi, DecisionBatch, DecisionKind, DecisionModel, DecisionResponse, DecisionTools,
};
use lk_agents_abi::metrics::base::{DecisionMetrics, Metadata};
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::telemetry::spans::inference::{DecisionEvaluation, DecisionEvaluationEnd};
use lk_agents_abi::{ApiConnectOptions, Clock, HOST_TEARDOWN_TIMEOUT, ProviderId, Ts, timeout};
use lk_agents_core::llm::decisions;
use lk_agents_core::request::Policy;
use lk_agents_net::env::ProcessEnv;
use tokio_util::sync::CancellationToken;

#[derive(Clone)]
pub struct DecisionRequest {
    batch: Arc<DecisionBatch>,
    clock: Arc<dyn Clock>,
    pub(crate) caller: Option<Arc<dyn Cancellation>>,
}

// A queued host call can start before the executor next polls the fallback chain.
// Let it see both the attempt's own cancellation and the caller's immediately.
struct AttemptCancel {
    stop: CancellationToken,
    caller: Option<Arc<dyn Cancellation>>,
}

impl Cancellation for AttemptCancel {
    fn is_cancelled(&self) -> bool {
        self.stop.is_cancelled() || self.caller.as_ref().is_some_and(|c| c.is_cancelled())
    }

    fn cancelled(&self) -> lk_agents_abi::BoxFuture<'_, ()> {
        let Some(caller) = &self.caller else {
            return Box::pin(self.stop.cancelled());
        };
        Box::pin(async move {
            tokio::select! {
                () = self.stop.cancelled() => {},
                () = caller.cancelled() => {},
            }
        })
    }
}

impl abi::DecisionRequest for DecisionRequest {
    type Env = ProcessEnv;

    fn new(
        env: &Self::Env,
        batch: DecisionBatch,
        kinds: Vec<DecisionKind>,
    ) -> Result<Self, Invalid> {
        decisions::validate_questions(&batch.decisions, &kinds)?;
        Ok(Self::prepared(env.clock.clone(), batch))
    }

    async fn evaluate(
        &self,
        cx: Cx,
        model: Arc<dyn DecisionModel>,
        conn_options: ApiConnectOptions,
    ) -> Result<DecisionResponse, ProviderError> {
        self.execute(&cx, model.as_ref(), conn_options, CancellationToken::new()).await
    }
}

impl DecisionRequest {
    /// The caller already checked the questions at submission or guardrail registration.
    pub fn prepared(clock: Arc<dyn Clock>, batch: DecisionBatch) -> Self {
        Self { clock, batch: Arc::new(batch), caller: None }
    }

    pub async fn execute(
        &self,
        cx: &Cx,
        model: &dyn DecisionModel,
        conn_options: ApiConnectOptions,
        stop: CancellationToken,
    ) -> Result<DecisionResponse, ProviderError> {
        decisions::Decisions::decision_input(
            model.capabilities(),
            true,
            self.batch.audio.is_some(),
        )
        .map_err(|e| ApiError::new(ErrorKind::InvalidRequest, e.0))?;
        let Some(identity) = model.read_id()? else {
            // The chain applies each member's policy and reports only the member's usage.
            return self.attempt(cx, model, conn_options, &stop, None, None).await;
        };
        let start = self.clock.now();
        let span = lk_agents_telemetry::start(
            cx,
            DecisionEvaluation {
                model: identity.model.clone(),
                provider: identity.provider.clone(),
                count: self.batch.decisions.len() as u64,
                audio_duration: self.batch.audio.as_ref().map(|frame| frame.duration()),
            },
        );
        let result = self.run(span.cx(), model, identity, conn_options, start, &stop).await;
        match &result {
            Ok(response) => lk_agents_telemetry::end(
                span,
                DecisionEvaluationEnd {
                    model: response.model.clone(),
                    id: (!response.request_id.is_empty()).then(|| response.request_id.clone()),
                    errors: response.errors.len() as u64,
                    input_tokens: response.input_tokens,
                    output_tokens: response.output_tokens,
                },
            ),
            Err(error) => lk_agents_telemetry::end(span, error),
        }
        result
    }

    async fn attempt(
        &self,
        cx: &Cx,
        model: &dyn DecisionModel,
        options: ApiConnectOptions,
        stop: &CancellationToken,
        read: Option<Ts>,
        total: Option<Ts>,
    ) -> Result<DecisionResponse, ProviderError> {
        let clock = self.clock.as_ref();
        let cancel =
            Arc::new(AttemptCancel { stop: stop.child_token(), caller: self.caller.clone() });
        let mut attempt = model.attempt(cx, cancel.clone(), &self.batch, options);
        let error = tokio::select! {
            biased;
            _ = stop.cancelled() => ApiError::cancelled("decision cancelled"),
            result = &mut attempt => {
                // The host can acknowledge cancellation with its own exception before the
                // chain wakes. Reporting that as an outage would replay the stale batch.
                if cancel.is_cancelled() {
                    return Err(ApiError::cancelled("decision cancelled").into());
                }
                return result;
            }
            _ = crate::wait_for_deadline(clock, total) => ApiError::timed_out(Timeout::Total).into_final(),
            _ = crate::wait_for_deadline(clock, read) => ApiError::timed_out(Timeout::Read),
        };
        // Keep the settlement future alive until the provider acknowledges cancellation.
        cancel.stop.cancel();
        if timeout(clock, HOST_TEARDOWN_TIMEOUT, attempt).await.is_err() {
            log::error!(target: lk_agents_abi::LOG_TARGET, "decision attempt cleanup timed out");
            return Err(error.into_final().into());
        }
        Err(error.into())
    }

    async fn run(
        &self,
        cx: &Cx,
        model: &dyn DecisionModel,
        identity: ProviderId,
        conn_options: ApiConnectOptions,
        start: Ts,
        stop: &CancellationToken,
    ) -> Result<DecisionResponse, ProviderError> {
        let clock = self.clock.as_ref();
        let policy = Policy::from_options(&conn_options);
        let total =
            conn_options.total_timeout.map(|s| start.saturating_add(Duration::from_secs_f64(s)));
        let mut retries = 0;
        let mut response = loop {
            let now = clock.now();
            if total.is_some_and(|deadline| now >= deadline) {
                return Err(ApiError::timed_out(Timeout::Total).into_final().into());
            }
            let read = conn_options.read_deadline(now);
            let error = match self.attempt(cx, model, conn_options, stop, read, total).await {
                Ok(response) => break response,
                Err(error) => error,
            };
            let failure = error.attempt_error();
            let Some(delay) = policy.retry_delay(retries, failure.retryable) else {
                return Err(error);
            };
            let retry_at = clock.now().saturating_add(failure.retry_after().unwrap_or(delay));
            tokio::select! {
                _ = stop.cancelled() => return Err(ApiError::cancelled("decision cancelled").into()),
                _ = clock.wait_until(total.map_or(retry_at, |at| at.min(retry_at))) => {}
            }
            retries += 1;
        };
        if response.model.is_empty() {
            response.model = identity.model;
        }
        if response.provider.is_empty() {
            response.provider = identity.provider;
        }
        // Usage belongs to the completed request even if its answers are ambiguous.
        model
            .metrics(
                cx,
                DecisionMetrics {
                    label: identity.label,
                    request_id: response.request_id.clone(),
                    timestamp: cx.now_nanos() as f64 / 1e9,
                    duration: clock.now().saturating_duration_since(start).as_secs_f64(),
                    input_tokens: response.input_tokens,
                    output_tokens: response.output_tokens,
                    metadata: Some(Metadata {
                        model_name: Some(response.model.clone()),
                        model_provider: Some(response.provider.clone()),
                    }),
                },
            )
            .await?;
        decisions::validate(&self.batch, response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::decisions::batch;
    use lk_agents_abi::errors::HostError;
    use lk_agents_abi::llm::decisions::DecisionCapabilities;
    use lk_agents_abi::{BoxFuture, VirtualClock};
    use parking_lot::Mutex;

    struct Provider(Mutex<Vec<&'static str>>);

    impl DecisionModel for Provider {
        fn label(&self) -> String {
            "test".into()
        }

        fn read_id(&self) -> Result<Option<ProviderId>, HostError> {
            Ok(Some(ProviderId::of_label(self.label())))
        }

        fn capabilities(&self) -> DecisionCapabilities {
            DecisionCapabilities {
                decision_kinds: vec![DecisionKind::Probability],
                input_modalities: vec!["text".into()],
            }
        }

        fn attempt<'a>(
            &'a self,
            _: &Cx,
            cancel: Arc<dyn lk_agents_abi::invoke::Cancellation>,
            _: &'a DecisionBatch,
            _: ApiConnectOptions,
        ) -> BoxFuture<'a, Result<DecisionResponse, ProviderError>> {
            Box::pin(async move {
                if self.0.lock().is_empty() {
                    self.0.lock().push("started");
                    cancel.cancelled().await;
                    self.0.lock().push("settled");
                    return Err(ApiError::connection(Some("host call interrupted".into())).into());
                }
                self.0.lock().push("retried");
                Ok(DecisionResponse::default())
            })
        }

        fn metrics<'a>(
            &'a self,
            _: &Cx,
            metrics: DecisionMetrics,
        ) -> BoxFuture<'a, Result<(), HostError>> {
            assert_eq!(metrics.label, self.label());
            self.0.lock().push("usage");
            Box::pin(std::future::ready(Ok(())))
        }
    }

    #[tokio::test]
    async fn a_host_error_after_caller_cancellation_is_not_a_provider_failure() {
        let provider = Provider(Mutex::default());
        let caller = Arc::new(lk_agents_net::task::Cancellation::default());
        let mut request = DecisionRequest::prepared(Arc::new(VirtualClock::new()), batch("yes"));
        request.caller = Some(caller.clone());
        let options = ApiConnectOptions { max_retry: 0, ..Default::default() };
        let mut run =
            Box::pin(request.execute(&Cx::NONE, &provider, options, CancellationToken::new()));
        assert!(futures_util::poll!(&mut run).is_pending());
        caller.cancel();
        let error = run.await.unwrap_err();
        assert_eq!(error.api_kind(), Some(lk_agents_abi::errors::ApiErrorKind::Cancelled));
        assert_eq!(*provider.0.lock(), ["started", "settled"]);
    }

    // A binding implements just one attempt. The executor owns cleanup, retries and validation.
    #[tokio::test]
    async fn a_retry_waits_for_provider_cleanup_and_records_usage_once() {
        let provider = Provider(Mutex::default());
        let request = DecisionRequest::prepared(Arc::new(VirtualClock::new()), batch("yes"));
        let options = ApiConnectOptions {
            max_retry: 1,
            retry_interval: 0.0,
            read_timeout: Some(0.0),
            ..Default::default()
        };
        let response =
            request.execute(&Cx::NONE, &provider, options, CancellationToken::new()).await.unwrap();
        assert_eq!(response.errors["ready"], "missing decision answer");
        assert_eq!(*provider.0.lock(), ["started", "settled", "retried", "usage"]);
    }
}
