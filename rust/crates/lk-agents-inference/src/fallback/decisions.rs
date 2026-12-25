use crate::decisions::DecisionRequest;
use async_trait::async_trait;
use lk_agents_abi::errors::{HostError, Invalid, ProviderError};
use lk_agents_abi::invoke::Cancellation;
use lk_agents_abi::llm::decisions::{
    self as abi, DecisionBatch, DecisionCapabilities, DecisionModel, DecisionResponse,
};
use lk_agents_abi::metrics::base::DecisionMetrics;
use lk_agents_abi::telemetry::Cx;
use lk_agents_abi::{ApiConnectOptions, BoxFuture};
use lk_agents_core::llm::decisions::fallback_capabilities;
use lk_agents_net::env::ProcessEnv;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

use super::ChainPolicy;
use super::chain::{Attempt, Backend, ChainCall, ChainObserver, FallbackChain, RecoveryMode};

struct Member {
    model: Arc<dyn DecisionModel>,
    max_retry: u32,
}

#[async_trait]
impl Backend for Member {
    type Req = (Cx, DecisionRequest);
    type Session = (Cx, DecisionRequest, ApiConnectOptions);

    fn resource_id(&self) -> lk_agents_abi::resources::ResourceId {
        super::backend_resource(self.model.as_ref(), None)
    }

    fn label(&self) -> String {
        self.model.label()
    }

    fn failed(&self, _: ProviderError, _: bool) {}

    async fn open(
        &self,
        req: &Self::Req,
        conn: &ApiConnectOptions,
    ) -> Result<Self::Session, ProviderError> {
        let options = ApiConnectOptions { max_retry: self.max_retry, ..*conn };
        Ok((req.0.clone(), req.1.clone(), options))
    }

    async fn recover(
        &self,
        req: &Self::Req,
        conn: &ApiConnectOptions,
        _: RecoveryMode,
        stop: CancellationToken,
    ) -> Result<bool, ProviderError> {
        let (cx, request, options) = self.open(req, conn).await?;
        request.execute(&cx, self.model.as_ref(), options, stop).await.map(|_| true)
    }
}

pub struct FallbackDecision {
    chain: FallbackChain<Member>,
    capabilities: DecisionCapabilities,
}

impl abi::FallbackDecision for FallbackDecision {
    type Env = ProcessEnv;

    fn new(
        env: &Self::Env,
        observer: Arc<dyn ChainObserver>,
        models: Vec<Arc<dyn DecisionModel>>,
        attempt_timeout: f64,
        max_retry_per_model: u32,
        retry_interval: f64,
    ) -> Result<Self, Invalid> {
        let capabilities =
            fallback_capabilities(models.iter().map(|m| m.capabilities()).collect())?;
        let policy = ChainPolicy {
            // A decision is atomic. Exhaust the member's retries before marking it down
            // and starting a recovery probe, which would otherwise race the retry.
            max_retry_per_backend: 0,
            attempt_timeout: Some(attempt_timeout),
            retry_interval: Some(retry_interval),
            sticky: false,
        };
        let spawner = (env.spawner)().map_err(|e| Invalid(e.to_string()))?;
        let entries = models
            .into_iter()
            .map(|model| Arc::new(Member { model, max_retry: max_retry_per_model }))
            .collect();
        Ok(Self {
            capabilities,
            chain: FallbackChain::new(entries, policy, env.clock.clone(), spawner, observer)?,
        })
    }

    fn capabilities(&self) -> DecisionCapabilities {
        self.capabilities.clone()
    }

    fn active_index(&self) -> usize {
        (0..self.chain.entries().len()).find(|i| self.chain.is_available(*i)).unwrap_or(0)
    }

    async fn evaluate(
        &self,
        cx: Cx,
        batch: DecisionBatch,
        conn_options: ApiConnectOptions,
    ) -> Result<DecisionResponse, ProviderError> {
        self.run(cx, batch, conn_options, self.chain.request_stop(), None).await
    }

    async fn aclose(&self) {
        self.chain.close().await;
    }
}

impl FallbackDecision {
    async fn run(
        &self,
        cx: Cx,
        batch: DecisionBatch,
        conn_options: ApiConnectOptions,
        stop: CancellationToken,
        caller: Option<Arc<dyn Cancellation>>,
    ) -> Result<DecisionResponse, ProviderError> {
        // The adapter sets every phase timeout, including for recovery probes.
        // Keep the caller's total deadline across retries and fallback.
        let call = ChainCall {
            conn_options: ApiConnectOptions {
                pool_timeout: None,
                connect_timeout: None,
                write_timeout: None,
                read_timeout: None,
                ..conn_options
            },
            accepted_at: self.chain.clock().now(),
            slot: RecoveryMode::OneShot,
        };
        self.chain
            .run_cancellable(
                &(cx, DecisionRequest::prepared(self.chain.clock(), batch)),
                call,
                &mut (),
                stop,
                move |_, member, (cx, mut request, options), _, stop| {
                    // Only foreground attempts belong to the caller. Recovery probes outlive it.
                    request.caller = caller.clone();
                    Box::pin(async move {
                        match request.execute(&cx, member.model.as_ref(), options, stop).await {
                            Ok(response) => Attempt::Served(response),
                            Err(error) => Attempt::Failed { error, produced_output: false },
                        }
                    })
                },
            )
            .await
    }
}

/// A guardrail or another chain can use a fallback without going back through the host.
impl DecisionModel for FallbackDecision {
    fn label(&self) -> String {
        "DecisionModelFallbackAdapter".into()
    }

    fn capabilities(&self) -> DecisionCapabilities {
        self.capabilities.clone()
    }

    fn metrics<'a>(&'a self, _: &Cx, _: DecisionMetrics) -> BoxFuture<'a, Result<(), HostError>> {
        Box::pin(std::future::ready(Ok(())))
    }

    fn attempt<'a>(
        &'a self,
        cx: &Cx,
        cancel: Arc<dyn Cancellation>,
        batch: &'a DecisionBatch,
        conn_options: ApiConnectOptions,
    ) -> BoxFuture<'a, Result<DecisionResponse, ProviderError>> {
        let stop = self.chain.request_stop();
        let run =
            self.run(cx.clone(), batch.clone(), conn_options, stop.clone(), Some(cancel.clone()));
        Box::pin(async move {
            tokio::pin!(run);
            tokio::select! {
                result = &mut run => return result,
                _ = cancel.cancelled() => stop.cancel(),
            }
            run.await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::decisions::{batch, model};
    use crate::testkit::fallback::{boom, until, within};
    use lk_agents_abi::llm::decisions::FallbackDecision as _;

    fn fallback(models: Vec<Arc<dyn DecisionModel>>) -> FallbackDecision {
        FallbackDecision::new(
            &ProcessEnv::current_runtime(),
            Arc::new(crate::fallback::IgnoreEvents),
            models,
            10.0,
            0,
            0.0,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn recovery_replays_the_failed_batch_and_restores_the_primary_after_success() {
        let (primary, mut first) = model("primary");
        let (secondary, mut second) = model("secondary");
        let chain = fallback(vec![primary, secondary]);
        let evaluate = |input: &str| {
            let mut request = batch(input);
            request.extra_headers.insert("region".into(), "eu".into());
            chain.evaluate(Cx::NONE, request, ApiConnectOptions::default())
        };
        within("decision model recovery", async {
            let (result, probe) = tokio::join!(evaluate("first"), async {
                first.recv().await.unwrap().reply.send(Err(boom("offline"))).unwrap();
                second.recv().await.unwrap().answer(0.1);
                first.recv().await.unwrap()
            });
            assert_eq!(result.unwrap().model, "secondary");
            assert_eq!(probe.batch.input, "first");
            assert_eq!(probe.batch.extra_headers["region"], "eu");
            let (result, ()) = tokio::join!(evaluate("second"), async {
                second.recv().await.unwrap().answer(0.2);
            });
            assert_eq!(result.unwrap().model, "secondary");
            probe.answer(0.8);
            until("primary restored", || chain.active_index() == 0).await;
            let (result, ()) = tokio::join!(evaluate("third"), async {
                let call = first.recv().await.unwrap();
                assert_eq!(call.batch.input, "third");
                call.answer(0.9);
            });
            assert_eq!(result.unwrap().model, "primary");
            chain.aclose().await;
        })
        .await;
    }

    #[tokio::test]
    async fn close_cancels_and_settles_an_unanswered_probe() {
        let (primary, mut first) = model("primary");
        let chain = fallback(vec![primary]);
        within("closing the probe", async {
            let (result, probe) = tokio::join!(
                chain.evaluate(Cx::NONE, batch("first"), ApiConnectOptions::default()),
                async {
                    first.recv().await.unwrap().reply.send(Err(boom("offline"))).unwrap();
                    first.recv().await.unwrap()
                }
            );
            assert!(result.is_err());
            chain.aclose().await;
            assert!(probe.cancel.is_cancelled());
            assert!(probe.reply.is_closed());
        })
        .await;
    }

    #[tokio::test]
    async fn a_member_observes_caller_cancellation_before_the_chain_is_polled_again() {
        let (primary, mut calls) = model("primary");
        let chain = fallback(vec![primary]);
        within("guardrail cancellation", async {
            let caller = Arc::new(lk_agents_net::task::Cancellation::default());
            let request = batch("partial");
            let mut run =
                chain.attempt(&Cx::NONE, caller.clone(), &request, ApiConnectOptions::default());
            let member = tokio::select! {
                _ = &mut run => panic!("completed before the provider answered"),
                call = calls.recv() => call.unwrap(),
            };
            caller.cancel();
            assert!(member.cancel.is_cancelled());
            assert!(run.await.is_err());
            chain.aclose().await;
        })
        .await;
    }
}
