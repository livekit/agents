use std::sync::Arc;

use crate::errors::Invalid;
use crate::llm::decisions::DecisionCapabilities;
use crate::metrics::base::DecisionMetrics;

#[crate::host(functions)]
pub trait DecisionRegions {
    #[host(function)]
    fn decision_region(
        regions: Option<Vec<String>>,
        duplex_decisions: bool,
    ) -> Result<Option<String>, Invalid>;
}

/// A native gateway reports usage to its host model without retaining it.
#[crate::host(proxy(host = "livekit.agents.inference.DecisionModel", self_events))]
pub trait DecisionEvents: Send + Sync {
    #[host(notify, name = "_core_gateway_metrics")]
    fn collected(&self, metrics: DecisionMetrics);
}

/// LiveKit Inference decision provider. Each attempt signs a new token.
#[crate::host(class(name = "DecisionGateway", native = crate::llm::decisions::DecisionModel))]
pub trait DecisionGateway: Send + Sync + Sized + 'static {
    #[host(env)]
    type Env;

    #[host(init)]
    #[allow(clippy::too_many_arguments, reason = "mirrors the model constructor")]
    fn new(
        env: &Self::Env,
        #[host(label)] label: String,
        events: Arc<dyn DecisionEvents>,
        model: Option<String>,
        fallback: Option<Vec<String>>,
        region: Option<String>,
        base_url: Option<String>,
        api_key: Option<String>,
        api_secret: Option<String>,
    ) -> Result<Self, Invalid>;

    #[host(getter)]
    fn model(&self) -> String;

    #[host(getter, name = "_core_base_url")]
    fn base_url(&self) -> String;

    #[host(getter, name = "_core_gateway_capabilities")]
    fn capabilities(&self) -> DecisionCapabilities;
}
