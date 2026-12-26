use std::collections::BTreeMap;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::errors::{Invalid, ProviderError};
use crate::telemetry::Cx;
use crate::{ApiConnectOptions, AudioFrame, BoxFuture, Extra};

#[crate::host(file(module = "decisions", path = "livekit.agents.llm"))]
const _: () = ();

#[crate::host(record(module = "decisions", extract, emit))]
#[crate::host(wire_strs)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionKind {
    Probability,
    Choice,
    Score,
}

/// Estimate the probability that the prompt is true.
#[crate::host(record(module = "decisions", dataclass, frozen, emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct Probability {
    pub prompt: String,
}

/// Select one named option. Descriptions explain when each option applies.
#[crate::host(record(module = "decisions", dataclass, frozen, emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub prompt: String,
    pub options: IndexMap<String, String>,
}

/// Estimate the expected index on an ordered scale, starting at zero.
#[crate::host(record(module = "decisions", dataclass, frozen, emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub prompt: String,
    pub levels: Vec<String>,
}

#[crate::host(record(module = "decisions", transparent, emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    Probability(Probability),
    Choice(Choice),
    Score(Score),
}

#[crate::host(record(
    module = "decisions",
    pydantic,
    constant(kind = "probability"),
    emit,
    extract
))]
#[derive(Clone, Debug, PartialEq)]
pub struct ProbabilityResult {
    #[host(
        annotation = "typing.Annotated[float, pydantic.Field(ge=0, le=1, allow_inf_nan=False)]"
    )]
    pub value: f64,
    #[host(default_factory = "dict")]
    pub provider_data: Extra,
}

#[crate::host(record(module = "decisions", pydantic, constant(kind = "choice"), emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct ChoiceResult {
    pub value: String,
    #[host(default = None, annotation = "dict[str, typing.Annotated[float, pydantic.Field(ge=0, le=1, allow_inf_nan=False)]] | None")]
    pub probabilities: Option<IndexMap<String, f64>>,
    #[host(default_factory = "dict")]
    pub provider_data: Extra,
}

#[crate::host(record(module = "decisions", pydantic, constant(kind = "score"), emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreResult {
    #[host(annotation = "typing.Annotated[float, pydantic.Field(ge=0, allow_inf_nan=False)]")]
    pub value: f64,
    #[host(
        annotation = "dict[int, typing.Annotated[float, pydantic.Field(ge=0, le=1, allow_inf_nan=False)]]"
    )]
    pub probabilities: BTreeMap<i64, f64>,
    pub levels: Vec<String>,
    #[host(default_factory = "dict")]
    pub provider_data: Extra,
}

#[crate::host(record(module = "decisions", transparent, discriminator = "kind", emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub enum DecisionResult {
    Probability(ProbabilityResult),
    Choice(ChoiceResult),
    Score(ScoreResult),
}

#[crate::host(record(module = "decisions", pydantic, emit, extract))]
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DecisionResponse {
    pub results: IndexMap<String, DecisionResult>,
    /// Failed decisions are absent from results.
    #[host(default_factory = "dict")]
    pub errors: IndexMap<String, String>,
    #[host(default = "")]
    pub model: String,
    #[host(default = "")]
    pub provider: String,
    #[host(default = "")]
    pub request_id: String,
    #[host(default = None, annotation = "typing.Annotated[int, pydantic.Field(ge=0)] | None")]
    pub input_tokens: Option<u64>,
    #[host(default = None, annotation = "typing.Annotated[int, pydantic.Field(ge=0)] | None")]
    pub output_tokens: Option<u64>,
}

#[crate::host(record(module = "decision_request", dataclass, emit, extract))]
#[derive(Clone, Debug)]
pub struct DecisionBatch {
    pub input: String,
    pub decisions: IndexMap<String, Decision>,
    pub audio: Option<AudioFrame>,
    pub extra_headers: IndexMap<String, String>,
}

#[crate::host(record(module = "decisions", dataclass, frozen, emit, extract))]
#[derive(Clone, Debug, PartialEq)]
pub struct DecisionCapabilities {
    pub decision_kinds: Vec<DecisionKind>,
    #[host(
        default_factory = "builtins.list(['text'])",
        annotation = "list[typing.Literal['text', 'audio']]"
    )]
    pub input_modalities: Vec<String>,
}

#[crate::host(functions)]
pub trait DecisionTools {
    #[host(function)]
    fn decision_transcript(items: Vec<crate::ChatItem>, include_context_events: bool) -> String;

    #[host(function)]
    fn decision_input(
        capabilities: DecisionCapabilities,
        has_input: bool,
        audio: bool,
    ) -> Result<(), Invalid>;

    #[host(function)]
    fn decision_question(definition: Decision) -> Extra;

    #[host(function)]
    fn decision_answers(answers: Extra, invalid: String) -> DecisionResponse;
}

#[crate::host(proxy(host = "livekit.agents.llm.DecisionModel", generic, owns))]
pub trait DecisionModel: Send + Sync {
    #[host(read_once, name = "_core_label")]
    fn label(&self) -> String;

    /// A native chain attributes each attempt to its member.
    #[host(call, name = "_core_id")]
    fn read_id(&self) -> Result<Option<crate::ProviderId>, crate::errors::HostError> {
        Ok(None)
    }

    #[host(read_once, name = "_core_capabilities")]
    fn capabilities(&self) -> DecisionCapabilities;

    #[host(await, name = "_core_metrics")]
    fn metrics<'a>(
        &'a self,
        cx: &Cx,
        metrics: crate::metrics::base::DecisionMetrics,
    ) -> BoxFuture<'a, Result<(), crate::errors::HostError>>;

    #[host(await, name = "_core_attempt")]
    fn attempt<'a>(
        &'a self,
        cx: &Cx,
        #[host(cancel)] cancel: Arc<dyn crate::invoke::Cancellation>,
        batch: &'a DecisionBatch,
        conn_options: ApiConnectOptions,
    ) -> BoxFuture<'a, Result<DecisionResponse, ProviderError>>;
}

#[crate::host(class(name = "DecisionRequest"))]
pub trait DecisionRequest: Send + Sync + Sized + 'static {
    #[host(env)]
    type Env;

    #[host(init)]
    fn new(
        env: &Self::Env,
        batch: DecisionBatch,
        kinds: Vec<DecisionKind>,
    ) -> Result<Self, Invalid>;

    #[host(await)]
    async fn evaluate(
        &self,
        cx: Cx,
        model: Arc<dyn DecisionModel>,
        conn_options: ApiConnectOptions,
    ) -> Result<DecisionResponse, ProviderError>;
}

#[crate::host(class(name = "FallbackDecision", native = DecisionModel))]
pub trait FallbackDecision: Send + Sync + Sized + 'static {
    #[host(env)]
    type Env;

    #[host(init)]
    fn new(
        env: &Self::Env,
        observer: Arc<dyn crate::llm::fallback::ChainObserver>,
        models: Vec<Arc<dyn DecisionModel>>,
        attempt_timeout: f64,
        max_retry_per_model: u32,
        retry_interval: f64,
    ) -> Result<Self, Invalid>;

    #[host(getter, name = "_core_chain_capabilities")]
    fn capabilities(&self) -> DecisionCapabilities;

    #[host(getter, name = "_core_active_index")]
    fn active_index(&self) -> usize;

    #[host(await, name = "_core_native_evaluate")]
    async fn evaluate(
        &self,
        cx: Cx,
        batch: DecisionBatch,
        conn_options: ApiConnectOptions,
    ) -> Result<DecisionResponse, ProviderError>;

    #[host(await)]
    async fn aclose(&self);
}
